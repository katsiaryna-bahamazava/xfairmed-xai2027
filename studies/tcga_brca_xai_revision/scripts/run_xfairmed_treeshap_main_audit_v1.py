#!/usr/bin/env python3
"""TreeSHAP repeat of the XFAIR-MED main explanation audit for the two tree models.

Recomputes attribution similarity (ASS) and explanation robustness (ERS) for the
saved random-forest and XGBoost outer-fold pipelines of the frozen 5x5 run, using
TreeSHAP instead of coordinate-median occlusion.  Nothing is retrained and the
original run is only read.

Two TreeSHAP variants:
  interventional   probability of ILC, 100 training-fold background patients
                   (same output scale as the occlusion audit; primary)
  path_dependent   tree-path-dependent TreeSHAP (RF: probability; XGBoost: log-odds)

Same held-out rows, same ERS perturbation (Gaussian, 1% of outer-training SD on
non-mutation features, SeedSequence(20261027, repeat, fold)), same six supported
audit attributes, same Jensen-Shannon ASS and clipped relative-L1 ERS definitions
as the occlusion audit.  Checks before any result is written:
  * saved held-out probabilities are reproduced by the loaded pipelines;
  * the occlusion ASS recomputed from the archived occlusion files is printed next
    to the SHAP values so it can be compared with the published Table.

Outputs (aggregate only, no patient-level rows): one ASS table and one ERS table
per variant, and an explainer-agreement table.

Example (Windows, from the repository root):
  python run_xfairmed_treeshap_main_audit_v1.py --repo-root . ^
     --csv C:/.../raw/brca_data_w_subtypes.csv ^
     --run-dir studies/tcga_brca_xai_revision/runs/v2_unified_resumable_NON_PAPER_fullgrid_5x5_20261026 ^
     --occlusion-dir studies/tcga_brca_xai_revision/reports/xai_full5x5_explanations_v1 ^
     --support-csv studies/tcga_brca_xai_revision/reports/xai_full5x5_20261027/frozen_subgroup_support.csv ^
     --out-dir studies/tcga_brca_xai_revision/reports/xai_treeshap_main_audit_20261117
Requires: numpy, pandas, scipy, scikit-learn, xgboost (versions of the frozen run) and shap.
"""
from __future__ import annotations
import argparse, io, json, importlib.util, warnings
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')
MODELS=('random_forest','xgboost'); N=705; D=1930
ATTR=['audit_ER_Status','audit_PR_Status','audit_HER2_Final_Status','audit_PIK3CA_mut_status',
      'audit_CDH1_mut_status','audit_ECadherin_low_status']

def need(ok,msg):
    if not ok: raise RuntimeError('TREESHAP AUDIT STOP: '+msg)

def load_cohort(root,csv,run):
    src=root/'studies/tcga_brca_model_agnostic_fairness/scripts/tcga_brca_setup.py'
    spec=importlib.util.spec_from_file_location('xfm_v2_legacy_setup',src); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    with redirect_stdout(io.StringIO()):
        raw=m.load_data(csv); df=m.define_target_ilc_vs_idc(raw); exc=m.get_leakage_features(df)
        cols=m.define_predictor_panels(df,exc)['omics_leakage_safe']; df,attrs=m.define_audited_attributes(df)
    y=df['target_ilc'].to_numpy(dtype=np.int64); X=df[cols].apply(pd.to_numeric,errors='coerce').reset_index(drop=True)
    labels=df[attrs].reset_index(drop=True).copy()
    need(X.shape==(N,D) and int((y==1).sum())==131,'cohort shape or class counts changed')
    need(list(X.columns)==json.loads((run/'predictor_names.json').read_text(encoding='utf-8')),'predictor order differs from the frozen run')
    return X,y,labels

def outer_folds(y,cfg,rep):
    from sklearn.model_selection import StratifiedKFold
    seeds=cfg['validation']['split_stability']['outer_seeds']
    return list(StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seeds[rep-1])).split(np.zeros((len(y),1)),y))

def perturb(X,train,test,rep,fold):
    raw=X.iloc[test].to_numpy(dtype=float)
    sd=X.iloc[train].std(axis=0,ddof=1).to_numpy(dtype=float); sd=np.where(np.isfinite(sd),sd,0.)
    sd[np.asarray([c.startswith('mu_') for c in X.columns])]=0.
    rng=np.random.default_rng(np.random.SeedSequence([20261027,rep,fold]))
    return raw+rng.normal(size=raw.shape)*(0.01*sd[None,:])

def explainer(pipe,name,variant,background):
    import shap, xgboost
    imp,var,clf=pipe.named_steps['imputer'],pipe.named_steps['variance'],pipe.named_steps['classifier']
    tf=lambda Z: var.transform(imp.transform(Z)); keep=var.get_support()
    if variant=='interventional':
        ex=shap.TreeExplainer(clf,data=tf(background),feature_perturbation='interventional',model_output='probability')
        raw=lambda Z: ex.shap_values(tf(Z),check_additivity=False)
    elif name=='xgboost':
        raw=lambda Z: clf.get_booster().predict(xgboost.DMatrix(tf(Z)),pred_contribs=True)[:,:-1]
    else:
        ex=shap.TreeExplainer(clf,feature_perturbation='tree_path_dependent')
        raw=lambda Z: ex.shap_values(tf(Z),check_additivity=False)
    def run(Z):
        sv=np.asarray(raw(Z)); sv=sv[:,:,1] if sv.ndim==3 else sv
        out=np.zeros((sv.shape[0],len(keep)),np.float32); out[:,keep]=sv; return out
    return run

def js_batch(a,b):
    sa=a.sum(1);sb=b.sum(1); p=a/sa[:,None];q=b/sb[:,None];m=(p+q)/2
    with np.errstate(divide='ignore',invalid='ignore'):
        k1=np.where(p>0,p*np.log2(p/m),0);k2=np.where(q>0,q*np.log2(q/m),0)
    return np.sqrt(np.clip(.5*np.sum(k1+k2,1),0,1))

def ass_rows(G0,G1,phis):
    """Mean over repetitions of 1-JSD between weighted group profiles; one value per row of G0/G1."""
    out=np.zeros(len(G0))
    for phi in phis:
        for s in range(0,len(G0),100):
            out[s:s+100]+=1-js_batch(G0[s:s+100].astype(np.float32)@phi,G1[s:s+100].astype(np.float32)@phi)
    return out/len(phis)

def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);adj=np.empty(len(p));run=0.
    for i,j in enumerate(o):
        run=max(run,(len(p)-i)*p[j]); adj[j]=min(1.,run)
    return adj

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root',type=Path,default=Path('.'))
    ap.add_argument('--csv',type=Path,required=True); ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--occlusion-dir',type=Path,required=True); ap.add_argument('--support-csv',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--variants',nargs='+',default=['interventional','path_dependent'],choices=['interventional','path_dependent'])
    ap.add_argument('--bootstrap',type=int,default=2000); ap.add_argument('--permutations',type=int,default=1999)
    ap.add_argument('--seed',type=int,default=20261117)
    a=ap.parse_args()
    from scipy.stats import spearmanr
    root=a.repo_root.resolve(); run=a.run_dir.resolve(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    need(run not in out.parents and out!=run,'output inside the frozen run is not allowed')
    cfg=json.loads((root/'studies/tcga_brca_xai_revision/configs/model_protocol_v2.0.0.json').read_text(encoding='utf-8'))
    X,y,labels=load_cohort(root,a.csv,run)
    sup=pd.read_csv(a.support_csv)
    req={t:list(sup[(sup.audited_attribute==t)&(sup.primary_eligible.astype(str).str.lower()=='true')].group) for t in ATTR}
    need(all(len(v)==2 for v in req.values()),'each audited attribute needs exactly two supported groups')
    oof=pd.read_csv(run/'oof_predictions_COMPLETE_NON_PAPER.csv')
    # ---- archived occlusion attributions (reference explainer)
    def occlusion(name,rep):
        phi=np.zeros((N,D),np.float32); seen=np.zeros(N,bool)
        for f in range(1,6):
            with np.load(a.occlusion_dir/'per_outer_model'/f'r{rep}_f{f}_{name}_occlusion.npz',allow_pickle=False) as z:
                phi[z['row_index']]=z['signed_phi']; seen[z['row_index']]=True
        need(seen.all(),'archived occlusion does not cover all patients'); return np.abs(phi)
    PHI={('occlusion',m):[occlusion(m,r) for r in range(1,6)] for m in MODELS}
    # ---- TreeSHAP attributions on original and perturbed held-out rows
    DELTA={}
    for variant in a.variants:
        for name in MODELS:
            phis=[];deltas=[]
            for rep in range(1,6):
                phi=np.zeros((N,D),np.float32); delta=np.zeros(N)
                for fold,(tr,te) in enumerate(outer_folds(y,cfg,rep),start=1):
                    pipe=joblib.load(run/f'repeat_{rep:02d}'/f'outer_fold_{fold:02d}'/name/'refit_complete'/'fitted_pipeline.joblib')
                    ref=oof[(oof.model==name)&(oof.repeat==rep)].set_index('row_index').reindex(te).probability_ILC.to_numpy()
                    need(np.abs(pipe.predict_proba(X.iloc[te])[:,1]-ref).max()<1e-6,f'{name} r{rep} f{fold}: saved predictions not reproduced')
                    rng=np.random.default_rng(np.random.SeedSequence([a.seed,rep,fold]))
                    bg=X.iloc[np.sort(rng.choice(tr,100,replace=False))]
                    run_ex=explainer(pipe,name,variant,bg)
                    A=run_ex(X.iloc[te]); B=run_ex(pd.DataFrame(perturb(X,tr,te,rep,fold),columns=X.columns))
                    phi[te]=A; den=np.abs(A).sum(1); delta[te]=np.clip(np.abs(A-B).sum(1)/np.where(den>0,den,1),0,1)
                    print(f'{variant} {name} repeat {rep} fold {fold} done',flush=True)
                phis.append(np.abs(phi)); deltas.append(delta)
            PHI[(variant,name)]=phis; DELTA[(variant,name)]=np.mean(deltas,axis=0)
    # ---- ASS, bootstrap SD, permutation tests
    rng=np.random.default_rng(a.seed); Wb=rng.multinomial(N,np.full(N,1/N),size=a.bootstrap)
    rows=[]
    for t in ATTR:
        lab=labels[t].to_numpy(); g0=(lab==req[t][0]).astype(np.float32); g1=(lab==req[t][1]).astype(np.float32)
        elig=np.where((g0+g1)>0)[0]; un=[];st=[]
        for _ in range(a.permutations):   # labels exchanged among patients of the two supported groups
            idx=np.arange(N); idx[elig]=rng.permutation(elig); un.append(idx)
            idx=np.arange(N)
            for c in (0,1):
                w=elig[y[elig]==c]; idx[w]=rng.permutation(w)
            st.append(idx)
        for m in MODELS:
            for ex in ['occlusion']+list(a.variants):
                phis=PHI[(ex,m)]
                obs=ass_rows(g0[None,:],g1[None,:],phis)[0]
                sd=np.nanstd(ass_rows(Wb*g0[None,:],Wb*g1[None,:],phis),ddof=1)
                r=dict(model=m,explainer=ex,audited_attribute=t,group_A=req[t][0],group_B=req[t][1],ASS=obs,bootstrap_sd_conditional=sd)
                for k,pl in (('unconditional',un),('outcome_stratified',st)):
                    null=ass_rows(np.stack([g0[p] for p in pl]),np.stack([g1[p] for p in pl]),phis)
                    r[f'p_{k}']=(1+int(np.sum(null<=obs+1e-12)))/(a.permutations+1); r[f'null_mean_{k}']=null.mean()
                rows.append(r)
        print('ASS done for',t,flush=True)
    df=pd.DataFrame(rows)
    for ex in df.explainer.unique():
        for k in ('unconditional','outcome_stratified'):
            msk=df.explainer==ex; df.loc[msk,f'p_Holm_within_12_{k}']=holm(df.loc[msk,f'p_{k}'])
    df.to_csv(out/'TREESHAP_VS_OCCLUSION_ASS_RF_XGB.csv',index=False,float_format='%.10g')
    # ---- ERS
    ers=[]
    for variant in a.variants:
        d={m:DELTA[(variant,m)] for m in MODELS}
        for m in MODELS:
            b=1-(Wb@d[m])/N; ers.append(dict(explainer=variant,model=m,ERS=1-d[m].mean(),conditional_p025=np.percentile(b,2.5),conditional_p975=np.percentile(b,97.5)))
        diff=d['xgboost']-d['random_forest']; b=(Wb@diff)/N
        ers.append(dict(explainer=variant,model='RF_minus_XGBoost',ERS=diff.mean(),conditional_p025=np.percentile(b,2.5),conditional_p975=np.percentile(b,97.5)))
    pd.DataFrame(ers).to_csv(out/'TREESHAP_ERS_RF_XGB.csv',index=False,float_format='%.10g')
    # ---- agreement between explainers on global mean-|attribution| profiles
    ag=[]
    for variant in a.variants:
        for m in MODELS:
            v=[]
            for r in range(5):
                p=PHI[('occlusion',m)][r].mean(0); q=PHI[(variant,m)][r].mean(0); top=lambda z,k:set(np.argsort(-z)[:k])
                v.append([spearmanr(p,q).statistic,len(top(p,20)&top(q,20))/20,float(p@q/np.linalg.norm(p)/np.linalg.norm(q)),
                          float((PHI[('occlusion',m)][r]>1e-12).mean()),float((PHI[(variant,m)][r]>1e-12).mean())])
            v=np.mean(v,axis=0)
            ag.append(dict(explainer=variant,model=m,spearman_vs_occlusion=v[0],top20_overlap_vs_occlusion=v[1],cosine_vs_occlusion=v[2],
                           nonzero_share_occlusion=v[3],nonzero_share_shap=v[4]))
    pd.DataFrame(ag).to_csv(out/'TREESHAP_OCCLUSION_AGREEMENT.csv',index=False,float_format='%.10g')
    (out/'TREESHAP_AUDIT_MANIFEST.json').write_text(json.dumps({'run':run.name,'variants':a.variants,'bootstrap':a.bootstrap,
        'permutations':a.permutations,'seed':a.seed,'models':MODELS,'retraining':False,
        'note':'Aggregate outputs only. Conditional on the frozen fitted pipelines; percentile ranges are descriptive.'},indent=2)+'\n',encoding='utf-8')
    print(df.pivot(index='audited_attribute',columns=['explainer','model'],values='ASS').round(4).to_string())
    print(pd.DataFrame(ers).round(4).to_string())

if __name__=='__main__': main()
