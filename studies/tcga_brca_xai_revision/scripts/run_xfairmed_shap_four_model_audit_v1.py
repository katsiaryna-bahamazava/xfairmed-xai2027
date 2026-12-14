#!/usr/bin/env python3
"""SHAP repeat of the XFAIR-MED explanation layer for all four models (LR, RF, XGBoost, MLP).

Purpose: report the explanation layer under a second explainer on the same footing for
every model, so that attribution similarity (ASS), explanation robustness (ERS), EXL and
the compound score XCFS can be compared across model families under SHAP as well as
under the original coordinate-median occlusion.

Explainer (same definition for all models): interventional SHAP of the predicted
probability of ILC with 100 background patients sampled from the outer-training fold.
  * RF, XGBoost : exact interventional TreeSHAP (shap.TreeExplainer).
  * LR, MLP     : permutation SHAP with antithetic permutation pairs.  The same
                  permutations are used for a patient and its perturbed copy, so ERS
                  measures the change of one fixed attribution function.
Everything else is identical to the occlusion audit: frozen fitted pipelines (nothing is
retrained), held-out rows, ERS perturbation (Gaussian, 1% of outer-training SD on
non-mutation features, SeedSequence(20261027, repeat, fold)), six supported audit
attributes, Jensen-Shannon ASS, clipped relative-L1 ERS, EXL=(ASS+ERS)/2,
XCFS=(DF*AMF*EXL)^(1/3) with the released DF and AMF recomputed from the saved
held-out predictions.

Safety checks: saved held-out probabilities must be reproduced by every loaded pipeline;
the recomputed PP/PR/RP/AMF are printed next to the released values.

Outputs in --out-dir (aggregate tables only):
  SHAP4_COMPONENTS.csv      PP, PR, RP, AMF, ASS, ERS, EXL, XCFS per model with conditional ranges
  SHAP4_ASS_24.csv          24 model-attribute ASS values, bootstrap SD, two permutation nulls, Holm-24
  SHAP4_XCFS_PAIRS.csv      six paired XCFS contrasts (joint AMF/EXL patient bootstrap, DF fixed)
  SHAP4_XCFS_ABLATION.csv   layer ablation and alternative aggregations
  SHAP4_SUMMARY.json        ordering frequencies, weight-grid counts, ERS contrast, settings
  SHAP4_OCCLUSION_AGREEMENT.csv   (only with --occlusion-dir) sparsity and agreement with occlusion
Patient-level attributions are cached in <out-dir>/private_attribution_cache (DO NOT COMMIT);
the run is resumable and skips finished model/repetition units.
"""
from __future__ import annotations
import argparse, io, itertools, json, importlib.util, time, warnings
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings('ignore')
MODELS=['logistic_regression','random_forest','xgboost','mlp']
SHORT=dict(logistic_regression='LR',random_forest='RF',xgboost='XGBoost',mlp='MLP')
N=705; D=1930
ATTR=['audit_ER_Status','audit_PR_Status','audit_HER2_Final_Status','audit_PIK3CA_mut_status',
      'audit_CDH1_mut_status','audit_ECadherin_low_status']
short_attr=lambda a:a.replace('audit_','').replace('_Status','').replace('_status','')

def need(ok,msg):
    if not ok: raise RuntimeError('SHAP FOUR-MODEL AUDIT STOP: '+msg)

# ---------------------------------------------------------------- cohort / folds / perturbation
def load_cohort(root,csv,run):
    src=Path(root)/'studies/tcga_brca_model_agnostic_fairness/scripts/tcga_brca_setup.py'
    spec=importlib.util.spec_from_file_location('xfm_v2_legacy_setup',src); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    with redirect_stdout(io.StringIO()):
        raw=m.load_data(Path(csv)); df=m.define_target_ilc_vs_idc(raw); exc=m.get_leakage_features(df)
        cols=m.define_predictor_panels(df,exc)['omics_leakage_safe']; df,attrs=m.define_audited_attributes(df)
    y=df['target_ilc'].to_numpy(dtype=np.int64); X=df[cols].apply(pd.to_numeric,errors='coerce').reset_index(drop=True)
    labels=df[attrs].reset_index(drop=True).copy()
    need(X.shape==(N,D) and int((y==1).sum())==131,'cohort shape or class counts changed')
    need(list(X.columns)==json.loads((Path(run)/'predictor_names.json').read_text(encoding='utf-8')),'predictor order differs from the frozen run')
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

# ---------------------------------------------------------------- permutation SHAP for LR / MLP
def net_from_pipeline(pipe,name):
    clf=pipe.named_steps['classifier']
    if name=='logistic_regression':
        return [clf.coef_.T.astype(np.float32)],[clf.intercept_.astype(np.float32)]
    need(clf.activation=='relu' and clf.out_activation_=='logistic','unexpected MLP activations')
    return [w.astype(np.float32) for w in clf.coefs_],[b.astype(np.float32) for b in clf.intercepts_]

def forward_from_first(A,Ws,bs):
    h=A
    for k in range(1,len(Ws)): h=np.maximum(h,0)@Ws[k]+bs[k]
    return 1/(1+np.exp(-h[...,0].astype(np.float64)))

def perm_shap(x,B,Ws,bs,perms):
    """Interventional permutation SHAP of the probability for one row; every permutation is
    used forwards and reversed. The first layer is linear in the input, so prefix coalitions
    are evaluated by a cumulative sum of first-layer pre-activations."""
    W1=Ws[0]; a0=B@W1+bs[0]; Dx=x[None,:]-B; p0=forward_from_first(a0,Ws,bs)
    phi=np.zeros(len(x)); n=0
    for pi in perms:
        for p in (pi,pi[::-1]):
            T=np.cumsum(Dx[:,p,None]*W1[p][None,:,:],axis=1,dtype=np.float32)
            pr=forward_from_first(a0[:,None,:]+T,Ws,bs)
            phi[p]+=np.diff(np.concatenate([p0[:,None],pr],axis=1),axis=1).mean(0); n+=1
    return phi/n

# ---------------------------------------------------------------- one (model, repetition) unit
def unit_file(name,rep,pairs,nbg):
    """Cache name carries the settings, so a quick test can never be mistaken for the full run."""
    return f'{name}_r{rep}_bg{nbg}.npz' if name in ('random_forest','xgboost') else f'{name}_r{rep}_bg{nbg}_pairs{pairs}.npz'

def attribution_unit(args):
    name,rep,root,csv,run,cache,pairs,nbg,seed=args
    out=Path(cache)/unit_file(name,rep,pairs,nbg)
    if out.is_file(): return f'{name} repetition {rep}: cached'
    t0=time.time(); run=Path(run)
    cfg=json.loads((Path(root)/'studies/tcga_brca_xai_revision/configs/model_protocol_v2.0.0.json').read_text(encoding='utf-8'))
    X,y,_=load_cohort(root,csv,run)
    oof=pd.read_csv(run/'oof_predictions_COMPLETE_NON_PAPER.csv'); oof=oof[(oof.model==name)&(oof.repeat==rep)].set_index('row_index')
    phi=np.zeros((N,D),np.float32); delta=np.zeros(N); dp=np.zeros(N)
    for fold,(tr,te) in enumerate(outer_folds(y,cfg,rep),start=1):
        pipe=joblib.load(run/f'repeat_{rep:02d}'/f'outer_fold_{fold:02d}'/name/'refit_complete'/'fitted_pipeline.joblib')
        ref=oof.reindex(te).probability_ILC.to_numpy()
        need(np.abs(pipe.predict_proba(X.iloc[te])[:,1]-ref).max()<1e-6,f'{name} r{rep} f{fold}: saved predictions not reproduced')
        rng=np.random.default_rng(np.random.SeedSequence([seed,rep,fold])); bg=np.sort(rng.choice(tr,nbg,replace=False))
        Xp=pd.DataFrame(perturb(X,tr,te,rep,fold),columns=X.columns)
        keep=pipe.named_steps['variance'].get_support()
        if name in ('random_forest','xgboost'):
            import shap
            imp,var,clf=pipe.named_steps['imputer'],pipe.named_steps['variance'],pipe.named_steps['classifier']
            tf=lambda Z: var.transform(imp.transform(Z))
            ex=shap.TreeExplainer(clf,data=tf(X.iloc[bg]),feature_perturbation='interventional',model_output='probability')
            def run_ex(Z):
                sv=np.asarray(ex.shap_values(tf(Z),check_additivity=False)); return sv[:,:,1] if sv.ndim==3 else sv
            A=run_ex(X.iloc[te]); Bv=run_ex(Xp)
        else:
            pre=pipe[:-1]; Ws,bs=net_from_pipeline(pipe,name)
            Bg=pre.transform(X.iloc[bg]).astype(np.float32); d=int(keep.sum())
            prng=np.random.default_rng(np.random.SeedSequence([seed,pairs,rep,fold])); perms=[prng.permutation(d) for _ in range(pairs)]
            Xa=pre.transform(X.iloc[te]).astype(np.float32); Xb=pre.transform(Xp).astype(np.float32)
            A=np.stack([perm_shap(v,Bg,Ws,bs,perms) for v in Xa]); Bv=np.stack([perm_shap(v,Bg,Ws,bs,perms) for v in Xb])
        phi[np.ix_(te,np.where(keep)[0])]=A
        den=np.abs(A).sum(1); delta[te]=np.clip(np.abs(A-Bv).sum(1)/np.where(den>0,den,1),0,1)
        dp[te]=np.abs(pipe.predict_proba(Xp)[:,1]-ref)
    np.savez_compressed(out,phi=phi,delta=delta,dp=dp)
    return f'{name} repetition {rep}: done in {time.time()-t0:.0f} s'

# ---------------------------------------------------------------- scores
def js_batch(a,b):
    sa=a.sum(1);sb=b.sum(1); p=a/sa[:,None];q=b/sb[:,None];m=(p+q)/2
    with np.errstate(divide='ignore',invalid='ignore'):
        k1=np.where(p>0,p*np.log2(p/m),0);k2=np.where(q>0,q*np.log2(q/m),0)
    return np.sqrt(np.clip(.5*np.sum(k1+k2,1),0,1))

def ass_rows(G0,G1,phis):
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
    ap.add_argument('--support-csv',type=Path,required=True); ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--released-df-amf-csv',type=Path,default=None,help='DF_AMF_REAL_5X5_FOR_ABLATION.csv (for the AMF check and DF)')
    ap.add_argument('--occlusion-dir',type=Path,default=None,help='xai_full5x5_explanations_v1 (optional agreement table)')
    ap.add_argument('--df',type=float,default=0.540528069579)
    ap.add_argument('--reps',type=int,nargs='+',default=[1,2,3,4,5])
    ap.add_argument('--lr-pairs',type=int,default=16); ap.add_argument('--mlp-pairs',type=int,default=8)
    ap.add_argument('--background',type=int,default=100); ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--bootstrap',type=int,default=2000); ap.add_argument('--permutations',type=int,default=1999)
    ap.add_argument('--seed',type=int,default=20261117)
    a=ap.parse_args()
    root=a.repo_root.resolve(); run=a.run_dir.resolve(); out=a.out_dir.resolve(); cache=out/'private_attribution_cache'
    need(run not in out.parents and out!=run,'output inside the frozen run is not allowed')
    cache.mkdir(parents=True,exist_ok=True)
    X,y,labels=load_cohort(root,a.csv,run)
    # ---- attributions (resumable; MLP units are the slow ones)
    units=[(m,r,str(root),str(a.csv),str(run),str(cache),a.mlp_pairs if m=='mlp' else a.lr_pairs,a.background,a.seed)
           for m in ('mlp','logistic_regression','random_forest','xgboost') for r in a.reps]
    if a.workers>1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for f in as_completed([pool.submit(attribution_unit,u) for u in units]): print(f.result(),flush=True)
    else:
        for u in units: print(attribution_unit(u),flush=True)
    # ---- load
    sup=pd.read_csv(a.support_csv)
    req={t:list(sup[(sup.audited_attribute==t)&(sup.primary_eligible.astype(str).str.lower()=='true')].group) for t in ATTR}
    need(all(len(v)==2 for v in req.values()),'each audited attribute needs exactly two supported groups')
    G={t:[(labels[t].to_numpy()==g).astype(np.float32) for g in req[t]] for t in ATTR}
    npairs=dict(logistic_regression=a.lr_pairs,mlp=a.mlp_pairs,random_forest=0,xgboost=0)
    Z={m:[np.load(cache/unit_file(m,r,npairs[m],a.background)) for r in a.reps] for m in MODELS}
    PHI={m:[np.abs(z['phi']) for z in Z[m]] for m in MODELS}
    DEL={m:np.mean([z['delta'] for z in Z[m]],axis=0) for m in MODELS}; DP={m:np.mean([z['dp'] for z in Z[m]],axis=0) for m in MODELS}
    oof=pd.read_csv(run/'oof_predictions_COMPLETE_NON_PAPER.csv')
    PROB={m:[oof[(oof.model==m)&(oof.repeat==r)].set_index('row_index').reindex(range(N)).probability_ILC.to_numpy() for r in a.reps] for m in MODELS}
    def pp_rp(W,m):
        PPs=[];RPs=[]
        for p in PROB[m]:
            for t in ATTR:
                bal=[];err=[]
                for g in G[t]:
                    m0=g*(y==0); m1=g*(y==1); n0=W@m0; n1=W@m1
                    with np.errstate(divide='ignore',invalid='ignore'):
                        bal.append(.5*((W@(m0*(p<0.5)))/n0+(W@(m1*(p>=0.5)))/n1)); err.append((W@(g*np.abs(y-p)))/(n0+n1))
                bal=np.stack(bal);err=np.stack(err); PPs.append(1-(bal.max(0)-bal.min(0))); RPs.append(1-(err.max(0)-err.min(0)))
        return np.mean(PPs,axis=0),np.mean(RPs,axis=0)
    def layers(W):
        res={}
        for m in MODELS:
            PP,RP=pp_rp(W,m); PR=1-(W@DP[m])/N; AMF=(PP+PR+RP)/3
            ASSa={t:ass_rows(W*G[t][0][None,:],W*G[t][1][None,:],PHI[m]) for t in ATTR}
            ASS=np.mean([ASSa[t] for t in ATTR],axis=0); ERS=1-(W@DEL[m])/N
            res[m]=dict(PP=PP,PR=PR,RP=RP,AMF=AMF,ASS=ASS,ERS=ERS,EXL=(ASS+ERS)/2,ASSa=ASSa)
        return res
    DF=a.df
    if a.released_df_amf_csv:
        rel=pd.read_csv(a.released_df_amf_csv).set_index('model'); DF=float(rel.DF.iloc[0])
    L0=layers(np.ones((1,N)))
    print('\nAMF check (recomputed vs released):')
    for m in MODELS:
        line=f"  {SHORT[m]:8s} PP {L0[m]['PP'][0]:.6f} PR {L0[m]['PR'][0]:.6f} RP {L0[m]['RP'][0]:.6f} AMF {L0[m]['AMF'][0]:.6f}"
        if a.released_df_amf_csv: line+=f"   released AMF {rel.loc[m].AMF:.6f}"
        print(line)
    x0={m:float((DF*L0[m]['AMF'][0]*L0[m]['EXL'][0])**(1/3)) for m in MODELS}
    comp=pd.DataFrame([{'model':SHORT[m],**{k:float(L0[m][k][0]) for k in ('PP','PR','RP','AMF','ASS','ERS','EXL')},'XCFS':x0[m]} for m in MODELS])
    asst=pd.DataFrame([{'model':SHORT[m],'attribute':short_attr(t),'group_A':req[t][0],'group_B':req[t][1],'ASS':float(L0[m]['ASSa'][t][0])} for m in MODELS for t in ATTR])
    # ---- patient bootstrap (shared draws; conditional on fitted pipelines; DF fixed)
    rng=np.random.default_rng(a.seed); Wb=rng.multinomial(N,np.full(N,1/N),size=a.bootstrap).astype(np.float64)
    LB=layers(Wb)
    for m in MODELS:
        for t in ATTR: asst.loc[(asst.model==SHORT[m])&(asst.attribute==short_attr(t)),'bootstrap_sd_conditional']=np.nanstd(LB[m]['ASSa'][t],ddof=1)
        for k in ('AMF','ASS','ERS','EXL'):
            comp.loc[comp.model==SHORT[m],k+'_p025']=np.nanpercentile(LB[m][k],2.5); comp.loc[comp.model==SHORT[m],k+'_p975']=np.nanpercentile(LB[m][k],97.5)
    xb={m:(DF*LB[m]['AMF']*LB[m]['EXL'])**(1/3) for m in MODELS}
    for m in MODELS:
        comp.loc[comp.model==SHORT[m],'XCFS_p025']=np.nanpercentile(xb[m],2.5); comp.loc[comp.model==SHORT[m],'XCFS_p975']=np.nanpercentile(xb[m],97.5)
    pairs=[]
    for p,q in itertools.combinations(MODELS,2):
        d=xb[p]-xb[q]; ok=np.isfinite(d)
        pairs.append(dict(pair=f'{SHORT[p]}--{SHORT[q]}',delta=x0[p]-x0[q],bootstrap_sd=np.nanstd(d,ddof=1),p025=np.nanpercentile(d,2.5),p975=np.nanpercentile(d,97.5),
                          n_A_higher=int((d[ok]>0).sum()),n_valid=int(ok.sum())))
    order=pd.Series([' > '.join(SHORT[m] for m in sorted(MODELS,key=lambda m:-xb[m][i])) for i in range(a.bootstrap)]).value_counts()
    first=pd.Series([SHORT[max(MODELS,key=lambda m:xb[m][i])] for i in range(a.bootstrap)]).value_counts()
    last=pd.Series([SHORT[min(MODELS,key=lambda m:xb[m][i])] for i in range(a.bootstrap)]).value_counts()
    ers_d=(Wb@(DEL['xgboost']-DEL['random_forest']))/N
    # ---- ablation, aggregation, weight grid
    abl=[]
    for m in MODELS:
        A,E,Er=(float(L0[m][k][0]) for k in ('AMF','EXL','ERS'))
        abl.append(dict(model=SHORT[m],Full=(DF*A*E)**(1/3),No_DF=(A*E)**.5,No_AMF=(DF*E)**.5,No_EXL=(DF*A)**.5,No_ASS=(DF*A*Er)**(1/3),
                        arithmetic_mean=(DF+A+E)/3,harmonic_mean=3/(1/DF+1/A+1/E)))
    la={m:np.log([DF,float(L0[m]['AMF'][0]),float(L0[m]['EXL'][0])]) for m in MODELS}
    grid={};mid={};gfirst={};glast={}
    for i in range(101):
        for j in range(101-i):
            w=np.array([i,j,100-i-j])/100; s={m:float(w@la[m]) for m in MODELS}
            tie=max(s.values())-min(s.values())<1e-12
            key='TIE' if tie else ' > '.join(SHORT[m] for m in sorted(MODELS,key=lambda m:-s[m]))
            grid[key]=grid.get(key,0)+1
            if not tie:
                f=SHORT[max(MODELS,key=lambda m:s[m])]; l=SHORT[min(MODELS,key=lambda m:s[m])]; gfirst[f]=gfirst.get(f,0)+1; glast[l]=glast.get(l,0)+1
            if all(20<=k<=50 for k in (i,j,100-i-j)): mid[key]=mid.get(key,0)+1
    # ---- permutation tests, Holm within the 24 comparisons
    rows=[]
    for t in ATTR:
        g0,g1=G[t]; elig=np.where((g0+g1)>0)[0]; un=[];st=[]
        for _ in range(a.permutations):          # labels exchanged among patients of the two supported groups
            idx=np.arange(N); idx[elig]=rng.permutation(elig); un.append(idx)
            idx=np.arange(N)
            for c in (0,1):
                w=elig[y[elig]==c]; idx[w]=rng.permutation(w)
            st.append(idx)
        for m in MODELS:
            obs=float(L0[m]['ASSa'][t][0]); r=dict(model=SHORT[m],attribute=short_attr(t))
            for k,pl in (('unconditional',un),('outcome_stratified',st)):
                null=ass_rows(np.stack([g0[p] for p in pl]),np.stack([g1[p] for p in pl]),PHI[m])
                r['p_'+k]=(1+int(np.sum(null<=obs+1e-12)))/(a.permutations+1); r['null_mean_'+k]=float(null.mean())
            rows.append(r)
        print('permutation tests done for',short_attr(t),flush=True)
    perm=pd.DataFrame(rows)
    for k in ('unconditional','outcome_stratified'): perm['p_Holm24_'+k]=holm(perm['p_'+k])
    asst=asst.merge(perm,on=['model','attribute'])
    # ---- optional agreement with archived occlusion
    if a.occlusion_dir:
        from scipy.stats import spearmanr
        ag=[]
        for m in MODELS:
            v=[]
            for i,r in enumerate(a.reps):
                files=[a.occlusion_dir/'per_outer_model'/f'r{r}_f{f}_{m}_occlusion.npz' for f in range(1,6)]
                if not all(p.is_file() for p in files): continue
                occ=np.zeros((N,D),np.float32)
                for p in files:
                    with np.load(p,allow_pickle=False) as z: occ[z['row_index']]=np.abs(z['signed_phi'])
                p_=occ.mean(0); q_=PHI[m][i].mean(0); top=lambda z,k:set(np.argsort(-z)[:k])
                v.append([spearmanr(p_,q_).statistic,len(top(p_,20)&top(q_,20))/20,float((occ>1e-12).mean()),float((PHI[m][i]>1e-12).mean())])
            if v:
                v=np.mean(v,axis=0); ag.append(dict(model=SHORT[m],spearman_vs_occlusion=v[0],top20_overlap_vs_occlusion=v[1],nonzero_share_occlusion=v[2],nonzero_share_shap=v[3]))
        pd.DataFrame(ag).to_csv(out/'SHAP4_OCCLUSION_AGREEMENT.csv',index=False,float_format='%.10g')
    comp.to_csv(out/'SHAP4_COMPONENTS.csv',index=False,float_format='%.10g'); asst.to_csv(out/'SHAP4_ASS_24.csv',index=False,float_format='%.10g')
    pd.DataFrame(pairs).to_csv(out/'SHAP4_XCFS_PAIRS.csv',index=False,float_format='%.10g'); pd.DataFrame(abl).to_csv(out/'SHAP4_XCFS_ABLATION.csv',index=False,float_format='%.10g')
    summary=dict(run=run.name,explainer='interventional SHAP, probability of ILC, %d training-fold background patients; exact TreeSHAP (RF, XGBoost); permutation SHAP with %d (LR) and %d (MLP) antithetic pairs'%(a.background,a.lr_pairs,a.mlp_pairs),
        repetitions=a.reps,bootstrap=a.bootstrap,permutations=a.permutations,seed=a.seed,DF=DF,retraining=False,
        bootstrap_full_ordering_counts=order.to_dict(),bootstrap_first_place_counts=first.to_dict(),bootstrap_last_place_counts=last.to_dict(),
        weight_grid_ordering_counts=grid,weight_grid_first_place_counts=gfirst,weight_grid_last_place_counts=glast,weight_grid_all_weights_between_020_and_050=mid,
        ERS_RF_minus_XGBoost=dict(point=float((DEL['xgboost']-DEL['random_forest']).mean()),p025=float(np.percentile(ers_d,2.5)),p975=float(np.percentile(ers_d,97.5))),
        n_Holm24_significant=dict(unconditional=int((perm.p_Holm24_unconditional<.05).sum()),outcome_stratified=int((perm.p_Holm24_outcome_stratified<.05).sum())),
        Holm24_significant_outcome_stratified=sorted((perm[perm.p_Holm24_outcome_stratified<.05].model+'/'+perm[perm.p_Holm24_outcome_stratified<.05].attribute).tolist()),
        note='Aggregate outputs only. Ranges are conditional on the frozen fitted pipelines and are descriptive. private_attribution_cache holds patient-level attributions and must not be committed.')
    (out/'SHAP4_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
    print('\nCOMPONENTS\n',comp[['model','PP','PR','RP','AMF','ASS','ERS','EXL','XCFS']].round(4).to_string(index=False))
    print('\nASS\n',asst.pivot(index='attribute',columns='model',values='ASS').round(4).to_string())
    print('\nXCFS PAIRS\n',pd.DataFrame(pairs).round(5).to_string(index=False))
    print('\nBootstrap ordering counts:',order.to_dict()); print('Outcome-stratified Holm-24 significant:',summary['Holm24_significant_outcome_stratified'])
    print('\nFinished. Aggregate tables are in',out)

if __name__=='__main__': main()
