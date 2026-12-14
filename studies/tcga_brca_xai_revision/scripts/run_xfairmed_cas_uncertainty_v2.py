#!/usr/bin/env python3
"""Resampling uncertainty for the XFAIR-MED version 2 scores (CAS, model score XCFS, worst component W).

Version 2 adds bootstrap SDs of the prediction-layer components (PP, PRb, RP, AMF) and a weight and
aggregation check of the model score (CASU_WEIGHTS.csv).

For each explainer (SHAP, and occlusion when the archived occlusion files are available)
this script reports:
  * point estimates: ASS, expected distance under the outcome-stratified null, CAS per
    model-attribute comparison; CAS, ERS, EXL, XCFS = sqrt(AMF*EXL), W per model;
  * a patient bootstrap (shared draws across models and explainers, conditional on the frozen
    fitted pipelines) in which the outcome-stratified null is recomputed inside every resample;
    bootstrap SDs, paired model contrasts, ordering and dominance frequencies;
  * the spread across the five cross-validation repetitions.
Bootstrap means are written next to the point estimates because the bootstrap distribution of
a distance-based score is shifted; SDs are the quantity to report, not percentile intervals.

Place this file next to run_xfairmed_shap_four_model_audit_v1.py (it imports its functions).
Inputs: the private attribution cache written by that script (SHAP attributions, perturbation
deltas) and, optionally, the archived occlusion directory (xai_full5x5_explanations_v1).
Outputs are aggregate tables only.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_xfairmed_shap_four_model_audit_v1 as R
N=R.N; D=R.D; ATTR=R.ATTR; SHORT=R.SHORT

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root',type=Path,default=Path('.')); ap.add_argument('--csv',type=Path,required=True)
    ap.add_argument('--run-dir',type=Path,required=True); ap.add_argument('--support-csv',type=Path,required=True)
    ap.add_argument('--shap-cache',type=Path,required=True,help='private_attribution_cache of the four-model SHAP audit')
    ap.add_argument('--occlusion-dir',type=Path,default=None); ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--lr-pairs',type=int,default=16); ap.add_argument('--mlp-pairs',type=int,default=8); ap.add_argument('--background',type=int,default=100)
    ap.add_argument('--models',nargs='+',default=R.MODELS); ap.add_argument('--reps',type=int,nargs='+',default=[1,2,3,4,5])
    ap.add_argument('--bootstrap',type=int,default=1000); ap.add_argument('--null-perms',type=int,default=30)
    ap.add_argument('--point-perms',type=int,default=1999); ap.add_argument('--seed',type=int,default=20261118)
    ap.add_argument('--weights',type=float,nargs='+',default=[0.25,0.375,0.5,0.625,0.75])
    a=ap.parse_args(); MODELS=list(a.models)
    root=a.repo_root.resolve(); run=a.run_dir.resolve(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    X,y,labels=R.load_cohort(root,a.csv,run)
    sup=pd.read_csv(a.support_csv)
    req={t:list(sup[(sup.audited_attribute==t)&(sup.primary_eligible.astype(str).str.lower()=='true')].group) for t in ATTR}
    G={t:[(labels[t].to_numpy()==g).astype(np.float32) for g in req[t]] for t in ATTR}
    npairs=dict(logistic_regression=a.lr_pairs,mlp=a.mlp_pairs,random_forest=0,xgboost=0)
    Z={m:[np.load(a.shap_cache/R.unit_file(m,r,npairs[m],a.background)) for r in a.reps] for m in MODELS}
    DP={m:np.mean([z['dp'] for z in Z[m]],axis=0) for m in MODELS}
    PHI={'SHAP':{m:[np.abs(z['phi']) for z in Z[m]] for m in MODELS}}; DEL={'SHAP':{m:[z['delta'] for z in Z[m]] for m in MODELS}}
    if a.occlusion_dir:
        d=a.occlusion_dir/'per_outer_model'
        if all((d/f'r{r}_f{f}_{m}_{k}.npz').is_file() for m in MODELS for r in a.reps for f in range(1,6) for k in ('occlusion','ers')):
            PHI['occlusion']={};DEL['occlusion']={}
            for m in MODELS:
                ph=[];de=[]
                for r in a.reps:
                    phi=np.zeros((N,D),np.float32); dl=np.zeros(N)
                    for f in range(1,6):
                        with np.load(d/f'r{r}_f{f}_{m}_occlusion.npz',allow_pickle=False) as z: phi[z['row_index']]=np.abs(z['signed_phi'])
                        with np.load(d/f'r{r}_f{f}_{m}_ers.npz',allow_pickle=False) as z: dl[z['row_index']]=z['delta_clipped']
                    ph.append(phi);de.append(dl)
                PHI['occlusion'][m]=ph;DEL['occlusion'][m]=de
        else: print('Occlusion files incomplete for the requested models/repetitions: occlusion is skipped.')
    oof=pd.read_csv(run/'oof_predictions_COMPLETE_NON_PAPER.csv')
    PROB={m:[oof[(oof.model==m)&(oof.repeat==r)].set_index('row_index').reindex(range(N)).probability_ILC.to_numpy() for r in a.reps] for m in MODELS}
    def pred_layer(W,m,reps=None):
        """PP, RP, BA for each row of W (mean over attributes and repetitions)."""
        PPs=[];RPs=[];BAs=[]
        for i,p in enumerate(PROB[m]):
            if reps is not None and i not in reps: continue
            n0=W@(y==0).astype(float); n1=W@(y==1).astype(float)
            BAs.append(.5*((W@((y==0)*(p<0.5)))/n0+(W@((y==1)*(p>=0.5)))/n1))
            for t in ATTR:
                bal=[];err=[]
                for g in G[t]:
                    m0=g*(y==0); m1=g*(y==1); a0=W@m0; a1=W@m1
                    with np.errstate(divide='ignore',invalid='ignore'):
                        bal.append(.5*((W@(m0*(p<0.5)))/a0+(W@(m1*(p>=0.5)))/a1)); err.append((W@(g*np.abs(y-p)))/(a0+a1))
                bal=np.stack(bal);err=np.stack(err); PPs.append(1-(bal.max(0)-bal.min(0))); RPs.append(1-(err.max(0)-err.min(0)))
        return np.mean(PPs,axis=0),np.mean(RPs,axis=0),np.mean(BAs,axis=0)
    rng=np.random.default_rng(a.seed)
    def strat_perms(t,P):
        g0,g1=G[t]; elig=np.where((g0+g1)>0)[0]; res=[]
        for _ in range(P):
            idx=np.arange(N)
            for c in (0,1):
                w=elig[y[elig]==c]; idx[w]=rng.permutation(w)
            res.append(idx)
        return res
    dist=lambda G0,G1,phis: 1-R.ass_rows(G0,G1,phis)
    Wb=rng.multinomial(N,np.full(N,1/N),size=a.bootstrap).astype(np.float32)
    PERM_POINT={t:strat_perms(t,a.point_perms) for t in ATTR}
    PERM_BOOT=[{t:strat_perms(t,a.null_perms) for t in ATTR} for _ in range(a.bootstrap)]   # shared by all models and explainers
    comp_rows=[];model_rows=[];pair_rows=[];weight_rows=[];summary={}
    for ex in PHI:
        t0=time.time(); pt={};bs={}
        for m in MODELS:
            PP,RP,BA=pred_layer(np.ones((1,N)),m); PR=1-DP[m].mean(); AMF=(PP[0]+PR+RP[0])/3
            PPb,RPb,BAb=pred_layer(Wb.astype(np.float64),m); PRb=1-(Wb@DP[m])/N; AMFb=(PPb+PRb+RPb)/3
            ERS=1-np.mean(DEL[ex][m],axis=0).mean(); ERSb=1-(Wb@np.mean(DEL[ex][m],axis=0))/N
            cas=[];casb=[]
            for t in ATTR:
                g0,g1=G[t]; phis=PHI[ex][m]
                dobs=dist(g0[None,:],g1[None,:],phis)[0]; pl=PERM_POINT[t]
                dnull=dist(np.stack([g0[p] for p in pl]),np.stack([g1[p] for p in pl]),phis).mean()
                c=min(1.,dnull/dobs); cb=np.zeros(a.bootstrap)
                for b in range(a.bootstrap):
                    w=Wb[b]; pb=PERM_BOOT[b][t]
                    dn=dist(np.stack([w*g0[p] for p in pb]),np.stack([w*g1[p] for p in pb]),phis).mean()
                    do=dist((w*g0)[None,:],(w*g1)[None,:],phis)[0]; cb[b]=min(1.,dn/do)
                cas.append(c);casb.append(cb)
                comp_rows.append(dict(explainer=ex,model=SHORT[m],attribute=R.short_attr(t),ASS=1-dobs,expected_distance_null=dnull,observed_distance=dobs,CAS=c,
                                      CAS_bootstrap_sd=cb.std(ddof=1),CAS_bootstrap_mean=cb.mean()))
            CAS=float(np.mean(cas)); CASb=np.mean(casb,axis=0); EXL=(CAS+ERS)/2; EXLb=(CASb+ERSb)/2
            S=float(np.sqrt(AMF*EXL)); Sb=np.sqrt(AMFb*EXLb)
            Wc=min(PP[0],PR,RP[0],CAS,ERS); Wcb=np.minimum.reduce([PPb,PRb,RPb,CASb,ERSb])
            # spread across repetitions (point estimates per repetition, fewer permutations)
            rep_vals=[]
            for i in range(len(a.reps)):
                cr=[]
                for t in ATTR:
                    g0,g1=G[t]; ph=[PHI[ex][m][i]]; pl=PERM_POINT[t][:300]
                    cr.append(min(1.,dist(np.stack([g0[p] for p in pl]),np.stack([g1[p] for p in pl]),ph).mean()/dist(g0[None,:],g1[None,:],ph)[0]))
                PPr,RPr,_=pred_layer(np.ones((1,N)),m,reps=[i]); er=1-DEL[ex][m][i].mean()
                rep_vals.append((np.mean(cr),er,np.sqrt(((PPr[0]+PR+RPr[0])/3)*((np.mean(cr)+er)/2))))
            rv=np.array(rep_vals)
            pt[m]=dict(BA=BA[0],PP=PP[0],PRb=PR,RP=RP[0],CAS=CAS,ERS=ERS,XCFS=S,W=Wc); bs[m]=dict(BA=BAb,PP=PPb,PRb=PRb,RP=RPb,CAS=CASb,ERS=ERSb,XCFS=Sb,W=Wcb)
            model_rows.append(dict(explainer=ex,model=SHORT[m],BA=BA[0],PP=PP[0],PRb=PR,RP=RP[0],AMF=AMF,CAS=CAS,ERS=ERS,EXL=EXL,XCFS=S,W=Wc,
                CAS_bootstrap_sd=CASb.std(ddof=1),ERS_bootstrap_sd=ERSb.std(ddof=1),PP_bootstrap_sd=PPb.std(ddof=1),PRb_bootstrap_sd=PRb.std(ddof=1),RP_bootstrap_sd=RPb.std(ddof=1),AMF_bootstrap_sd=AMFb.std(ddof=1),BA_bootstrap_sd=BAb.std(ddof=1),XCFS_bootstrap_sd=Sb.std(ddof=1),W_bootstrap_sd=Wcb.std(ddof=1),
                CAS_bootstrap_mean=CASb.mean(),XCFS_bootstrap_mean=Sb.mean(),
                CAS_sd_across_repetitions=rv[:,0].std(ddof=1) if len(rv)>1 else np.nan,ERS_sd_across_repetitions=rv[:,1].std(ddof=1) if len(rv)>1 else np.nan,
                XCFS_sd_across_repetitions=rv[:,2].std(ddof=1) if len(rv)>1 else np.nan))
            print(f'{ex} {SHORT[m]} done ({time.time()-t0:.0f} s)',flush=True)
        # weight and aggregation check of the model score
        for agg in ('geometric','arithmetic'):
            for wa in a.weights:
                for wc in a.weights:
                    sc={};sp={}
                    for m in MODELS:
                        P=pt[m]; B=bs[m]
                        A=(P['PP']+P['PRb']+P['RP'])/3; E=wc*P['CAS']+(1-wc)*P['ERS']
                        Ab=(B['PP']+B['PRb']+B['RP'])/3; Eb=wc*B['CAS']+(1-wc)*B['ERS']
                        if agg=='geometric': sp[m]=A**wa*E**(1-wa); sc[m]=Ab**wa*Eb**(1-wa)
                        else: sp[m]=wa*A+(1-wa)*E; sc[m]=wa*Ab+(1-wa)*Eb
                    S_={SHORT[m]:v for m,v in sc.items()}; P_={SHORT[m]:v for m,v in sp.items()}
                    tiers=(np.minimum(S_['LR'],S_['MLP'])>S_['RF'])&(S_['RF']>S_['XGBoost'])
                    weight_rows.append(dict(explainer=ex,aggregation=agg,weight_AMF=wa,weight_CAS_in_EXL=wc,
                        order_point=' > '.join(sorted(P_,key=lambda k:-P_[k])),
                        tiers_point=bool(min(P_['LR'],P_['MLP'])>P_['RF']>P_['XGBoost']),share_tiers_bootstrap=float(tiers.mean()),
                        share_LR_above_MLP=float((S_['LR']>S_['MLP']).mean()),share_RF_above_XGBoost=float((S_['RF']>S_['XGBoost']).mean()),
                        share_min_LR_MLP_above_RF=float((np.minimum(S_['LR'],S_['MLP'])>S_['RF']).mean()),**{f'score_{k}':v for k,v in P_.items()}))
        for p,q in itertools.combinations(MODELS,2):
            for k in ('CAS','XCFS','W'):
                dlt=bs[p][k]-bs[q][k]
                pair_rows.append(dict(explainer=ex,pair=f'{SHORT[p]}--{SHORT[q]}',score=k,delta=pt[p][k]-pt[q][k],bootstrap_sd_of_difference=dlt.std(ddof=1),
                                      n_A_higher=int((dlt>0).sum()),n_draws=a.bootstrap))
        order=pd.Series([' > '.join(SHORT[m] for m in sorted(MODELS,key=lambda m:-bs[m]['XCFS'][i])) for i in range(a.bootstrap)]).value_counts().to_dict()
        crit=['BA','PP','PRb','RP','CAS','ERS']; dom={}
        for delta in (0.005,0.01,0.02):
            for p,q in itertools.permutations(MODELS,2):
                diffp=np.array([pt[p][c]-pt[q][c] for c in crit]); diffb=np.stack([bs[p][c]-bs[q][c] for c in crit])
                dom[f'delta={delta}: {SHORT[p]} dominates {SHORT[q]}']=dict(point=bool((diffp>=-delta).all() and (diffp>delta).any()),
                    bootstrap_fraction=float(((diffb>=-delta).all(0)&(diffb>delta).any(0)).mean()))
        summary[ex]=dict(XCFS_bootstrap_ordering_counts=order,dominance=dom)
    pd.DataFrame(comp_rows).to_csv(out/'CASU_COMPARISONS.csv',index=False,float_format='%.10g')
    pd.DataFrame(model_rows).to_csv(out/'CASU_MODELS.csv',index=False,float_format='%.10g')
    pd.DataFrame(pair_rows).to_csv(out/'CASU_PAIRS.csv',index=False,float_format='%.10g')
    wr=pd.DataFrame(weight_rows); wr.to_csv(out/'CASU_WEIGHTS.csv',index=False,float_format='%.6g')
    print(wr.groupby(['explainer','aggregation']).agg(n=('tiers_point','size'),tiers_point=('tiers_point','sum'),min_share=('share_tiers_bootstrap','min'),max_share=('share_tiers_bootstrap','max')).to_string())
    summary['settings']=dict(bootstrap=a.bootstrap,null_permutations_per_resample=a.null_perms,point_permutations=a.point_perms,seed=a.seed,models=MODELS,repetitions=a.reps,
        lr_pairs=a.lr_pairs,mlp_pairs=a.mlp_pairs,note='Conditional on the frozen fitted pipelines. Bootstrap distributions of distance-based scores are shifted; report SDs, not percentile intervals.')
    (out/'CASU_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
    M=pd.DataFrame(model_rows); print(M[['explainer','model','CAS','CAS_bootstrap_sd','CAS_sd_across_repetitions','ERS','XCFS','XCFS_bootstrap_sd','XCFS_sd_across_repetitions','W','W_bootstrap_sd','CAS_bootstrap_mean']].round(4).to_string(index=False))
    Pp=pd.DataFrame(pair_rows); print(Pp[Pp.score=='XCFS'].round(4).to_string(index=False))
    for ex in PHI: print(ex,'ordering counts:',summary[ex]['XCFS_bootstrap_ordering_counts'])
    print('Finished. Tables are in',out)

if __name__=='__main__': main()
