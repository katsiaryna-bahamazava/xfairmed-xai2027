#!/usr/bin/env python3
"""Placebo and positive controls for the composition-adjusted similarity (CAS) of XFAIR-MED.

Question: does CAS remove the effect of outcome composition, and only that?
For every supported audit attribute, model, and explainer, three kinds of artificial groups
are built on the same patients and the same attributions (nothing is refitted):

  Placebo C (composition-matched): random groups with exactly the group sizes AND the IDC/ILC
      counts of the real attribute. They differ only in outcome composition.
      Expected: raw ASS lowered by composition; CAS close to 1; about 5% of the placebos
      significant in the outcome-stratified permutation test.
  Placebo U (unconditional): random groups with the real group sizes but drawn regardless of
      outcome, so the outcome mix is the same in both groups on average.
      Expected: raw ASS higher than for placebo C; CAS close to 1.
  Dilution (known-answer positive control): for the attributes with the largest divergence
      (CDH1 and E-cadherin), a fraction lambda of the eligible patients in each outcome class is
      chosen at random and their group labels are shuffled among them. lambda=0 is the real
      comparison, lambda=1 is a composition-matched placebo; the outcome composition never changes.
      Expected: CAS rises towards 1 and the share of significant tests falls towards 5% as lambda grows.

Placebo C draws and the permutations of the outcome-stratified null are independent draws from the
same distribution, so the null of the real attribute (1,999 permutations) serves for all
placebo C groups and dilution draws. Placebo U groups get their own null (--u-null-perms).

Place this file next to run_xfairmed_shap_four_model_audit_v1.py (it imports its functions).
Outputs are aggregate tables only:
  PLACEBO_SUMMARY.csv    one row per explainer, model, attribute
  DILUTION.csv           one row per explainer, model, attribute, lambda
  PLACEBO_SETTINGS.json
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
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
    ap.add_argument('--shap-cache',type=Path,required=True); ap.add_argument('--occlusion-dir',type=Path,default=None)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--lr-pairs',type=int,default=16); ap.add_argument('--mlp-pairs',type=int,default=16); ap.add_argument('--background',type=int,default=100)
    ap.add_argument('--models',nargs='+',default=R.MODELS); ap.add_argument('--reps',type=int,nargs='+',default=[1,2,3,4,5])
    ap.add_argument('--null-perms',type=int,default=1999); ap.add_argument('--placebos',type=int,default=500)
    ap.add_argument('--u-placebos',type=int,default=200); ap.add_argument('--u-null-perms',type=int,default=100)
    ap.add_argument('--dilution-levels',type=float,nargs='+',default=[0,.1,.25,.5,.75,1]); ap.add_argument('--dilution-draws',type=int,default=200)
    ap.add_argument('--seed',type=int,default=20261119)
    a=ap.parse_args(); MODELS=list(a.models)
    root=a.repo_root.resolve(); run=a.run_dir.resolve(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    X,y,labels=R.load_cohort(root,a.csv,run)
    sup=pd.read_csv(a.support_csv)
    req={t:list(sup[(sup.audited_attribute==t)&(sup.primary_eligible.astype(str).str.lower()=='true')].group) for t in ATTR}
    G={t:[(labels[t].to_numpy()==g).astype(np.float32) for g in req[t]] for t in ATTR}

    # ---- attributions (absolute), same loading as the uncertainty script
    npairs=dict(logistic_regression=a.lr_pairs,mlp=a.mlp_pairs,random_forest=0,xgboost=0)
    PHI={'SHAP':{m:[np.abs(np.load(a.shap_cache/R.unit_file(m,r,npairs[m],a.background))['phi']) for r in a.reps] for m in MODELS}}
    if a.occlusion_dir:
        d=a.occlusion_dir/'per_outer_model'
        if all((d/f'r{r}_f{f}_{m}_occlusion.npz').is_file() for m in MODELS for r in a.reps for f in range(1,6)):
            PHI['occlusion']={}
            for m in MODELS:
                ph=[]
                for r in a.reps:
                    phi=np.zeros((N,D),np.float32)
                    for f in range(1,6):
                        with np.load(d/f'r{r}_f{f}_{m}_occlusion.npz',allow_pickle=False) as z: phi[z['row_index']]=np.abs(z['signed_phi'])
                    ph.append(phi)
                PHI['occlusion'][m]=ph
        else: print('Occlusion files incomplete for the requested models/repetitions: occlusion is skipped.')
    dist=lambda G0,G1,phis: 1-R.ass_rows(G0,G1,phis)

    # ---- group constructions, shared by all models and explainers
    rng=np.random.default_rng(a.seed)
    def strat_draw(elig,n0_by_class):
        """Random first group with n0_by_class[c] members from each outcome class c among elig."""
        g=np.zeros(N,np.float32)
        for c in (0,1): g[rng.choice(elig[y[elig]==c],n0_by_class[c],replace=False)]=1
        return g
    SET={}
    for t in ATTR:
        g0,g1=G[t]; elig=np.where((g0+g1)>0)[0]; e=np.zeros(N,np.float32); e[elig]=1
        n0c=[int(((g0==1)&(y==c)).sum()) for c in (0,1)]; n0=int(g0.sum())
        nullG=[strat_draw(elig,n0c) for _ in range(a.null_perms)]
        C=[strat_draw(elig,n0c) for _ in range(a.placebos)]
        U=[];UN=[]
        for _ in range(a.u_placebos):
            u=np.zeros(N,np.float32); u[rng.choice(elig,n0,replace=False)]=1
            k=[int(((u==1)&(y==c)).sum()) for c in (0,1)]
            U.append(u); UN.append([strat_draw(elig,k) for _ in range(a.u_null_perms)])
        SET[t]=dict(e=e,null=np.stack(nullG),C=np.stack(C),U=np.stack(U),UN=UN,n0c=n0c,elig=elig)

    # ---- dilution: shuffle the labels of a random fraction lam of eligible patients within each outcome class
    DIL_ATTR=[t for t in ATTR if 'CDH1' in t or 'adherin' in t]
    DIL={}
    for t in DIL_ATTR:
        g0=G[t][0]; elig=SET[t]['elig']
        for lam in a.dilution_levels:
            dr=[]
            for _ in range(a.dilution_draws if lam>0 else 1):
                g=g0.copy()
                for c in (0,1):
                    idx=elig[y[elig]==c]; k=int(round(lam*len(idx)))
                    if k>1: sel=rng.choice(idx,k,replace=False); g[sel]=g0[rng.permutation(sel)]
                dr.append(g)
            DIL[(t,lam)]=np.stack(dr)
    rows=[];prow=[]
    for ex in PHI:
        for m in MODELS:
            t0=time.time(); phis=PHI[ex][m]
            for t in ATTR:
                s=SET[t]; e=s['e']; g0,g1=G[t]
                dn=dist(s['null'],e[None,:]-s['null'],phis); dnull=dn.mean()
                dobs=dist(g0[None,:],g1[None,:],phis)[0]
                pval=lambda d:(1+(dn>=d).sum())/(1+len(dn))
                dc=dist(s['C'],e[None,:]-s['C'],phis); cc=np.minimum(1,dnull/dc); pc=np.array([pval(d) for d in dc])
                du=dist(s['U'],e[None,:]-s['U'],phis); cu=np.zeros(len(du)); pu=np.zeros(len(du))
                for i,nl in enumerate(s['UN']):
                    nl=np.stack(nl); dd=dist(nl,e[None,:]-nl,phis); cu[i]=min(1,dd.mean()/du[i]); pu[i]=(1+(dd>=du[i]).sum())/(1+len(dd))
                creal=min(1,dnull/dobs)
                rows.append(dict(explainer=ex,model=SHORT[m],attribute=R.short_attr(t),
                    real_ASS=1-dobs,real_CAS=creal,real_p_outcome_stratified=pval(dobs),
                    placeboC_ASS_mean=1-dc.mean(),placeboC_ASS_p05=np.quantile(1-dc,.05),placeboC_ASS_p95=np.quantile(1-dc,.95),
                    placeboC_CAS_median=np.median(cc),placeboC_CAS_mean=cc.mean(),placeboC_CAS_p05=np.quantile(cc,.05),placeboC_CAS_p01=np.quantile(cc,.01),
                    placeboC_share_p_below_005=(pc<0.05).mean(),
                    placeboC_share_CAS_at_or_below_real=(cc<=creal).mean(),
                    placeboU_ASS_mean=1-du.mean(),placeboU_CAS_median=np.median(cu),placeboU_CAS_p05=np.quantile(cu,.05),placeboU_share_p_below_005=(pu<0.05).mean(),
                    composition_effect_on_ASS=(1-du.mean())-(1-dc.mean()),
                    n_placebo_C=len(dc),n_placebo_U=len(du),n_null=len(dn)))
                if t in DIL_ATTR:
                    for lam in a.dilution_levels:
                        gs=DIL[(t,lam)]; dd=dist(gs,e[None,:]-gs,phis); cd=np.minimum(1,dnull/dd)
                        prow.append(dict(explainer=ex,model=SHORT[m],attribute=R.short_attr(t),lam=lam,n_draws=len(dd),ASS_mean=1-dd.mean(),
                                         CAS_mean=cd.mean(),CAS_p05=np.quantile(cd,.05),CAS_p95=np.quantile(cd,.95),
                                         share_p_below_005=np.mean([pval(x)<0.05 for x in dd])))
            print(f'{ex} {SHORT[m]} done ({time.time()-t0:.0f} s)',flush=True)
    res=pd.DataFrame(rows); dil=pd.DataFrame(prow)
    res.to_csv(out/'PLACEBO_SUMMARY.csv',index=False,float_format='%.6g'); dil.to_csv(out/'DILUTION.csv',index=False,float_format='%.6g')
    json.dump(dict(placebos_composition_matched=a.placebos,placebos_unconditional=a.u_placebos,null_permutations=a.null_perms,
                   null_permutations_per_unconditional_placebo=a.u_null_perms,seed=a.seed,lr_pairs=a.lr_pairs,mlp_pairs=a.mlp_pairs,
                   explainers=list(PHI),dilution_attributes=[R.short_attr(t) for t in DIL_ATTR],dilution_levels=a.dilution_levels,dilution_draws=a.dilution_draws,
                   note='Aggregate outputs only; conditional on the frozen fitted pipelines.'),open(out/'PLACEBO_SETTINGS.json','w'),indent=1)
    pd.set_option('display.width',220)
    cols=['explainer','model','attribute','real_ASS','placeboU_ASS_mean','placeboC_ASS_mean','real_CAS','placeboC_CAS_median','placeboC_CAS_p05','placeboC_share_p_below_005','placeboU_CAS_median','placeboU_share_p_below_005']
    print(res[cols].round(3).to_string(index=False))
    print(); print(dil.pivot_table(index=['explainer','attribute','model'],columns='lam',values='CAS_mean').round(3).to_string())
    print(); print('share of dilution draws with p<0.05:'); print(dil.pivot_table(index=['explainer','attribute','model'],columns='lam',values='share_p_below_005').round(2).to_string())
    print(f'\nFinished. Tables are in {out}')

if __name__=='__main__': main()
