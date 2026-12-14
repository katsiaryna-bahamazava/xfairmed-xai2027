#!/usr/bin/env python3
"""Sensitivity of the XFAIR-MED audit to the subgroup-support thresholds.

The primary rule keeps a group if it has at least 35 patients and at least 10 IDC and 10 ILC
patients; an attribute is audited if at least two groups are kept. This script repeats the audit
for other thresholds, using the saved attributions and held-out predictions (nothing is refitted):
  * which attributes and groups are supported;
  * performance parity and residual parity (range over the kept groups), AMF;
  * for every pair of kept groups: ASS, CAS (outcome-stratified null), permutation p-value,
    Holm-adjusted within each explainer and setting;
  * CAS and the model score XCFS = sqrt(AMF * (CAS + ERS) / 2) per model and the resulting order.
For attributes with more than two kept groups, ASS and CAS are averaged over the pairs.
Prediction robustness and ERS do not depend on the thresholds and are read from CASU_MODELS.csv.
Outputs are aggregate tables only.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_xfairmed_shap_four_model_audit_v1 as R
N=R.N; D=R.D; SHORT=R.SHORT

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo-root',type=Path,default=Path('.')); ap.add_argument('--csv',type=Path,required=True)
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--shap-cache',type=Path,required=True); ap.add_argument('--occlusion-dir',type=Path,default=None)
    ap.add_argument('--casu-models',type=Path,nargs='+',required=True,help='CASU_MODELS.csv files (for PRb and ERS)')
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--lr-pairs',type=int,default=16); ap.add_argument('--mlp-pairs',type=int,default=16); ap.add_argument('--background',type=int,default=100)
    ap.add_argument('--settings',nargs='+',default=['35:10','35:5','35:8','35:12','35:15','35:25','100:10','25:10'],help='min_group_size:min_per_class')
    ap.add_argument('--perms',type=int,default=1999); ap.add_argument('--seed',type=int,default=20261120)
    a=ap.parse_args(); MODELS=R.MODELS
    root=a.repo_root.resolve(); run=a.run_dir.resolve(); out=a.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    X,y,labels=R.load_cohort(root,a.csv,run)
    ATTR=[c for c in labels.columns if c.startswith('audit_')]
    npairs=dict(logistic_regression=a.lr_pairs,mlp=a.mlp_pairs,random_forest=0,xgboost=0)
    PHI={'SHAP':{m:[np.abs(np.load(a.shap_cache/R.unit_file(m,r,npairs[m],a.background))['phi']) for r in range(1,6)] for m in MODELS}}
    if a.occlusion_dir:
        d=a.occlusion_dir/'per_outer_model'; PHI['occlusion']={}
        for m in MODELS:
            ph=[]
            for r in range(1,6):
                phi=np.zeros((N,D),np.float32)
                for f in range(1,6):
                    with np.load(d/f'r{r}_f{f}_{m}_occlusion.npz',allow_pickle=False) as z: phi[z['row_index']]=np.abs(z['signed_phi'])
                ph.append(phi)
            PHI['occlusion'][m]=ph
    cm=pd.concat([pd.read_csv(f) for f in a.casu_models]).drop_duplicates(['explainer','model'],keep='last').set_index(['explainer','model'])
    oof=pd.read_csv(run/'oof_predictions_COMPLETE_NON_PAPER.csv')
    PROB={m:[oof[(oof.model==m)&(oof.repeat==r)].set_index('row_index').reindex(range(N)).probability_ILC.to_numpy() for r in range(1,6)] for m in MODELS}
    dist=lambda G0,G1,phis: 1-R.ass_rows(G0,G1,phis)
    rng=np.random.default_rng(a.seed)
    # group counts
    cnt=[]
    for t in ATTR:
        for g,v in labels[t].value_counts().items():
            mask=(labels[t]==g).to_numpy(); cnt.append(dict(attribute=t,group=g,n=int(mask.sum()),n_IDC=int((mask&(y==0)).sum()),n_ILC=int((mask&(y==1)).sum())))
    cnt=pd.DataFrame(cnt)
    perm_cache={}
    def null_groups(t,g0n,g1n):
        key=(t,g0n,g1n)
        if key not in perm_cache:
            g0=(labels[t]==g0n).to_numpy(); g1=(labels[t]==g1n).to_numpy(); elig=np.where(g0|g1)[0]
            n0c=[int((g0&(y==c)).sum()) for c in (0,1)]; G=np.zeros((a.perms,N),np.float32)
            for i in range(a.perms):
                for c in (0,1): G[i,rng.choice(elig[y[elig]==c],n0c[c],replace=False)]=1
            e=np.zeros(N,np.float32); e[elig]=1; perm_cache[key]=(G,e)
        return perm_cache[key]
    pair_cache={}
    rows=[];mrows=[];setrows=[]
    for st in a.settings:
        ms,mc=map(int,st.split(':'))
        keep=cnt[(cnt.n>=ms)&(cnt.n_IDC>=mc)&(cnt.n_ILC>=mc)]
        sup={t:list(v.group) for t,v in keep.groupby('attribute') if len(v)>=2}
        setrows.append(dict(setting=st,min_group_size=ms,min_per_class=mc,n_attributes=len(sup),
                            attributes='; '.join(f"{R.short_attr(t)} ({', '.join(map(str,g))})" for t,g in sup.items()),
                            n_pairs=sum(len(g)*(len(g)-1)//2 for g in sup.values())))
        for ex in PHI:
            prs=[]
            for m in MODELS:
                # prediction layer over kept groups
                PPs=[];RPs=[]
                for p in PROB[m]:
                    for t,gs in sup.items():
                        bal=[];err=[]
                        for g in gs:
                            mk=(labels[t]==g).to_numpy(); m0=mk&(y==0); m1=mk&(y==1)
                            bal.append(.5*((p[m0]<.5).mean()+(p[m1]>=.5).mean())); err.append(np.abs(y[mk]-p[mk]).mean())
                        PPs.append(1-(max(bal)-min(bal))); RPs.append(1-(max(err)-min(err)))
                PP=np.mean(PPs); RP=np.mean(RPs); PRb=cm.loc[(ex,SHORT[m]),'PRb']; ERS=cm.loc[(ex,SHORT[m]),'ERS']; AMF=(PP+PRb+RP)/3
                cas_att=[]
                for t,gs in sup.items():
                    cs=[]
                    for g0n,g1n in itertools.combinations(gs,2):
                        k=(ex,m,t,g0n,g1n)
                        if k not in pair_cache:
                            g0=(labels[t]==g0n).to_numpy().astype(np.float32); g1=(labels[t]==g1n).to_numpy().astype(np.float32)
                            G,e=null_groups(t,g0n,g1n); dn=dist(G,e[None,:]-G,PHI[ex][m]); do=dist(g0[None,:],g1[None,:],PHI[ex][m])[0]
                            pair_cache[k]=(1-do,min(1.,dn.mean()/do),(1+(dn>=do).sum())/(1+len(dn)))
                        ass,cas,pv=pair_cache[k]; cs.append(cas)
                        prs.append(dict(setting=st,explainer=ex,model=SHORT[m],attribute=R.short_attr(t),group_A=g0n,group_B=g1n,ASS=ass,CAS=cas,p=pv))
                    cas_att.append(np.mean(cs))
                CAS=np.mean(cas_att); XCFS=np.sqrt(AMF*(CAS+ERS)/2); W=min(PP,PRb,RP,CAS,ERS)
                mrows.append(dict(setting=st,explainer=ex,model=SHORT[m],PP=PP,PRb=PRb,RP=RP,AMF=AMF,CAS=CAS,ERS=ERS,XCFS=XCFS,W=W))
            pr=pd.DataFrame(prs); pr['p_Holm']=R.holm(pr.p.to_numpy()); rows.append(pr)
            print(f'{st} {ex} done',flush=True)
    pr=pd.concat(rows); mo=pd.DataFrame(mrows); se=pd.DataFrame(setrows)
    mo['order']=mo.groupby(['setting','explainer']).XCFS.transform(lambda s: ' > '.join(mo.loc[s.sort_values(ascending=False).index,'model']))
    sig=pr[pr.p_Holm<0.05].groupby(['setting','explainer']).apply(lambda d:'; '.join(f'{m}/{t}' for m,t in zip(d.model,d.attribute))).rename('significant_after_Holm')
    nsig=pr.groupby(['setting','explainer']).apply(lambda d:f'{int((d.p_Holm<0.05).sum())}/{len(d)}').rename('n_significant')
    summ=mo.pivot_table(index=['setting','explainer'],columns='model',values='XCFS').join(mo.groupby(['setting','explainer']).order.first()).join(nsig).join(sig).reset_index()
    cnt.to_csv(out/'THRESH_GROUP_COUNTS.csv',index=False); se.to_csv(out/'THRESH_SETTINGS.csv',index=False)
    pr.to_csv(out/'THRESH_PAIRS.csv',index=False,float_format='%.6g'); mo.to_csv(out/'THRESH_MODELS.csv',index=False,float_format='%.6g'); summ.to_csv(out/'THRESH_SUMMARY.csv',index=False,float_format='%.6g')
    pd.set_option('display.width',250); pd.set_option('display.max_colwidth',200)
    print(se.to_string(index=False)); print(); print(summ.round(4).to_string(index=False))
    print(f'\nFinished. Tables are in {out}')

if __name__=='__main__': main()
