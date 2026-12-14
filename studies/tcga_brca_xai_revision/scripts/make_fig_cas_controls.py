"""Figure: raw vs composition-adjusted similarity under two explainers, and the dilution control.
Inputs: CASU_COMPARISONS.csv for occlusion and for SHAP, DILUTION.csv (one or more files)."""
import argparse
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ap=argparse.ArgumentParser()
ap.add_argument('--casu',nargs='+',required=True); ap.add_argument('--dilution',nargs='+',required=True)
ap.add_argument('--out',default='cas_explainers_dilution.pdf'); a=ap.parse_args()
c=pd.concat([pd.read_csv(f) for f in a.casu]).drop_duplicates(['explainer','model','attribute'],keep='last')
dl=pd.concat([pd.read_csv(f) for f in a.dilution]).drop_duplicates(['explainer','model','attribute','lam'],keep='last')
COL=dict(LR='#1f6fb2',RF='#2e9e5b',XGBoost='#d97a1e',MLP='#8458b3'); MODELS=['LR','RF','XGBoost','MLP']
MK=dict(ER='o',PR='o',HER2_Final='o',PIK3CA_mut='^',CDH1_mut='s',ECadherin_low='D')
w=c.pivot_table(index=['model','attribute'],columns='explainer',values=['ASS','CAS']).reset_index()
fig,axs=plt.subplots(1,3,figsize=(11.2,3.55),gridspec_kw=dict(width_ratios=[1,1,1.12]))
for ax,k,title in [(axs[0],'ASS','(a) Raw similarity (ASS)'),(axs[1],'CAS','(b) Composition-adjusted (CAS)')]:
    x=w[(k,'occlusion')].to_numpy(); y=w[(k,'SHAP')].to_numpy(); lo=.5
    ax.plot([lo,1.01],[lo,1.01],color='#9aa7b1',lw=.9,ls='--',zorder=1)
    for (_,r),xi,yi in zip(w.iterrows(),x,y):
        ax.scatter(xi,yi,s=34,marker=MK[r[('attribute','')]],facecolor=COL[r[('model','')]],edgecolor='white',linewidth=.6,zorder=3,alpha=.95)
    rho=spearmanr(x,y).statistic; mad=np.abs(x-y).mean()
    ax.text(.04,.96,f'rank corr. {rho:.2f}\nmean |diff.| {mad:.3f}',transform=ax.transAxes,va='top',fontsize=8.2,color='#25394e')
    ax.set(xlim=(lo,1.01),ylim=(lo,1.01),xlabel=f'{k} under occlusion',ylabel=f'{k} under SHAP',aspect='equal'); ax.set_title(title,fontsize=9.5,loc='left')
    ax.grid(True,alpha=.22,lw=.6); ax.spines[['top','right']].set_visible(False)
ax=axs[2]; e=dl[dl.attribute=='ECadherin_low']
for m in MODELS:
    for ex,ls,mk in [('SHAP','-','D'),('occlusion','--','o')]:
        q=e[(e.model==m)&(e.explainer==ex)].sort_values('lam')
        if len(q): ax.plot(q.lam,q.CAS_mean,ls=ls,marker=mk,ms=3.6,color=COL[m],lw=1.3,mfc='white' if ex=='SHAP' else COL[m])
ax.axhline(1,color='#9aa7b1',lw=.8,ls=':')
ax.set(xlim=(-.03,1.03),ylim=(.48,1.02),xlabel='Fraction of patients reassigned at random ($\\lambda$)',ylabel='CAS, E-cadherin (mean over draws)')
ax.set_title('(c) Dilution of the E-cadherin groups',fontsize=9.5,loc='left'); ax.grid(True,alpha=.22,lw=.6); ax.spines[['top','right']].set_visible(False)
h=[Line2D([],[],color=COL[m],lw=0,marker='s',ms=6,label=m) for m in MODELS]
h+=[Line2D([],[],color='#555',lw=0,marker=mk,ms=5,label=l) for mk,l in [('o','ER, PR, HER2'),('^','PIK3CA'),('s','CDH1'),('D','E-cadherin')]]
h+=[Line2D([],[],color='#555',ls='-',lw=1.2,label='SHAP (c)'),Line2D([],[],color='#555',ls='--',lw=1.2,label='Occlusion (c)')]
fig.legend(handles=h,loc='lower center',ncol=10,fontsize=7.6,frameon=False,bbox_to_anchor=(.5,-.035),handletextpad=.3,columnspacing=1.0)
fig.tight_layout(rect=(0,.06,1,1)); fig.savefig(a.out,bbox_inches='tight',pad_inches=.05); print('written',a.out)
