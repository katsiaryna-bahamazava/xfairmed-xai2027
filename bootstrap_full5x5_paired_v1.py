#!/usr/bin/env python3
"""XFAIR-MED completed 5x5 paired conditional-OOF bootstrap (read-only).

Primary analyses (B=2000 by default): observed-row paired resampling across all
5 OOF repetitions and all four models; balanced accuracy, AUROC, ILC recall,
Brier, PP and probability-RP for all frozen-eligible audited attributes,
plus cohort MIS. Never refits or loads a model. Output is outside run directory.

Optionally bootstrap precomputed ASS/ERS attribution output (without refitting):
--with-explanations --explanation-repeats 1|5 --ass-bootstrap 200|2000.
Use 5 explanation repeats for paper-facing descriptions; 1 is preliminary.

Intervals: exploratory conditional percentile intervals, *not* calibrated
full-learning CIs, p-values or statements of statistical significance.
An identical observation-index draw is used for every model, audit attribute,
metric and repetition; OOF repetitions are correlated observations, not new people.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

MODELS=('logistic_regression','random_forest','xgboost','mlp')
PMETRICS=('balanced_accuracy','AUROC','ILC_recall','Brier')
FMETRICS=('PP_balanced_accuracy','RP_probability')
N=705
REPEATS=(1,2,3,4,5)
SEED=20261027


def ensure(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): d.update(chunk)
    return d.hexdigest()


def resample_counts(draws, n):
    draws=np.asarray(draws)
    ensure(draws.ndim==2 and np.issubdtype(draws.dtype,np.integer) and
           draws.min()>=0 and draws.max()<n,'Invalid resampling matrix')
    b=draws.shape[0]
    counts=np.zeros((b,n),dtype=np.float64)
    np.add.at(counts,(np.arange(b)[:,None],draws),1.0)
    ensure(np.all(counts.sum(axis=1)==n),'Each draw must contain n observations')
    return counts


def performance_bootstrap(weights, y, p):
    """Exact weighted empirical metrics on resampled observations; tie-aware AUC."""
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=float)
    ensure(len(y)==len(p)==weights.shape[1] and np.isin(y,[0,1]).all() and
           np.isfinite(p).all() and ((0<=p)&(p<=1)).all(), 'Bad performance input')
    positive=(y==1).astype(float); negative=1-positive
    npos=weights@positive; nneg=weights@negative
    pred=(p>=.5).astype(float)
    tp=weights@(positive*pred); tn=weights@(negative*(1-pred))
    with np.errstate(invalid='ignore',divide='ignore'):
        recall=tp/npos
        bal=.5*(recall+tn/nneg)
    brier=(weights@((y-p)**2))/weights.sum(axis=1)
    order=np.argsort(p,kind='stable')
    starts=np.r_[0,1+np.flatnonzero(np.diff(p[order])!=0)]
    win=weights[:,order]
    wp=np.add.reduceat(win*positive[order][None,:],starts,axis=1)
    wn=np.add.reduceat(win*negative[order][None,:],starts,axis=1)
    left=np.cumsum(wn,axis=1)-wn
    with np.errstate(invalid='ignore',divide='ignore'):
        auc=np.sum(wp*(left+.5*wn),axis=1)/(npos*nneg)
    return dict(balanced_accuracy=bal,AUROC=auc,ILC_recall=recall,Brier=brier)


def fairness_bootstrap(weights, y, p, groups, required):
    """Frozen comparison set, one or more inner-group rates per bootstrap draw."""
    b=weights.shape[0]
    if len(required)<2:
        return {key:np.full(b,np.nan) for key in FMETRICS}
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    grp=np.asarray(groups,dtype=str)
    pred=(p>=.5)
    per_pp=[]; per_rp=[]
    for g in required:
        mask=grp==g
        w0=(mask & (y==0)).astype(float); w1=(mask & (y==1)).astype(float)
        n0=weights@w0; n1=weights@w1
        with np.errstate(invalid='ignore',divide='ignore'):
            ba=.5*((weights@(w0*(~pred)))/n0+(weights@(w1*pred))/n1)
            n=n0+n1
            residual=(weights@(mask*np.abs(y-p)))/n
        per_pp.append(ba);per_rp.append(residual)
    pp=np.stack(per_pp); rp=np.stack(per_rp)
    with np.errstate(invalid='ignore'):
        ppscore=1-(np.max(pp,axis=0)-np.min(pp,axis=0))
        rpscore=1-(np.max(rp,axis=0)-np.min(rp,axis=0))
    ppscore[~np.isfinite(pp).all(axis=0)]=np.nan
    rpscore[~np.isfinite(rp).all(axis=0)]=np.nan
    return dict(PP_balanced_accuracy=ppscore,RP_probability=rpscore)


def support_warning_rate(weights,y,groups,required,min_total=35,min_class=10):
    """Fraction of bootstrap draws dropping below frozen original-cohort support guidelines.

    Warnings do NOT remove eligible groups from the primary estimand.
    """
    if len(required)<2:return None
    g=np.asarray(groups,dtype=str)
    y=np.asarray(y,dtype=int)
    warning=np.zeros(len(weights),dtype=bool)
    for label in required:
        mask=(g==label)
        n=weights@mask.astype(float)
        n0=weights@(mask & (y==0)).astype(float)
        n1=weights@(mask & (y==1)).astype(float)
        warning|=(n<min_total)|(n0<min_class)|(n1<min_class)
    return float(warning.mean())

def mis_bootstrap(weights,y,audits):
    """Recalculate uncorrected nominal Cramer's V and global 1-max(V)."""
    y=np.asarray(y,dtype=int)
    n=weights.sum(axis=1)
    n0=weights@(y==0).astype(float); n1=weights@(y==1).astype(float)
    vals=[]
    for attr in audits.columns:
        labels=np.asarray(audits[attr],dtype=str)
        v=np.zeros(len(weights),dtype=float)
        observed_count=np.zeros(len(weights),int)
        for group in pd.unique(labels):
            w=labels==group
            a0=weights@(w & (y==0)).astype(float)
            a1=weights@(w & (y==1)).astype(float)
            ng=a0+a1
            observed_count+=(ng>0)
            with np.errstate(divide='ignore',invalid='ignore'):
                e0=ng*n0/n;e1=ng*n1/n
                term=np.where(e0>0,(a0-e0)**2/e0,0)+np.where(e1>0,(a1-e1)**2/e1,0)
            v+=term
        with np.errstate(invalid='ignore',divide='ignore'):
            v=np.sqrt(v/n)
        v[(observed_count<2)|(n0==0)|(n1==0)]=np.nan
        vals.append(np.clip(v,0,1))
    depends=np.stack(vals)
    # Require all declared attributes available for the complete nine-attribute MIS.
    valid=np.isfinite(depends).all(axis=0)
    scores=np.full(len(weights),np.nan)
    scores[valid]=1-np.max(depends[:,valid],axis=0)
    return scores


def bounds(values, B):
    a=np.asarray(values,dtype=float)
    finite=a[np.isfinite(a)]
    valid=len(finite)
    status='PROVISIONAL_CONDITIONAL_95PCT_CI_COVERAGE_UNCALIBRATED' if B>=2000 and valid>=.95*B else 'EXPLORATORY_BELOW_2000_OR_95PCT_VALID'
    if valid==0:
        return dict(n_attempted=B,n_valid=0,n_undefined=B,valid_fraction=0,ci_lower=None,ci_upper=None,
                    bootstrap_sd=None,interval_status='UNDEFINED_NO_VALID_REPLICATES',boundary_flag=False)
    lo,hi=np.quantile(finite,[.025,.975])
    return dict(n_attempted=B,n_valid=valid,n_undefined=B-valid,valid_fraction=valid/B,
                ci_lower=float(lo),ci_upper=float(hi),bootstrap_sd=float(np.std(finite,ddof=1)) if valid>1 else None,
                interval_status=status,boundary_flag=bool(np.isclose(lo,hi,rtol=0,atol=1e-12)))


def js_batch(left,right):
    """Vectorized base-2 Jensen-Shannon distance for nonnegative 2D profiles."""
    sa=left.sum(axis=1);sb=right.sum(axis=1)
    ok=np.isfinite(sa)&np.isfinite(sb)&(sa>1e-14)&(sb>1e-14)
    ans=np.full(len(left),np.nan)
    if not ok.any():return ans
    a=left[ok]/sa[ok,None];b=right[ok]/sb[ok,None];m=.5*(a+b)
    with np.errstate(divide='ignore',invalid='ignore'):
        x=np.where(a>0,a*np.log2(a/m),0)
        z=np.where(b>0,b*np.log2(b/m),0)
    ans[ok]=np.sqrt(np.clip(.5*np.sum(x+z,axis=1),0,1))
    return ans


def ass_bootstrap(weights,phi,labels,required,batch=40):
    """ASS across a fixed subgroup set; do not silently skip absent groups."""
    B=len(weights)
    if len(required)<2:return np.full(B,np.nan)
    phi=np.abs(np.asarray(phi,dtype=np.float32))
    groups=np.asarray(labels,dtype=str)
    masks=[(groups==g).astype(np.float32) for g in required]
    output=np.full(B,np.nan)
    # Weighting by bootstrap multiplicities. Normalizing group mean abs
    # attribution cancels n_group and preserves original ASS definition.
    for start in range(0,B,batch):
        stop=min(B,start+batch)
        w=weights[start:stop].astype(np.float32)
        sums=[(w*m[None,:])@phi for m in masks]
        pairs=[]
        for a,bb in combinations(range(len(required)),2):
            pairs.append(js_batch(sums[a],sums[bb]))
        if pairs:
            stacked=np.stack(pairs)
            ok=np.isfinite(stacked).all(axis=0)
            result=np.full(stop-start,np.nan)
            result[ok]=1-stacked[:,ok].mean(axis=0)
            output[start:stop]=result
    return output


def read_explanation_arrays(expl_dir, r, model, n, require_ers):
    """Load the exact aligned OOF output from explanation runner, never joblib."""
    phi=np.empty((n,1930),np.float32);delta=np.empty(n,float) if require_ers else None
    covered=np.zeros(n,bool)
    for f in range(1,6):
        prefix=f'r{r}_f{f}_{model}'
        with np.load(expl_dir/'per_outer_model'/(prefix+'_occlusion.npz'),allow_pickle=False) as a:
            ids=np.asarray(a['row_index'],int)
            pf=np.asarray(a['signed_phi'],np.float32)
            ensure(len(ids)==len(set(ids.tolist())) and np.all((0<=ids)&(ids<n)),'Invalid cached explanation IDs')
            ensure(pf.shape==(len(ids),1930) and np.isfinite(pf).all(),'Wrong explanation dimensions')
            ensure(not covered[ids].any(),'Duplicate explanation rows')
            phi[ids]=pf;covered[ids]=True
        if require_ers:
            with np.load(expl_dir/'per_outer_model'/(prefix+'_ers.npz'),allow_pickle=False) as a:
                ensure(np.array_equal(np.asarray(a['row_index'],int),ids),'ERS row alignment mismatch')
                delta[ids]=np.asarray(a['delta_clipped'],float)
    ensure(covered.all(),'Partial OOF explanations')
    if require_ers:ensure(np.isfinite(delta).all() and ((0<=delta)&(delta<=1)).all(),'Bad ERS deltas')
    return phi,delta


def run(args):
    t0=time.monotonic()
    root=args.repo_root.resolve(strict=True)
    study=root/'studies'/'tcga_brca_xai_revision'
    run_dir=args.run_dir.resolve(strict=True)
    ensure(run_dir.parent==(study/'runs').resolve(), 'Run directory must be beneath study/runs')
    ensure(args.b>=20 and args.b<=10000, 'Bootstrap iterations outside 20..10000')
    ensure(args.explanation_repeats in (1,5),'Explanation repetitions must be 1 or 5')
    ensure(args.ass_bootstrap==0 or (20<=args.ass_bootstrap<=args.b),'ASS bootstrap size outside 20..B')
    out_dir=args.out_dir.resolve()
    ensure(out_dir!=run_dir and run_dir not in out_dir.parents,'Do not write into immutable training run')
    sys.path.insert(0,str(study/'scripts'))
    import run_unified_v2 as runner
    from oof_scientific_audit_adapter_v2 import prepare_scientific_oof
    cfg=runner.load_frozen_protocol(runner.PROTOCOL_FILE)
    runner.demand_locked_environment()
    X,y,audits,provenance,_=runner.load_cohort(cfg,root,None)
    ensure(len(y)==N and X.shape==(N,1930),'Unexpected source cohort')
    progress=json.loads((run_dir/'progress.json').read_text(encoding='utf-8'))
    ensure(progress['status']=='COMPLETE_5X5_NON_PAPER' and progress['units_complete']==100,'Training run is incomplete')
    identity=json.loads((run_dir/'immutable_run_identity.json').read_text(encoding='utf-8'))
    ensure(identity['repetitions']==5 and identity['outer_folds_per_repetition']==5 and
           identity['candidate_limit_per_model']==32 and not identity['smoke_overrides'],'Not complete frozen design')
    ensure(identity['protocol_sha256_lf']==runner.canonical_protocol_hash(runner.PROTOCOL_FILE), 'Protocol mismatch')
    ensure(json.loads((run_dir/'predictor_names.json').read_text(encoding='utf-8'))==list(X.columns),'Predictor-order mismatch')
    oof=pd.read_csv(run_dir/'oof_predictions_COMPLETE_NON_PAPER.csv')
    ensure(len(oof)==N*4*5,'OOF rows incomplete')
    baseline=pd.concat([pd.DataFrame({'row_index':np.arange(N),'y_true':y}),audits.reset_index(drop=True)],axis=1)
    prepared=prepare_scientific_oof(oof,baseline,list(audits.columns),repeats=REPEATS)
    ensure(prepared['full_five_repeats'] and prepared['n_predictions']==14100,'Scientific OOF adapter failed')
    manifest=prepared['support_manifest']
    rng=np.random.default_rng(args.seed)
    draws=rng.integers(0,N,size=(args.b,N),dtype=np.int32)
    W=resample_counts(draws,N)
    out_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out_dir/'SHARED_PAIRED_DRAW_INDICES.npz',draw_indices=draws,seed=args.seed)
    drawsha=sha(out_dir/'SHARED_PAIRED_DRAW_INDICES.npz')
    B=args.b
    support_warning_rows=[]
    for attr in audits.columns:
        entry=manifest['attributes'][attr]
        rate=support_warning_rate(W,y,audits[attr],entry['eligible_groups'])
        support_warning_rows.append({'audited_attribute':attr,
            'n_frozen_required_groups':len(entry['eligible_groups']),
            'n_bootstrap_resamples':B,
            'fraction_with_low_support_warning':rate,
            'number_with_low_support_warning':int(round(rate*B)) if rate is not None else None,
            'policy':'n>=35 and >=10 per outcome class; diagnostic only, groups remain frozen'})
    cols=defaultdict(dict)  # (layer,metric,attribute) -> model arrays
    point_rows=[];interval_rows=[];difference_rows=[]

    def add(key,model,point,replicates,scope='FIVE_REPEATS_FULL_GRID'):
        ensure(len(replicates)>0,'No resample scores')
        replicates=np.asarray(replicates,dtype=float)
        cols[key][model]=replicates
        layer,metric,attr=key
        record={'layer':layer,'metric':metric,'audited_attribute':attr or '',
                'model':model,'point_estimate':float(point) if point is not None and np.isfinite(point) else None,
                'scope':scope,'bootstrap_seed':args.seed,**bounds(replicates,len(replicates))}
        interval_rows.append(record)

    # The same observation weights are applied to all models and repeats.
    stored={}
    for model in MODELS:
        presults=defaultdict(list)
        fresults=defaultdict(list)
        obsperf=defaultdict(list)
        for rep in REPEATS:
            d=oof[(oof.model==model)&(oof['repeat']==rep)].sort_values('row_index')
            ensure(len(d)==N and np.array_equal(d.row_index.to_numpy(int),np.arange(N)),f'OOF alignment invalid {model}/{rep}')
            p=d.probability_ILC.to_numpy(float)
            pred=d.y_pred.to_numpy(int)
            ensure(np.array_equal((p>=.5).astype(int),pred),'Threshold mismatch')
            perf=performance_bootstrap(W,y,p)
            original=runner.score_metrics(y,p)
            for k in PMETRICS:
                presults[k].append(perf[k]);obsperf[k].append(original[k])
            for attr in audits.columns:
                req=manifest['attributes'][attr]['eligible_groups']
                fair=fairness_bootstrap(W,y,p,audits[attr],req)
                for metric in FMETRICS:fresults[(metric,attr)].append(fair[metric])
        for metric in PMETRICS:
            add(('PERFORMANCE',metric,''),model,np.mean(obsperf[metric]),np.mean(presults[metric],axis=0))
        for (metric,attr),repvals in fresults.items():
            pnt=next(item for item in prepared['metric_rows'] if item['model']==model and item['metric']==metric and item['audited_attribute']==attr)['value_mean_repeats']
            mean=np.mean(repvals,axis=0)
            add(('AMF_COMPONENT',metric,attr),model,pnt,mean)
        print(f'PAIRED FULL-5x5 BOOTSTRAP {model}: four performance metrics + PP/RP for nine attributes',flush=True)

    # MIS on original cohort, with unchanged attributes and null/undefined handling.
    mis=mis_bootstrap(W,y,audits)
    add(('DF_COMPONENT','MIS_global',''),'COHORT',prepared['cohort_mis']['value'],mis,scope='COHORT_ONLY_ONE_BASELINE_PER_DRAW')
    print('GLOBAL MIS BOOTSTRAP PASS',flush=True)

    if args.with_explanations:
        explain_dir=args.explanations_dir.resolve(strict=True)
        meta=json.loads((explain_dir/'results_manifest.json').read_text(encoding='utf-8'))
        ensure(meta['repetitions_analyzed']>=args.explanation_repeats and meta['ERS_requested'],
               'Generate enough full-OOF explanations with --ers first')
        ensure(meta['run_name']==run_dir.name and meta['n_unique_observations_not_verified_patients']==N and
               meta['n_original_features']==1930,'Explanation provenance mismatch')
        we=W[:args.ass_bootstrap] if args.ass_bootstrap else None
        for model in MODELS:
            er_scores=[];er_pts=[]; ass_scores=defaultdict(list);ass_pts=defaultdict(list)
            for rep in range(1,args.explanation_repeats+1):
                phi,delta=read_explanation_arrays(explain_dir,rep,model,N,True)
                er_scores.append((W@delta)/N)
                er_pts.append(1-float(delta.mean()))
                if args.ass_bootstrap:
                    for attr in audits.columns:
                        req=manifest['attributes'][attr]['eligible_groups']
                        if len(req)<2: continue
                        ass_scores[attr].append(ass_bootstrap(we,phi,audits[attr],req,batch=args.ass_batch))
                        # Compute original cohort ASS via same frozen metric as explanation runner.
                        ass_pts[attr].append(ass_bootstrap(np.ones((1,N),dtype=float),phi,audits[attr],req)[0])
                print(f'EXPLANATION READ r{rep} {model}',flush=True)
            add(('EXL_COMPONENT','ERS',''),model,float(np.mean(er_pts)),
                1-np.mean(er_scores,axis=0),scope=f'{args.explanation_repeats}_EXPLANATION_REPEATS_PROVISIONAL')
            for attr, repvals in ass_scores.items():
                add(('EXL_COMPONENT','ASS',attr),model,float(np.mean(ass_pts[attr])),
                    np.mean(repvals,axis=0),scope=f'{args.explanation_repeats}_EXPLANATION_REPEATS_PROVISIONAL')
            print(f'EXPLANATION BOOTSTRAP PASS {model}',flush=True)

    # Paired differences, same draws, including all repeat-level views.
    for key, modelvalues in cols.items():
        if 'COHORT' in modelvalues:continue
        for aa,bb in combinations(MODELS,2):
            if aa not in modelvalues or bb not in modelvalues:continue
            arr=modelvalues[aa]-modelvalues[bb]
            pa=next(x['point_estimate'] for x in interval_rows if
                    (x['layer'],x['metric'],x['audited_attribute'],x['model'])==(key[0],key[1],key[2],aa))
            pb=next(x['point_estimate'] for x in interval_rows if
                    (x['layer'],x['metric'],x['audited_attribute'],x['model'])==(key[0],key[1],key[2],bb))
            info=bounds(arr,len(arr))
            difference_rows.append({'layer':key[0],'metric':key[1],'audited_attribute':key[2],
                                    'model_a':aa,'model_b':bb,'point_a_minus_b':pa-pb if pa is not None and pb is not None else None,
                                    'scope': 'EXPLANATION_SCOPE_IF_EXL_ELSE_FIVE_REPEATS',
                                    **info,
                                    'ci_excludes_zero_descriptive':(bool(info['ci_lower']>0 or info['ci_upper']<0)
                                    if info['ci_lower'] is not None else None),
                                    'multiplicity':'UNADJUSTED_EXPLORATORY_CONTRAST_NOT_CONFIRMATORY'})

    pd.DataFrame(support_warning_rows).to_csv(out_dir/'bootstrap_support_warning_rates.csv',index=False)
    pd.DataFrame(interval_rows).to_csv(out_dir/'bootstrap_metric_intervals.csv',index=False)
    pd.DataFrame(difference_rows).to_csv(out_dir/'bootstrap_paired_model_differences.csv',index=False)
    support_rows=[]
    for attr,vals in manifest['attributes'].items():
        for g in vals['groups']:
            support_rows.append({'audited_attribute':attr,**{k:v for k,v in g.items() if k!='warnings'},
                                 'support_warnings':'|'.join(g['warnings'])})
    pd.DataFrame(support_rows).to_csv(out_dir/'frozen_support.csv',index=False)
    info={'run_name':run_dir.name,'run_protocol':'XFM-TCGA-IDCILC-v2.0.0',
          'n_observation_indices_not_verified_patients':N,'model_families':list(MODELS),
          'oof_repetitions':5,'B':B,'seed':args.seed,'draw_archive_sha256':drawsha,
          'source_oof_sha256':sha(run_dir/'oof_predictions_COMPLETE_NON_PAPER.csv'),
          'explanations_included':args.with_explanations,
          'explanation_repeats':args.explanation_repeats if args.with_explanations else 0,
          'ASS_bootstrap_replicates':args.ass_bootstrap if args.with_explanations else 0,
          'no_retraining_or_model_deserialization':True,
          'scope':'CONDITIONAL_ON_EXISTING_FITTED_OOF',
          'interval_method':'pointwise_95pct_unadjusted_percentile_exploratory',
          'interval_validity':'COVERAGE_NOT_CALIBRATED; bounded/saturated metrics may under-cover',
          'warning':'Five OOF repeats from the same 705 observations are NOT independent patients; patient-ID status unverified; no full-learning variance; do not interpret exploratory CI excluding zero as conclusive significance.'}
    (out_dir/'bootstrap_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('\nBOOTSTRAP COMPLETE: '+str(B)+' shared, paired observation-index resamples; full 5x5 PP/RP/MIS/performance.')
    print('METRIC ROWS:',len(interval_rows),'PAIRED CONTRAST ROWS:',len(difference_rows))
    print('DRAW MATRIX SHA256:',drawsha)
    print('OUTPUT:',out_dir)
    print('CONDITIONAL OOF BOOTSTRAP PASS — provisional percentile intervals, NOT calibrated primary CI or p-values')
    print('Elapsed:',round(time.monotonic()-t0,1),'seconds')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path('.'))
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,default=Path('studies/tcga_brca_xai_revision/reports/xai_full5x5_bootstrap_v1'))
    p.add_argument('--b',type=int,default=2000)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--with-explanations',action='store_true')
    p.add_argument('--explanation-repeats',type=int,default=1)
    p.add_argument('--ass-bootstrap',type=int,default=0,help='0=skip ASS; 200 pilot, 2000 intended')
    p.add_argument('--ass-batch',type=int,default=40)
    p.add_argument('--explanations-dir',type=Path,default=Path('studies/tcga_brca_xai_revision/reports/xai_full5x5_explanations_v1'))
    run(p.parse_args())

if __name__=='__main__':main()
