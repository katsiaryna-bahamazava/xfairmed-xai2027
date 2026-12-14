#!/usr/bin/env python3
"""Real TCGA-BRCA conditional inference for the ORIGINAL XFAIR-MED JS ASS.

No model fitting. No synthetic simulations. No inference from invalid ASS percentile CIs.

Inputs: complete v2 non-paper five-repeat OOF predictions, cached occlusion attributions,
        frozen subgroup eligibility, and the previous 2,000-draw bootstrap metrics.

Primary fixed-OOF question: Does a model's mean across five repetitions of
  Jensen-Shannon DISTANCE between two eligible subgroup absolute-attribution profiles
  exceed what would be expected by relabelling the same observed explanation vectors?

Two *different* conditional tests:
  UNCONDITIONAL: exchange subgroup labels within eligible observations.
  OUTCOME_STRATIFIED: exchange labels inside each IDC/ILC stratum of eligible observations.
Neither guarantees valid unconditional inference if group-label exchangeability fails.

Each permutation is applied identically across all four models and all five repetitions.
Two-sided null of exchangeability maps to one-sided large-distance discrepancy statistic.
Holm correction across 24 model×attribute tests in each testing family; additional
48-test adjustment is supplied as a conservative sensitivity analysis.

The original 2,000-draw bootstrap SD is reproduced only by *reading* its completed CSV.
Jackknife linearized SD from an optional existing file provides a diagnostic comparison,
NOT calibration/coverage certification. No CI for original ASS is reported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

MODELS=("logistic_regression", "random_forest", "xgboost", "mlp")
N=705
D=1930
REPS=range(1,6)
NULLS=("UNCONDITIONAL", "OUTCOME_STRATIFIED")


def require(flag, message):
    if not flag:
        raise RuntimeError(message)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda:stream.read(1<<20), b''):
            h.update(piece)
    return h.hexdigest()


def original_js_distance_from_sums(sum_a,sum_b):
    """Source-identical to bootstrap_full5x5_paired_v1.py: sqrt(base-2 JSD)."""
    a=np.asarray(sum_a, dtype=np.float64)
    b=np.asarray(sum_b, dtype=np.float64)
    if a.ndim==1:
        a=a[None,:];b=b[None,:]
    require(a.shape==b.shape and a.ndim==2, 'Invalid JS sum shapes')
    # Float32 matrix multiplication can create tiny negative rounding residues in
    # sum_b=total-sum_a. Attribution sums are nonnegative by definition.
    a=np.maximum(a,0.)
    b=np.maximum(b,0.)
    sa=a.sum(axis=1);sb=b.sum(axis=1)
    require(np.isfinite(a).all() and np.isfinite(b).all() and
            np.all(sa>1e-14) and np.all(sb>1e-14), 'Zero/nonfinite group attribution profile')
    a=a/sa[:,None]; b=b/sb[:,None];m=(a+b)*.5
    with np.errstate(divide='ignore',invalid='ignore'):
        d=np.where(a>0,a*np.log2(a/m),0.)+np.where(b>0,b*np.log2(b/m),0.)
    return np.sqrt(np.clip(0.5*d.sum(axis=1),0.,1.))


def read_phi(folder, repeat, model):
    arr=np.empty((N,D),dtype=np.float32)
    found=np.zeros(N,dtype=bool)
    for fold in range(1,6):
        source=folder/'per_outer_model'/f'r{repeat}_f{fold}_{model}_occlusion.npz'
        require(source.is_file(),f'Missing 5×5 explanation cache: {source}')
        with np.load(source, allow_pickle=False) as obj:
            ids=np.asarray(obj['row_index'],dtype=int)
            phi=np.asarray(obj['signed_phi'],dtype=np.float32)
        require(phi.shape==(len(ids),D) and np.isfinite(phi).all(),f'Invalid cached phi: {source}')
        require(np.all((0<=ids)&(ids<N)) and len(np.unique(ids))==len(ids) and
                not found[ids].any(),f'Duplicate/invalid observations: {source}')
        found[ids]=True
        arr[ids]=np.abs(phi)
    require(found.all(),f'Incomplete out-of-fold profiles for {model} repetition {repeat}')
    return arr


def holm(p):
    values=np.asarray(p,dtype=float)
    order=np.argsort(values)
    out=np.empty(len(values),dtype=float)
    maxv=0.0
    for rank,k in enumerate(order):
        maxv=max(maxv,min(1.0,(len(values)-rank)*values[k]))
        out[k]=maxv
    return out


def load_real_labels(run,boot):
    csv=run/'oof_predictions_COMPLETE_NON_PAPER.csv'
    require(csv.exists(),'Missing complete five-repeat original OOF predictions')
    df=pd.read_csv(csv)
    require(len(df)==N*5*len(MODELS),'Expected 14,100 saved OOF prediction rows')
    require(not df.duplicated(['repeat','model','row_index']).any(), 'Duplicate OOF rows')
    all_ref=df[(df['model']==MODELS[0]) & (df['repeat']==1)].sort_values('row_index')
    require(np.array_equal(all_ref['row_index'].to_numpy(dtype=int),np.arange(N)),
            'Original observation indexing not 0..704')
    require(set(all_ref['y_true'].unique()) <= {0,1} and all_ref['y_true'].nunique()==2,
            'Invalid IDC/ILC outcome labels')
    frozen=pd.read_csv(boot/'frozen_support.csv',keep_default_na=False)
    require({'audited_attribute','group','primary_eligible'}.issubset(frozen.columns),
            'Frozen support columns missing')
    eligible={}
    for attr,g in frozen.groupby('audited_attribute',sort=False):
        approved=g.loc[g['primary_eligible'].astype(str).str.lower().eq('true'),'group'].astype(str).tolist()
        if len(approved)==2:
            eligible[attr]=approved
    require(len(eligible)==6,'Frozen support must have exactly six two-group ASS comparisons')
    for attr in eligible:
        require(attr in df.columns and not all_ref[attr].isna().any(),f'Missing audit labels {attr}')
    # Confirm all four models and repetitions refer to the same 705 labelled rows.
    checkcols=['y_true',*eligible.keys()]
    for col in checkcols:
        require((df.groupby('row_index')[col].nunique(dropna=False)==1).all(),
                f'OOF attribute/outcome not aligned by source row: {col}')
    names=json.loads((run/'predictor_names.json').read_text(encoding='utf-8'))
    require(len(names)==D and len(set(names))==D,'Feature list/order invalid')
    ref=all_ref.set_index('row_index')
    return ref,eligible,sha256(csv)


def build_masks(group_is_a, y, scenario, n_perm, seed):
    """Same group-A counts overall; inside y for stratified scenario.

    Use one B×n membership matrix for every model and repetition to retain
    source-row pairing. The observed assignment is not counted as a permutation.
    """
    rng=np.random.default_rng(seed)
    n=len(group_is_a)
    output=np.zeros((n_perm,n),dtype=np.float32)
    strata=[np.arange(n)] if scenario=='UNCONDITIONAL' else [np.flatnonzero(y==0),np.flatnonzero(y==1)]
    for ix in strata:
        na=int(group_is_a[ix].sum())
        require(len(ix)>0 and na>=0 and na<=len(ix), 'Invalid permutation stratum')
        if na==0:continue
        if na==len(ix):
            output[:,ix]=1
            continue
        for j in range(n_perm):
            # idx is in the subgroup-eligible, sorted original-row coordinate system.
            chosen=rng.choice(ix,size=na,replace=False)
            output[j,chosen]=1
    require(np.all(output.sum(axis=1)==int(group_is_a.sum())), 'Changed subgroup sizes')
    if scenario=='OUTCOME_STRATIFIED':
        for cls in (0,1):
            require(np.all(output[:,y==cls].sum(axis=1)==int(group_is_a[y==cls].sum())),
                    'Outcome-stratified subgroup counts changed')
    return output


def permuted_distance_batch(phi, eligible_ids, group_a_mask, permutation_masks, batch_size):
    """Compute original JS divergence for B permutations, no feature aggregation."""
    x=np.asarray(phi[eligible_ids],dtype=np.float32)
    total=x.sum(axis=0,dtype=np.float64)
    point_a=x[group_a_mask].sum(axis=0,dtype=np.float64)
    point_b=x[~group_a_mask].sum(axis=0,dtype=np.float64)
    point=float(original_js_distance_from_sums(point_a,point_b)[0])
    out=np.empty(len(permutation_masks),dtype=np.float64)
    for start in range(0,len(out),batch_size):
        stop=min(start+batch_size,len(out))
        # BLAS float32 multiplication, float64 JS divergence. Make the complement
        # from the exact total; float32 nonnegative cancellation residues clipped.
        v=permutation_masks[start:stop]@x
        out[start:stop]=original_js_distance_from_sums(v,total[None,:]-v)
    require(np.isfinite(out).all(),'Invalid permuted JS distances')
    return point,out


def process(args):
    started=time.monotonic()
    run=args.run_dir.resolve(strict=True)
    expl=args.explanations_dir.resolve(strict=True)
    boot=args.bootstrap_dir.resolve(strict=True)
    out=args.out_dir.resolve()
    require(99<=args.permutations<=9999,'Use 99 to 9999 permutations')
    require(args.batch_size>=10 and args.batch_size<=1000,'Invalid batch size')
    require(out not in (run,expl,boot) and
            all((out not in p.parents and p not in out.parents) for p in (run,expl,boot)),
            'Output directory must be separate from source results')
    require('NON_PAPER' in run.name,'Use the unchanged original frozen 5×5 source run')
    meta=json.loads((expl/'results_manifest.json').read_text(encoding='utf-8'))
    require(meta['run_name']==run.name and meta['repetitions_analyzed']==5 and
            meta['n_original_features']==D,'Explanation/run identity mismatch')
    ref,eligible,oof_hash=load_real_labels(run,boot)
    old=pd.read_csv(boot/'bootstrap_metric_intervals.csv')
    ass_old=old[(old['metric']=='ASS')&(old['layer']=='EXL_COMPONENT')]
    require(len(ass_old)==24 and (ass_old['n_valid']==2000).all(),
            'Need completed original 2,000-resample ASS results for all 24 metrics')
    jack=None
    if args.jackknife_csv and args.jackknife_csv.exists():
        jack=pd.read_csv(args.jackknife_csv)
        require(len(jack)==24,'Unexpected old jackknife diagnostic size')
    # Preserve every tested metric and subgroup in the original frozen study.
    index={}
    masks={}
    for ai,(attr,groups) in enumerate(eligible.items()):
        labels=ref[attr].astype(str).to_numpy()
        ids=np.flatnonzero(np.isin(labels,groups))
        ga=(labels[ids]==groups[0])
        outcome=ref.loc[ids,'y_true'].to_numpy(dtype=int)
        require(np.all(np.isin(labels[ids],groups)) and ga.sum()>=35 and
                (~ga).sum()>=35, f'Insufficient eligible subgroup membership {attr}')
        index[attr]=(ids,ga,outcome,groups)
        for mi,mode in enumerate(NULLS):
            masks[(attr,mode)]=build_masks(ga,outcome,mode,args.permutations,
                                          np.random.SeedSequence([args.seed,ai,mi]))
    distances={}
    perm={}
    for model in MODELS:
        for attr in eligible:
            distances[(model,attr)]=0.0
            for mode in NULLS:
                perm[(model,attr,mode)]=np.zeros(args.permutations,dtype=np.float64)
        for rep in REPS:
            phi=read_phi(expl,rep,model)
            for attr in eligible:
                ids,ga,_,_=index[attr]
                # Same original absolute phi and groups as source ASS calculation.
                for mi,mode in enumerate(NULLS):
                    obs,reference=permuted_distance_batch(phi,ids,ga,masks[(attr,mode)],args.batch_size)
                    perm[(model,attr,mode)]+=reference/5
                    if mi==0: distances[(model,attr)]+=obs/5
            print(f'ORIGINAL JS ASS PERMUTATION {model} repetition {rep}/5 complete',flush=True)
    rows=[]
    for model in MODELS:
        for attr in eligible:
            obs_dist=distances[(model,attr)]
            obs_score=1-obs_dist
            expect=ass_old[(ass_old['model']==model)&(ass_old['audited_attribute']==attr)]
            require(len(expect)==1 and np.isclose(obs_score,float(expect.iloc[0]['point_estimate']),atol=1.5e-5,rtol=0),
                    f'Original ASS mismatch {model}/{attr}: {obs_score} != {expect.iloc[0].point_estimate}')
            row={'model':model,'audited_attribute':attr,
                 'group_A':index[attr][3][0],'n_group_A':int(index[attr][1].sum()),
                 'group_B':index[attr][3][1],'n_group_B':int((~index[attr][1]).sum()),
                 'ASS_original_JS':float(obs_score),
                 'bootstrap_sd_2000_conditional':float(expect.iloc[0]['bootstrap_sd']),
                 'original_ass_percentile_intervals':'WITHHELD_FAILED_CALIBRATION',
                 'five_repetitions_are_not_independent_patients':True}
            if jack is not None:
                diag=jack[(jack.model==model)&(jack.audited_attribute==attr)]
                require(len(diag)==1,f'Missing jackknife diagnostic {model}/{attr}')
                j=float(diag.iloc[0]['linearized_sd'])
                s=float(row['bootstrap_sd_2000_conditional'])
                row['jackknife_linearized_sd_diagnostic']=j
                row['bootstrap_sd_to_jackknife_sd_ratio']=s/j if j>0 else np.nan
                row['sd_agreement_is_not_coverage_certification']=True
            for mode in NULLS:
                dnull=perm[(model,attr,mode)]
                p=(1+int(np.count_nonzero(dnull>=obs_dist-1e-12)))/(1+args.permutations)
                row[f'{mode}_p_unadjusted']=float(p)
                row[f'{mode}_null_mean_ASS']=float(1-np.mean(dnull))
                row[f'{mode}_null_025_ASS']=float(1-np.quantile(dnull,.975))
                row[f'{mode}_null_975_ASS']=float(1-np.quantile(dnull,.025))
                row[f'{mode}_observed_minus_null_mean_ASS']=float(obs_score-(1-np.mean(dnull)))
            rows.append(row)
    output=pd.DataFrame(rows)
    long=[]
    for mode in NULLS:
        pcol=f'{mode}_p_unadjusted'
        adjusted=holm(output[pcol].to_numpy(float))
        output[f'{mode}_p_Holm_across_24']=adjusted
        for idx,r in output.iterrows():
            long.append({'model':r.model,'audited_attribute':r.audited_attribute,
                         'null_hypothesis':mode,'observed_ASS_JS':r.ASS_original_JS,
                         'p_unadjusted':float(r[pcol]),
                         'p_Holm_24':float(adjusted[idx]),
                         'null_mean_ASS':float(r[f'{mode}_null_mean_ASS']),
                         'null_95pct_reference_low_ASS':float(r[f'{mode}_null_025_ASS']),
                         'null_95pct_reference_high_ASS':float(r[f'{mode}_null_975_ASS']),
                         'null_interval_is_not_confidence_interval':True,
                         'number_permutations':args.permutations})
    long=pd.DataFrame(long)
    long['p_Holm_48_both_families']=holm(long.p_unadjusted.to_numpy(dtype=float))
    out.mkdir(parents=True,exist_ok=True)
    output.to_csv(out/'ASS_JS_REAL_DATA_24_WITH_BOOTSTRAP_SD_AND_HOLM.csv',index=False)
    long.to_csv(out/'ASS_JS_PERMUTATION_48_TWO_NULLS.csv',index=False)
    pcounts={mode:int((output[f'{mode}_p_Holm_across_24']<.05).sum()) for mode in NULLS}
    manifest={'analysis':'REAL_DATA_JS_ASS_PERMUTATION_5x5','timestamp_utc':datetime.now(timezone.utc).isoformat(),
             'n_source_observation_indices':N,'patient_ids_independently_verified':False,
             'ass_formula':'1 - sqrt(Jensen-Shannon divergence in base 2 of subgroup summed absolute attribution profiles)',
             'original_formula_unchanged':True,'models':list(MODELS),'n_repetitions':5,
             'n_supported_attributes':len(eligible),'n_ass_estimates':len(output),
             'n_permutation_tests':len(long),'seed':args.seed,'permutations':args.permutations,
             'same_permutations_across_models_and_repetitions':True,
             'source_run':run.name,'source_oof_sha256':oof_hash,
             'source_bootstrap_csv_sha256':sha256(boot/'bootstrap_metric_intervals.csv'),
             'nulls':{
               'UNCONDITIONAL':'Exchangeability of group labels among original two eligible categories; no outcome constraints',
               'OUTCOME_STRATIFIED':'Exchangeability of group labels conditional on original y (IDC/ILC); group×outcome counts fixed'},
             'n_significant_Holm_adjusted_p_below_0.05':pcounts,
             'bootstrap_sd_status':'Existing 2,000-resample conditional variability diagnostic only; coverage not calibrated',
             'original_JS_ASS_percentile_intervals':'WITHHELD_FAILED_CALIBRATION',
             'permutation_p_interpretation':'Conditional on saved fitted OOF explanations and label-exchangeability assumptions; neither unconditional generalization nor patient-level full-learning inference established',
             'known_nonpaper_status':'Source frozen v2 protocol explicitly blocks definitive runs',
             'no_models_trained':True,'no_simulations_performed':True}
    (out/'ASS_JS_REAL_DATA_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    significant=output[(output.UNCONDITIONAL_p_Holm_across_24<.05)|(output.OUTCOME_STRATIFIED_p_Holm_across_24<.05)]
    with (out/'ASS_JS_REAL_DATA_RESULTS_FOR_MANUSCRIPT.md').open('w',encoding='utf-8') as f:
        f.write('# Original Jensen–Shannon ASS: real-data conditional inference\n\n')
        f.write('**Original ASS metric unchanged.** Existing 2,000-draw bootstrap SDs and patient/observation-index paired group-label permutations were analysed on five OOF repetitions of TCGA-BRCA, with all 1,930 attribution coordinates. No training was performed.\n\n')
        f.write('The source dataset lacks independently verified patient identifiers. All five repetitions share the same 705 observation indices and are *not* 3,525 independent patients.\n\n')
        f.write(f'Tested {len(output)} eligible model–attribute pairs, two different nulls, {args.permutations} permutations per null; Holm-adjusted per 24-test family.\n\n')
        f.write(f'Holm p<0.05 counts: unconditional {pcounts["UNCONDITIONAL"]}/24; outcome-stratified {pcounts["OUTCOME_STRATIFIED"]}/24.\n\n')
        f.write('A small permutation p-value indicates observed subgroup-profile discrepancy greater than expected **under the stated label-exchangeability null**, conditional on the saved fitted explanations. It is not a confidence interval for the true ASS. Null-reference quantiles in the CSV must NOT be presented as confidence intervals.\n\n')
        f.write('## Conditional results with Holm-adjusted p < 0.05 in at least one family\n\n')
        if len(significant):
            f.write('| Model | Attribute | Original ASS | Bootstrap SD | p Holm unconditional | p Holm by outcome |\n|---|---|---:|---:|---:|---:|\n')
            for _,r in significant.iterrows():
                f.write(f'| {r.model} | {r.audited_attribute} | {r.ASS_original_JS:.4f} | {r.bootstrap_sd_2000_conditional:.4f} | {r.UNCONDITIONAL_p_Holm_across_24:.4g} | {r.OUTCOME_STRATIFIED_p_Holm_across_24:.4g} |\n')
        else:
            f.write('None under the applied conditional tests. This is not evidence of subgroup equivalence.\n')
        f.write('\n## Non-negotiable reporting qualifications\n\n')
        f.write('- Bootstrap SDs quantify conditional resampling variability, but full-learning and population CI coverage are not established. Previous original-JS percentile intervals failed coverage calibration and are withheld.\n')
        f.write('- Two nulls are scientifically different: outcome-stratified tests retain real subgroup differences in class composition. Neither is automatically valid under clinical group confounding or heteroskedasticity.\n')
        f.write('- Source v2 experiment still carries NON_PAPER authorization gate. Holm adjustment addresses the declared 24-test comparison family, not post-hoc selection across every metric examined.\n')
        f.write('- No false-positive-rate/power validation was performed here, by request to run directly on real data. Such validation requires known-null/control data and must not be claimed.\n')
    print(f'REAL ORIGINAL JS ASS COMPLETE: {len(output)} scores, {len(long)} permutation tests; B={args.permutations}')
    print(f'HOLM<0.05 unconditional {pcounts["UNCONDITIONAL"]}/24; outcome-stratified {pcounts["OUTCOME_STRATIFIED"]}/24')
    print('EXISTING 2000-DRAW BOOTSTRAP SD REUSED; INVALID ORIGINAL ASS PERCENTILE CIs WITHHELD')
    print('SOURCE RUN RETAINS NON_PAPER STATUS; NO REFITTING OR SYNTHETIC TESTS')
    print('OUTPUT:',out)
    print('ELAPSED SECONDS:',round(time.monotonic()-started,1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--explanations-dir',required=True,type=Path)
    p.add_argument('--bootstrap-dir',required=True,type=Path)
    p.add_argument('--out-dir',required=True,type=Path)
    p.add_argument('--jackknife-csv',default=None,type=Path)
    p.add_argument('--permutations',default=1999,type=int)
    p.add_argument('--seed',default=20261028,type=int)
    p.add_argument('--batch-size',default=120,type=int)
    process(p.parse_args())
