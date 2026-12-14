#!/usr/bin/env python3
"""Real TCGA-BRCA intervention infidelity (Yeh et al. 2019) for saved 5x5 OOF models.

Reads ORIGINAL real 705-row data, original 1,930-feature occlusion explanation vectors,
100 frozen fitted fold models; fits NO models and generates NO synthetic datasets.

Yeh et al. INFD = E[(I^T Phi - (f(x)-f(x-I)))^2]. For grouped feature
median-replacement masks M_j in {0,1}, I_j=M_j (x_j-r_j). Represent stored
single-feature occlusion contributions a_j as Phi_j=a_j/(x_j-r_j) when the
denominator is nonzero, Phi_j=0 otherwise. Hence I^T Phi = sum_j M_j a_j,
computed WITHOUT taking potentially unstable divisions. The independent
outcome f(x-I) is measured by re-querying the original saved heldout pipeline
on 32- and 128-feature simultaneous masks, NOT by summing single occlusions.

This is a reference- and perturbation-specific infidelity metric, not clinical
truth or explanation fidelity under all perturbations. A low raw MSE in groups
with little actual model response must not be interpreted as strong fidelity.

The same deterministic, model-agnostic masks for each (repeat,row_index) are
reused across models. Outputs include exact masks and actual model response,
so a subsequent SHAP comparison can use identical interventions.

No retraining, SHAP calculation, or simulation. There are normal safety checks
of existing saved outputs to avoid accidentally mixing incompatible runs.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd

MODELS = ('logistic_regression', 'random_forest', 'xgboost', 'mlp')
REPEATS = (1, 2, 3, 4, 5)
FOLDS = (1, 2, 3, 4, 5)
D = 1930
N = 705
K_VALUES = (32, 128)
DEFAULT_DRAW_PER_K = 8
SEED = 20261028


def check(cond, message):
    if not cond:
        raise RuntimeError(message)


def stable_seed(*items):
    v = '|'.join(str(t) for t in items).encode('utf-8')
    return int.from_bytes(hashlib.sha256(v).digest()[:8], byteorder='big')


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for buf in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + '.writing')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_npz(path, **kwargs):
    tmp = path.with_suffix('.writing.npz')
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)


def import_runner(repo):
    f = repo / 'studies' / 'tcga_brca_xai_revision' / 'scripts' / 'run_unified_v2.py'
    check(f.is_file(), f'Cannot locate frozen v2 cohort loader: {f}')
    spec = importlib.util.spec_from_file_location('xfair_real_model_loader_v2', f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sources(args):
    repo = args.repo_root.resolve()
    runner = import_runner(repo)
    cfg_file = repo / 'studies' / 'tcga_brca_xai_revision' / 'configs' / 'model_protocol_v2.0.0.json'
    cfg = runner.load_frozen_protocol(cfg_file)
    X, y, labels, cohort_meta, _ = runner.load_cohort(cfg, repo, args.input)
    check(X.shape == (N, D), 'Expected original 705 x 1930 real predictors.')
    check((np.asarray(y)==1).sum() == 131, 'Real cohort ILC count is not frozen.')
    check(X.columns.is_unique, 'Duplicated feature names.')
    oof_file = args.run_dir / 'oof_predictions_COMPLETE_NON_PAPER.csv'
    check(oof_file.is_file(), f'Original OOF file missing: {oof_file}')
    oof = pd.read_csv(oof_file)
    check(len(oof)==N*5*4 and not oof.duplicated(['model','repeat','row_index']).any(),
          'Saved original OOF file is not the complete four-model five-repeat study.')
    check(np.array_equal(oof.loc[(oof.model==MODELS[0]) & (oof.repeat==1)].sort_values('row_index').y_true.to_numpy(dtype=int),y),
          'OOF and real cohort target alignment failed.')
    sup_file = args.bootstrap_dir / 'frozen_support.csv'
    check(sup_file.is_file(),f'Missing original subgroup support: {sup_file}')
    sup = pd.read_csv(sup_file,keep_default_na=False)
    eligible={}
    for attr, data in sup.groupby('audited_attribute',sort=False):
        g=data[data.primary_eligible.astype(str).str.lower()=='true'].group.astype(str).tolist()
        if len(g)==2: eligible[attr]=g
    check(len(eligible)==6 and len(labels.columns)==9,
          f'Unexpected original eligibility: {eligible}')
    for attr, gs in eligible.items():
        for group in gs:
            expected=int(sup.loc[(sup.audited_attribute==attr)&(sup.group==group),'n'].iloc[0])
            actual=int((labels[attr].astype(str).to_numpy()==group).sum())
            check(actual==expected,f'Cohort subgroup mismatch: {attr} {group} {actual}/{expected}')
    return X,y,labels,oof,eligible,cohort_meta,cfg_file


def real_fold(args, X, y, oof, rep, fold, model):
    fold_path=args.run_dir / f'repeat_{rep:02d}' / f'outer_fold_{fold:02d}' / model / 'refit_complete'
    model_file=fold_path / 'fitted_pipeline.joblib'
    med_file=fold_path / 'outer_training_medians.npy'
    pred_file=fold_path / 'heldout_predictions.csv'
    manifest_file=fold_path / 'bundle_manifest.json'
    explained=args.explanations_dir / 'per_outer_model' / f'r{rep}_f{fold}_{model}_occlusion.npz'
    for f in (model_file,med_file,pred_file,manifest_file,explained):
        check(f.is_file(), f'Missing frozen saved experiment artifact: {f}')
    manifest=json.loads(manifest_file.read_text(encoding='utf-8'))
    for fn in ('fitted_pipeline.joblib', 'outer_training_medians.npy', 'heldout_predictions.csv'):
        wanted=manifest.get('files_sha256',{}).get(fn)
        check(wanted and file_sha256(fold_path/fn)==wanted,f'Frozen refit artifact hash mismatch: {fn} at {fold_path}')
    pdf=pd.read_csv(pred_file)
    check(len(pdf)>0 and (pdf.model==model).all() and (pdf.repeat==rep).all() and (pdf.outer_fold==fold).all(),
          f'Wrong prediction bundle: {fold_path}')
    ids=pdf.row_index.to_numpy(dtype=int)
    check(np.array_equal(y[ids],pdf.y_true.to_numpy(dtype=int)), f'Wrong target in {fold_path}')
    check(len(set(ids))==len(ids) and (ids>=0).all() and (ids<N).all(), f'Invalid fold row indices {fold_path}')
    with np.load(explained,allow_pickle=False) as x:
        eids=x['row_index'].astype(int)
        phi=x['signed_phi'].astype(np.float32)
    check(phi.shape==(len(eids),D) and np.isfinite(phi).all(), f'Bad original attribution cache {explained}')
    check(set(eids.tolist())==set(ids.tolist()),f'Explanation and model fold sets differ {explained}')
    idx={int(t):i for i,t in enumerate(eids)}
    phi=np.stack([phi[idx[int(t)]] for t in ids]).astype(np.float32,copy=False)
    med=np.load(med_file,allow_pickle=False)
    check(med.shape==(D,) and np.isfinite(med).all(),f'Invalid stored training median {med_file}')
    # Only locally generated, manifest-verified pipelines from the user's trusted run.
    fitted=joblib.load(model_file)
    px=fitted.predict_proba(X.iloc[ids])[:,list(fitted.classes_).index(1)]
    check(np.allclose(px,pdf.probability_ILC.to_numpy(float),rtol=0,atol=2e-6),
          f'Saved model predictions do not match frozen OOF predictions {fold_path}')
    return ids,phi,med,fitted,np.asarray(px,dtype=float),file_sha256(model_file),file_sha256(explained)


def generate_masks(rep, rowids, per_k, max_features):
    """Model-independent deterministic per-patient mask sequence; SAME for all model families."""
    draw_total = per_k * len(K_VALUES)
    arr = np.full((len(rowids),draw_total,max(K_VALUES)), -1,dtype=np.int16)
    nk = np.empty(draw_total,dtype=np.int16)
    for q, k in enumerate(K_VALUES): nk[q*per_k:(q+1)*per_k] = k
    for ii,rid in enumerate(rowids):
        rng=np.random.default_rng(stable_seed('XFAIR_YEH_REAL',SEED,rep,int(rid)))
        for q,k in enumerate(nk):
            arr[ii,q,:k]=rng.choice(max_features,int(k),replace=False).astype(np.int16)
    return arr,nk


def run_fold(args, X, y, oof, rep, fold, model, out):
    out_csv=out/'per_fold'/f'r{rep:02d}_f{fold:02d}_{model}.csv'
    out_npz=out/'interventions'/f'r{rep:02d}_f{fold:02d}_{model}.npz'
    if out_csv.exists() and out_npz.exists() and not args.force:
        cache = pd.read_csv(out_csv)
        with np.load(out_npz,allow_pickle=False) as saved:
            cache_ids=saved['row_index']
            cache_masks=saved['mask_counts']
        check(len(cache)>0 and len(cache)==len(cache_ids) and
              np.array_equal(cache.row_index.to_numpy(dtype=int),cache_ids) and
              (cache.draws_per_k==args.draws_per_k).all() and
              len(cache_masks)==2*args.draws_per_k and
              np.array_equal(cache_masks, np.repeat(np.array(K_VALUES),args.draws_per_k)),
              f'Completed fold cache does not match settings: {out_csv}; use --force if intentionally replacing.')
        print(f'REUSE completed real fidelity r{rep} f{fold} {model}',flush=True)
        return
    ids,phi,median,fitted,original_p,model_sha,explanation_sha=real_fold(args,X,y,oof,rep,fold,model)
    masks,nk=generate_masks(rep,ids,args.draws_per_k,D)
    n,nd,_=masks.shape
    xt=X.iloc[ids].to_numpy(dtype=np.float64,copy=True)
    predicted = np.zeros((n,nd),dtype=np.float64)
    actual = np.zeros((n,nd),dtype=np.float64)
    max_batch=int(args.batch_size)
    # Chunk in patients; construct all intervention rows in one chunk and predict in batches.
    for i0 in range(0,n,args.patient_chunk):
        i1=min(n,i0+args.patient_chunk)
        block=xt[i0:i1]
        altered=np.repeat(block,nd,axis=0)
        for j in range(i1-i0):
            for q,k in enumerate(nk):
                coords=masks[i0+j,q,:k].astype(int)
                altered[j*nd+q,coords]=median[coords]
                # For these reference interventions, the Yeh inner product I^T Phi
                # equals the sum of stored single-feature median-occlusion contributions.
                predicted[i0+j,q]=float(np.sum(phi[i0+j,coords],dtype=np.float64))
        model_p=[]
        for j0 in range(0,len(altered),max_batch):
            xframe=pd.DataFrame(altered[j0:j0+max_batch],columns=X.columns)
            pp=fitted.predict_proba(xframe)[:,list(fitted.classes_).index(1)]
            model_p.append(pp)
        changes=(original_p[i0:i1,None] - np.concatenate(model_p).reshape(i1-i0,nd))
        actual[i0:i1]=changes
    residual=predicted-actual
    rows=[]
    for ii,row_index in enumerate(ids):
        row={'model':model,'repeat':rep,'outer_fold':fold,'row_index':int(row_index),
             'y_true':int(y[row_index]),'reference':'outer_training_median',
             'draws_per_k':args.draws_per_k,'model_sha256':model_sha,
             'explanation_sha256':explanation_sha}
        for k in K_VALUES:
            selector=nk==k
            e=residual[ii,selector];t=actual[ii,selector];h=predicted[ii,selector]
            row[f'infd_sq_k{k}']=float(np.mean(e**2))
            row[f'model_response_sq_k{k}']=float(np.mean(t**2))
            row[f'model_response_abs_k{k}']=float(np.mean(np.abs(t)))
            row[f'attribution_response_sq_k{k}']=float(np.mean(h**2))
            row[f'infd_abs_k{k}']=float(np.mean(np.abs(e)))
        rows.append(row)
    out_csv.parent.mkdir(parents=True,exist_ok=True)
    out_npz.parent.mkdir(parents=True,exist_ok=True)
    # Mask arrays and model outcomes enable SHAP/other-method comparison on IDENTICAL held-out interventions.
    save_npz(out_npz,row_index=ids.astype(np.int32),mask_feature_indices=masks,
             mask_counts=nk,model_prediction=original_p.astype(np.float32),
             model_response=actual.astype(np.float32),
             occlusion_predicted_response=predicted.astype(np.float32))
    atomic_csv(pd.DataFrame(rows),out_csv)
    print(f'REAL FIDELITY COMPLETE r{rep}/5 f{fold}/5 {model}, patients={n} masks={nd}',flush=True)


def aggregate(args, labels, eligible, out):
    files=sorted((out/'per_fold').glob('r*_f*_*csv'))
    check(len(files)==100,f'Expected 100 completed heldout fold-model summaries, found {len(files)}')
    allrows=pd.concat((pd.read_csv(f) for f in files),ignore_index=True)
    check(len(allrows)==N*5*4 and not allrows.duplicated(['row_index','repeat','model']).any(),
          'Missing/duplicated model-patient-repetition fidelity outputs.')
    atomic_csv(allrows,out/'fidelity_all_14100_oof_model_repeat_patients.csv')
    rows=[]
    for model in MODELS:
        df=allrows[allrows.model==model].copy()
        df=df.groupby('row_index',sort=True).mean(numeric_only=True).reset_index()
        check(np.array_equal(df.row_index.to_numpy(int),np.arange(N)),f'Failed patient alignment for {model}')
        for attr, groups in [('ALL_PATIENTS',['ALL'])]+list(eligible.items()):
            for group in groups:
                sel=np.ones(N,dtype=bool) if group=='ALL' else labels[attr].astype(str).to_numpy()==group
                outcome_options=['all'] if group=='ALL' else ['all','IDC','ILC']
                for outcome in outcome_options:
                    subsel=sel.copy()
                    # y_true from the patient-mean row is integer 0 or 1.
                    if outcome=='IDC': subsel=sel & (df.y_true.to_numpy()==0)
                    if outcome=='ILC': subsel=sel & (df.y_true.to_numpy()==1)
                    ix=np.flatnonzero(subsel)
                    if len(ix)==0: continue
                    for k in K_VALUES:
                        mse=df.loc[ix,f'infd_sq_k{k}'].to_numpy(float)
                        model_energy=df.loc[ix,f'model_response_sq_k{k}'].to_numpy(float)
                        model_change=df.loc[ix,f'model_response_abs_k{k}'].to_numpy(float)
                        ms=float(mse.mean()); en=float(model_energy.mean())
                        ratio=float(ms/en) if en>1e-12 else np.nan
                        row={'model':model,'audited_attribute':attr,'group':group,
                             'outcome':outcome,'n_unique_observations':len(ix),
                             'n_repetitions_per_patient':5,'num_masked_features':k,
                             'draws_per_patient_per_repetition':args.draws_per_k,
                             'mean_squared_infidelity':ms,'root_mean_squared_infidelity':float(np.sqrt(ms)),
                             'mean_squared_actual_prediction_change':en,
                             'mean_abs_actual_prediction_change':float(model_change.mean()),
                             'infidelity_to_zero_attribution_error_ratio':ratio,
                             'above_zero_attribution_baseline':bool(ratio<1.) if np.isfinite(ratio) else False,
                             'conditional_bootstrap_sd_mse':np.nan,
                             'conditional_bootstrap_p025_mse':np.nan,
                             'conditional_bootstrap_p975_mse':np.nan}
                        if len(ix)>=10 and args.bootstrap_draws>0:
                            # Patient-level bootstrap of saved per-patient (5-repeat averaged) losses;
                            # no data synthesis, model refits, or repeated original model queries.
                            rng=np.random.default_rng(stable_seed(SEED,'boot',model,attr,group,outcome,k))
                            bootstrap=np.empty(args.bootstrap_draws,dtype=float)
                            for b in range(args.bootstrap_draws):
                                bootstrap[b]=mse[rng.integers(0,len(ix),len(ix))].mean()
                            row['conditional_bootstrap_sd_mse']=float(bootstrap.std(ddof=1))
                            row['conditional_bootstrap_p025_mse']=float(np.quantile(bootstrap,.025))
                            row['conditional_bootstrap_p975_mse']=float(np.quantile(bootstrap,.975))
                        rows.append(row)
    full=pd.DataFrame(rows)
    atomic_csv(full,out/'YEH_REAL_FIDELITY_BY_MODEL_GROUP_AND_OUTCOME.csv')
    original=pd.read_csv(args.ass_csv)
    join=[]
    for _,r in original.iterrows():
        m=str(r['model']); attr=str(r['audited_attribute']);g1=str(r['group_A']);g2=str(r['group_B'])
        for k in K_VALUES:
            d=full[(full.model==m)&(full.audited_attribute==attr)&(full.outcome=='all')&
                   (full.num_masked_features==k)]
            a=d[d.group==g1];b=d[d.group==g2]
            check(len(a)==len(b)==1,f'Missing real group fidelity {m}/{attr}/{k}')
            aa=a.iloc[0];bb=b.iloc[0]
            join.append({'model':m,'audited_attribute':attr,'group_A':g1,'n_A':int(aa.n_unique_observations),
                         'group_B':g2,'n_B':int(bb.n_unique_observations),
                         'original_ass_js':float(r['ASS_original_JS']),
                         'original_ass_bootstrap_sd':float(r['bootstrap_sd_2000_conditional']),
                         'ass_outcome_stratified_holm_p':float(r['OUTCOME_STRATIFIED_p_Holm_across_24']),
                         'masked_features':k,
                         'infidelity_mse_A':float(aa.mean_squared_infidelity),
                         'infidelity_mse_B':float(bb.mean_squared_infidelity),
                         'infidelity_ratio_A':float(aa.infidelity_to_zero_attribution_error_ratio),
                         'infidelity_ratio_B':float(bb.infidelity_to_zero_attribution_error_ratio),
                         'response_rms_A':float(np.sqrt(aa.mean_squared_actual_prediction_change)),
                         'response_rms_B':float(np.sqrt(bb.mean_squared_actual_prediction_change)),
                         'infidelity_mse_B_minus_A':float(bb.mean_squared_infidelity-aa.mean_squared_infidelity)})
    table=pd.DataFrame(join)
    check(len(table)==48,'Expected 24 original supported group contrasts x 2 mask sizes.')
    atomic_csv(table,out/'ASS_VS_YEH_INF_REAL_24_CONTRASTS_BY_MASK_SIZE.csv')
    report=[
        '# XFAIR-MED real-cohort explanation fidelity: original ASS vs Yeh infidelity',
        '',
        'Computed directly from saved 705-patient TCGA-BRCA data and 100 fitted outer-fold models; no refitting.',
        'Explanation method: existing signed 1,930-coordinate median occlusion. SHAP NOT yet evaluated.',
        'True model response: prediction difference after simultaneous replacement of 32 or 128 randomly selected features with outer-fold training medians.',
        'Yeh infidelity: mean square error between summed original occlusion contributions and the actual group-intervention model response.',
        'Identical masks at (repeat,patient,mask index) across all four models; 5 repeats per patient are averaged BEFORE bootstrap.',
        'Lower raw infidelity is better ONLY relative to response magnitude and the same intervention distribution.',
        'Error ratio = squared infidelity divided by squared response of the model (zero-attribution comparator: 1). A ratio below 1 means a better squared-response approximation than predicting zero change.',
        'Important: median subset removal is a model intervention not a clinically realistic joint molecular manipulation. The output does NOT prove true biology or fair treatment.',
        'Important: this is CONDITIONAL resampling of saved fitted models. The available CSV source is NON_PAPER and cohort provenance must be cleared before submission.',
        '',
        '## Group comparisons potentially relevant to divergence versus infidelity',
        '',
    ]
    focus=table[(table.audited_attribute.isin(['audit_CDH1_mut_status','audit_ECadherin_low_status'])) & (table.masked_features==128)]
    for _,r in focus.iterrows():
        report.append(f"- {r['model']}: {r['audited_attribute']} ASS={r['original_ass_js']:.4f}; infidelity ratios {r['group_A']}={r['infidelity_ratio_A']:.4g}, {r['group_B']}={r['infidelity_ratio_B']:.4g}; response RMS {r['group_A']}={r['response_rms_A']:.4g}, {r['group_B']}={r['response_rms_B']:.4g}.")
    report+=['','Interpreting divergence with low infidelity as *possibly faithful subgroup-specific reliance* requires additional biological/expert evidence; it is not established by these statistics alone.','']
    (out/'REAL_DATA_FIDELITY_INTERPRETATION.md').write_text('\n'.join(report),encoding='utf-8')
    return full,table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path('.'))
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--explanations-dir',type=Path,required=True)
    p.add_argument('--bootstrap-dir',type=Path,required=True)
    p.add_argument('--ass-csv',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--input',type=Path,default=None)
    p.add_argument('--draws-per-k',type=int,default=DEFAULT_DRAW_PER_K)
    p.add_argument('--patient-chunk',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--bootstrap-draws',type=int,default=2000)
    p.add_argument('--force',action='store_true')
    args=p.parse_args()
    check(args.draws_per_k>=2 and args.batch_size>0 and args.patient_chunk>0,'Invalid sampling sizes.')
    for key in ('run_dir','explanations_dir','bootstrap_dir','ass_csv'):
        setattr(args,key,getattr(args,key).resolve())
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    X,y,labels,oof,eligible,meta,protocol_file=load_sources(args)
    print(f'REAL DATA: {N} TCGA-BRCA observations / {D} predictors / 4 models / 5 repeats',flush=True)
    start=time.time()
    for rep in REPEATS:
        for fold in FOLDS:
            for model in MODELS:
                run_fold(args,X,y,oof,rep,fold,model,out)
    full,contrasts=aggregate(args,labels,eligible,out)
    info={'research_question':'Does low original Jensen-Shannon ASS coincide with high or low Yeh-style intervention infidelity?',
          'cohort_type':'real_TCGA_BRCA_only', 'fitted_models_loaded':100,'model_retraining':False,
          'model_names':list(MODELS),'outer_cv_repeats':5,'outer_cv_folds':5,
          'n_patients':N,'predictor_count':D,'mask_sizes':list(K_VALUES),
          'draws_per_size_per_patient':args.draws_per_k,'bootstrap_draws':args.bootstrap_draws,
          'interventions':'outer_training_median_multi_feature_subsets',
          'mask_sampling':'uniform_without_replacement_patient_repeat_seed_shared_across_models',
          'source_protocol_sha256':file_sha256(protocol_file),
          'ass_csv_sha256':file_sha256(args.ass_csv),
          'cohort_meta':str(meta),'ass_formula_changed':False,
          'shap_explanations_generated':False,
          'probability_scale':'P(ILC)',
          'inference_scope':'Conditional on saved model fits and observed cohort; repeated folds are correlated',
          'interpretation_limitations':['in-distribution clinical interventions not established',
             'group divergence need not imply unfairness',
             'single-feature occlusion directly matches single removals; multi-feature removal probes nonadditivity',
             'absolute squared error depends on magnitude of actual model response'],
          'elapsed_seconds':round(time.time()-start,1)}
    (out/'YEH_REAL_FIDELITY_MANIFEST.json').write_text(json.dumps(info,indent=2,default=str),encoding='utf-8')
    print('REAL YEH INFIDELITY COMPLETE: 100 preserved models; 14100 model-repetition-patient rows; 48 ASS-fidelity contrasts.',flush=True)
    print('SUMMARY:',out/'ASS_VS_YEH_INF_REAL_24_CONTRASTS_BY_MASK_SIZE.csv',flush=True)
    print('GROUPS:',out/'YEH_REAL_FIDELITY_BY_MODEL_GROUP_AND_OUTCOME.csv',flush=True)
    print('REPORT:',out/'REAL_DATA_FIDELITY_INTERPRETATION.md',flush=True)


if __name__=='__main__':
    main()
