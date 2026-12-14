#!/usr/bin/env python3
"""XFAIR-MED v2: resumable full-coordinate out-of-fold ASS/ERS from saved models.

Compute one or all five COMPLETE outer-fold repetitions across four tuned models.
Uses all 705 held-out records per model/repetition, all 1930 original features.
Never fits a model or writes in the immutable training directory.

ASS = 1 - mean pairwise base-2 Jensen-Shannon distance between normalized
      subgroup mean ABSOLUTE signed median-occlusion profiles. Uses frozen
      original-cohort eligible subgroups (n>=35 and >=10/class); unsupported
      attributes are N/A and all-zero profiles are undefined.
ERS = 1 - mean clipped relative L1 change in coordinate-occlusion attributions
      from ONE 1% outer-training-SD Gaussian perturbation of non-mutation omics.
      Mutations mu_* are not perturbed. Same perturbation for all models within
      the same repetition/fold. ERS is a stability diagnostic, NOT fidelity.

Both are method-dependent EXL components; neither alone is full EXL or XCFS.
Results remain tagged NON-PAPER until publication gates are reconciled.
Only load local joblib models that you yourself created (never untrusted files).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits

MODELS = ('logistic_regression','random_forest','xgboost','mlp')
FEATURES = 1930
ROWS = 705


def need(flag, message):
    if not flag:
        raise RuntimeError(message)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def persist_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+'.incomplete')
    with temp.open('wb') as fh:
        np.savez_compressed(fh,**arrays)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(temp,path)


def occlude(predict, raw, reference, block, rows_per_batch):
    """Bound memory usage by evaluating original rows in batches."""
    n,p=raw.shape
    result=np.empty((n,p),np.float32)
    original=np.empty(n,float)
    # Imported from existing research implementation, same measurement as pilot.
    from explanation_pilot_core import occlusion_attributions
    for start in range(0,n,rows_per_batch):
        end=min(n,start+rows_per_batch)
        probs,phi=occlusion_attributions(predict,raw[start:end],reference,feature_block_size=block)
        original[start:end]=probs
        result[start:end]=phi
    return original,result


def ass_for_attribute(phi, labels, required):
    if len(required)<2:
        return None,'LESS_THAN_TWO_ELIGIBLE_GROUPS',[]
    profiles={}
    for group in required:
        sel=np.asarray(labels,dtype=object)==group
        if not sel.any():
            return None,'FROZEN_REQUIRED_GROUP_ABSENT',[]
        profile=np.mean(np.abs(phi[sel].astype(float)),axis=0)
        size=float(profile.sum())
        if not np.isfinite(size) or size<=1e-14:
            return None,'ALL_ZERO_OR_NONFINITE_ATTRIBUTION_PROFILE',[]
        profiles[group]=profile/size
    pair_rows=[]
    keys=list(required)
    for i,one in enumerate(keys):
        for two in keys[i+1:]:
            val=float(jensenshannon(profiles[one],profiles[two],base=2.0))
            need(np.isfinite(val) and 0 <= val <=1.000000001,'Invalid Jensen-Shannon distance')
            pair_rows.append((one,two,min(val,1.0)))
    return 1-float(np.mean([p[2] for p in pair_rows])),'VALID',pair_rows


def list_positive_predictions(oof):
    need(len(oof)==ROWS*len(MODELS)*5,'Expected complete 5x5 OOF prediction table')
    cols={'model','repeat','outer_fold','row_index','y_true','probability_ILC'}
    need(cols.issubset(oof.columns),'Missing complete OOF fields')
    need(not oof.duplicated(['repeat','model','row_index']).any(),'Duplicate OOF row/repeat/model')
    for rep in range(1,6):
        for model in MODELS:
            group=oof[(oof['repeat']==rep)&(oof['model']==model)]
            need(len(group)==ROWS and group.row_index.nunique()==ROWS,
                 'Incomplete OOF rows: '+str((rep,model)))


def run(args):
    root=args.repo_root.resolve(strict=True)
    study=root/'studies'/'tcga_brca_xai_revision'
    source=args.run_dir.resolve(strict=True)
    output=args.out_dir.resolve()
    need(source.parent == (study/'runs').resolve(),'Training run not under expected study/runs')
    need(source.name.startswith('v2_unified_resumable_NON_PAPER_'),'Unexpected training run name')
    need(source != output and source not in output.parents,'Output cannot be inside training run')
    need(1<=args.repeats<=5 and 1<=args.row_batch<=64 and 1<=args.feature_block<=128,
         'Invalid repetition or batch size')
    sys.path.insert(0,str(study/'scripts'))
    import run_unified_v2 as runner
    import run_resumable_nested_v2_repair01 as scheduler
    from subgroup_support_uncertainty_v2 import freeze_baseline_manifest
    cfg=runner.load_frozen_protocol(runner.PROTOCOL_FILE)
    runner.demand_locked_environment()
    X,y,audits,provenance,_=runner.load_cohort(cfg,root,None)
    need(X.shape==(ROWS,FEATURES) and len(y)==ROWS,'Unexpected complete cohort')
    progress=json.loads((source/'progress.json').read_text(encoding='utf-8'))
    need(progress['status']=='COMPLETE_5X5_NON_PAPER' and progress['units_complete']==100,
         'Source 5x5 run is incomplete')
    identity=scheduler.read_sealed(source/'immutable_run_identity.json')
    need(identity['repetitions']==5 and identity['outer_folds_per_repetition']==5 and
         identity['candidate_limit_per_model']==32 and not identity['smoke_overrides'],
         'Source is not the complete full-bank, non-smoke 5x5 experiment')
    need(identity['data_provenance']==provenance and
         identity['protocol_sha256_lf']==runner.canonical_protocol_hash(runner.PROTOCOL_FILE),
         'Cohort or frozen protocol mismatch')
    need(identity['runners_sha256']['scheduler']==scheduler.sha_file(Path(scheduler.__file__)) and
         identity['runners_sha256']['base_runner']==scheduler.sha_file(Path(runner.__file__)),
         'Runner versions do not match trained files')
    names=json.loads((source/'predictor_names.json').read_text(encoding='utf-8'))
    need(names==list(X.columns),'Original predictor ordering mismatch')
    oof=pd.read_csv(source/'oof_predictions_COMPLETE_NON_PAPER.csv')
    list_positive_predictions(oof)
    audit_names=list(audits.columns)
    need(len(audit_names)==9,'Expected nine predeclared audited attributes')
    baseline=freeze_baseline_manifest(np.arange(ROWS),y,audits,audit_names)
    output.mkdir(parents=True,exist_ok=True)
    cache=output/'per_outer_model'
    cache.mkdir(exist_ok=True)
    need(np.isfinite(X.to_numpy(dtype=float)).all(),'Nonfinite input predictor')

    report_meta=output/'explanation_run_identity.json'
    expected_meta={'run_name':source.name,'protocol_sha256_lf':identity['protocol_sha256_lf'],
       'source_data_provenance':provenance,
       'predictor_names_sha256':digest(source/'predictor_names.json'),
       'subgroup_manifest_sha256':baseline['manifest_sha256'],
       'method':'coordinate_median_occlusion_probability_ILC',
       'ERs_perturbation':'gaussian_0.01_outer_training_sd_for_non_mu_columns',
       'perturbation_seed_policy':'SeedSequence(20261027,repeat,fold), shared across models',
       'schema':'xfairmed_full5x5_oof_ass_ers_v1'}
    if report_meta.exists():
        old=json.loads(report_meta.read_text(encoding='utf-8'))
        need(old==expected_meta,'The target report directory belongs to a different run')
    else:
        report_meta.write_text(json.dumps(expected_meta,indent=2),encoding='utf-8')

    measured_reps=list(range(1,args.repeats+1))
    for rep in measured_reps:
        for fold,(train,test) in enumerate(runner.outer_folds(y,cfg,rep),start=1):
            frame=X.iloc[test]
            raw=frame.to_numpy(dtype=float)
            noise_std=None
            if args.ers:
                noise_std=X.iloc[train].std(axis=0,ddof=1).to_numpy(dtype=float)
                noise_std=np.where(np.isfinite(noise_std),noise_std,0)
                modifiable=np.asarray([not n.startswith('mu_') for n in names],bool)
                noise_std[~modifiable]=0.
                rng=np.random.default_rng(np.random.SeedSequence([20261027,rep,fold]))
                pert=raw+rng.normal(size=raw.shape)*(0.01*noise_std[None,:])
                # Each model sees exactly the same changed observations.
            for model in MODELS:
                prefix=f'r{rep}_f{fold}_{model}'
                dest=cache/(prefix+'_occlusion.npz')
                ersdest=cache/(prefix+'_ers.npz')
                bundle=source/f'repeat_{rep:02d}'/f'outer_fold_{fold:02d}'/model/'refit_complete'
                saved,summary=scheduler.check_refit_bundle(bundle,model,rep,fold,test,X,y,cfg)
                need(summary['candidates_evaluated']==len(cfg['models'][model]['candidates']),
                     'Outer fit candidate count mismatched frozen bank')
                proof=scheduler.read_sealed(bundle/'bundle_manifest.json')
                model_path=bundle/'fitted_pipeline.joblib'
                require_digest=proof['files_sha256']['fitted_pipeline.joblib']
                need(digest(model_path)==require_digest,'Saved model was modified')
                expected_prob=saved.set_index('row_index').reindex(test)['probability_ILC'].to_numpy(float)
                if dest.exists():
                    with np.load(dest,allow_pickle=False) as artifact:
                        row=artifact['row_index'].astype(int)
                        phi=artifact['signed_phi'].astype(np.float32)
                        prob=artifact['probability_ILC'].astype(float)
                        mhash=str(artifact['source_model_sha256'].item())
                    need(np.array_equal(row,test) and phi.shape==(len(test),FEATURES)
                         and np.isfinite(phi).all() and np.allclose(prob,expected_prob,atol=1e-9,rtol=1e-9)
                         and mhash==require_digest,'Corrupted/mismatched cached occlusion: '+str(dest))
                    print(f'CACHE PASS {prefix}: {len(test)} rows',flush=True)
                else:
                    train_med=np.load(bundle/'outer_training_medians.npy',allow_pickle=False)
                    keep=np.load(bundle/'original_feature_keep_mask.npy',allow_pickle=False)
                    need(train_med.shape==(FEATURES,) and keep.shape==(FEATURES,),
                         'Original feature coordinate mismatch')
                    need(np.allclose(train_med,X.iloc[train].median(axis=0).to_numpy(float),
                                      atol=1e-11,rtol=1e-11),'Outer TRAIN medians mismatch')
                    fitted=joblib.load(model_path)
                    def predict(arr):
                        return runner.probs_one(fitted,pd.DataFrame(arr,columns=names))
                    started=time.perf_counter()
                    with threadpool_limits(limits=1):
                        prob,phi=occlude(predict,raw,train_med,args.feature_block,args.row_batch)
                    need(np.allclose(prob,expected_prob,atol=1e-9,rtol=1e-9),
                         'Saved OOF probabilities NOT reproduced: '+prefix)
                    need(np.isfinite(phi).all() and np.all(np.abs(phi[:,~keep])<1e-7),
                         'Invalid or misaligned occlusion array')
                    persist_npz(dest,row_index=test,signed_phi=phi,
                                probability_ILC=prob,source_model_sha256=np.array(require_digest))
                    print(f'OCCLUSION PASS {prefix}: {len(test)} held-out rows x {FEATURES} features; '
                          f'{time.perf_counter()-started:.1f}s',flush=True)
                if args.ers:
                    if ersdest.exists():
                        with np.load(ersdest,allow_pickle=False) as archive:
                            erow=archive['row_index'].astype(int)
                            delta=archive['delta_clipped'].astype(float)
                            emhash=str(archive['source_model_sha256'].item())
                        need(np.array_equal(erow,test) and delta.shape==(len(test),) and
                             np.isfinite(delta).all() and np.all((0<=delta)&(delta<=1))
                             and emhash==require_digest,'Cached ERS mismatch: '+str(ersdest))
                        print('ERS CACHE PASS '+prefix,flush=True)
                    else:
                        if 'fitted' not in locals():
                            fitted=joblib.load(model_path)
                        train_med=np.load(bundle/'outer_training_medians.npy',allow_pickle=False)
                        def predict_pert(arr):
                            return runner.probs_one(fitted,pd.DataFrame(arr,columns=names))
                        started=time.perf_counter()
                        with threadpool_limits(limits=1):
                            _,pert_phi=occlude(predict_pert,pert,train_med,args.feature_block,args.row_batch)
                        delta=np.sum(np.abs(pert_phi.astype(float)-phi.astype(float)),axis=1)/(
                              np.sum(np.abs(phi.astype(float)),axis=1)+1e-12)
                        delta=np.clip(delta,0,1)
                        need(np.isfinite(delta).all(),'ERS perturbation produced undefined values')
                        persist_npz(ersdest,row_index=test,delta_clipped=delta,
                                    source_model_sha256=np.array(require_digest))
                        print(f'ERS PASS {prefix}: ERS={1-delta.mean():.5f}; '
                              f'{time.perf_counter()-started:.1f}s',flush=True)
                # Avoid accidentally reusing last fold's model.
                if 'fitted' in locals():
                    del fitted
                del phi
        print(f'COMPLETE REPETITION {rep}: 5 matched outer folds and all four models',flush=True)

    ass_rows=[]; pair_rows=[]; ers_rows=[]; feature_rows=[]
    for rep in measured_reps:
        for model in MODELS:
            full=np.empty((ROWS,FEATURES),np.float32)
            coverage=np.zeros(ROWS,bool)
            delta_all=np.empty(ROWS,float) if args.ers else None
            for fold,(_,test) in enumerate(runner.outer_folds(y,cfg,rep),start=1):
                prefix=f'r{rep}_f{fold}_{model}'
                with np.load(cache/(prefix+'_occlusion.npz'),allow_pickle=False) as a:
                    ids=a['row_index'].astype(int)
                    need(np.array_equal(ids,test),'Full-cohort assembly indices disagree')
                    full[ids,:]=a['signed_phi']
                need(not coverage[ids].any(),'Repeated held-out row during explanation assembly')
                coverage[ids]=True
                if args.ers:
                    with np.load(cache/(prefix+'_ers.npz'),allow_pickle=False) as a:
                        need(np.array_equal(a['row_index'],test),'ERS indices disagree')
                        delta_all[ids]=a['delta_clipped']
            need(coverage.all(),'Incomplete full OOF attribution coverage')
            means=np.abs(full).mean(axis=0)
            for rank,idx in enumerate(np.argsort(-means,kind='stable')[:30],start=1):
                feature_rows.append({'repeat':rep,'model':model,'rank':rank,
                                     'predictor':names[idx],
                                     'mean_abs_probability_occlusion':float(means[idx])})
            for attr in audit_names:
                required=baseline['attributes'][attr]['eligible_groups']
                value,status,pairs=ass_for_attribute(full,audits[attr].to_numpy(),required)
                ass_rows.append({'repeat':rep,'model':model,'audited_attribute':attr,
                                 'ASS':value,'status':status,
                                 'n_required_groups':len(required),
                                 'required_groups':';'.join(required)})
                for one,two,dist in pairs:
                    pair_rows.append({'repeat':rep,'model':model,'audited_attribute':attr,
                                      'group1':one,'group2':two,'JS_distance_base2':dist})
            if args.ers:
                ers_rows.append({'repeat':rep,'model':model,'ERS':1-float(delta_all.mean()),
                                 'mean_clipped_attribution_drift':float(delta_all.mean()),
                                 'n_observations':ROWS,
                                 'perturbation':'1percent_training_std_non_mutation_one_draw'})

    df=pd.DataFrame(ass_rows)
    df.to_csv(output/'ASS_by_repetition_attribute.csv',index=False)
    pd.DataFrame(pair_rows).to_csv(output/'ASS_pairwise_groups.csv',index=False)
    pd.DataFrame(feature_rows).to_csv(output/'Top30_features_by_repetition.csv',index=False)
    if args.ers:
        pd.DataFrame(ers_rows).to_csv(output/'ERS_by_repetition.csv',index=False)
    summary=[]
    for (model,attr),group in df.groupby(['model','audited_attribute'],sort=False):
        ok=len(group)==args.repeats and group.status.eq('VALID').all()
        summary.append({'model':model,'audited_attribute':attr,
                        'ASS_mean_over_repetitions':float(group.ASS.mean()) if ok else np.nan,
                        'status':'VALID_ALL_REPEATS' if ok else 'UNDEFINED_OR_INCOMPLETE',
                        'n_repeats':args.repeats})
    pd.DataFrame(summary).to_csv(output/'ASS_summary.csv',index=False)
    if args.ers:
        er=pd.DataFrame(ers_rows)
        er.groupby('model',as_index=False)['ERS'].mean().rename(
          columns={'ERS':'ERS_mean_over_repetitions'}).to_csv(output/'ERS_summary.csv',index=False)
    readme={**expected_meta,'status':'COMPLETE_SELECTED_REPEATS_NON_PAPER',
            'repetitions_analyzed':args.repeats,'outer_folds_per_repetition':5,
            'n_unique_observations_not_verified_patients':ROWS,
            'n_original_features':FEATURES,'model_families':list(MODELS),
            'ASS_eligible_groups_source':'Frozen original-cohort n>=35 and >=10 per class',
            'ASS_undefined_handling':'N/A if <2 supported groups, absent group, or all-zero profile',
            'ERS_requested':bool(args.ers),'n_saved_outer_model_units':4*5*args.repeats,
            'warnings':['No SHAP comparison in this script','ASS measures similarity, not fidelity',
                        'ERS is one perturbation realization, not clinical perturbation validity',
                        'SAS and CSD are not computed; full EXL and XCFS unavailable',
                        'No patient ID provenance verified; no confidence intervals',
                        'Training run is tagged NON_PAPER under v2 frozen protocol']}
    (output/'results_manifest.json').write_text(json.dumps(readme,indent=2),encoding='utf-8')
    print('\nFULL OOF ASS RESULT (mean across requested repetitions):',flush=True)
    focus=pd.DataFrame(summary).query('status == "VALID_ALL_REPEATS"')
    for model in MODELS:
        values=focus[focus.model==model]
        if len(values):
            print(f'  {model:20s}: {len(values)} eligible attributes, '
                  f'ASS range {values.ASS_mean_over_repetitions.min():.4f}–'
                  f'{values.ASS_mean_over_repetitions.max():.4f}',flush=True)
    if args.ers:
        for row in er.groupby('model',as_index=False)['ERS'].mean().itertuples(index=False):
            print(f'  ERS {row.model}: {row.ERS:.5f}',flush=True)
    print('FULL OOF ASS/ERS ANALYSIS PASS — NON-PAPER; no refitting or training-run writes',flush=True)
    print('OUTPUT:',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path('.'))
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,default=Path('studies/tcga_brca_xai_revision/reports/xai_full5x5_explanations_v1'))
    p.add_argument('--repeats',type=int,default=1,help='1 for the first full-OOF explanation repeat; 5 for all.')
    p.add_argument('--ers',action='store_true',help='Also compute deterministic 1pct train-SD ERS; approximately doubles occlusion work.')
    p.add_argument('--feature-block',type=int,default=32)
    p.add_argument('--row-batch',type=int,default=12)
    run(p.parse_args())

if __name__=='__main__':
    main()
