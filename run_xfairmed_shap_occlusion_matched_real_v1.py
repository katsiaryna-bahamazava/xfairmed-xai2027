#!/usr/bin/env python3
"""Direct real TCGA-BRCA restricted-player Permutation SHAP vs saved full-coordinate occlusion.

Only saved fitted v2 pipelines, saved original 1930-coordinate signed occlusions,
original 705-patient cohort. NEVER fits models, fabricates patient rows or retrains.

The official SHAP PermutationExplainer solves an explicitly LIMITED 32-player
median-reference game with the other 1898 predictors frozen at each patient's
observed values. This is NOT full 1930-feature SHAP. This scope is reported
throughout, including in all output CSVs. Both methods evaluated on exactly
matched held-out patients and median-removal intervention masks.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import warnings

import joblib
import numpy as np
import pandas as pd

MODELS=('logistic_regression','random_forest','xgboost','mlp')
D=1930
N=705
ATTRS=('audit_CDH1_mut_status','audit_ECadherin_low_status')
K_VALUES=(8,16)
SEED=20261028


def require(x,message):
    if not x: raise RuntimeError(message)


def seed(*values):
    raw='|'.join(map(str,values)).encode('utf-8')
    return int.from_bytes(hashlib.sha256(raw).digest()[:4],'big')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save_csv(df,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing.csv');df.to_csv(tmp,index=False)
    os.replace(tmp,path)


def save_npz(path,**kw):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing.npz');np.savez_compressed(tmp,**kw)
    os.replace(tmp,path)


def save_json(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.writing.json');tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n',encoding='utf8')
    os.replace(tmp,path)


def load_cohort(args):
    root=args.repo_root.resolve()
    runner=root/'studies'/'tcga_brca_xai_revision'/'scripts'/'run_unified_v2.py'
    require(runner.is_file(),f'Missing genuine v2 cohort loader: {runner}')
    s=importlib.util.spec_from_file_location('xfair_shap_real_cohort_loader',runner)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    cfg_path=root/'studies'/'tcga_brca_xai_revision'/'configs'/'model_protocol_v2.0.0.json'
    cfg=m.load_frozen_protocol(cfg_path)
    X,y,labels,cohort_meta,_=m.load_cohort(cfg,root,args.input)
    require(X.shape==(N,D) and len(labels)==N and len(y)==N,'Wrong cohort (require original 705x1930).')
    require(all(a in labels for a in ATTRS),'Missing real audited labels.')
    f=args.run_dir/'oof_predictions_COMPLETE_NON_PAPER.csv'
    require(f.exists(),f'Missing saved OOF file {f}')
    oof=pd.read_csv(f)
    require(len(oof)==N*5*len(MODELS) and not oof.duplicated(['model','repeat','row_index']).any(),
            'Not the completed original 5-repeat x 4-model OOF run.')
    require(set(oof.model)==set(MODELS) and set(oof.repeat)==set(range(1,6)),
            'Unexpected model/repetition coverage.')
    require(np.array_equal(oof.loc[(oof.model==MODELS[0])&(oof.repeat==1)].sort_values('row_index').y_true.astype(int),y),
            'Cohort label order does not match original OOF data.')
    return X,np.asarray(y,dtype=int),labels.reset_index(drop=True),oof,cohort_meta,sha(cfg_path)


def load_fold(args,X,oof,rep,fold,model):
    folder=args.run_dir/f'repeat_{rep:02d}'/f'outer_fold_{fold:02d}'/model/'refit_complete'
    pf=folder/'fitted_pipeline.joblib'
    med=folder/'outer_training_medians.npy'
    pdfile=folder/'heldout_predictions.csv'
    manifest=folder/'bundle_manifest.json'
    exp=args.explanations_dir/'per_outer_model'/f'r{rep}_f{fold}_{model}_occlusion.npz'
    for f in (pf,med,pdfile,manifest,exp):require(f.is_file(),f'Missing original artifact: {f}')
    meta=json.loads(manifest.read_text(encoding='utf8'))
    for name in ('fitted_pipeline.joblib','outer_training_medians.npy','heldout_predictions.csv'):
        require(meta.get('files_sha256',{}).get(name)==sha(folder/name),
                f'Original sealed refit artifact changed: {folder/name}')
    pred=pd.read_csv(pdfile)
    ids=pred.row_index.to_numpy(dtype=int)
    require(len(ids)>0 and len(set(ids))==len(ids),'Invalid held-out IDs')
    require(pred.model.eq(model).all() and pred.repeat.eq(rep).all() and pred.outer_fold.eq(fold).all(),
            'Wrong refit output identifiers')
    ref=np.load(med,allow_pickle=False)
    require(ref.shape==(D,) and np.isfinite(ref).all(),'Wrong reference medians')
    with np.load(exp,allow_pickle=False) as saved:
        eids=saved['row_index'].astype(int)
        phi=saved['signed_phi'].astype(float)
    require(phi.shape==(len(eids),D) and set(eids)==set(ids),'Original attributions do not match fold')
    lookup={int(i):k for k,i in enumerate(eids)}
    phi=phi[[lookup[int(i)] for i in ids]]
    require(np.isfinite(phi).all(),'Nonfinite attributions')
    fit=joblib.load(pf)  # user's locally produced, manifest-checked models ONLY
    predp=fit.predict_proba(X.iloc[ids])[:,list(fit.classes_).index(1)]
    require(np.allclose(predp,pred.probability_ILC.to_numpy(float),rtol=0,atol=2e-6),
            f'Fitted model does not reproduce saved probabilities {folder}')
    require(np.array_equal(ids,np.sort(ids)) or len(ids)==len(set(ids)),'Unexpected IDs')
    return {'model':fit,'median':ref,'ids':ids,'phi':phi,'p':predp,'model_sha256':sha(pf),
            'explanation_sha256':sha(exp)}


def select_patients(ids,y,labels,rep,fold,n):
    """Model-independent, outcome-aware TARGETED sample; NOT a random cohort sample."""
    ids=np.asarray(ids,dtype=int)
    rng=np.random.default_rng(seed('select_patients',SEED,rep,fold))
    cd=labels['audit_CDH1_mut_status'].astype(str).to_numpy()
    ec=labels['audit_ECadherin_low_status'].astype(str).to_numpy()
    groups=[
        ((cd=='CDH1_mut')&(y==0),2),((cd=='CDH1_mut')&(y==1),2),
        ((ec=='Ecadherin_low_q25')&(y==0),2),((ec=='Ecadherin_low_q25')&(y==1),2),
        ((cd=='CDH1_WT')&(y==0),2),((ec=='Ecadherin_not_low')&(y==1),2),
    ]
    selected=[]
    for cond,limit in groups:
        options=[int(i) for i in ids if cond[i] and int(i) not in selected]
        if options:
            perm=rng.permutation(options)
            selected.extend(map(int,perm[:min(limit,len(perm),max(n-len(selected),0))]))
        if len(selected)>=n:break
    if len(selected)<n:
        rest=np.array([int(i) for i in ids if int(i) not in selected],dtype=int)
        selected.extend(map(int,rng.permutation(rest)[:n-len(selected)]))
    return np.array(sorted(selected),dtype=int)


def common_pool(phis, ids, selected_ids, n_players, n_top, rep):
    """Same (model-pooled occlusion) candidate players for all 4 models."""
    require(n_players==32 and n_top==16,'v1 frozen 32 players: 16 pooled top + 16 random')
    look={int(i):j for j,i in enumerate(ids)}
    pools={}
    for rid in selected_ids:
        j=look[int(rid)]
        importance=np.zeros(D)
        for model in MODELS:
            a=np.abs(phis[model][j]).astype(float)
            importance+=a/(a.sum()+1e-20)
        # Stable sort breaks ties by feature coordinate, preserving reproducibility.
        top=np.argsort(-importance,kind='stable')[:n_top]
        leftover=np.setdiff1d(np.arange(D),top,assume_unique=False)
        rng=np.random.default_rng(seed('player_pool',SEED,rep,int(rid)))
        random=rng.choice(leftover,n_players-n_top,replace=False)
        pools[int(rid)]=np.sort(np.concatenate((top,random))).astype(int)
    return pools


def predict_array(fitted,arr,cols,batch_size):
    arr=np.asarray(arr,dtype=float)
    if arr.ndim==1:arr=arr.reshape(1,-1)
    out=[]
    classidx=list(fitted.classes_).index(1)
    for i in range(0,len(arr),batch_size):
        frame=pd.DataFrame(arr[i:i+batch_size],columns=cols)
        out.append(fitted.predict_proba(frame)[:,classidx])
    return np.concatenate(out)


def explain_one(shap_mod,model,orig,median,players,passes,seed_value,columns,batch):
    """Official SHAP in a clearly defined RESTRICTED-player, single-reference game."""
    full=np.array(orig,dtype=float,copy=True)
    subset=np.asarray(players,dtype=int)
    # In the restricted game: f(x[S], reference[players\\S], x[other 1898]).
    def model_callback(parts):
        parts=np.atleast_2d(np.asarray(parts,dtype=float))
        rows=np.broadcast_to(full,(len(parts),D)).copy()
        rows[:,subset]=parts
        return predict_array(model,rows,columns,batch)
    base=median[subset][None,:]
    explainer=shap_mod.PermutationExplainer(model_callback,
                shap_mod.maskers.Independent(base,max_samples=1),seed=seed_value)
    max_evals=(2*len(subset)+1)*passes
    explain=explainer(full[subset][None,:],max_evals=max_evals,silent=True)
    vals=np.asarray(explain.values,dtype=float).reshape(-1)
    require(vals.shape==(len(players),) and np.isfinite(vals).all(),'Malformed SHAP attribution vector')
    baseline=predict_array(model,np.where(np.isin(np.arange(D),subset),median,full)[None,:],columns,batch)[0]
    current=predict_array(model,full[None,:],columns,batch)[0]
    reconstruction=float(np.sum(vals))
    closure=float(current-baseline)
    require(abs(reconstruction-closure)<max(1e-5,0.0005*abs(closure)),
            f'SHAP restricted-game additivity failed: sum={reconstruction} true={closure}')
    return vals,closure


def masks_for_patient(occlusion,shap_values,rep,row_index,random_draws):
    res=[]
    n=len(occlusion)
    for k in K_VALUES:
        rng=np.random.default_rng(seed('shared_random_mask',SEED,rep,row_index,k))
        for j in range(random_draws):
            coords=np.sort(rng.choice(n,k,replace=False))
            res.append((k,'uniform_random',j,coords))
        for method,attr in [('top_occlusion',occlusion),('top_SHAP',shap_values)]:
            coords=np.sort(np.argsort(-np.abs(attr),kind='stable')[:k])
            res.append((k,method,0,coords))
    return res


def per_fold(args,shap_mod,X,y,labels,oof,rep,fold):
    key=f'r{rep:02d}_f{fold:02d}'
    csv=args.out_dir/'per_fold'/f'{key}_matched_interventions.csv'
    arrays=args.out_dir/'per_fold'/f'{key}_restricted_SHAP_attributions.npz'
    provenance=args.out_dir/'per_fold'/f'{key}_provenance.json'
    if csv.exists() and arrays.exists() and provenance.exists() and not args.force:
        p=json.loads(provenance.read_text(encoding='utf8'))
        require(p['settings_sha256']==args.settings_sha256 and
                p.get('csv_sha256')==sha(csv) and p.get('npz_sha256')==sha(arrays),
                f'Existing fold output differs from settings; use new --out-dir: {key}')
        print(f'REUSE matched SHAP real {key}',flush=True)
        return
    folds={m:load_fold(args,X,oof,rep,fold,m) for m in MODELS}
    ids=folds[MODELS[0]]['ids']
    require(all(np.array_equal(folds[m]['ids'],ids) for m in MODELS),'Model held-out indices mismatch')
    selected=select_patients(ids,y,labels,rep,fold,args.patients_per_fold)
    pools=common_pool({m:folds[m]['phi'] for m in MODELS},ids,selected,
                       args.player_count,args.pool_top_count,rep)
    cols=list(X.columns)
    row_to_i={int(row):i for i,row in enumerate(ids)}
    rows=[];attr_rows=[];shap_values_all=[];occlusion_all=[];player_coords=[]
    for mod in MODELS:
        fd=folds[mod]
        for rid in selected:
            j=row_to_i[int(rid)]
            p=pools[int(rid)]
            original=X.iloc[int(rid)].to_numpy(dtype=float)
            occ=fd['phi'][j,p].astype(float)
            vals,closure=explain_one(shap_mod,fd['model'],original,fd['median'],p,
                          args.shap_passes,seed('shap',SEED,rep,fold,mod,int(rid)),cols,args.batch_size)
            attr_rows.append((mod,rep,fold,int(rid),float(closure)))
            player_coords.append(p.astype(np.int32));shap_values_all.append(vals);occlusion_all.append(occ)
            for k,policy,draw,local in masks_for_patient(occ,vals,rep,int(rid),args.random_draws):
                coord=p[local]
                modified=original.copy();modified[coord]=fd['median'][coord]
                post=predict_array(fd['model'],modified[None,:],cols,args.batch_size)[0]
                true_delta=float(fd['p'][j]-post)
                occ_pred=float(np.sum(occ[local]));shap_pred=float(np.sum(vals[local]))
                base={'model':mod,'repeat':rep,'outer_fold':fold,'row_index':int(rid),'y_true':int(y[rid]),
                      'CDH1':str(labels.iloc[int(rid)]['audit_CDH1_mut_status']),
                      'Ecadherin':str(labels.iloc[int(rid)]['audit_ECadherin_low_status']),
                      'players':args.player_count,'selected_occlusion_features':args.pool_top_count,
                      'SHAP_scoping':'restricted_32_player_median_reference_probability',
                      'reference':'outer_train_feature_median','mask_policy':policy,'k':k,'draw':draw,
                      'mask_feature_indices':';'.join(map(str,coord.tolist())),
                      'true_delta':true_delta,'true_sq':true_delta**2,
                      'model_sha256':fd['model_sha256']}
                for method,pred in (('occlusion',occ_pred),('restricted_SHAP',shap_pred)):
                    rows.append({**base,'explanation_method':method,'pred_delta':pred,
                         'residual':pred-true_delta,'sq_error':(pred-true_delta)**2,
                         'abs_error':abs(pred-true_delta)})
        print(f'MATCHED SHAP {key} {mod} patients={len(selected)} complete',flush=True)
    save_csv(pd.DataFrame(rows),csv)
    save_npz(arrays,method=np.asarray([a[0] for a in attr_rows]),
             repeat=np.asarray([a[1] for a in attr_rows],dtype=np.int16),
             fold=np.asarray([a[2] for a in attr_rows],dtype=np.int16),
             row_index=np.asarray([a[3] for a in attr_rows],dtype=np.int32),
             game_prediction_difference=np.asarray([a[4] for a in attr_rows]),
             feature_indices=np.asarray(player_coords,dtype=np.int32),
             restricted_shap_values=np.asarray(shap_values_all),
             original_occlusion_values=np.asarray(occlusion_all))
    save_json({'repeat':rep,'outer_fold':fold,'settings_sha256':args.settings_sha256,
       'patients':selected.tolist(),'selection':'targeted_by_CDH1_Ecadherin_and_outcome_not_representative',
       'pool_policy':'top16_across_4_models_pooled_normalized_occlusion_plus16_uniform_random',
       'model_sha256':{m:folds[m]['model_sha256'] for m in MODELS},
       'explanation_sha256':{m:folds[m]['explanation_sha256'] for m in MODELS},
       'csv_sha256':sha(csv),'npz_sha256':sha(arrays)},provenance)


def summarize(d, keys):
    group=[]
    for val,g in d.groupby(keys,dropna=False,sort=True):
        if not isinstance(val,tuple): val=(val,)
        denom=g.true_sq.sum()
        ratio=g.sq_error.sum()/denom if denom>1e-20 else np.nan
        group.append({**dict(zip(keys,val)),'n_interventions':len(g),
          'n_unique_patients':g.row_index.nunique(),
          'n_patient_repetitions':len(g[['repeat','row_index']].drop_duplicates()),
          'MSE_infidelity':g.sq_error.mean(),
          'RMSE_infidelity':np.sqrt(g.sq_error.mean()),
          'response_RMS':np.sqrt(g.true_sq.mean()),
          'normalized_infidelity_ratio':ratio,
          'mean_absolute_error':g.abs_error.mean()})
    return pd.DataFrame(group)


def paired_patient_bootstrap(d, draws, seed_value):
    """Descriptive clustered paired bootstrap on the PURPOSEFULLY SELECTED patients.

    NOT an externally valid confidence interval for a random TCGA-BRCA sample.
    Average across repeated appearances via per-patient summed intervention losses;
    same resampled patient IDs are used for both attribution methods.
    """
    out=[]
    for (model,policy,k),sub in d.groupby(['model','mask_policy','k'],sort=True):
        agg=sub.groupby(['row_index','explanation_method']).agg(
            loss=('sq_error','sum'),response=('true_sq','sum')).reset_index()
        a=agg.pivot(index='row_index',columns='explanation_method',values='loss')
        b=agg.loc[agg.explanation_method=='occlusion'].set_index('row_index').loc[a.index,'response']
        require(a.notna().all().all() and len(a)>=8,'Bootstrap paired sample missing methods/patients')
        values=a[['occlusion','restricted_SHAP']].to_numpy(float)
        response=b.to_numpy(float)
        den=response.sum()
        if den<=1e-20:continue
        point=(values[:,1].sum()-values[:,0].sum())/den
        rng=np.random.default_rng(seed('paired_selected_bootstrap',seed_value,model,policy,k))
        n=len(values)
        diff=np.empty(draws)
        for j in range(draws):
            ix=rng.integers(0,n,size=n)
            ds=response[ix].sum()
            diff[j]=(values[ix,1].sum()-values[ix,0].sum())/ds if ds>1e-20 else np.nan
        valid=diff[np.isfinite(diff)]
        require(len(valid)>=draws*.95,'Selected patient bootstrap had too many undefined draws')
        out.append({'model':model,'mask_policy':policy,'k':int(k),'n_unique_patients':n,
                    'point_paired_SHAP_minus_occlusion_normalized_infidelity':float(point),
                    'selected_patient_conditional_percentile_025':float(np.quantile(valid,.025)),
                    'selected_patient_conditional_percentile_975':float(np.quantile(valid,.975)),
                    'selected_patient_bootstrap_SD':float(np.std(valid,ddof=1)),
                    'note':'Exploratory paired patient-resampling of purposefully selected explanations; not a population CI'})
    return pd.DataFrame(out)


def finalize(args,X,y,labels,oof):
    files=sorted((args.out_dir/'per_fold').glob('r??_f??_matched_interventions.csv'))
    require(len(files)==25,'Results incomplete: expected 25 fold intervention files')
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    require(set(d.model)==set(MODELS) and set(d.explanation_method)=={'occlusion','restricted_SHAP'},
            'Incomplete methods or models')
    require(not d.duplicated(['model','repeat','outer_fold','row_index','mask_policy','k','draw','explanation_method']).any(),
            'Duplicate matched intervention')
    key=['model','repeat','outer_fold','row_index','mask_policy','k','draw']
    chk=d.pivot(index=key,columns='explanation_method',values='true_delta')
    require(np.allclose(chk['occlusion'],chk['restricted_SHAP'],rtol=0,atol=1e-12),
            'SHAP and occlusion outcomes not matched')
    mch=d.pivot(index=key,columns='explanation_method',values='mask_feature_indices')
    require((mch['occlusion']==mch['restricted_SHAP']).all(),
            'SHAP and occlusion removal-coordinate masks are not matched')
    save_csv(d,args.out_dir/'ALL_MATCHED_INTERVENTIONS_RAW.csv')
    save_csv(summarize(d,['model','explanation_method','mask_policy','k']),
             args.out_dir/'SHAP_VS_OCCLUSION_MATCHED_FIDELITY_SUMMARY.csv')
    results=[]
    for attr,coln in [('audit_CDH1_mut_status','CDH1'),('audit_ECadherin_low_status','Ecadherin')]:
        t=d.copy();t['audit_attribute']=attr;t['audit_group']=t[coln]
        results.append(summarize(t,['audit_attribute','audit_group','model','explanation_method','mask_policy','k']))
    by_group=pd.concat(results,ignore_index=True)
    save_csv(by_group,args.out_dir/'SHAP_VS_OCCLUSION_SUBGROUP_FIDELITY.csv')
    # Paired comparison of squared errors on precisely the same mask/intervention.
    piv=d.pivot(index=key,columns='explanation_method',values='sq_error').reset_index()
    piv['SHAP_minus_occlusion_sq_error']=piv['restricted_SHAP']-piv['occlusion']
    save_csv(piv,args.out_dir/'SHAP_MINUS_OCCLUSION_PAIRED_ERRORS.csv')
    p=piv.groupby(['model','mask_policy','k'],as_index=False).agg(
        n_matched_interventions=('SHAP_minus_occlusion_sq_error','size'),
        mean_paired_SHAP_minus_occlusion_sq_error=('SHAP_minus_occlusion_sq_error','mean'),
        share_masks_SHAP_better=('SHAP_minus_occlusion_sq_error',lambda x:float((x<0).mean())))
    save_csv(p,args.out_dir/'SHAP_MINUS_OCCLUSION_PAIRED_SUMMARY.csv')
    save_csv(paired_patient_bootstrap(d,args.bootstrap_draws,SEED),
             args.out_dir/'PAIRED_SELECTED_PATIENT_BOOTSTRAP_DESCRIPTIVE.csv')
    # Attribution agreement within each patient's FIXED restricted 32-player set.
    agreement=[]
    for f in sorted((args.out_dir/'per_fold').glob('r??_f??_restricted_SHAP_attributions.npz')):
        with np.load(f,allow_pickle=False) as a:
            for i in range(len(a['row_index'])):
                occ=np.abs(a['original_occlusion_values'][i].astype(float))
                shp=np.abs(a['restricted_shap_values'][i].astype(float))
                top_occ=set(np.argsort(-occ,kind='stable')[:8].tolist())
                top_shp=set(np.argsort(-shp,kind='stable')[:8].tolist())
                cos=(occ@shp)/(np.linalg.norm(occ)*np.linalg.norm(shp)+1e-30)
                agreement.append({'model':str(a['method'][i]),'repeat':int(a['repeat'][i]),
                    'outer_fold':int(a['fold'][i]),'row_index':int(a['row_index'][i]),
                    'cosine_abs_in_restricted32':float(cos),
                    'top8_overlap_fraction_restricted32':len(top_occ&top_shp)/8,
                    'signed_sum_occlusion_32':float(a['original_occlusion_values'][i].sum()),
                    'signed_sum_shap_32':float(a['restricted_shap_values'][i].sum()),
                    'true_all32_response':float(a['game_prediction_difference'][i])})
    save_csv(pd.DataFrame(agreement),args.out_dir/'RESTRICTED32_ATTRIBUTION_AGREEMENT.csv')
    manifest={'status':'REAL_MATCHED_RESTRICTED_PLAYER_SHAP_COMPLETE','source_run_status':'NON_PAPER',
       'n_outer_models':100,'n_model_patient_repeat':len(agreement),
       'n_unique_patient_ids':len(set(a['row_index'] for a in agreement)),
       'shap':__import__('shap').__version__, 'python':platform.python_version(),
       'method':'official_shap.PermutationExplainer limited to 32 selected features',
       'not_full_1930_shap':True,'perturbations':'same_model_patient_mask_for_both_methods',
       'purposeful_sampling_not_population_random_sample':True,
       'models_trained_here':0,'bootstrap_only_selected_patients_conditional':True,
       'comparisons_not_in_prior_32_or_128_random_mask_yeh_experiment':True,
       'settings_sha256':args.settings_sha256,
       'source_run':str(args.run_dir),'explanations':str(args.explanations_dir),
       'files_sha256':{f.name:sha(f) for f in args.out_dir.glob('*.csv')}}
    save_json(manifest,args.out_dir/'MATCHED_SHAP_REAL_MANIFEST.json')
    print('\nFINAL COMPLETE: 100 frozen models, original patients, no retraining.',flush=True)
    print('Restricted-feature permutation SHAP on 32 players; NOT full-1930 SHAP.',flush=True)
    print(p.to_string(index=False),flush=True)
    print(f'OUTPUT: {args.out_dir}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root',type=Path,default=Path.cwd())
    ap.add_argument('--input',type=Path,help='Optional existing source CSV override; requires frozen hash.')
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--explanations-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--patients-per-fold',type=int,default=12)
    ap.add_argument('--player-count',type=int,default=32)
    ap.add_argument('--pool-top-count',type=int,default=16)
    ap.add_argument('--shap-passes',type=int,default=5)
    ap.add_argument('--random-draws',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--bootstrap-draws',type=int,default=2000)
    ap.add_argument('--force',action='store_true')
    args=ap.parse_args()
    args.repo_root=args.repo_root.resolve()
    args.run_dir=args.run_dir.resolve();args.explanations_dir=args.explanations_dir.resolve()
    args.out_dir=args.out_dir.resolve()
    require(args.shap_passes>=1 and args.random_draws>=1 and 1<=args.patients_per_fold<=141 and args.batch_size>=1 and args.bootstrap_draws>=200,
            'Invalid user settings')
    require(args.player_count==32 and args.pool_top_count==16,
            'This version uses a prespecified 32-player game, with 16 pooled-important + 16 random.')
    params={'patients_per_fold':args.patients_per_fold,'players':32,'pool_top':16,
            'shap_passes':args.shap_passes,'random_draws':args.random_draws,'batch':args.batch_size,'bootstrap_draws':args.bootstrap_draws,
            'source_run':str(args.run_dir),'explanations_dir':str(args.explanations_dir)}
    args.settings_sha256=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    # Use one known, pinned sklearn version for loading the original serialized models.
    try:import shap
    except Exception as e:raise RuntimeError('The model-loading Python environment must contain official SHAP. '
                'Use a compatible separate environment; do not upgrade the frozen model-training environment casually.') from e
    print(f'OFFICIAL SHAP {shap.__version__}; restricted 32-player probability-output game',flush=True)
    X,y,labels,oof,meta,ph=load_cohort(args)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    # preserve settings before long-running resumed research job
    conf=args.out_dir/'ANALYSIS_SETTINGS.json'
    if conf.exists():
        old=json.loads(conf.read_text(encoding='utf8'))
        require(old['settings_sha256']==args.settings_sha256,
                'Output directory belongs to different settings. Choose a different --out-dir.')
    else:save_json({'settings_sha256':args.settings_sha256,'settings':params,
        'protocol_sha256':ph,'source_status':'NON_PAPER'},conf)
    for rep in range(1,6):
        for fold in range(1,6):
            per_fold(args,shap,X,y,labels,oof,rep,fold)
    finalize(args,X,y,labels,oof)


if __name__=='__main__':
    try:main()
    except Exception as e:
        print('REAL MATCHED SHAP ERROR:',str(e),file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
