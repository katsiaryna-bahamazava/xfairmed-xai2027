"""XFAIR-MED v2: shared nested-CV runner for LR, RF, XGBoost and MLP.

Safety: protocol v2.0.0 has definitive_runs_enabled=false. Real-data fitting is
restricted to one explicitly NON-PAPER smoke/pilot outer fold until the research
gates (notably metric/explanation definitions and complete v2 CI design) pass.

Invocation from repository root:
  python studies/tcga_brca_xai_revision/scripts/run_unified_v2.py --mode self-test
  python studies/tcga_brca_xai_revision/scripts/run_unified_v2.py --mode preflight
  python studies/tcga_brca_xai_revision/scripts/run_unified_v2.py --mode smoke
  python studies/tcga_brca_xai_revision/scripts/run_unified_v2.py --mode pilot --candidate-limit 1
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import platform
from pathlib import Path
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, brier_score_loss,
                             log_loss, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
PROTOCOL_FILE = STUDY / 'configs' / 'model_protocol_v2.0.0.json'
PROTOCOL_SHA256_LF = 'eae9471eacdb64a45e8747b1239bd3c2bfac17985a296d37412ee5dbaf347d81'
DATA_SHA256 = '55e75f4931574d9026796d1b91bed9b17e10cae7d81bcb9741c89ceb3f797f16'
MODEL_NAMES = ('logistic_regression', 'random_forest', 'xgboost', 'mlp')
LOCKED_V2_VERSIONS = {
    'python': '3.14.7', 'numpy': '2.5.4', 'pandas': '3.1.0',
    'scipy': '1.18.1', 'scikit_learn': '1.9.0', 'xgboost': '3.4.1',
}


def demand(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def file_hash(p: Path) -> str:
    digest = hashlib.sha256()
    with Path(p).open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_protocol_hash(p: Path) -> str:
    # Git may check out CRLF on Windows. SHA256 sidecar was made from Git LF bytes.
    return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def stable_seed(*terms: object) -> int:
    value = '|'.join(str(term) for term in terms).encode('ascii')
    return int.from_bytes(hashlib.sha256(value).digest()[:4], 'big')


def dump_json(path: Path, data: object) -> None:
    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o).__name__)
    path.write_text(json.dumps(data, indent=2, default=conv, allow_nan=False) + '\n', encoding='utf-8')


def load_frozen_protocol(path: Path) -> dict:
    demand(path.is_file(), f'Missing frozen protocol: {path}')
    demand(canonical_protocol_hash(path) == PROTOCOL_SHA256_LF,
           'Protocol hash mismatch. Do not use a silently modified v2.0.0 config.')
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    demand(cfg.get('protocol_id') == 'XFM-TCGA-IDCILC-v2.0.0' and
           cfg.get('version') == '2.0.0', 'Unexpected protocol version.')
    demand(cfg.get('definitive_runs_enabled') is False,
           'Runner has not been audited for definitive execution; review required.')
    demand(list(cfg.get('models', {})) == list(MODEL_NAMES), 'Wrong model lineup/order.')
    demand(cfg['candidate_selection']['budgets'] == {
        'logistic_regression': 15, 'random_forest': 32, 'xgboost': 32, 'mlp': 32},
        'Unexpected candidate budgets.')
    for name in MODEL_NAMES:
        candidates = cfg['models'][name]['candidates']
        demand(len(candidates) == cfg['candidate_selection']['budgets'][name],
               f'Wrong candidate count: {name}')
        keys = [json.dumps(c, sort_keys=True, separators=(',', ':')) for c in candidates]
        demand(len(set(keys)) == len(keys), f'Duplicate frozen candidate in {name}.')
    v = cfg['validation']
    demand(v['primary_outer']['n_splits'] == 5 and
           v['split_stability']['outer_seeds'] == list(range(20261022, 20261027)) and
           v['inner']['n_splits'] == 5 and v['inner']['selection_metric'] == 'balanced_accuracy',
           'Unexpected nested CV definition.')
    demand(cfg['cohort']['expected_rows'] == 705 and
           cfg['cohort']['expected_predictors'] == 1930, 'Unexpected cohort dimensions.')
    return cfg


def environment_info() -> dict:
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
            'scikit_learn': sklearn.__version__, 'xgboost': xgboost.__version__}


def demand_locked_environment() -> None:
    seen = environment_info()
    wrong = {key: {'expected': expected, 'observed': seen.get(key)}
             for key, expected in LOCKED_V2_VERSIONS.items()
             if seen.get(key) != expected}
    demand(not wrong, f'Unexpected software versions; cannot use v2 real-cohort modes: {wrong}')


def load_cohort(cfg: dict, root: Path, input_path: Path | None) -> tuple:
    p = input_path.resolve() if input_path else (root / cfg['cohort']['input_csv']).resolve()
    source = (root / cfg['cohort']['legacy_setup']).resolve()
    demand(p.is_file(), f'Missing local CSV: {p}')
    demand(source.is_file(), f'Missing legacy cohort loader: {source}')
    demand(file_hash(p) == DATA_SHA256,
           'CSV differs from the locally verified SHA256. Stop and record a new provenance review.')
    spec = importlib.util.spec_from_file_location('xfm_v2_legacy_setup', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    capture = io.StringIO()
    with redirect_stdout(capture):
        raw = module.load_data(p)
        demand(raw.columns.is_unique, 'Input has duplicate column names.')
        df = module.define_target_ilc_vs_idc(raw)
        excluded = module.get_leakage_features(df)
        cols = module.define_predictor_panels(df, excluded)['omics_leakage_safe']
        df, attrs = module.define_audited_attributes(df)
    y = df['target_ilc'].to_numpy(dtype=np.int64)
    X = df[cols].apply(pd.to_numeric, errors='coerce')
    labels = df[attrs].reset_index(drop=True).copy()
    demand(len(raw) == 705 and len(df) == 705, 'Wrong cohort size.')
    demand(int(np.sum(y == 0)) == 574 and int(np.sum(y == 1)) == 131,
           'Class counts no longer match the frozen cohort.')
    demand(len(cols) == 1930 and len(attrs) == 9 and
           sum(labels[a].nunique(dropna=False) for a in attrs) == 21,
           'Feature or audited subgroup structure changed.')
    demand(not set(cols) & set(cfg['cohort']['excluded_predictor_candidates']),
           'A defining marker entered the model predictors.')
    demand(X.columns.is_unique and np.isfinite(X.to_numpy(dtype=float)).all(),
           'Predictors not unique or have missing/nonfinite values.')
    demand(int(raw.duplicated().sum()) == 0, 'Exact duplicate records were found.')
    demand(not labels.isna().any().any(), 'Missing audit label detected.')
    meta = {
        'source_csv_sha256': file_hash(p), 'legacy_setup_sha256': file_hash(source),
        'n_rows': len(df), 'class_counts': {'IDC': 574, 'ILC': 131},
        'n_features': len(cols), 'n_audit_attributes': len(attrs),
        'n_group_categories': 21, 'full_row_duplicates': 0,
        'split_unit_basis': 'Observation indices; original published cohort described as different patients; patient barcodes not available in local CSV',
        'verified_individual_patient_barcodes': False,
        'predictor_order_sha256': hashlib.sha256(
            json.dumps(list(cols), ensure_ascii=True, separators=(',', ':')).encode('ascii')).hexdigest(),
    }
    return X.reset_index(drop=True), y, labels, meta, capture.getvalue()


def outer_folds(y: np.ndarray, cfg: dict, repetition: int) -> list:
    seeds = cfg['validation']['split_stability']['outer_seeds']
    demand(1 <= repetition <= len(seeds), 'Repetition index out of range.')
    splitter = StratifiedKFold(n_splits=5, shuffle=True,
                              random_state=int(seeds[repetition-1]))
    return list(splitter.split(np.zeros((len(y), 1)), y))


def inner_folds(y_train: np.ndarray, cfg: dict, repetition: int, fold: int) -> tuple:
    seed = stable_seed(cfg['protocol_id'], 'inner', repetition, fold)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    result = list(splitter.split(np.zeros((len(y_train), 1)), y_train))
    demand(all(set(y_train[a]) == {0, 1} and set(y_train[b]) == {0, 1}
               for a, b in result), 'Inner fold lacks a class.')
    return result, seed


def fit_pipeline(name: str, spec: dict, candidate: dict, X_fit, y_fit,
                 seed: int, smoke: bool = False) -> tuple[Pipeline, dict]:
    """Compute model weights ONLY from y_fit. Do not pass validation/test y."""
    y_fit = np.asarray(y_fit, dtype=int)
    demand(set(np.unique(y_fit)) == {0, 1}, 'Fitting requires both IDC and ILC.')
    n0, n1 = (int(v) for v in np.bincount(y_fit, minlength=2))
    ratio = n0 / n1
    params = dict(candidate)
    if name == 'logistic_regression':
        fixed = spec['fixed']
        # sklearn >=1.8 deprecates penalty='l2'; l1_ratio=0.0 is the exact
        # L2-equivalent API. The frozen v2 protocol remains unchanged.
        demand(fixed['penalty'] == 'l2', 'Frozen LR penalty must remain L2.')
        classifier = LogisticRegression(l1_ratio=0.0, solver=fixed['solver'],
                                        C=params['C'], max_iter=fixed['max_iter'],
                                        tol=fixed['tol'], class_weight='balanced', random_state=seed)
    elif name == 'random_forest':
        fixed = spec['fixed']
        classifier = RandomForestClassifier(n_estimators=25 if smoke else fixed['n_estimators'],
                                            criterion=fixed['criterion'], bootstrap=True,
                                            class_weight='balanced', n_jobs=1, random_state=seed, **params)
    elif name == 'xgboost':
        fixed = spec['fixed']
        if smoke:
            params['n_estimators'] = min(25, params['n_estimators'])
        classifier = xgboost.XGBClassifier(booster=fixed['booster'], objective=fixed['objective'],
                                           tree_method=fixed['tree_method'], eval_metric=fixed['eval_metric'],
                                           gamma=fixed['gamma'], n_jobs=1, device='cpu',
                                           random_state=seed, scale_pos_weight=ratio, **params)
    elif name == 'mlp':
        fixed = spec['fixed']
        params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])
        classifier = MLPClassifier(activation=fixed['activation'], solver=fixed['solver'],
                                   max_iter=min(40, fixed['max_iter']) if smoke else fixed['max_iter'],
                                   early_stopping=fixed['early_stopping'],
                                   validation_fraction=fixed['validation_fraction'],
                                   n_iter_no_change=8 if smoke else fixed['n_iter_no_change'],
                                   tol=fixed['tol'], shuffle=fixed['shuffle'],
                                   random_state=seed, **params)
    else:
        raise ValueError(f'Unknown model {name}')
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('variance', VarianceThreshold(threshold=0.0)),
        ('scale', StandardScaler() if name in ('logistic_regression', 'mlp') else 'passthrough'),
        ('classifier', classifier),
    ])
    kwargs = {}
    if name == 'mlp':
        kwargs['classifier__sample_weight'] = compute_sample_weight('balanced', y_fit)
    pipeline.fit(X_fit, y_fit, **kwargs)
    return pipeline, {
        'n_fit_IDC': n0, 'n_fit_ILC': n1, 'fold_local_positive_weight_ratio': ratio,
        'weighting_method': ('sample_weight_balanced_fit_only' if name == 'mlp' else
                             'scale_pos_weight_fit_only' if name == 'xgboost' else
                             'class_weight_balanced_fit_only'),
        'smoke_overrides_applied': bool(smoke),
    }


def probs_one(pipeline: Pipeline, X_eval) -> np.ndarray:
    cls = list(pipeline.named_steps['classifier'].classes_)
    demand(cls == [0, 1], f'Unexpected class ordering: {cls}')
    p = np.asarray(pipeline.predict_proba(X_eval)[:, cls.index(1)], dtype=float)
    demand(np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)),
           'Invalid predicted class-1 probabilities.')
    return p


def score_metrics(y_true, p):
    y_true = np.asarray(y_true, dtype=int)
    demand(set(y_true) == {0, 1}, 'Held-out fold lacks either class.')
    guess = (p >= .5).astype(int)
    return {
        'accuracy': float(accuracy_score(y_true, guess)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, guess)),
        'ILC_recall': float(recall_score(y_true, guess, pos_label=1)),
        'IDC_specificity': float(recall_score(y_true, guess, pos_label=0)),
        'AUROC': float(roc_auc_score(y_true, p)),
        'ILC_average_precision': float(average_precision_score(y_true, p)),
        'Brier': float(brier_score_loss(y_true, p)),
        'log_loss': float(log_loss(y_true, np.clip(p, 1e-15, 1-1e-15), labels=[0,1])),
    }


def train_one_outer(name: str, cfg: dict, X: pd.DataFrame, y: np.ndarray,
                    train: np.ndarray, test: np.ndarray, repetition: int, fold: int,
                    max_candidates: int, smoke: bool, run_dir: Path,
                    attr_labels: pd.DataFrame) -> dict:
    spec = cfg['models'][name]
    candidates = spec['candidates'][:max_candidates]
    inner, inner_seed = inner_folds(y[train], cfg, repetition, fold)
    inner_assignment_rows = []
    for ifold, (_, valid) in enumerate(inner, start=1):
        for r in train[valid]:
            inner_assignment_rows.append({'repeat': repetition, 'outer_fold': fold,
                                          'inner_fold': ifold, 'row_index': int(r)})
    # Save this shared inner partition once; it is reused by all four models.
    path = run_dir / f'inner_splits_repeat{repetition}_fold{fold}.csv'
    if not path.is_file():
        pd.DataFrame(inner_assignment_rows).to_csv(path, index=False)
    candidate_rows = []
    fit_warning_rows = []
    for candidate_index, candidate in enumerate(candidates):
        for inner_fold, (it, iv) in enumerate(inner, start=1):
            subtrain, valid = train[it], train[iv]
            seed = stable_seed(cfg['protocol_id'], name, repetition, fold, inner_fold, candidate_index)
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                pipeline, weight_info = fit_pipeline(name, spec, candidate, X.iloc[subtrain],
                                                     y[subtrain], seed, smoke=smoke)
                probability = probs_one(pipeline, X.iloc[valid])
            score = float(balanced_accuracy_score(y[valid], probability >= .5))
            candidate_rows.append({
                'model': name, 'repeat': repetition, 'outer_fold': fold,
                'candidate_index': candidate_index, 'inner_fold': inner_fold,
                'inner_seed': inner_seed, 'fit_seed': seed,
                'candidate_json': json.dumps(candidate, sort_keys=True, separators=(',', ':')),
                'inner_balanced_accuracy': score, 'train_size': len(subtrain),
                'validation_size': len(valid), 'fit_class_ratio':weight_info['fold_local_positive_weight_ratio'],
                'fit_IDC':weight_info['n_fit_IDC'], 'fit_ILC':weight_info['n_fit_ILC'],
                'warnings_count': len(observed),
            })
            for w in observed:
                fit_warning_rows.append({'model':name, 'repeat':repetition,'outer_fold':fold,
                                         'candidate_index':candidate_index,'inner_fold':inner_fold,
                                         'warning_type':w.category.__name__, 'warning_message':str(w.message)[:1000]})
    scores = pd.DataFrame(candidate_rows)
    mean_scores = scores.groupby('candidate_index', sort=True)['inner_balanced_accuracy'].mean()
    winner = int(mean_scores.idxmax())  # earliest candidate breaks ties by sorted index
    candidate = candidates[winner]
    fit_seed = stable_seed(cfg['protocol_id'], name, repetition, fold, 'refit', winner)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always')
        trained, refit_weights = fit_pipeline(name, spec, candidate, X.iloc[train],
                                            y[train], fit_seed, smoke=smoke)
        probs = probs_one(trained, X.iloc[test])
    for w in observed:
        fit_warning_rows.append({'model':name, 'repeat':repetition,'outer_fold':fold,
                                 'candidate_index':winner,'inner_fold':'refit',
                                 'warning_type':w.category.__name__, 'warning_message':str(w.message)[:1000]})
    model_dir = run_dir / 'fitted_models'
    model_dir.mkdir(exist_ok=True)
    slug = f'{name}_r{repetition}_f{fold}'
    joblib.dump(trained, model_dir / (slug + '.joblib'), compress=3)
    medians = X.iloc[train].median(axis=0).to_numpy(float)
    np.save(model_dir / (slug + '_outer_training_medians.npy'), medians)
    selected = trained.named_steps['variance'].get_support().astype(bool)
    np.save(model_dir / (slug + '_feature_keep_mask.npy'), selected)
    demand(len(medians) == len(selected) == X.shape[1], 'Original coordinate integrity failed.')
    pd.DataFrame(candidate_rows).to_csv(run_dir / f'inner_scores_{slug}.csv',index=False)
    if fit_warning_rows:
        pd.DataFrame(fit_warning_rows).to_csv(run_dir / f'fit_warnings_{slug}.csv',index=False)
    pred = pd.DataFrame({
        'row_index': test, 'model': name, 'repeat': repetition,
        'outer_fold': fold, 'y_true': y[test], 'y_pred': (probs>=.5).astype(int),
        'probability_ILC': probs,
    })
    pred = pd.concat([pred.reset_index(drop=True), attr_labels.iloc[test].reset_index(drop=True)],axis=1)
    summary = {
        'model':name,'repeat':repetition,'outer_fold':fold,
        'n_train':len(train),'n_test':len(test),
        'candidates_evaluated':len(candidates), 'inner_folds':len(inner),
        'selected_candidate_index':winner,'selected_parameters':json.dumps(candidate,sort_keys=True),
        'best_inner_balanced_accuracy':float(mean_scores.loc[winner]),
        'outer_fit_seed':fit_seed,'outer_class_ratio':refit_weights['fold_local_positive_weight_ratio'],
        'n_warnings':len(fit_warning_rows), 'all_1930_coordinates_preserved':True,
        'retained_after_training_variance_filter':int(selected.sum()),
        **score_metrics(y[test],probs),
    }
    return {'predictions':pred,'summary':summary, 'warnings':fit_warning_rows}


def save_partial(run_dir: Path, preds: list, summaries: list, complete: list) -> None:
    pd.concat(preds,ignore_index=True).to_csv(run_dir / 'oof_predictions_NON_PAPER.csv',index=False)
    pd.DataFrame(summaries).to_csv(run_dir / 'heldout_fold_metrics_NON_PAPER.csv',index=False)
    dump_json(run_dir / 'completion_checkpoint.json',{'completed_model_folds':complete})


def self_test() -> None:
    rng = np.random.default_rng(20261022)
    y = np.array([0] * 84 + [1] * 36)
    X = pd.DataFrame(rng.normal(size=(len(y), 12)), columns=[f'rs_mock_{i}' for i in range(12)])
    X.iloc[y == 1, :2] += 0.75
    idx = np.arange(len(y))
    tr, te = next(iter(StratifiedKFold(n_splits=5,shuffle=True,random_state=20261022).split(X,y)))
    demand(not set(tr) & set(te), 'Self test: train/test overlap.')
    mock = {
        'logistic_regression': ({'penalty':'l2','solver':'lbfgs','max_iter':5000,'tol':.0001}, {'C':1}),
        'random_forest': ({'n_estimators':500,'criterion':'gini'}, {'max_depth':4,'min_samples_leaf':2,'max_features':'sqrt','max_samples':.7}),
        'xgboost': ({'booster':'gbtree','objective':'binary:logistic','tree_method':'hist','eval_metric':'logloss','gamma':0},
                    {'n_estimators':200,'learning_rate':.1,'max_depth':2,'min_child_weight':1,'subsample':.85,'colsample_bytree':.75,'reg_lambda':1,'reg_alpha':0}),
        'mlp': ({'activation':'relu','solver':'adam','max_iter':1000,'early_stopping':True,
                 'validation_fraction':.15,'n_iter_no_change':30,'tol':.0001,'shuffle':True},
                {'hidden_layer_sizes':[16],'alpha':.001,'learning_rate_init':.001,'batch_size':32}),
    }
    for name, (fixed, candidate) in mock.items():
        train_y = y[tr]
        label_copy = train_y.copy()
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            fitted, weights = fit_pipeline(name, {'fixed':fixed}, candidate, X.iloc[tr],
                                          train_y, 20261022, smoke=True)
            p = probs_one(fitted, X.iloc[te])
        demand(np.array_equal(train_y,label_copy), f'{name}: mutated training labels.')
        demand(abs(weights['fold_local_positive_weight_ratio'] - np.sum(train_y==0)/np.sum(train_y==1)) < 1e-12,
               f'{name}: incorrect fold-only class ratio.')
        demand(len(p)==len(te) and np.all(np.isfinite(p)),f'{name}: invalid predictions.')
        if name=='xgboost':
            demand(abs(fitted.named_steps['classifier'].get_params()['scale_pos_weight']-
                       weights['fold_local_positive_weight_ratio']) < 1e-12,
                   'XGB: weight not passed to estimator.')
        if name=='mlp':
            demand(fitted.named_steps['classifier'].early_stopping,
                   'MLP early stopping not retained.')
        print(f'SELF-TEST PASS {name}: fit-IDC={weights["n_fit_IDC"]}, '
              f'fit-ILC={weights["n_fit_ILC"]}, ratio={weights["fold_local_positive_weight_ratio"]:.4f}, '
              f'held-out-n={len(p)}',flush=True)
    print('SELF-TEST PASS: synthetic-only fit/weighting/probabilities for all four models.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['self-test','preflight','smoke','pilot','full'], default='self-test')
    parser.add_argument('--repo-root',type=Path, default=ROOT)
    parser.add_argument('--config',type=Path,default=PROTOCOL_FILE)
    parser.add_argument('--input',type=Path,help='Override local CSV; must match recorded SHA256.')
    parser.add_argument('--candidate-limit',type=int,default=1,
                        help='For smoke or pilot only: first N frozen candidates/model, capped by each model bank size (non-paper).')
    parser.add_argument('--repeat',type=int,default=1,help='For smoke/pilot, outer repetition (1..5).')
    parser.add_argument('--outer-fold',type=int,default=1,help='For smoke/pilot, outer fold (1..5).')
    args=parser.parse_args()
    if args.mode=='self-test':
        self_test()
        return
    root=args.repo_root.resolve()
    cfg=load_frozen_protocol(args.config)
    demand_locked_environment()
    if args.mode=='full':
        raise RuntimeError('DEFINITIVE RUN BLOCKED: frozen protocol definitive_runs_enabled=false; '
                           'metric/explanation spec, end-to-end model tests and inference design not yet approved. '
                           'No override exists.')
    demand(1<=args.repeat<=5 and 1<=args.outer_fold<=5, 'Invalid repeat/fold.')
    demand(1 <= args.candidate_limit <= 32, 'Candidate limit must be 1..32.')
    X,y,attributes,cohort_meta,setup_log=load_cohort(cfg,root,args.input)
    print(f'COHORT PASS: rows={len(y)}, IDC={(y==0).sum()}, ILC={(y==1).sum()}, '
          f'predictors={X.shape[1]}, audit_attrs={attributes.shape[1]}',flush=True)
    if args.mode=='preflight':
        print('PREFLIGHT PASS: no models fitted; no experiment outputs written.',flush=True)
        return
    # No pilot can be described or used as a definitive result: restricted candidates.
    smoke = args.mode=='smoke'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory=STUDY/'runs'/f'v2_unified_{args.mode}_NON_PAPER_{stamp}'
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'legacy_setup_log.txt').write_text(setup_log,encoding='utf-8')
    dump_json(directory/'predictor_names.json',list(X.columns))
    manifest={'protocol_id':cfg['protocol_id'], 'status':'RUNNING',
              'mode':args.mode,'scientific_results_for_paper':False,
              'non_protocol_fast_override':smoke,'candidate_limit_per_model':args.candidate_limit,
              'outer_repetition':args.repeat,'outer_fold':args.outer_fold,
              'environment':environment_info(), 'protocol_sha256_lf':PROTOCOL_SHA256_LF,
              'source_cohort':cohort_meta,
              'runner_sha256':file_hash(Path(__file__)),
              'requirements_snapshot_sha256':file_hash(STUDY/'configs'/'environment_v2_requirements.txt')
                    if (STUDY/'configs'/'environment_v2_requirements.txt').is_file() else None,
              'explicit_patient_barcode_verification':False,
              'explanations':'NOT YET IMPLEMENTED; metric spec requires separate freeze',
              'bootstraps':'NOT RUN; conditional/full-learning uncertainty separate',
              'warnings_policy':'Captured and saved, not silently ignored.'}
    dump_json(directory/'run_manifest.json',manifest)
    all_assigned=[]
    for rep in range(1,6):
        foldids=np.zeros(len(y),dtype=int)
        for fold,(tr,te) in enumerate(outer_folds(y,cfg,rep),start=1):
            foldids[te]=fold
        demand(np.all(foldids>0),'Missing outer assignment.')
        all_assigned.append(pd.DataFrame({'row_index':np.arange(len(y)),'repeat':rep,
                                          'outer_fold':foldids}))
    pd.concat(all_assigned,ignore_index=True).to_csv(directory/'outer_fold_assignments.csv',index=False)
    chosen = outer_folds(y,cfg,args.repeat)[args.outer_fold-1]
    train,test=chosen
    summary_rows=[]
    predictions=[]
    completed=[]
    started=time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            for name in MODEL_NAMES:
                print(f'RUNNING NON-PAPER {args.mode}: {name}; '
                      f'{min(args.candidate_limit, len(cfg["models"][name]["candidates"]))} candidate(s), 5 inner folds...',flush=True)
                t0=time.perf_counter()
                result=train_one_outer(name,cfg,X,y,train,test,args.repeat,args.outer_fold,
                                       args.candidate_limit,smoke,directory,attributes)
                result['summary']['elapsed_seconds']=time.perf_counter()-t0
                summary_rows.append(result['summary'])
                predictions.append(result['predictions'])
                completed.append(name)
                save_partial(directory,predictions,summary_rows,completed)
                dump_json(directory/'run_manifest.json',dict(manifest, models_completed=completed))
                print(f'COMPLETED {name}: {result["summary"]["elapsed_seconds"]:.1f}s',flush=True)
        p=pd.concat(predictions,ignore_index=True)
        for name in MODEL_NAMES:
            subset=p[p.model.eq(name)]
            demand(len(subset)==len(test) and subset.row_index.is_unique,
                   f'Prediction coverage invalid for {name}.')
            demand(np.array_equal(np.sort(subset.row_index.to_numpy()),np.sort(test)),
                   f'Held-out rows differ between models: {name}.')
        dump_json(directory/'run_manifest.json',dict(manifest,status='NON_PAPER_COMPLETE',
                    models_completed=completed,elapsed_seconds=time.perf_counter()-started,
                    output_roles=['oof_predictions_NON_PAPER.csv', 'heldout_fold_metrics_NON_PAPER.csv']))
        print(f'NON-PAPER {args.mode.upper()} PASS: four models share the same held-out fold. '
              f'Outputs: {directory}',flush=True)
    except Exception as error:
        dump_json(directory/'run_manifest.json',dict(manifest,status='ERROR',
                    models_completed=completed,error=str(error),
                    elapsed_seconds=time.perf_counter()-started))
        raise


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        raise SystemExit(1)
