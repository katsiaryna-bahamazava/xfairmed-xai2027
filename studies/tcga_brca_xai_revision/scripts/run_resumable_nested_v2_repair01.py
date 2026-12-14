"""Checkpointed, restart-safe *NON-PAPER* XFAIR-MED v2 nested-CV scheduler.

One checkpoint per (repetition, outer fold, model, candidate, inner fold),
plus an atomic refit artifact bundle per (repetition, outer fold, model).
This runner NEVER enables definitive scientific results, audit metric claims,
explanations or bootstrap confidence intervals.

Use --run-dir to resume an existing run; immutable run settings and all on-disk
checkpoints are validated before reuse. The --max-new-fits budget limits new
fit calls per invocation; it does NOT change the frozen experimental design.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load_runner():
    source = HERE / 'run_unified_v2.py'
    spec = importlib.util.spec_from_file_location('xfm_unified_v2', source)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def now():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for part in iter(lambda: fh.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def canonical_json(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def index_digest(seq):
    return sha_bytes(canonical_json([int(i) for i in seq]))


def fail(condition: bool, reason: str):
    if not condition:
        raise RuntimeError(reason)


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='._writing_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path: Path, value):
    atomic_bytes(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode('utf-8') + b'\n')


def atomic_csv(path: Path, frame: pd.DataFrame):
    atomic_bytes(path, frame.to_csv(index=False, lineterminator='\n').encode('utf-8'))


def immutable_bytes(path: Path, contents: bytes):
    if path.exists():
        fail(path.read_bytes() == contents, f'PROVENANCE MISMATCH: {path}; refusing overwrite.')
    else:
        atomic_bytes(path, contents)


def sealed(value: dict) -> dict:
    payload = dict(value)
    payload['record_sha256'] = sha_bytes(canonical_json(value))
    return payload


def read_sealed(path: Path) -> dict:
    try:
        rec = json.loads(path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise RuntimeError(f'BROKEN CHECKPOINT: {path}: {exc}') from exc
    digest = rec.pop('record_sha256', None)
    fail(digest is not None and digest == sha_bytes(canonical_json(rec)),
         f'CORRUPT/TAMPERED checkpoint: {path}')
    return rec


def put_or_check(path: Path, record: dict):
    if path.exists():
        fail(read_sealed(path) == record, f'PROVENANCE CONFLICT at {path}')
    else:
        atomic_json(path, sealed(record))


class RunLock:
    def __init__(self, run_dir: Path):
        self.file = run_dir / '.scheduler.lock'
        self.owned = False

    def __enter__(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.file.open('x', encoding='utf-8') as f:
                json.dump({'pid': os.getpid(), 'started_utc': now(), 'host_pid_warning':
                           'Do not remove this lock while another scheduler is running.'}, f)
            self.owned = True
        except FileExistsError as exc:
            raise RuntimeError(f'RUN LOCKED: {self.file}. Ensure the other process stopped; '
                               'then remove the lock manually before resuming.') from exc
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.owned:
            self.file.unlink(missing_ok=True)


def split_rows(r, y, cfg, repeats: int, folds: int):
    frames = []
    for rep in range(1, repeats + 1):
        foldids = np.zeros(len(y), dtype=int)
        for idx, (_, te) in enumerate(r.outer_folds(y, cfg, rep), start=1):
            foldids[te] = idx
        fail(np.all(foldids > 0), 'Missing outer assignment')
        frames.append(pd.DataFrame({'row_index': np.arange(len(y)),
                                    'repeat': rep, 'outer_fold': foldids}))
    return pd.concat(frames, ignore_index=True)


def valid_record(r, cfg, name, rep, fold, candidate_idx, inner_idx,
                 candidate, seed, inner_seed, train_positions, valid_positions):
    return {
        'protocol': cfg['protocol_id'], 'model': name, 'repeat': rep, 'outer_fold': fold,
        'candidate_index': candidate_idx, 'inner_fold': inner_idx,
        'candidate_json': canonical_json(candidate).decode('ascii'),
        'fit_seed': seed, 'inner_seed': inner_seed,
        'fit_rows_sha256': index_digest(train_positions),
        'validation_rows_sha256': index_digest(valid_positions),
    }


def model_subdir(run_dir, rep, fold, name):
    return run_dir / f'repeat_{rep:02d}' / f'outer_fold_{fold:02d}' / name


def check_refit_bundle(bundle: Path, name: str, rep: int, fold: int,
                       test, X, y, cfg) -> tuple[pd.DataFrame, dict]:
    fail(bundle.is_dir(), f'Refit bundle missing: {bundle}')
    proof = read_sealed(bundle / 'bundle_manifest.json')
    fail((proof['model'], proof['repeat'], proof['outer_fold']) == (name, rep, fold),
         'Incorrect refit bundle provenance.')
    fail(proof['protocol_id'] == cfg['protocol_id'], 'Refit protocol mismatch.')
    fail(proof['heldout_row_digest'] == index_digest(test), 'Refit test rows changed.')
    for artifact, expected_hash in proof['files_sha256'].items():
        file = bundle / artifact
        fail(file.is_file() and sha_file(file) == expected_hash,
             f'Refit bundle file missing or modified: {file}')
    pred = pd.read_csv(bundle / 'heldout_predictions.csv')
    summary = json.loads((bundle / 'fold_metrics.json').read_text(encoding='utf-8'))
    fail(len(pred) == len(test) and
         np.array_equal(pred.row_index.to_numpy(dtype=int), np.asarray(test)),
         'Refit predicted row coverage mismatch.')
    fail(pred.model.eq(name).all() and pred['repeat'].eq(rep).all() and
         pred.outer_fold.eq(fold).all(), 'Refit identifiers mismatch.')
    fail(np.array_equal(pred.y_true.to_numpy(dtype=int), y[test]),
         'Refit true labels mismatch.')
    fail(np.isfinite(pred.probability_ILC.to_numpy(dtype=float)).all() and
         pred.probability_ILC.between(0, 1).all(), 'Refit invalid probabilities.')
    fail(np.array_equal(pred.y_pred.to_numpy(dtype=int),
                        (pred.probability_ILC.to_numpy() >= .5).astype(int)),
         'Refit decision threshold mismatch.')
    fail(summary['model'] == name and summary['repeat'] == rep and
         summary['outer_fold'] == fold, 'Refit summary mismatch.')
    fail(int(summary['retained_after_training_variance_filter']) <= X.shape[1],
         'Refit feature dimensions impossible.')
    return pred, summary


def write_refit_bundle(r, model_path, name, rep, fold, cfg, X, y, labels,
                       train, test, winner_idx, best_score, candidates, smoke,
                       mean_scores, scores) -> None:
    final = model_path / 'refit_complete'
    fail(not final.exists(), f'Refit output already exists: {final}')
    stage = Path(tempfile.mkdtemp(dir=model_path, prefix='._incomplete_refit_'))
    try:
        candidate = candidates[winner_idx]
        seed = r.stable_seed(cfg['protocol_id'], name, rep, fold, 'refit', winner_idx)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            fitted, weight_info = r.fit_pipeline(name, cfg['models'][name], candidate,
                                                  X.iloc[train], y[train], seed,
                                                  smoke=smoke)
            probs = r.probs_one(fitted, X.iloc[test])
        preds = pd.DataFrame({'row_index': test, 'model': name, 'repeat': rep,
                              'outer_fold': fold, 'y_true': y[test],
                              'y_pred': (probs >= .5).astype(int),
                              'probability_ILC': probs})
        preds = pd.concat([preds.reset_index(drop=True),
                           labels.iloc[test].reset_index(drop=True)], axis=1)
        atomic_csv(stage / 'heldout_predictions.csv', preds)
        medians = X.iloc[train].median(axis=0).to_numpy(dtype=float)
        keep = fitted.named_steps['variance'].get_support().astype(bool)
        fail(len(medians) == len(keep) == X.shape[1], 'Explanation coordinate mismatch.')
        np.save(stage / 'outer_training_medians.npy', medians)
        np.save(stage / 'original_feature_keep_mask.npy', keep)
        joblib.dump(fitted, stage / 'fitted_pipeline.joblib', compress=3)
        atomic_json(stage / 'selected_candidate.json', {
            'selected_candidate_index': winner_idx,
            'parameters': candidate,
            'candidate_mean_scores': [float(score) for score in mean_scores],
            'outer_fit_seed': seed,
            'train_only_class_weights': weight_info,
        })
        atomic_json(stage / 'fit_warnings.json', [
            {'category': w.category.__name__, 'message': str(w.message)} for w in captured])
        summary = {
            'model': name, 'repeat': rep, 'outer_fold': fold,
            'n_train': len(train), 'n_test': len(test),
            'candidates_evaluated': len(candidates),
            'inner_folds': 5,
            'best_inner_balanced_accuracy': float(best_score),
            'selected_candidate_index': winner_idx,
            'selected_parameters': json.dumps(candidate, sort_keys=True),
            'outer_fit_seed': seed,
            'outer_class_ratio': weight_info['fold_local_positive_weight_ratio'],
            'n_warnings_refit': len(captured),
            'retained_after_training_variance_filter': int(keep.sum()),
            'all_original_coordinates_preserved': True,
            **r.score_metrics(y[test], probs),
        }
        atomic_json(stage / 'fold_metrics.json', summary)
        names = sorted(p.name for p in stage.iterdir() if p.is_file())
        proof = {
            'protocol_id': cfg['protocol_id'], 'model': name,
            'repeat': rep, 'outer_fold': fold,
            'heldout_row_digest': index_digest(test),
            'files_sha256': {name: sha_file(stage / name) for name in names},
        }
        atomic_json(stage / 'bundle_manifest.json', sealed(proof))
        # Atomic rename on the same filesystem. A crash before this point leaves
        # an explicitly uncommitted temporary directory, never a valid refit.
        os.replace(stage, final)
    except Exception:
        # Preserve prior valid inner checkpoints; retry only the incomplete refit.
        shutil.rmtree(stage, ignore_errors=True)
        raise


def aggregate(r, run_dir: Path, cfg, X, y, repeats, folds, model_names):
    predictions, summaries, detail_rows = [], [], []
    incomplete = []
    for rep in range(1, repeats + 1):
        for fold, (tr, te) in enumerate(r.outer_folds(y, cfg, rep)[:folds], start=1):
            for name in model_names:
                part = model_subdir(run_dir, rep, fold, name)
                for f in sorted((part / 'inner').glob('candidate_*.json')):
                    rec = read_sealed(f)
                    detail_rows.append(rec)
                if (part / 'refit_complete').is_dir():
                    pred, summary = check_refit_bundle(part / 'refit_complete',
                                                        name, rep, fold, te, X, y, cfg)
                    predictions.append(pred)
                    summaries.append(summary)
                else:
                    incomplete.append((rep, fold, name))
    if detail_rows:
        atomic_csv(run_dir / 'inner_candidate_scores_PARTIAL_NON_PAPER.csv', pd.DataFrame(detail_rows))
    if predictions:
        all_preds = pd.concat(predictions, ignore_index=True)
        fail(not all_preds.duplicated(['repeat', 'model', 'row_index']).any(),
             'Repeated patient/row in within-repetition OOF predictions.')
        atomic_csv(run_dir / 'oof_predictions_PARTIAL_NON_PAPER.csv', all_preds)
        atomic_csv(run_dir / 'heldout_fold_metrics_PARTIAL_NON_PAPER.csv', pd.DataFrame(summaries))
    else:
        all_preds = None
    total = repeats * folds * len(model_names)
    state = ('PAUSED_NON_PAPER' if incomplete else
             'COMPLETE_5X5_NON_PAPER' if folds == 5 and repeats == 5 else
             'COMPLETE_SELECTED_REPEATS_NON_PAPER' if folds == 5 else
             'BOUNDED_PILOT_COMPLETE_NON_PAPER')
    if not incomplete and folds == 5:
        fail(all_preds is not None and len(all_preds) == len(y) * repeats * len(model_names),
             'Expected all 5 folds in each repetition before declaring full OOF.')
        for (rep, name), group in all_preds.groupby(['repeat', 'model']):
            fail(len(group) == len(y) and group.row_index.nunique() == len(y),
                 f'Incomplete OOF for repetition {rep}, model {name}.')
        atomic_csv(run_dir / 'oof_predictions_COMPLETE_NON_PAPER.csv', all_preds)
        atomic_csv(run_dir / 'heldout_fold_metrics_COMPLETE_NON_PAPER.csv', pd.DataFrame(summaries))
    status = {'status': state, 'updated_utc': now(), 'units_complete': total - len(incomplete),
              'units_planned': total, 'inner_candidate_fits_checkpointed': len(detail_rows),
              'is_full_frozen_5x5_outer_schedule': repeats == 5 and folds == 5,
              'incomplete_units': [{'repeat':rp,'fold':fd,'model':m} for rp,fd,m in incomplete],
              'warning': 'NON_PAPER only: no explanations or CIs; repeated OOF predictions are NOT independent patients.'}
    atomic_json(run_dir / 'progress.json', status)
    return status


def run_scheduler(r, cfg, X, y, attrs, provenance, run_dir, limit=1,
                  repeats=1, folds=1, max_new_fits=6, smoke=False,
                  model_names=None, hooks=None):
    """Run or resume one immutable non-paper configuration; hooks for testing only."""
    model_names = tuple(model_names or r.MODEL_NAMES)
    fail(model_names == tuple(r.MODEL_NAMES), 'All four models required for matched comparisons.')
    fail(not cfg['definitive_runs_enabled'], 'Definitive protocol status unexpectedly changed.')
    fail(1 <= repeats <= 5 and 1 <= folds <= 5, 'Only up to 5 x 5 outer folds supported.')
    fail(1 <= limit <= 32, 'Candidate limit must be 1..32.')
    fail(1 <= max_new_fits <= 10000, 'Specify finite positive fit budget.')
    for name in model_names:
        fail(len(cfg['models'][name]['candidates']) >= 1, 'Missing candidate bank.')
    run_dir = Path(run_dir)
    fail(re.fullmatch(r'[A-Za-z0-9_.-]+', run_dir.name) is not None,
         'Unsafe run folder name.')
    with RunLock(run_dir):
        immutable_settings = {
            'protocol_id': cfg['protocol_id'],
            'protocol_sha256_lf': r.canonical_protocol_hash(r.PROTOCOL_FILE),
            'data_provenance': provenance,
            'runners_sha256': {'scheduler':sha_file(Path(__file__)),
                               'base_runner':sha_file(HERE / 'run_unified_v2.py')},
            'environment': r.environment_info(),
            'requirements_snapshot_sha256': (
                sha_file(r.STUDY / 'configs' / 'environment_v2_requirements.txt')
                if (r.STUDY / 'configs' / 'environment_v2_requirements.txt').is_file() else None),
            'candidate_limit_per_model': limit,
            'repetitions': repeats,
            'outer_folds_per_repetition': folds,
            'model_names': list(model_names),
            'smoke_overrides': bool(smoke),
            'mode': 'NON_PAPER_ONLY',
        }
        put_or_check(run_dir / 'immutable_run_identity.json', immutable_settings)
        immutable_bytes(run_dir / 'predictor_names.json',
                        (json.dumps(list(X.columns), indent=2) + '\n').encode('utf-8'))
        immutable_bytes(run_dir / 'outer_fold_assignments.csv',
                        split_rows(r, y, cfg, repeats, folds).to_csv(index=False, lineterminator='\n').encode('utf-8'))
        new_fits, cached = 0, 0
        started = time.perf_counter()
        try:
            with threadpool_limits(limits=1):
                for rep in range(1, repeats + 1):
                    for fold, (train, test) in enumerate(r.outer_folds(y, cfg, rep)[:folds], start=1):
                        inner, inner_seed = r.inner_folds(y[train], cfg, rep, fold)
                        inner_rows = []
                        for ifold, (it, iv) in enumerate(inner, start=1):
                            for ix in train[iv]:
                                inner_rows.append({'row_index': int(ix), 'repeat': rep,
                                                   'outer_fold': fold, 'inner_fold': ifold})
                        p = run_dir / f'inner_splits_r{rep}_f{fold}.csv'
                        immutable_bytes(p, pd.DataFrame(inner_rows).to_csv(index=False, lineterminator='\n').encode('utf-8'))
                        for name in model_names:
                            part = model_subdir(run_dir, rep, fold, name)
                            inner_dir = part / 'inner'
                            inner_dir.mkdir(parents=True, exist_ok=True)
                            candidates = cfg['models'][name]['candidates'][:limit]
                            records = []
                            for ci, candidate in enumerate(candidates):
                                for ifold, (it, iv) in enumerate(inner, start=1):
                                    tr, va = train[it], train[iv]
                                    seed = r.stable_seed(cfg['protocol_id'], name, rep, fold, ifold, ci)
                                    expected = valid_record(r, cfg, name, rep, fold, ci, ifold,
                                                            candidate, seed, inner_seed, tr, va)
                                    chk = inner_dir / f'candidate_{ci:03d}_fold_{ifold:02d}.json'
                                    if chk.exists():
                                        record = read_sealed(chk)
                                        fail(all(record.get(k) == v for k, v in expected.items()),
                                             f'Checkpoint provenance does not match requested fit: {chk}')
                                        fail(np.isfinite(record['inner_balanced_accuracy']) and
                                             0 <= record['inner_balanced_accuracy'] <= 1,
                                             f'Invalid cached balanced accuracy: {chk}')
                                        cached += 1
                                    else:
                                        if new_fits >= max_new_fits:
                                            status = aggregate(r, run_dir, cfg, X, y, repeats, folds, model_names)
                                            print(f'PAUSED: new_fits={new_fits}, validated_cached={cached}, '
                                                  f'completed_model_folds={status["units_complete"]}/{status["units_planned"]}',flush=True)
                                            return status
                                        t0 = time.perf_counter()
                                        with warnings.catch_warnings(record=True) as captured:
                                            warnings.simplefilter('always')
                                            pipeline, weights = r.fit_pipeline(
                                                name, cfg['models'][name], candidate,
                                                X.iloc[tr], y[tr], seed, smoke=smoke)
                                            probs = r.probs_one(pipeline, X.iloc[va])
                                        value = float(balanced_accuracy_score(y[va], probs >= .5))
                                        record = dict(expected, inner_balanced_accuracy=value,
                                                      fit_IDC=weights['n_fit_IDC'],
                                                      fit_ILC=weights['n_fit_ILC'],
                                                      fit_class_ratio=weights['fold_local_positive_weight_ratio'],
                                                      validation_n=len(va), train_n=len(tr),
                                                      elapsed_seconds=time.perf_counter()-t0,
                                                      warnings=[{'category':w.category.__name__,
                                                                 'message':str(w.message)} for w in captured])
                                        atomic_json(chk, sealed(record))
                                        new_fits += 1
                                        print(f'CHECKPOINT r{rep}/f{fold} {name} '
                                              f'candidate {ci+1}/{len(candidates)} inner {ifold}/5 '
                                              f'score={value:.4f} total_new_fits={new_fits}',flush=True)
                                        if hooks:
                                            hooks('after_inner_commit', chk)
                                    records.append(record)
                            # REPAIR01: JSON checkpoints have sorted keys; freshly
                            # constructed records use insertion order. Freeze the
                            # original fresh-fit CSV schema to make resume hashes stable.
                            score_columns = list(expected) + [
                                'inner_balanced_accuracy', 'fit_IDC', 'fit_ILC',
                                'fit_class_ratio', 'validation_n', 'train_n',
                                'elapsed_seconds', 'warnings']
                            scores = pd.DataFrame(records)
                            fail(len(scores.columns) == len(score_columns) and
                                 set(scores.columns) == set(score_columns),
                                 'Inner checkpoint score-column schema mismatch.')
                            scores = scores.loc[:, score_columns].sort_values(
                                ['candidate_index', 'inner_fold'])
                            fail(len(scores) == len(candidates) * 5, 'Inner candidate score coverage incomplete.')
                            atomic_csv(part / 'inner_scores_NON_PAPER.csv', scores)
                            means = scores.groupby('candidate_index', sort=True).inner_balanced_accuracy.mean()
                            winner = int(means.idxmax())
                            chosen = candidates[winner]
                            expected_selection = {'winner_index':winner,
                                                  'best_inner_balanced_accuracy':float(means.loc[winner]),
                                                  'selected_candidate':chosen,
                                                  'scores_file_sha256':sha_file(part/'inner_scores_NON_PAPER.csv')}
                            put_or_check(part/'selection.json', expected_selection)
                            if (part / 'refit_complete').is_dir():
                                check_refit_bundle(part/'refit_complete', name, rep, fold, test, X, y, cfg)
                            else:
                                if new_fits >= max_new_fits:
                                    status = aggregate(r, run_dir, cfg, X, y, repeats, folds, model_names)
                                    print(f'PAUSED before refit: new_fits={new_fits}, '
                                          f'completed_model_folds={status["units_complete"]}/{status["units_planned"]}',flush=True)
                                    return status
                                write_refit_bundle(r, part, name, rep, fold, cfg,
                                                   X, y, attrs, train, test, winner,
                                                   means.loc[winner], candidates, smoke,
                                                   means.tolist(), scores)
                                new_fits += 1
                                check_refit_bundle(part/'refit_complete', name, rep, fold, test, X, y, cfg)
                                print(f'REFIT COMPLETE r{rep}/f{fold} {name}; new_fits={new_fits}',flush=True)
                                if hooks:
                                    hooks('after_refit_commit', part / 'refit_complete')
                status = aggregate(r, run_dir, cfg, X, y, repeats, folds, model_names)
                print(f'RUN {status["status"]}: new_fits={new_fits}; '
                      f'{status["units_complete"]}/{status["units_planned"]} model-folds.',flush=True)
                return status
        except Exception:
            # The last committed checkpoints/refit bundles survive errors.
            aggregate(r, run_dir, cfg, X, y, repeats, folds, model_names)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True,
                        help='Stable local run directory; use exactly the same directory to resume.')
    parser.add_argument('--candidate-limit',type=int,default=1,
                        help='Number of *first frozen* candidates per model (NON-PAPER).')
    parser.add_argument('--repeats',type=int,default=1,help='1..5 frozen outer repetitions.')
    parser.add_argument('--folds-per-repeat',type=int,default=1,
                        help='1..5 frozen outer folds/repetition.')
    parser.add_argument('--max-new-fits',type=int,default=6,
                        help='Hard cap on additional estimator fits this invocation, including refits.')
    parser.add_argument('--smoke',action='store_true',
                        help='Use speed caps for RF/XGB/MLP; NON-PAPER.')
    parser.add_argument('--plan',action='store_true',
                        help='Print fit counts without reading the cohort or fitting models.')
    args=parser.parse_args()
    r=load_runner()
    cfg=r.load_frozen_protocol(r.PROTOCOL_FILE)
    r.demand_locked_environment()
    if args.plan:
        r.demand(1 <= args.repeats <= 5 and 1 <= args.folds_per_repeat <= 5 and
                 1 <= args.candidate_limit <= 32, 'Invalid plan limits.')
        n_units = args.repeats * args.folds_per_repeat
        n_candidates = sum(min(args.candidate_limit, len(cfg['models'][m]['candidates']))
                           for m in r.MODEL_NAMES)
        print(f'NON-PAPER PLAN: units={n_units}, inner_fits={n_units * 5 * n_candidates}, '
              f'outer_refits={n_units * 4}, total_fits={n_units * (5*n_candidates + 4)}')
        print('NOT APPROVED FOR DEFINITIVE PAPER RESULTS; no training performed.')
        return
    X, y, labels, provenance, _=r.load_cohort(cfg, r.ROOT, None)
    print(f'COHORT VERIFIED: n={len(y)}, features={X.shape[1]}, '
          f'IDC={sum(y==0)}, ILC={sum(y==1)}',flush=True)
    safe_root = (r.STUDY / 'runs').resolve()
    selected_run = args.run_dir.resolve()
    fail(selected_run.parent == safe_root and
         selected_run.name.startswith('v2_unified_resumable_NON_PAPER_'),
         'Run directory must be studies/tcga_brca_xai_revision/runs/'
         'v2_unified_resumable_NON_PAPER_<name> (ignored by Git).')
    result = run_scheduler(r,cfg,X,y,labels,provenance,selected_run,
                           limit=args.candidate_limit,repeats=args.repeats,
                           folds=args.folds_per_repeat,max_new_fits=args.max_new_fits,
                           smoke=args.smoke)
    print(f'STATUS: {result["status"]}. Non-paper results only.',flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
