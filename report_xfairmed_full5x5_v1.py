"""Read-only source analysis for the completed XFAIR-MED 5x5 full-candidate NON-PAPER run.

Writes only aggregate CSV / Markdown tables to a separate output directory.
Does not train, deserialize joblib models, change the run, bootstrap, or claim
full DF/AMF/EXL/XCFS; OOF repetitions are correlated views of 705 observations.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

METRICS = ('balanced_accuracy', 'AUROC', 'ILC_recall', 'IDC_specificity',
           'accuracy', 'ILC_average_precision', 'Brier', 'log_loss')


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def fmt(x, digits=4):
    return 'N/A' if x is None or pd.isna(x) else f'{float(x):.{digits}f}'


def run(root: Path, run_dir: Path, out_dir: Path) -> None:
    root = root.resolve(strict=True)
    study = root / 'studies' / 'tcga_brca_xai_revision'
    scripts = study / 'scripts'
    run_dir = run_dir.resolve(strict=True)
    out_dir = out_dir.resolve()
    require(run_dir.parent == (study / 'runs').resolve(),
            'Run directory must be a direct child of this study runs directory.')
    require(run_dir.name.startswith('v2_unified_resumable_NON_PAPER_'),
            'Run directory is not a v2 non-paper scheduler run.')
    require(out_dir != run_dir and run_dir not in out_dir.parents,
            'Never write the analysis inside the immutable training run.')
    sys.path.insert(0, str(scripts))
    import run_unified_v2 as runner
    import run_resumable_nested_v2_repair01 as scheduler
    from oof_scientific_audit_adapter_v2 import EXPECTED_MODELS, prepare_scientific_oof

    cfg = runner.load_frozen_protocol(runner.PROTOCOL_FILE)
    runner.demand_locked_environment()
    X, y, audit_labels, provenance, _ = runner.load_cohort(cfg, root, None)
    require(len(y) == 705 and X.shape == (705, 1930), 'Unexpected cohort dimensions.')
    require(len(audit_labels.columns) == 9, 'Expected nine audited attributes.')

    progress = json.loads((run_dir / 'progress.json').read_text(encoding='utf-8'))
    require(progress['status'] == 'COMPLETE_5X5_NON_PAPER', 'Not a completed full 5x5 run.')
    require(progress['units_complete'] == progress['units_planned'] == 100,
            'The 100 paired model-fold units were not all completed.')
    require(progress['is_full_frozen_5x5_outer_schedule'] is True,
            'Run manifest does not identify full 5x5 schedule.')
    identity = scheduler.read_sealed(run_dir / 'immutable_run_identity.json')
    require(identity['mode'] == 'NON_PAPER_ONLY', 'Unexpected release mode.')
    require(identity['candidate_limit_per_model'] == 32, 'Not the frozen full candidate banks.')
    require(identity['repetitions'] == 5 and identity['outer_folds_per_repetition'] == 5,
            'Not the frozen 5x5 schedule.')
    require(identity['smoke_overrides'] is False, 'Smoke caps were applied.')
    require(identity['model_names'] == list(EXPECTED_MODELS), 'Model families changed.')
    require(identity['runners_sha256']['scheduler'] == scheduler.sha_file(Path(scheduler.__file__)),
            'Scheduler code differs from saved full-run manifest.')
    require(identity['runners_sha256']['base_runner'] == scheduler.sha_file(Path(runner.__file__)),
            'Base runner code differs from saved full-run manifest.')
    require(identity['protocol_sha256_lf'] == runner.canonical_protocol_hash(runner.PROTOCOL_FILE),
            'Frozen protocol differs from the training run.')
    require(identity['data_provenance'] == provenance, 'Cohort provenance differs from the training run.')
    require(json.loads((run_dir / 'predictor_names.json').read_text(encoding='utf-8')) == list(X.columns),
            'Training feature order differs from the reloaded dataset.')

    source_path = run_dir / 'oof_predictions_COMPLETE_NON_PAPER.csv'
    require(source_path.is_file(), 'Complete OOF file is missing.')
    oof = pd.read_csv(source_path)
    require(len(oof) == 705 * 4 * 5, 'Expected 14,100 OOF records.')
    require(not oof.duplicated(['repeat', 'model', 'row_index']).any(), 'Duplicate OOF key.')

    # Verify the sealed refit prediction bundles and all 32/15 selected search budgets,
    # without loading serialized models or doing any new fitting.
    refit_frames = []
    for rep in range(1, 6):
        for fold, (_, test) in enumerate(runner.outer_folds(y, cfg, rep), start=1):
            for model in EXPECTED_MODELS:
                bundle = run_dir / f'repeat_{rep:02d}' / f'outer_fold_{fold:02d}' / model / 'refit_complete'
                saved, summary = scheduler.check_refit_bundle(bundle, model, rep, fold, test, X, y, cfg)
                expected_bank_size = len(cfg['models'][model]['candidates'])
                require(summary['candidates_evaluated'] == expected_bank_size and
                        summary['inner_folds'] == 5, f'Candidate budget mismatch: {rep}/{fold}/{model}')
                refit_frames.append(saved)
    pd.testing.assert_frame_equal(oof.reset_index(drop=True),
                                  pd.concat(refit_frames, ignore_index=True).reset_index(drop=True),
                                  check_dtype=False, atol=1e-13, rtol=1e-13)
    print('FULL 5x5 INTEGRITY PASS: 100 sealed refits, complete frozen search banks, 14,100 OOF rows')

    baseline = pd.concat([pd.DataFrame({'row_index': np.arange(len(y)), 'y_true': y}),
                          audit_labels.reset_index(drop=True)], axis=1)
    prepared = prepare_scientific_oof(oof, baseline, list(audit_labels.columns),
                                      repeats=(1, 2, 3, 4, 5))
    require(prepared['full_five_repeats'] and prepared['n_predictions'] == 14100,
            'Scientific adapter did not accept the five repeated OOF views.')
    print('SCIENTIFIC ADAPTER PASS: 5 paired repetitions, frozen subgroup eligibility, MIS/PP/RP')

    repeat_rows = []
    for rep in range(1, 6):
        for model in EXPECTED_MODELS:
            sub = oof[(oof['repeat'] == rep) & (oof['model'] == model)].sort_values('row_index')
            require(len(sub) == len(y) and
                    np.array_equal(sub['row_index'].to_numpy(dtype=int), np.arange(len(y))) and
                    np.array_equal(sub['y_true'].to_numpy(dtype=int), y),
                    f'OOF label/index problem in repeat {rep}, model {model}.')
            repeat_rows.append({'repeat': rep, 'model': model,
                                **runner.score_metrics(y, sub['probability_ILC'].to_numpy(float))})
    repeat_perf = pd.DataFrame(repeat_rows)
    summary_rows = []
    for model in EXPECTED_MODELS:
        rows = repeat_perf[repeat_perf.model == model]
        record = {'model': model, 'n_independent_observation_indices':len(y),
                  'n_correlated_repeat_views':5}
        for metric in METRICS:
            record[metric + '_mean'] = float(rows[metric].mean())
            record[metric + '_sd_across_repeats_descriptive'] = float(rows[metric].std(ddof=1))
        summary_rows.append(record)
    model_summary = pd.DataFrame(summary_rows)

    contrasts = []
    for a, b in combinations(EXPECTED_MODELS, 2):
        left = repeat_perf[repeat_perf.model == a].set_index('repeat')
        right = repeat_perf[repeat_perf.model == b].set_index('repeat')
        for metric in METRICS:
            d = left[metric].to_numpy() - right[metric].to_numpy()
            contrasts.append({'model_a':a, 'model_b':b, 'metric':metric,
                              'mean_a_minus_b':float(d.mean()),
                              'sd_across_repeats_descriptive':float(d.std(ddof=1)),
                              'repeat_differences_json':json.dumps([float(z) for z in d]),
                              'n_positive_repeats':int((d > 0).sum()),
                              'n_negative_repeats':int((d < 0).sum()),
                              'n_zero_repeats':int((d == 0).sum()),
                              'inferential_status':'DESCRIPTIVE_ONLY_CORRELATED_REPEATS'})

    fairness_rows = []
    for item in prepared['metric_rows']:
        fairness_rows.append({'model':item['model'],
                              'audited_attribute':item['audited_attribute'],
                              'metric':item['metric'],
                              'mean_across_5_repeats':item['value_mean_repeats'],
                              'status':item['status'],
                              'n_valid_repeats':item['n_valid_repeats'],
                              'n_total_repeats':item['n_total_repeats'],
                              'n_frozen_required_groups':item['n_frozen_required_groups'],
                              'frozen_required_groups_json':json.dumps(item['frozen_required_groups']),
                              'repeat_details_json':json.dumps(item['repeat_details'])})
    fairness = pd.DataFrame(fairness_rows)

    groups = []
    for attr, entry in prepared['support_manifest']['attributes'].items():
        for group in entry['groups']:
            groups.append({'audited_attribute':attr, **group})
    support = pd.DataFrame(groups)
    support['warnings'] = support['warnings'].map(json.dumps)

    out_dir.mkdir(parents=True, exist_ok=True)
    repeat_perf.to_csv(out_dir / 'performance_by_repeat.csv', index=False)
    model_summary.to_csv(out_dir / 'performance_summary.csv', index=False)
    pd.DataFrame(contrasts).to_csv(out_dir / 'paired_model_contrasts_descriptive.csv', index=False)
    fairness.to_csv(out_dir / 'fairness_PP_RP_5x5.csv', index=False)
    support.to_csv(out_dir / 'frozen_subgroup_support.csv', index=False)
    mis = prepared['cohort_mis']
    (out_dir / 'cohort_MIS.json').write_text(json.dumps(mis, indent=2), encoding='utf-8')

    hdr = ['# XFAIR-MED 5×5 full-search empirical analysis', '',
           '**Status:** FULL-SEARCH 5×5 COMPUTATION COMPLETE; NON-PAPER SCIENTIFIC RELEASE PENDING.',
           '**Population:** 705 observation indices, not independently verified patient identifiers.',
           '**Design:** 5 correlated OOF repetitions × 5 outer folds × 4 models; 100 refitted outer models.',
           '**Limitation:** No EXL, DF/AMF composite, full XCFS, validated 95% CI, or significance claims.', '',
           '## Predictive performance (mean across five OOF repetitions)', '',
           '| Model | Balanced accuracy | AUROC | ILC recall | Brier (lower better) |',
           '|---|---:|---:|---:|---:|']
    for item in summary_rows:
        hdr.append('| ' + item['model'] + ' | ' + ' | '.join(fmt(item[k + '_mean']) for k in
                   ('balanced_accuracy','AUROC','ILC_recall','Brier')) + ' |')
    hdr += ['', 'Per-repetition values and descriptive across-repetition SDs are in the CSV files.',
            'These five scores share the same original observations and are **not five independent cohorts**.',
            '', '## Data association', '', f"Global cohort MIS: {fmt(mis['value'])}; status {mis['status']}.",
            '', '## Supported PP/RP scope', '',
            f"Valid model–attribute–metric comparisons across all five repeats: {int((fairness.status == 'VALID_ALL_REPEATS').sum())}/{len(fairness)}.",
            'Undefined comparisons are N/A, never parity=1.',
            '', '| Audit attribute | Eligible groups |', '|---|---|']
    for attr, item in prepared['support_manifest']['attributes'].items():
        hdr.append(f"| {attr} | {', '.join(item['eligible_groups']) or 'None'} |")
    hdr += ['', '## Interpretation', '',
            'PP is balanced-accuracy parity; RP is parity in mean absolute probability residuals.',
            'A high parity score is not proof of clinical fairness, explanation fidelity or causality.',
            'Paired contrasts are descriptive and have no independence-based p-values.',
            'Do not treat the NON-PAPER label as full scientific release approval.', '']
    (out_dir / 'XAI_5x5_empirical_results.md').write_text('\n'.join(hdr), encoding='utf-8')
    print('\nFIVE-REPEAT PERFORMANCE (mean across OOF repetition; descriptive)')
    for item in summary_rows:
        print(f"{item['model']:21s} bal_acc={item['balanced_accuracy_mean']:.4f} "
              f"AUROC={item['AUROC_mean']:.4f} ILC_recall={item['ILC_recall_mean']:.4f} "
              f"Brier={item['Brier_mean']:.4f}")
    print(f"COHORT MIS: {fmt(mis['value'])} ({mis['status']})")
    print(f"FAIRNESS: {(fairness.status == 'VALID_ALL_REPEATS').sum()}/{len(fairness)} "
          'model-attribute-metric comparisons valid in every repetition')
    print(f'RESULTS WRITTEN OUTSIDE RUN DIRECTORY: {out_dir}')
    print('FULL 5x5 READ-ONLY EMPIRICAL PERFORMANCE AND PP/RP ANALYSIS PASS')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', type=Path, default=Path.cwd())
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, default=Path('studies/tcga_brca_xai_revision/reports/xai_full5x5_20261027'))
    a = ap.parse_args()
    run(a.repo_root, a.run_dir, a.out_dir)


if __name__ == '__main__':
    main()
