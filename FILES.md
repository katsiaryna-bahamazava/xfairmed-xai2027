# Where each result of the paper comes from

All result files are aggregate tables. `S` = `studies/tcga_brca_xai_revision/scripts/`.

| Paper | Result file(s) in `results/` | Script |
|---|---|---|
| Sect. 5.1, data layer, group sizes | `01_performance_and_support/frozen_subgroup_support.csv`, `cohort_MIS.json`, `bootstrap_support_warning_rates.csv` | `bootstrap_full5x5_paired_v1.py`, `report_xfairmed_full5x5_v1.py` |
| Table 7, predictive performance | `01_performance_and_support/performance_summary.csv`, `bootstrap_metric_intervals.csv`, `bootstrap_paired_model_differences.csv` | `bootstrap_full5x5_paired_v1.py` |
| Fig. 2, accuracy vs ERS | `04_cas_xcfs_uncertainty/CASU_MODELS.csv` (columns BA, ERS) | `S/make_fig_prediction_explanation.py` |
| Table 8, RAS (occlusion and SHAP) | `04_cas_xcfs_uncertainty/CASU_COMPARISONS.csv` (column ASS = RAS); SDs: `02_occlusion_permutation_tests/...HOLM.csv`, `03_shap_audit/SHAP4_ASS_24.csv` | `run_full5x5_oof_ass_ers_v1.py`, `S/run_xfairmed_shap_four_model_audit_v1.py` |
| Sect. 5.3, permutation tests (21 → 7 occlusion; 22 → 10 SHAP) | `02_occlusion_permutation_tests/ASS_JS_REAL_DATA_24_WITH_BOOTSTRAP_SD_AND_HOLM.csv`, `03_shap_audit/SHAP4_ASS_24.csv` | `ass_js_real_data_permutation_v1.py`, `S/run_xfairmed_shap_four_model_audit_v1.py` |
| Table 9, CAS | `04_cas_xcfs_uncertainty/CASU_COMPARISONS.csv` | `S/run_xfairmed_cas_uncertainty_v2.py` |
| Sect. 5.4, explainer agreement, sparsity, TreeSHAP | `06_explainer_comparison/*` | `S/run_xfairmed_treeshap_main_audit_v1.py` |
| Fig. 3a,b, RAS and CAS under both explainers | `04_cas_xcfs_uncertainty/CASU_COMPARISONS.csv` | `S/make_fig_cas_controls.py` |
| Table 10, fidelity | `07_fidelity/SHAP_VS_OCCLUSION_MATCHED_FIDELITY_SUMMARY.csv` and related files | `run_xfairmed_shap_occlusion_matched_real_v1.py`, `run_xfairmed_yeh_infidelity_real_v1.py` |
| Sect. 5.5, placebo controls | `05_cas_controls/PLACEBO_SUMMARY.csv`, `PLACEBO_SETTINGS.json` | `S/run_xfairmed_cas_placebo_v1.py` |
| Sect. 5.5 and Fig. 3c, dilution | `05_cas_controls/DILUTION.csv` | `S/run_xfairmed_cas_placebo_v1.py`, `S/make_fig_cas_controls.py` |
| Table 11, model profiles, XCFS, W | `04_cas_xcfs_uncertainty/CASU_MODELS.csv` | `S/run_xfairmed_cas_uncertainty_v2.py` |
| Table 12, paired differences | `04_cas_xcfs_uncertainty/CASU_PAIRS.csv` | `S/run_xfairmed_cas_uncertainty_v2.py` |
| Sect. 5.6, weights and aggregation | `04_cas_xcfs_uncertainty/CASU_WEIGHTS.csv`, `CASU_SUMMARY.json` | `S/run_xfairmed_cas_uncertainty_v2.py` |
| Table 13, support thresholds | `08_threshold_sensitivity/*` | `S/run_xfairmed_threshold_sensitivity_v1.py` |
| Sect. 4.2, selected hyperparameters | `09_selected_hyperparameters/SELECTED_HYPERPARAMETERS.csv` | `S/run_resumable_nested_v2_repair01.py` |
| Table 6, model configuration | `studies/tcga_brca_xai_revision/configs/model_protocol_v2.0.0.json` | — |
| Fig. 1 | `figures/xfairmed_fig1.tex` (compile with pdflatex) | — |

Note: `03_shap_audit/SHAP4_ASS_24.csv` comes from an earlier output of the SHAP audit script, which also reported a three-layer score; that score is not used in the paper and is not released. The paper's XCFS is in `04_cas_xcfs_uncertainty/CASU_MODELS.csv`.
