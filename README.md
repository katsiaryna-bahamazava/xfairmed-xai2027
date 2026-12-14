# XFAIR-MED: Auditing the Reliability of Explanations Across Patient Groups

Code and aggregate results for the paper

> K. Bahamazava, K. Crowley, R. O'Reilly. *XFAIR-MED: Auditing the Reliability of Explanations Across Patient Groups.* Submitted to xAI 2027.

XFAIR-MED audits a classifier at three layers (data, predictions, explanations) and compares the explanations of patient groups after adjusting for their class composition (composition-adjusted similarity, CAS). The case study classifies invasive lobular (ILC) versus invasive ductal (IDC) breast carcinoma in 705 TCGA-BRCA patients with four models (logistic regression, random forest, XGBoost, multilayer perceptron) and two explainers (occlusion and SHAP).

## What is in this repository

| Folder | Content |
|---|---|
| `studies/tcga_brca_xai_revision/scripts/` | Model training, explanation audit, CAS, controls, uncertainty, sensitivity and figure scripts |
| `studies/tcga_brca_xai_revision/configs/` | Frozen model protocol (hyperparameter grids, folds, seeds) and data provenance record |
| `studies/tcga_brca_model_agnostic_fairness/scripts/` | Data loading and leakage-feature definitions shared by all scripts |
| `*.py` (repository root) | Occlusion explanations and ERS, predictive-performance bootstrap, occlusion permutation tests, fidelity substudy |
| `results/` | **Aggregate** outputs behind every table and figure of the paper |
| `figures/` | Figure 1 (TikZ source) |

`FILES.md` maps every table and figure of the paper to the script and result file that produce it.

**Not included:** the input data, fitted models, and any patient-level output (per-patient attributions, predictions or interventions). Only aggregate tables are released.

## Data

The analyses use the processed TCGA-BRCA multi-omics table `brca_data_w_subtypes.csv` (705 patients; gene expression, copy number, somatic mutation and protein blocks), described in Christensen et al., *Bioinformatics* 38(15), 2022 (doi:10.1093/bioinformatics/btac405) and distributed as "BRCA Multi-Omics (TCGA)" on Kaggle (https://www.kaggle.com/datasets/samdemharter/brca-multiomics-tcga). The underlying data come from The Cancer Genome Atlas. Download the file yourself and place it at `datasets/raw/brca_data_w_subtypes.csv`. The expected SHA-256 is recorded in `studies/tcga_brca_xai_revision/configs/cohort_provenance_v2.0.0.json`.

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Running the analysis

Run all commands from the repository root. Each script lists its arguments with `--help`. The order is:

1. **Train the models** (nested cross-validation, 5 repetitions x 5 outer folds, 4 models):
   `studies/tcga_brca_xai_revision/scripts/run_resumable_nested_v2_repair01.py` (uses `run_unified_v2.py`). Writes fitted pipelines and held-out predictions to a local run folder (not released).
2. **Predictive performance, PP, RP and support** (Table 7, Section 5.1): `bootstrap_full5x5_paired_v1.py`, `report_xfairmed_full5x5_v1.py`.
3. **Occlusion explanations and ERS**: `run_full5x5_oof_ass_ers_v1.py`; occlusion permutation tests: `ass_js_real_data_permutation_v1.py`.
4. **SHAP explanations for the four models**: `studies/.../run_xfairmed_shap_four_model_audit_v1.py`; TreeSHAP check: `studies/.../run_xfairmed_treeshap_main_audit_v1.py`.
5. **CAS, XCFS, worst component, bootstrap uncertainty and weight sensitivity** (Tables 9, 11, 12): `studies/.../run_xfairmed_cas_uncertainty_v2.py`.
6. **Placebo and dilution controls** (Section 5.5, Fig. 3c): `studies/.../run_xfairmed_cas_placebo_v1.py`.
7. **Support-threshold sensitivity** (Table 13): `studies/.../run_xfairmed_threshold_sensitivity_v1.py`.
8. **Fidelity substudy** (Table 10): `run_xfairmed_shap_occlusion_matched_real_v1.py`, `run_xfairmed_yeh_infidelity_real_v1.py`.
9. **Figures**: `studies/.../make_fig_prediction_explanation.py` (Fig. 2) and `studies/.../make_fig_cas_controls.py` (Fig. 3). Both run directly on the released files in `results/`, without the data.

Some scripts and file names carry the label `NON_PAPER` (for example `oof_predictions_COMPLETE_NON_PAPER.csv`). It is an authorization gate of the internal development protocol, kept unchanged so that the file hashes still match; the results reported in the paper come from this run.

## Score definitions (as in the paper)

- AMF = (PP + PRb + RP) / 3
- CAS = min(1, expected distance / observed distance), expected distance from permutations of the group labels within each class
- EXL = (CAS + ERS) / 2
- XCFS = sqrt(AMF x EXL); the data layer (DF) is reported separately and is not part of XCFS

Some intermediate outputs of earlier versions used the name ASS for the raw attribution similarity; it is called RAS in the paper.

## Citation

If you use this code, please cite the paper above.

## License

Add a license before making the repository public (for example MIT for the code).
