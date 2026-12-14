
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path("datasets/raw/brca_data_w_subtypes.csv")

def load_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_columns(df: pd.DataFrame) -> None:
    print("\nColumns:")
    for col in df.columns:
        print(col)


def inspect_possible_targets(df: pd.DataFrame) -> None:
    """Inspect exact candidate target and clinical audit columns."""

    candidate_cols = [
        "histological.type",
        "vital.status",
        "PR.Status",
        "ER.Status",
        "HER2.Final.Status",
    ]

    print("\nCandidate target or audited-attribute columns:")

    for col in candidate_cols:
        if col not in df.columns:
            print("\n" + "=" * 80)
            print(f"Column not found: {col}")
            continue

        print("\n" + "=" * 80)
        print(f"Column: {col}")
        print(f"Missing: {df[col].isna().sum()} / {len(df)}")
        print(df[col].value_counts(dropna=False))


def define_target_ilc_vs_idc(df: pd.DataFrame) -> pd.DataFrame:
    """Use an existing toy target, otherwise derive IDC/ILC from histology."""

    df = df.copy()

    if "target_ilc" in df.columns:
        target = pd.to_numeric(df["target_ilc"], errors="coerce")

        if target.isna().any() or not target.isin([0, 1]).all():
            raise ValueError(
                "Existing target_ilc must contain only 0 (IDC) and 1 (ILC)."
            )

        df["target_ilc"] = target.astype(int)

        print("\nUsing existing target: target_ilc")
        print("0 = IDC; 1 = ILC")
        print(df["target_ilc"].value_counts())

        return df

    target_col = "histological.type"

    target_map = {
        "infiltrating ductal carcinoma": 0,
        "infiltrating lobular carcinoma": 1,
    }

    df = df[df[target_col].isin(target_map)].copy()
    df["target_ilc"] = df[target_col].map(target_map).astype(int)

    print("\nDefined target: target_ilc")
    print("0 = infiltrating ductal carcinoma / IDC")
    print("1 = infiltrating lobular carcinoma / ILC")
    print(df["target_ilc"].value_counts())

    return df

def summarize_feature_blocks(df: pd.DataFrame) -> None:
    """Summarize available feature blocks by column prefix."""

    feature_blocks = {
        "rna_expression": [c for c in df.columns if c.startswith("rs_")],
        "copy_number": [c for c in df.columns if c.startswith("cn_")],
        "mutation": [c for c in df.columns if c.startswith("mu_")],
        "protein": [c for c in df.columns if c.startswith("pp_")],
     }

    print("\nFeature block summary:")
    for block_name, cols in feature_blocks.items():
        print(f"{block_name}: {len(cols)} features")

def get_leakage_features(df: pd.DataFrame) -> list[str]:
    """Identify direct leakage features to remove from leakage-safe panels.

    These include direct ILC-associated CDH1/E-cadherin markers and direct
    mutation columns used to define molecular audit groups.
    """

    leakage_candidates = [
        # Direct ILC/CDH1/E-cadherin biology
        "rs_CDH1",
        "cn_CDH1",
        "mu_CDH1",
        "pp_E.Cadherin",

        # Direct mutation-status audit definitions
        "mu_TP53",
        "mu_PIK3CA",
        "mu_GATA3",
    ]

    leakage_features = [
        col for col in leakage_candidates
        if col in df.columns
    ]

    print("\nDirect leakage features:")
    if leakage_features:
        for col in leakage_features:
            print(col)
    else:
        print("None found")

    return leakage_features

def define_predictor_panels(
    df: pd.DataFrame,
    leakage_features: list[str],
) -> dict[str, list[str]]:
    """Define predictor panels for the ILC vs IDC classification task."""

    omics_features = [
        col for col in df.columns
        if col.startswith(("rs_", "cn_", "mu_", "pp_"))
    ]

    omics_leakage_safe = [
        col for col in omics_features
        if col not in leakage_features
    ]

    panels = {
        "omics_full": omics_features,
        "omics_leakage_safe": omics_leakage_safe,
    }

    print("\nPredictor panels:")
    for panel_name, cols in panels.items():
        print(f"{panel_name}: {len(cols)} features")

    return panels

def clean_status_column(series: pd.Series) -> pd.Series:
    """Clean receptor-status columns into Positive, Negative, or Unknown."""

    cleaned = series.copy()

    cleaned = cleaned.replace({
        "Positive": "Positive",
        "Negative": "Negative",
        "Equivocal": "Unknown",
        "Indeterminate": "Unknown",
        "Not Available": "Unknown",
        "Not Performed": "Unknown",
        "Performed but Not Available": "Unknown",
    })

    cleaned = cleaned.fillna("Unknown")

    return cleaned

def add_mutation_audit_attribute(
    df: pd.DataFrame,
    source_col: str,
    output_col: str,
    mutated_label: str,
    wildtype_label: str,
) -> tuple[pd.DataFrame, bool]:
    """Create a binary mutation-status audit attribute."""

    if source_col not in df.columns:
        print(f"\nSkipping {output_col}: {source_col} not found")
        return df, False

    mutation_values = pd.to_numeric(df[source_col], errors="coerce").fillna(0)

    df[output_col] = np.where(
        mutation_values > 0,
        mutated_label,
        wildtype_label,
    )

    print(f"\nCreated molecular audit attribute: {output_col}")
    print(df[output_col].value_counts(dropna=False))

    return df, True


def add_low_quantile_audit_attribute(
    df: pd.DataFrame,
    source_col: str,
    output_col: str,
    low_label: str,
    not_low_label: str,
    quantile: float = 0.25,
) -> tuple[pd.DataFrame, bool, float | None]:
    """Create a low-expression or low-copy-number audit attribute."""

    if source_col not in df.columns:
        print(f"\nSkipping {output_col}: {source_col} not found")
        return df, False, None

    values = pd.to_numeric(df[source_col], errors="coerce")

    if values.notna().sum() == 0:
        print(f"\nSkipping {output_col}: {source_col} has no numeric values")
        return df, False, None

    threshold = float(values.quantile(quantile))

    df[output_col] = np.where(
        values.isna(),
        "Unknown",
        np.where(values <= threshold, low_label, not_low_label),
    )

    print(f"\nCreated molecular audit attribute: {output_col}")
    print(f"{source_col} q{quantile:.2f} threshold = {threshold:.6f}")
    print(df[output_col].value_counts(dropna=False))

    return df, True, threshold


def define_audited_attributes(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Define clinical and molecular audit attributes."""

    df = df.copy()
    existing_audits = [
        col for col in df.columns
        if col.startswith("audit_")
    ]

    if existing_audits:
        print("\nUsing pre-existing audit metadata from the toy cohort:")
        for attr in existing_audits:
            print(f"\n{attr}")
            print(df[attr].value_counts(dropna=False))

        return df, existing_audits

    df["audit_ER_Status"] = clean_status_column(df["ER.Status"])
    df["audit_PR_Status"] = clean_status_column(df["PR.Status"])
    df["audit_HER2_Final_Status"] = clean_status_column(
        df["HER2.Final.Status"]
    )

    audited_attributes = [
        "audit_ER_Status",
        "audit_PR_Status",
        "audit_HER2_Final_Status",
    ]

    molecular_attributes_added = []

    df, added = add_mutation_audit_attribute(
        df=df,
        source_col="mu_TP53",
        output_col="audit_TP53_mut_status",
        mutated_label="TP53_mut",
        wildtype_label="TP53_WT",
    )
    if added:
        audited_attributes.append("audit_TP53_mut_status")
        molecular_attributes_added.append("audit_TP53_mut_status")

    df, added = add_mutation_audit_attribute(
        df=df,
        source_col="mu_PIK3CA",
        output_col="audit_PIK3CA_mut_status",
        mutated_label="PIK3CA_mut",
        wildtype_label="PIK3CA_WT",
    )
    if added:
        audited_attributes.append("audit_PIK3CA_mut_status")
        molecular_attributes_added.append("audit_PIK3CA_mut_status")

    df, added = add_mutation_audit_attribute(
        df=df,
        source_col="mu_GATA3",
        output_col="audit_GATA3_mut_status",
        mutated_label="GATA3_mut",
        wildtype_label="GATA3_WT",
    )
    if added:
        audited_attributes.append("audit_GATA3_mut_status")
        molecular_attributes_added.append("audit_GATA3_mut_status")

    df, added = add_mutation_audit_attribute(
        df=df,
        source_col="mu_CDH1",
        output_col="audit_CDH1_mut_status",
        mutated_label="CDH1_mut",
        wildtype_label="CDH1_WT",
    )
    if added:
        audited_attributes.append("audit_CDH1_mut_status")
        molecular_attributes_added.append("audit_CDH1_mut_status")

    df, ecad_added, ecad_threshold = add_low_quantile_audit_attribute(
        df=df,
        source_col="pp_E.Cadherin",
        output_col="audit_ECadherin_low_status",
        low_label="Ecadherin_low_q25",
        not_low_label="Ecadherin_not_low",
        quantile=0.25,
    )
    if ecad_added:
        audited_attributes.append("audit_ECadherin_low_status")
        molecular_attributes_added.append("audit_ECadherin_low_status")

    # Composite CDH1/E-cadherin disruption proxy.
    # This is an audit stratum, not a predictor. Direct defining features are
    # removed from the leakage-safe predictor panel by get_leakage_features().
    disruption_signals = []

    if "mu_CDH1" in df.columns:
        cdh1_mut = (
            pd.to_numeric(df["mu_CDH1"], errors="coerce")
            .fillna(0)
            > 0
        )
        disruption_signals.append(cdh1_mut)

    if "cn_CDH1" in df.columns:
        cn_values = pd.to_numeric(df["cn_CDH1"], errors="coerce")
        if cn_values.notna().sum() > 0:
            cn_threshold = float(cn_values.quantile(0.25))
            cdh1_cn_low = cn_values <= cn_threshold
            disruption_signals.append(cdh1_cn_low)
            print(
                "\nCDH1 copy-number low q0.25 threshold "
                f"for disruption proxy = {cn_threshold:.6f}"
            )

    if "pp_E.Cadherin" in df.columns:
        ecad_values = pd.to_numeric(df["pp_E.Cadherin"], errors="coerce")
        if ecad_values.notna().sum() > 0:
            if ecad_threshold is None:
                ecad_threshold = float(ecad_values.quantile(0.25))

            ecad_low = ecad_values <= ecad_threshold
            disruption_signals.append(ecad_low)

    if disruption_signals:
        disruption_matrix = pd.concat(disruption_signals, axis=1)
        disrupted = disruption_matrix.any(axis=1)

        df["audit_CDH1_ECadherin_disruption_status"] = np.where(
            disrupted,
            "CDH1_Ecadherin_disrupted_proxy",
            "CDH1_Ecadherin_not_disrupted_proxy",
        )

        audited_attributes.append(
            "audit_CDH1_ECadherin_disruption_status"
        )
        molecular_attributes_added.append(
            "audit_CDH1_ECadherin_disruption_status"
        )

        print(
            "\nCreated molecular audit attribute: "
            "audit_CDH1_ECadherin_disruption_status"
        )
        print(
            df["audit_CDH1_ECadherin_disruption_status"]
            .value_counts(dropna=False)
        )

    print("\nAudited attributes:")
    for attr in audited_attributes:
        print("\n" + "=" * 80)
        print(attr)
        print(df[attr].value_counts(dropna=False))

    print("\nMolecular audit attributes added:")
    if molecular_attributes_added:
        for attr in molecular_attributes_added:
            print(attr)
    else:
        print("None")

    return df, audited_attributes

def inspect_audited_attribute_support(
    df: pd.DataFrame,
    audited_attributes: list[str],
    target_col: str = "target_ilc",
) -> None:
    """Inspect target distribution within each audited attribute."""

    print("\nAudited attribute support by target:")

    for attr in audited_attributes:
        print("\n" + "=" * 80)
        print(f"Audited attribute: {attr}")

        counts = pd.crosstab(df[attr], df[target_col])
        counts = counts.rename(columns={
            0: "IDC_0",
            1: "ILC_1",
        })

        counts["total"] = counts.sum(axis=1)
        counts["ILC_rate"] = counts["ILC_1"] / counts["total"]

        print(counts)

def flag_low_support_subgroups(
    df: pd.DataFrame,
    audited_attributes: list[str],
    target_col: str = "target_ilc",
    min_total: int = 35,
    min_class_count: int = 10,
) -> pd.DataFrame:
    """Flag audited subgroups with insufficient total or class-specific support."""

    rows = []

    for attr in audited_attributes:
        counts = pd.crosstab(df[attr], df[target_col])

        for group_name in counts.index:
            idc_count = counts.loc[group_name].get(0, 0)
            ilc_count = counts.loc[group_name].get(1, 0)
            total = idc_count + ilc_count

            rows.append({
                "audited_attribute": attr,
                "group": group_name,
                "IDC_count": int(idc_count),
                "ILC_count": int(ilc_count),
                "total": int(total),
                "ILC_rate": ilc_count / total if total > 0 else 0,
                "low_total_support": total < min_total,
                "low_class_support": min(idc_count, ilc_count) < min_class_count,
            })

    support_df = pd.DataFrame(rows)

    print("\nLow-support subgroup flags:")
    print(support_df)

    return support_df
