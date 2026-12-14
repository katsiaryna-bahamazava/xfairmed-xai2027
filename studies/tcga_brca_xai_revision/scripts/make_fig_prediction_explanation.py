"""Figure 2: held-out balanced accuracy against explanation robustness (ERS)
for the four models, under occlusion and under SHAP.

Input: results/04_cas_xcfs_uncertainty/CASU_MODELS.csv (aggregate, released).
Usage (from the repository root):
  python studies/tcga_brca_xai_revision/scripts/make_fig_prediction_explanation.py \
      --models results/04_cas_xcfs_uncertainty/CASU_MODELS.csv --out prediction_vs_explanation.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="results/04_cas_xcfs_uncertainty/CASU_MODELS.csv")
ap.add_argument("--out", default="prediction_vs_explanation.pdf")
a = ap.parse_args()

m = pd.read_csv(a.models)
occ = m[m.explainer == "occlusion"].set_index("model")
shp = m[m.explainer == "SHAP"].set_index("model")
names = ["LR", "RF", "XGBoost", "MLP"]

fig, ax = plt.subplots(figsize=(4.8, 3.3))
for n in names:
    x = occ.loc[n, "BA"]
    ax.plot([x, x], [occ.loc[n, "ERS"], shp.loc[n, "ERS"]], color="#8a99a8", lw=0.9, zorder=1)
ax.scatter(occ.loc[names, "BA"], occ.loc[names, "ERS"], s=70, marker="o",
           facecolor="#c3dae7", edgecolor="#254764", lw=1.3, zorder=3, label="Occlusion")
ax.scatter(shp.loc[names, "BA"], shp.loc[names, "ERS"], s=70, marker="D",
           facecolor="white", edgecolor="#9a5a1c", lw=1.3, zorder=3, label="SHAP")
for n in names:
    ax.annotate(n, (occ.loc[n, "BA"], min(occ.loc[n, "ERS"], shp.loc[n, "ERS"])),
                xytext=(6, -4), textcoords="offset points", fontsize=9, fontweight="semibold")
ax.set(xlim=(0.76, 0.88), ylim=(0.83, 1.005),
       xlabel="Held-out balanced accuracy", ylabel="Explanation robustness (ERS)")
ax.grid(True, alpha=0.25, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", fontsize=8, frameon=True)
fig.tight_layout()
fig.savefig(a.out, bbox_inches="tight", pad_inches=0.05)
print("wrote", a.out)
