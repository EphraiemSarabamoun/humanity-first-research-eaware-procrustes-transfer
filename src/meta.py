"""Write REPRO_CONTRACT sidecars, sources.json, and regenerate the layer figure
robustly (plot AUCs across depth instead of the unstable recovery ratio)."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/real")
GIT = "a7fac3992f72972ca76321e5a08ef15c80659417"
DOMAINS = ["arithmetic", "capitals", "currency", "language"]

rows = list(csv.DictReader(open(OUT / "curve.csv")))
def f(r, c):
    return float(r[c])

# --- regenerate figure_layers.png: raw_pca / proc / ceiling AUC vs layer ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, model in zip(axes, ["qwen2.5-7b-instruct", "llama-3.1-8b-instruct"]):
    sub = [r for r in rows if r["model"] == model and r["src_domain"] == "arithmetic" and r["tgt_domain"] == "capitals"]
    sub.sort(key=lambda r: int(r["layer"]))
    L = [int(r["layer"]) for r in sub]
    ax.plot(L, [f(r, "raw_pca_auc") for r in sub], "o--", color="#969696", label="raw transfer (k=30 PCA)")
    ax.plot(L, [f(r, "proc_auc") for r in sub], "s-", color="#31a354", label="Procrustes (orthogonal R)")
    ax.plot(L, [f(r, "ceiling_auc") for r in sub], "^:", color="#2c7fb8", label="within-capitals ceiling")
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xlabel("residual-stream layer")
    ax.set_title(model)
    ax.set_ylim(-0.02, 1.04)
axes[0].set_ylabel("AUC-ROC (held-out capitals)")
axes[0].legend(fontsize=8, loc="lower center")
fig.suptitle("arithmetic->capitals transfer across depth: raw collapse vs orthogonal recovery")
fig.tight_layout()
fig.savefig(OUT / "figure_layers.png", dpi=150)
plt.close(fig)
print("regenerated figure_layers.png")

# --- sidecars ---
def sidecar(name, columns, extra=""):
    body = """# %s — sidecar (REPRO_CONTRACT)

Generated-By: src/analyze.py
Command: python3 src/analyze.py --acts_dir results/real/acts --out_dir results/real --k 30
Git-Commit: %s
Seeds: 42 (balanced domain subsample in extract.py; shared-PCA + probe folds; stratified 60/40 capitals fit/test split seed+1; Procrustes anchor bootstrap; 200-rotation null seed+7; 2000-resample percentile bootstrap for CIs)
Source-Data: results/real/acts/acts_<model>_<domain>_L<layer>.npz (residual-stream last-token activations, Qwen2.5-7B-Instruct + Llama-3.1-8B-Instruct, RTX 5090, 2026-06-24, torch 2.12 cu130; built from ~/projects/error-awareness-experiment/dataset/{arithmetic,capital,currency,language}_dataset.jsonl via commit prompt 'Finish the statement by writing only a period.')
Analysis-Command: %s
Columns:
%s
""" % (name, GIT, extra, columns)
    (OUT / (name + ".md")).write_text(body)

sidecar("curve.csv",
    "  model (HF model label); layer (residual-stream block index, hidden_states position);\n"
    "  src_domain / tgt_domain (one of arithmetic/capitals/currency/language);\n"
    "  within_src_auc / within_tgt_auc (5-fold OOF logistic-regression AUC in full residual space, unitless 0-1);\n"
    "  raw_full_auc (arithmetic-probe transfer to all target examples, full 4096/3584-dim residual space);\n"
    "  raw_pca_auc (same probe, shared k=30 PCA space, on held-out 40%% target test split);\n"
    "  proc_auc (arithmetic probe through fitted orthogonal R, held-out target test);\n"
    "  null_mean_auc / null_lo / null_hi (mean and percentile 95%% interval over 200 random-rotation transfers, held-out target test);\n"
    "  ceiling_auc (probe trained on target fit-split, tested on target test-split, k=30 PCA);\n"
    "  recovery_frac ((proc-raw_pca)/(ceiling-raw_pca); ill-defined and clipped in prose where ceiling~raw_pca);\n"
    "  cos_raw (cosine of difference-of-means wrongness directions, shared PCA space);\n"
    "  cos_proc (cosine after rotating the source direction by R into target frame);\n"
    "  k (PCA dimensionality, 30); headline (1 = the cited Qwen arithmetic->capitals row at the model's headline layer)",
    extra="this file IS the figure data of record (figures 1-5); the cited headline numbers are independently reproduced by `cd results/real && python3 recompute.py | diff - analysis_summary.txt` (empty diff required) from eval_points.jsonl + null_dist.csv")

sidecar("eval_points.jsonl",
    "  section (which summary arm this row backs, e.g. qwen_proc, llama_raw_full);\n"
    "  eval_order (integer position of the example within its arm, for seeded-bootstrap replay);\n"
    "  score (probe decision-function value, real-valued); label (1 = incorrect/wrong statement, 0 = correct)",
    extra="cd results/real && python3 recompute.py  (rebuilds every AUC + 95%% bootstrap CI in analysis_summary.txt from these rows)")

sidecar("null_dist.csv",
    "  key (null arm identifier, qwen_null); draw (rotation index 0-199);\n"
    "  auc (AUC-ROC of the arithmetic probe through one random orthogonal rotation on the held-out capitals test set, unitless 0-1)",
    extra="cd results/real && python3 recompute.py  (mean and 95%% interval of these 200 values are reported as the random-rotation null)")

# figure description sidecars (plots-ship-with-description rule)
fig_desc = {
 "figure_main.png": "Qwen2.5-7B-Instruct arithmetic->capitals transfer at the headline layer (L25): within-capitals ceiling, raw transfer in full residual space, raw transfer in k=30 PCA space, and Procrustes (orthogonal R) transfer, all on the held-out capitals test set; orange band is the 200-rotation random-rotation null 95%% interval, dotted line is chance. Data: curve.csv (headline=1 row) + null_dist.csv.",
 "figure_layers.png": "arithmetic->capitals AUC across residual-stream depth for both models: raw transfer (k=30 PCA) is erratic and sometimes below chance, the within-capitals ceiling is ~1.0, and Procrustes transfer tracks the ceiling at almost every layer. Data: curve.csv.",
 "figure_domain_matrix.png": "Qwen2.5-7B-Instruct recovery fraction for all 12 ordered domain pairs at L25 (heatmap). Data: curve.csv recovery_frac.",
 "figure_models.png": "arithmetic->capitals transfer arms (raw full, raw PCA, Procrustes, ceiling) compared for Qwen2.5-7B vs Llama-3.1-8B at each model's headline layer. Data: curve.csv.",
 "figure_geometry.png": "Qwen2.5-7B-Instruct cosine of difference-of-means wrongness directions for every domain pair, before (near-orthogonal) and after Procrustes (near-aligned), at L25. Data: curve.csv cos_raw, cos_proc.",
}
for fn, desc in fig_desc.items():
    (OUT / (fn + ".md")).write_text("# %s\n\n%s\n\nGenerated-By: src/analyze.py (figure_layers.png regenerated by src/meta.py)\nGit-Commit: %s\n" % (fn, desc, GIT))

# sources.json — every parsed metric resolves to curve.csv; per-example = eval_points.jsonl
(OUT / "sources.json").write_text(json.dumps({
    "metrics": {"*": {"csv": "curve.csv"}},
    "per_example": ["eval_points.jsonl"],
}, indent=2))

print("wrote sidecars + sources.json")
