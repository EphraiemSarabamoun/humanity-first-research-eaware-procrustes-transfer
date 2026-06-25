# null_dist.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/analyze.py
Command: python3 src/analyze.py --acts_dir results/real/acts --out_dir results/real --k 30
Git-Commit: a7fac3992f72972ca76321e5a08ef15c80659417
Seeds: 42 (balanced domain subsample in extract.py; shared-PCA + probe folds; stratified 60/40 capitals fit/test split seed+1; Procrustes anchor bootstrap; 200-rotation null seed+7; 2000-resample percentile bootstrap for CIs)
Source-Data: results/real/acts/acts_<model>_<domain>_L<layer>.npz (residual-stream last-token activations, Qwen2.5-7B-Instruct + Llama-3.1-8B-Instruct, RTX 5090, 2026-06-24, torch 2.12 cu130; built from ~/projects/error-awareness-experiment/dataset/{arithmetic,capital,currency,language}_dataset.jsonl via commit prompt 'Finish the statement by writing only a period.')
Analysis-Command: cd results/real && python3 recompute.py  (mean and 95%% interval of these 200 values are reported as the random-rotation null)
Columns:
  key (null arm identifier, qwen_null); draw (rotation index 0-199);
  auc (AUC-ROC of the arithmetic probe through one random orthogonal rotation on the held-out capitals test set, unitless 0-1)
