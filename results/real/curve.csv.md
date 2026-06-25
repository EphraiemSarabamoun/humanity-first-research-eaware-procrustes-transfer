# curve.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/analyze.py
Command: python3 src/analyze.py --acts_dir results/real/acts --out_dir results/real --k 30
Git-Commit: a7fac3992f72972ca76321e5a08ef15c80659417
Seeds: 42 (balanced domain subsample in extract.py; shared-PCA + probe folds; stratified 60/40 capitals fit/test split seed+1; Procrustes anchor bootstrap; 200-rotation null seed+7; 2000-resample percentile bootstrap for CIs)
Source-Data: results/real/acts/acts_<model>_<domain>_L<layer>.npz (residual-stream last-token activations, Qwen2.5-7B-Instruct + Llama-3.1-8B-Instruct, RTX 5090, 2026-06-24, torch 2.12 cu130; built from ~/projects/error-awareness-experiment/dataset/{arithmetic,capital,currency,language}_dataset.jsonl via commit prompt 'Finish the statement by writing only a period.')
Analysis-Command: this file IS the figure data of record (figures 1-5); the cited headline numbers are independently reproduced by `cd results/real && python3 recompute.py | diff - analysis_summary.txt` (empty diff required) from eval_points.jsonl + null_dist.csv
Columns:
  model (HF model label); layer (residual-stream block index, hidden_states position);
  src_domain / tgt_domain (one of arithmetic/capitals/currency/language);
  within_src_auc / within_tgt_auc (5-fold OOF logistic-regression AUC in full residual space, unitless 0-1);
  raw_full_auc (arithmetic-probe transfer to all target examples, full 4096/3584-dim residual space);
  raw_pca_auc (same probe, shared k=30 PCA space, on held-out 40%% target test split);
  proc_auc (arithmetic probe through fitted orthogonal R, held-out target test);
  null_mean_auc / null_lo / null_hi (mean and percentile 95%% interval over 200 random-rotation transfers, held-out target test);
  ceiling_auc (probe trained on target fit-split, tested on target test-split, k=30 PCA);
  recovery_frac ((proc-raw_pca)/(ceiling-raw_pca); ill-defined and clipped in prose where ceiling~raw_pca);
  cos_raw (cosine of difference-of-means wrongness directions, shared PCA space);
  cos_proc (cosine after rotating the source direction by R into target frame);
  k (PCA dimensionality, 30); headline (1 = the cited Qwen arithmetic->capitals row at the model's headline layer)
