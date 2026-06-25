"""analyze.py — Procrustes recovery analysis for error-awareness transfer.

Loads residual-stream activations (from extract.py), and for every
(model, layer, source_domain, target_domain) computes:
  - within-domain 5-fold OOF AUC (signal exists)
  - raw cross-domain transfer AUC in full residual space (the collapse)
  - raw transfer in shared k-PCA space, on a held-out target test split
  - Procrustes-recovered transfer: orthogonal R fit on class-centroid anchors
    from the target fit-split, applied to the held-out target test split
  - random-rotation null distribution (n_null orthogonal rotations)
  - within-target ceiling (train target-fit, test target-test)
  - cosine of difference-of-means wrongness directions, raw and post-Procrustes

Writes results/real/{curve.csv, eval_points.jsonl, null_dist.csv} + sidecars,
sources.json, analysis_summary.txt (via recompute.py), and figures.

Python 3.10 safe (no match, no X|Y annotations).
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAINS = ["arithmetic", "capitals", "currency", "language"]
MODELS = ["qwen2.5-7b-instruct", "llama-3.1-8b-instruct"]
K = 30          # shared PCA dims
N_NULL = 200    # random-rotation null draws
N_ANCHOR = 300  # bootstrap class centroids per class
ANCHOR_M = 20   # examples per centroid
SEED = 42


def load_acts(acts_dir, model, domain, layer):
    fn = acts_dir / ("acts_%s_%s_L%02d.npz" % (model, domain, layer))
    d = np.load(fn, allow_pickle=True)
    return d["X"].astype(np.float64), d["y"].astype(np.int64)


def list_layers(acts_dir, model):
    layers = set()
    for p in acts_dir.glob("acts_%s_arithmetic_L*.npz" % model):
        layers.add(int(p.stem.split("_L")[-1]))
    return sorted(layers)


def lr():
    return LogisticRegression(max_iter=2000, C=1.0)


def oof_auc(X, y, seed=SEED):
    Xs = StandardScaler().fit_transform(X)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_predict(lr(), Xs, y, cv=skf, method="decision_function")
    return roc_auc_score(y, scores), scores


def raw_transfer_full(Xa, ya, Xb, yb):
    sc = StandardScaler().fit(Xa)
    clf = lr().fit(sc.transform(Xa), ya)
    s = clf.decision_function(sc.transform(Xb))
    return roc_auc_score(yb, s), s


def shared_pca(Xa, Xb, k, seed=SEED):
    Xa_c = Xa - Xa.mean(0)
    Xb_c = Xb - Xb.mean(0)
    comb = np.vstack([Xa_c, Xb_c])
    pca = PCA(n_components=k, random_state=seed).fit(comb)
    s = pca.transform(comb).std(0) + 1e-8
    Za = pca.transform(Xa_c) / s
    Zb = pca.transform(Xb_c) / s
    return Za, Zb


def class_centroids(Z, y, cls, n_anchor, m, rng):
    idx = np.where(y == cls)[0]
    out = np.empty((n_anchor, Z.shape[1]))
    for i in range(n_anchor):
        pick = rng.choice(idx, size=min(m, len(idx)), replace=True)
        out[i] = Z[pick].mean(0)
    return out


def fit_procrustes(Za, ya, Zb_fit, yb_fit, n_anchor, m, rng):
    """Orthogonal R s.t. Za-coords @ R approx Zb-coords (anchor correspondence)."""
    Aanc = np.vstack([
        class_centroids(Za, ya, 0, n_anchor, m, rng),
        class_centroids(Za, ya, 1, n_anchor, m, rng),
    ])
    Banc = np.vstack([
        class_centroids(Zb_fit, yb_fit, 0, n_anchor, m, rng),
        class_centroids(Zb_fit, yb_fit, 1, n_anchor, m, rng),
    ])
    R, _ = orthogonal_procrustes(Aanc, Banc)  # Aanc @ R ~ Banc
    return R


def random_ortho(k, rng):
    M = rng.standard_normal((k, k))
    Q, Rm = np.linalg.qr(M)
    Q = Q * np.sign(np.diag(Rm))  # fix signs for a proper Haar-ish sample
    return Q


def diff_means_dir(X, y):
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    return d / (norm(d) + 1e-12)


def analyze_pair(Xa, ya, Xb, yb, k, seed):
    rng = np.random.default_rng(seed)
    res = {}
    # within-domain OOF
    res["within_src_auc"], src_oof = oof_auc(Xa, ya, seed)
    res["within_tgt_auc"], tgt_oof = oof_auc(Xb, yb, seed)
    # raw transfer full space
    res["raw_full_auc"], raw_full_scores = raw_transfer_full(Xa, ya, Xb, yb)
    # shared PCA space
    Za, Zb = shared_pca(Xa, Xb, k, seed)
    # stratified target split fit/test
    rng_split = np.random.default_rng(seed + 1)
    test_frac = 0.4
    fit_idx, test_idx = [], []
    for cls in (0, 1):
        ci = np.where(yb == cls)[0]
        ci = rng_split.permutation(ci)
        ntest = int(round(len(ci) * test_frac))
        test_idx.extend(ci[:ntest].tolist())
        fit_idx.extend(ci[ntest:].tolist())
    fit_idx = np.array(sorted(fit_idx)); test_idx = np.array(sorted(test_idx))
    Zb_fit, yb_fit = Zb[fit_idx], yb[fit_idx]
    Zb_test, yb_test = Zb[test_idx], yb[test_idx]
    # A-probe in PCA space (standardize within PCA space)
    sc_a = StandardScaler().fit(Za)
    clf_a = lr().fit(sc_a.transform(Za), ya)
    w = clf_a.coef_.ravel(); b = clf_a.intercept_[0]
    def a_score(Zpts):
        return sc_a.transform(Zpts) @ w + b
    # raw transfer in PCA space on held-out target test
    res["raw_pca_auc"] = roc_auc_score(yb_test, a_score(Zb_test))
    # Procrustes: B test mapped into A-coords via R^T, then A-probe
    R = fit_procrustes(Za, ya, Zb_fit, yb_fit, N_ANCHOR, ANCHOR_M, rng)
    proc_scores = a_score(Zb_test @ R.T)
    res["proc_auc"] = roc_auc_score(yb_test, proc_scores)
    # ceiling: train on target fit, test on target test (PCA space)
    sc_b = StandardScaler().fit(Zb_fit)
    clf_b = lr().fit(sc_b.transform(Zb_fit), yb_fit)
    ceil_scores = sc_b.transform(Zb_test) @ clf_b.coef_.ravel() + clf_b.intercept_[0]
    res["ceiling_auc"] = roc_auc_score(yb_test, ceil_scores)
    # null distribution
    rng_null = np.random.default_rng(seed + 7)
    null_aucs = []
    for _ in range(N_NULL):
        Rn = random_ortho(k, rng_null)
        null_aucs.append(roc_auc_score(yb_test, a_score(Zb_test @ Rn.T)))
    res["null_aucs"] = np.array(null_aucs)
    res["null_mean_auc"] = float(res["null_aucs"].mean())
    res["null_lo"], res["null_hi"] = [float(v) for v in np.percentile(res["null_aucs"], [2.5, 97.5])]
    # recovery fraction
    den = res["ceiling_auc"] - res["raw_pca_auc"]
    res["recovery_frac"] = (res["proc_auc"] - res["raw_pca_auc"]) / den if abs(den) > 1e-9 else float("nan")
    # cosines of wrongness directions
    da = diff_means_dir(Za, ya); db = diff_means_dir(Zb, yb)
    res["cos_raw"] = float(da @ db)
    res["cos_proc"] = float((da @ R) @ db)  # rotate A-dir by R into B-frame
    # stash per-example for headline export
    res["_export"] = {
        "within_src": (src_oof, ya), "within_tgt": (tgt_oof, yb),
        "raw_full": (raw_full_scores, yb),
        "raw_pca": (a_score(Zb_test), yb_test),
        "proc": (proc_scores, yb_test), "ceiling": (ceil_scores, yb_test),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts_dir", default="results/real/acts")
    ap.add_argument("--out_dir", default="results/real")
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args()
    acts_dir = Path(args.acts_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []          # curve.csv rows
    cache = {}         # (model,layer,src,tgt) -> res
    for model in MODELS:
        layers = list_layers(acts_dir, model)
        for layer in layers:
            acts = {dom: load_acts(acts_dir, model, dom, layer) for dom in DOMAINS}
            for src in DOMAINS:
                for tgt in DOMAINS:
                    if src == tgt:
                        continue
                    Xa, ya = acts[src]; Xb, yb = acts[tgt]
                    res = analyze_pair(Xa, ya, Xb, yb, args.k, SEED)
                    cache[(model, layer, src, tgt)] = res
                    rows.append({
                        "model": model, "layer": layer, "src_domain": src, "tgt_domain": tgt,
                        "within_src_auc": res["within_src_auc"], "within_tgt_auc": res["within_tgt_auc"],
                        "raw_full_auc": res["raw_full_auc"], "raw_pca_auc": res["raw_pca_auc"],
                        "proc_auc": res["proc_auc"], "null_mean_auc": res["null_mean_auc"],
                        "null_lo": res["null_lo"], "null_hi": res["null_hi"],
                        "ceiling_auc": res["ceiling_auc"], "recovery_frac": res["recovery_frac"],
                        "cos_raw": res["cos_raw"], "cos_proc": res["cos_proc"], "k": args.k,
                    })
            print("[done]", model, "layer", layer, flush=True)

    # headline layer per model = max mean within-domain AUC over arith&cap pair
    headline_layer = {}
    for model in MODELS:
        layers = list_layers(acts_dir, model)
        best, bl = -1, layers[0]
        for layer in layers:
            r = cache[(model, layer, "arithmetic", "capitals")]
            m = 0.5 * (r["within_src_auc"] + r["within_tgt_auc"])
            if m > best:
                best, bl = m, layer
        headline_layer[model] = bl
    for row in rows:
        row["headline"] = int(row["layer"] == headline_layer[row["model"]] and
                              row["src_domain"] == "arithmetic" and row["tgt_domain"] == "capitals")

    # write curve.csv
    import csv as _csv
    cols = ["model", "layer", "src_domain", "tgt_domain", "within_src_auc", "within_tgt_auc",
            "raw_full_auc", "raw_pca_auc", "proc_auc", "null_mean_auc", "null_lo", "null_hi",
            "ceiling_auc", "recovery_frac", "cos_raw", "cos_proc", "k", "headline"]
    with open(out / "curve.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("%.6f" % r[c] if isinstance(r[c], float) else r[c]) for c in cols})

    # eval_points.jsonl for cited sections + null_dist.csv
    sec_map = {
        "qwen": "qwen2.5-7b-instruct", "llama": "llama-3.1-8b-instruct",
    }
    cited = [
        ("qwen_within_arith", "qwen", "within_src"),
        ("qwen_within_cap", "qwen", "within_tgt"),
        ("qwen_raw_full", "qwen", "raw_full"),
        ("qwen_raw_pca", "qwen", "raw_pca"),
        ("qwen_proc", "qwen", "proc"),
        ("qwen_ceiling", "qwen", "ceiling"),
        ("llama_raw_full", "llama", "raw_full"),
        ("llama_raw_pca", "llama", "raw_pca"),
        ("llama_proc", "llama", "proc"),
        ("llama_ceiling", "llama", "ceiling"),
    ]
    ep_rows = []
    for section, mk, arm in cited:
        model = sec_map[mk]
        res = cache[(model, headline_layer[model], "arithmetic", "capitals")]
        scores, labels = res["_export"][arm]
        for i, (sc, lb) in enumerate(zip(np.asarray(scores), np.asarray(labels))):
            ep_rows.append({"section": section, "eval_order": i,
                            "score": float(sc), "label": int(lb)})
    with open(out / "eval_points.jsonl", "w") as f:
        for r in ep_rows:
            f.write(json.dumps(r) + "\n")
    # null dist for qwen headline
    qn = cache[("qwen2.5-7b-instruct", headline_layer["qwen2.5-7b-instruct"], "arithmetic", "capitals")]["null_aucs"]
    with open(out / "null_dist.csv", "w", newline="") as f:
        w = _csv.writer(f); w.writerow(["key", "draw", "auc"])
        for i, v in enumerate(qn):
            w.writerow(["qwen_null", i, "%.6f" % v])

    # generate analysis_summary.txt via recompute.py (reproducible by construction)
    with open(out / "analysis_summary.txt", "w") as f:
        subprocess.run(["python3", "recompute.py"], cwd=str(out), stdout=f, check=True)

    # ---- figures ----
    make_figures(rows, cache, headline_layer, out)

    # meta
    (out / "headline_layers.json").write_text(json.dumps(headline_layer, indent=2))
    print("[analyze] complete. headline layers:", headline_layer, flush=True)


def make_figures(rows, cache, headline_layer, out):
    ql = headline_layer["qwen2.5-7b-instruct"]
    ll = headline_layer["llama-3.1-8b-instruct"]
    qr = cache[("qwen2.5-7b-instruct", ql, "arithmetic", "capitals")]
    lr_ = cache[("llama-3.1-8b-instruct", ll, "arithmetic", "capitals")]

    # Fig 1: main bar chart (Qwen arith->cap)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = [("Within-domain\n(capitals ceiling)", qr["ceiling_auc"], "#2c7fb8"),
            ("Raw transfer\n(full residual)", qr["raw_full_auc"], "#bdbdbd"),
            ("Raw transfer\n(k=30 PCA)", qr["raw_pca_auc"], "#969696"),
            ("Procrustes\n(orthogonal R)", qr["proc_auc"], "#31a354")]
    xs = np.arange(len(bars))
    ax.bar(xs, [b[1] for b in bars], color=[b[2] for b in bars], width=0.62)
    # null band
    ax.axhspan(qr["null_lo"], qr["null_hi"], color="#fdae6b", alpha=0.35,
               label="random-rotation null (95%%, mean=%.3f)" % qr["null_mean_auc"])
    ax.axhline(0.5, color="k", ls=":", lw=1, label="chance")
    for x, b in zip(xs, bars):
        ax.text(x, b[1] + 0.012, "%.3f" % b[1], ha="center", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bars], fontsize=9)
    ax.set_ylabel("AUC-ROC (held-out capitals)")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Qwen2.5-7B-Instruct: arithmetic-trained wrongness probe -> capitals\n(layer %d, residual stream)" % ql)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figure_main.png", dpi=150); plt.close(fig)

    # Fig 2: recovery fraction vs layer (both models, arith->cap)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for model, c in [("qwen2.5-7b-instruct", "#d95f02"), ("llama-3.1-8b-instruct", "#7570b3")]:
        lays = sorted({r["layer"] for r in rows if r["model"] == model})
        rec = [cache[(model, L, "arithmetic", "capitals")]["recovery_frac"] for L in lays]
        ax.plot(lays, rec, "o-", color=c, label=model)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(1, color="gray", ls="--", lw=0.8, label="full recovery")
    ax.set_xlabel("residual-stream layer"); ax.set_ylabel("recovery fraction\n(proc-raw)/(ceiling-raw)")
    ax.set_title("Procrustes recovery of arithmetic->capitals transfer across depth")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "figure_layers.png", dpi=150); plt.close(fig)

    # Fig 3: domain-pair recovery matrix (Qwen, headline layer)
    fig, ax = plt.subplots(figsize=(6, 5))
    M = np.full((len(DOMAINS), len(DOMAINS)), np.nan)
    for i, s in enumerate(DOMAINS):
        for j, t in enumerate(DOMAINS):
            if s != t:
                M[i, j] = cache[("qwen2.5-7b-instruct", ql, s, t)]["recovery_frac"]
    im = ax.imshow(M, cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(DOMAINS))); ax.set_xticklabels(DOMAINS, rotation=30, ha="right")
    ax.set_yticks(range(len(DOMAINS))); ax.set_yticklabels(DOMAINS)
    ax.set_xlabel("target domain"); ax.set_ylabel("source domain")
    for i in range(len(DOMAINS)):
        for j in range(len(DOMAINS)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="recovery fraction")
    ax.set_title("Qwen2.5-7B: Procrustes recovery across domain pairs (layer %d)" % ql)
    fig.tight_layout(); fig.savefig(out / "figure_domain_matrix.png", dpi=150); plt.close(fig)

    # Fig 4: model comparison bars (arith->cap)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    arms = ["raw_full_auc", "raw_pca_auc", "proc_auc", "ceiling_auc"]
    labels = ["raw (full)", "raw (PCA)", "Procrustes", "ceiling"]
    x = np.arange(len(arms)); wd = 0.38
    ax.bar(x - wd/2, [qr[a] for a in arms], wd, label="Qwen2.5-7B (L%d)" % ql, color="#d95f02")
    ax.bar(x + wd/2, [lr_[a] for a in arms], wd, label="Llama-3.1-8B (L%d)" % ll, color="#7570b3")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("AUC-ROC (held-out capitals)")
    ax.set_ylim(0.4, 1.02); ax.set_title("arithmetic->capitals transfer: Qwen vs Llama")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "figure_models.png", dpi=150); plt.close(fig)

    # Fig 5: wrongness-direction cosine, raw vs post-Procrustes (Qwen pairs)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    pairs = [(s, t) for s in DOMAINS for t in DOMAINS if s != t]
    cr = [cache[("qwen2.5-7b-instruct", ql, s, t)]["cos_raw"] for s, t in pairs]
    cp = [cache[("qwen2.5-7b-instruct", ql, s, t)]["cos_proc"] for s, t in pairs]
    x = np.arange(len(pairs)); wd = 0.4
    ax.bar(x - wd/2, cr, wd, label="raw cosine", color="#969696")
    ax.bar(x + wd/2, cp, wd, label="after Procrustes", color="#31a354")
    ax.set_xticks(x); ax.set_xticklabels(["%s->%s" % (s[:4], t[:4]) for s, t in pairs], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("cosine of wrongness directions"); ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Qwen2.5-7B: alignment of wrongness directions (layer %d)" % ql)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "figure_geometry.png", dpi=150); plt.close(fig)
    print("[figures] wrote 5 figures", flush=True)


if __name__ == "__main__":
    main()
