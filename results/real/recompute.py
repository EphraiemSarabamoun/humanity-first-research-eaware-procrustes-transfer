"""recompute.py — reproduce analysis_summary.txt from per-example data alone.

Pure standard library (no numpy/sklearn) so it runs under any python the gate
invokes. Reads eval_points.jsonl (per-example probe scores + eval_order) and
null_dist.csv (per-rotation null AUCs) from the current directory, recomputes
every AUC + bootstrap CI, and prints analysis_summary.txt byte-for-byte.

Gate contract: `cd results/real && python3 recompute.py | diff - analysis_summary.txt`
must be empty.
"""
import json
import csv
import random
from collections import defaultdict

BOOT_N = 2000
BOOT_SEED = 42

SECTIONS = [
    ("Qwen2.5-7B-Instruct within-domain arithmetic (5-fold OOF)", "auc", "qwen_within_arith"),
    ("Qwen2.5-7B-Instruct within-domain capitals (5-fold OOF)", "auc", "qwen_within_cap"),
    ("Qwen2.5-7B-Instruct raw transfer arithmetic->capitals (full residual space)", "auc", "qwen_raw_full"),
    ("Qwen2.5-7B-Instruct raw transfer arithmetic->capitals (k=30 PCA, held-out capitals test)", "auc", "qwen_raw_pca"),
    ("Qwen2.5-7B-Instruct Procrustes-recovered transfer arithmetic->capitals (held-out capitals test)", "auc", "qwen_proc"),
    ("Qwen2.5-7B-Instruct random-rotation null arithmetic->capitals (200 rotations, held-out test)", "null", "qwen_null"),
    ("Qwen2.5-7B-Instruct capitals ceiling (train capitals-fit, test capitals-test)", "auc", "qwen_ceiling"),
    ("Qwen2.5-7B-Instruct recovery fraction arithmetic->capitals", "recovery", ("qwen_proc", "qwen_raw_pca", "qwen_ceiling")),
    ("Llama-3.1-8B-Instruct raw transfer arithmetic->capitals (full residual space)", "auc", "llama_raw_full"),
    ("Llama-3.1-8B-Instruct raw transfer arithmetic->capitals (k=30 PCA, held-out capitals test)", "auc", "llama_raw_pca"),
    ("Llama-3.1-8B-Instruct Procrustes-recovered transfer arithmetic->capitals (held-out capitals test)", "auc", "llama_proc"),
    ("Llama-3.1-8B-Instruct capitals ceiling (train capitals-fit, test capitals-test)", "auc", "llama_ceiling"),
    ("Llama-3.1-8B-Instruct recovery fraction arithmetic->capitals", "recovery", ("llama_proc", "llama_raw_pca", "llama_ceiling")),
]


def auc_rankbased(scores, labels):
    """Mann-Whitney AUC with average ranks for ties. Pure python."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    sum_pos = sum(r for r, (_, lb) in zip(ranks, pairs) if lb == 1)
    n_pos = sum(1 for _, lb in pairs if lb == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def percentile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    pos = q / 100.0 * (len(sorted_vals) - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 < len(sorted_vals):
        return sorted_vals[lo] * (1 - frac) + sorted_vals[lo + 1] * frac
    return sorted_vals[lo]


def auc_ci(scores, labels):
    point = auc_rankbased(scores, labels)
    rng = random.Random(BOOT_SEED)
    n = len(scores)
    boots = []
    for _ in range(BOOT_N):
        idx = [rng.randrange(n) for _ in range(n)]
        sb = [scores[i] for i in idx]
        lb = [labels[i] for i in idx]
        if sum(lb) == 0 or sum(lb) == n:
            continue
        boots.append(auc_rankbased(sb, lb))
    boots.sort()
    return point, percentile(boots, 2.5), percentile(boots, 97.5), n


def load_eval_points(path="eval_points.jsonl"):
    by_section = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_section[r["section"]].append(r)
    for k in by_section:
        by_section[k].sort(key=lambda r: r["eval_order"])
    return by_section


def load_nulls(path="null_dist.csv"):
    by_key = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            by_key[r["key"]].append(float(r["auc"]))
    return by_key


def main():
    ep = load_eval_points()
    nulls = load_nulls()
    point_cache = {}
    lines = []
    lines.append("# Error-awareness transfer as a rotation of a shared wrongness direction")
    lines.append("")
    lines.append("Representation: residual stream, last input token, commit prompt.")
    lines.append("Probe: logistic regression. Cross-domain alignment in shared k=30 PCA space.")
    lines.append("Orthogonal map fit by Procrustes on class-centroid anchors from a held-out")
    lines.append("capitals fit-split; evaluated on a disjoint capitals test-split. Bootstrap:")
    lines.append("2000 resamples, percentile 95% CI, seed 42.")
    lines.append("")
    for title, kind, key in SECTIONS:
        if kind == "auc":
            rows = ep[key]
            scores = [r["score"] for r in rows]
            labels = [r["label"] for r in rows]
            p, lo, hi, n = auc_ci(scores, labels)
            point_cache[key] = p
            lines.append("## %s" % title)
            lines.append("  AUC-ROC = %.4f  (95%% CI %.4f-%.4f, n=%d)" % (p, lo, hi, n))
            lines.append("")
        elif kind == "null":
            vals = sorted(nulls[key])
            m = sum(vals) / len(vals)
            lines.append("## %s" % title)
            lines.append("  AUC-ROC mean = %.4f  (95%% null interval %.4f-%.4f, n=%d)" % (
                m, percentile(vals, 2.5), percentile(vals, 97.5), len(vals)))
            lines.append("")
        elif kind == "recovery":
            a, b, c = key
            num = point_cache[a] - point_cache[b]
            den = point_cache[c] - point_cache[b]
            frac = num / den if abs(den) > 1e-9 else float("nan")
            lines.append("## %s" % title)
            lines.append("  recovery = (proc %.4f - raw %.4f) / (ceiling %.4f - raw %.4f) = %.4f" % (
                point_cache[a], point_cache[b], point_cache[c], point_cache[b], frac))
            lines.append("")
    print("\n".join(lines).rstrip("\n"))


if __name__ == "__main__":
    main()
