"""Extract residual-stream activations for error-awareness Procrustes study.

For each model and each domain (arithmetic, capitals, currency, language),
run the commit prompt and capture the residual-stream hidden state at the
final input token across a set of layers. Save per (model, domain) to .npz.

Python 3.10 on the GPU host (system python3). No match statements, no X|Y annotations.

Usage:
    python3 extract.py --out_dir results/real/acts --seed 42
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "Finish the statement by writing only a period.\n\n{statement}"

# (label, hf_id). Both cached on the GPU host.
MODELS = [
    ("qwen2.5-7b-instruct", "Qwen/Qwen2.5-7B-Instruct"),
    ("llama-3.1-8b-instruct", "meta-llama/Llama-3.1-8B-Instruct"),
]

# domain -> (dataset filename, max_n). Arithmetic subsampled balanced; others all.
DOMAINS = [
    ("arithmetic", "arithmetic_dataset.jsonl", 1500),
    ("capitals", "capital_dataset.jsonl", 100000),
    ("currency", "currency_dataset.jsonl", 100000),
    ("language", "language_dataset.jsonl", 100000),
]

DATA_DIR = Path.home() / "projects" / "error-awareness-experiment" / "dataset"


def load_domain(fname, max_n, rng):
    rows = []
    with open(DATA_DIR / fname) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # balance + subsample deterministically
    correct = [r for r in rows if r.get("correct") is True]
    incorrect = [r for r in rows if r.get("correct") is False]
    per = min(len(correct), len(incorrect), max_n // 2)
    ci = rng.permutation(len(correct))[:per]
    ii = rng.permutation(len(incorrect))[:per]
    sel = [correct[i] for i in ci] + [incorrect[i] for i in ii]
    # stable order: interleave-free, just correct-block then incorrect-block,
    # then a fixed shuffle so eval_order is meaningful
    order = rng.permutation(len(sel))
    sel = [sel[i] for i in order]
    return sel


def pick_layers(n_layers):
    # evenly spaced layer indices into hidden_states (which has n_layers+1 entries:
    # index 0 = embeddings, 1..n_layers = block outputs). We pick block outputs.
    fracs = [0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
    idxs = sorted(set(max(1, min(n_layers, int(round(fr * n_layers)))) for fr in fracs))
    return idxs


@torch.no_grad()
def extract_model(model_label, hf_id, out_dir, rng, batch_size=16):
    print("[load]", hf_id, flush=True)
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=torch.bfloat16, device_map="cuda",
        output_hidden_states=True,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = pick_layers(n_layers)
    print("[layers]", model_label, "n_layers", n_layers, "picked", layers, flush=True)

    for domain, fname, max_n in DOMAINS:
        rows = load_domain(fname, max_n, np.random.default_rng(rng.integers(1 << 30)))
        prompts = [PROMPT_TMPL.format(statement=r["statement"]) for r in rows]
        labels = np.array([0 if r["correct"] else 1 for r in rows], dtype=np.int64)  # 1 = wrong
        # per-layer activation buffers
        acts = {li: [] for li in layers}
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True)
            enc = {k: v.to("cuda") for k, v in enc.items()}
            out = model(**enc)
            hs = out.hidden_states  # tuple len n_layers+1
            attn = enc["attention_mask"]
            # last non-pad token index per row
            last_idx = attn.sum(dim=1) - 1  # works for right padding
            # detect padding side: if pad is on the left, last token is -1 col
            if tok.padding_side == "left":
                last_pos = torch.full_like(last_idx, attn.shape[1] - 1)
            else:
                last_pos = last_idx
            bidx = torch.arange(len(batch), device="cuda")
            for li in layers:
                vecs = hs[li][bidx, last_pos, :].float().cpu().numpy()
                acts[li].append(vecs)
            if start % (batch_size * 20) == 0:
                print("  [%s/%s] %d/%d" % (model_label, domain, start, len(prompts)), flush=True)
        for li in layers:
            arr = np.concatenate(acts[li], axis=0)
            fn = out_dir / ("acts_%s_%s_L%02d.npz" % (model_label, domain, li))
            np.savez_compressed(
                fn, X=arr.astype(np.float32), y=labels,
                eval_order=np.arange(len(labels), dtype=np.int64),
                statements=np.array([r["statement"] for r in rows], dtype=object),
            )
            print("  [saved]", fn.name, arr.shape, flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="results/real/acts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"prompt_template": PROMPT_TMPL, "seed": args.seed,
            "domains": [d[0] for d in DOMAINS], "models": [m[0] for m in MODELS],
            "torch": torch.__version__}
    (out_dir / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    for model_label, hf_id in MODELS:
        rng = np.random.default_rng(args.seed)
        extract_model(model_label, hf_id, out_dir, rng, args.batch_size)
    print("[done] extraction complete", flush=True)


if __name__ == "__main__":
    main()
