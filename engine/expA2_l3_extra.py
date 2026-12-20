#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score neutral cross-family L3 semantic dispersion on matched-prefix four-arm
direction controls and external GSM8K continuation runs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from q1x_core2 import get_layers, resolve_model_path  # noqa: E402


def bci(vals, n_boot=10000, seed=20261201):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    mean = float(arr.mean())
    if arr.size < 3:
        return {"n": int(arr.size), "mean": mean, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    m = arr[idx].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"n": int(arr.size), "mean": mean, "ci_lo": float(lo), "ci_hi": float(hi)}


def pair_cos_dist(embs: np.ndarray) -> float:
    k = embs.shape[0]
    if k < 2:
        return 0.0
    sim = embs @ embs.T
    ds = [1.0 - float(np.clip(sim[i, j], -1.0, 1.0)) for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(ds))


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], layer_index: int, dev: str, batch_size: int = 32) -> np.ndarray:
    vecs = []
    cleaned = [t if t.strip() else "[EMPTY_CONTINUATION]" for t in texts]
    for s in range(0, len(cleaned), batch_size):
        batch = cleaned[s:s + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        out = model(**enc, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[layer_index + 1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        vecs.append(F.normalize(pooled, p=2, dim=-1).cpu().numpy())
    return np.concatenate(vecs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expB-dir", default="data/results",
                    help="Directory containing expB_dir_control_<model>.json files")
    ap.add_argument("--gsm8k-sample-root", default="out/gsm8k",
                    help="Root containing sample_<model>/items/pi_*.json directories")
    ap.add_argument("--encoder-path", default="../models/gemma-4-12B-it")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default="out/expA2_l3_extra.json")
    args = ap.parse_args()

    expB_dir = Path(args.expB_dir)
    if not expB_dir.is_absolute():
        expB_dir = (ROOT / expB_dir).resolve()
    gsm_root = Path(args.gsm8k_sample_root)
    if not gsm_root.is_absolute():
        gsm_root = (ROOT / gsm_root).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    flat_texts, expB_data, expB_keys, gsm_data, gsm_keys = [], {}, [], {}, []
    for m in ("qwen35_4b_base", "qwen35_4b"):
        fp = expB_dir / f"expB_dir_control_{m}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        expB_data[m] = d["continuation_questions"]
        for qi, q in enumerate(expB_data[m]):
            for arm, samps in q["samples"].items():
                for si, s in enumerate(samps):
                    expB_keys.append(("expB", m, qi, arm, s["cut"], si))
                    flat_texts.append(s["text"])

    for m in ("qwen35_4b_base", "qwen35_4b", "lfm25_24b_a2b"):
        idir = gsm_root / f"sample_{m}" / "items"
        if not idir.exists():
            continue
        items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(idir.glob("pi_*.json"))]
        items = [it for it in items if it.get("status") == "complete"]
        gsm_data[m] = items
        for qi, it in enumerate(items):
            for pi_pt, pt in enumerate(it["points"]):
                for si, s in enumerate(pt["samples"]):
                    gsm_keys.append(("gsm8k", m, qi, pi_pt, si))
                    flat_texts.append(s["text"])

    if not flat_texts:
        raise FileNotFoundError("No Exp B or GSM8K continuations found to encode.")

    import transformers

    enc_path = resolve_model_path(args.encoder_path)
    tok = transformers.AutoTokenizer.from_pretrained(enc_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = transformers.Gemma4UnifiedForConditionalGeneration.from_pretrained(
        enc_path, dtype=torch.bfloat16, device_map={"": args.dev}, attn_implementation="eager"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    layer_index = len(get_layers(model)) - 1

    embs = encode_texts(model, tok, flat_texts, layer_index=layer_index, dev=args.dev, batch_size=32)
    lookup = {k: embs[i] for i, k in enumerate(expB_keys + gsm_keys)}
    out = {"encoder": Path(enc_path).name, "expB_l3": {}, "gsm8k_l3": {}}

    for m, qs in expB_data.items():
        arms = ("base", "supp_vext", "supp_rand_norm", "supp_vtotal")
        q_arm = {a: [] for a in arms}
        for qi, q in enumerate(qs):
            for a in arms:
                cut_ds = []
                for cut in q["cuts"]:
                    vecs = [lookup[("expB", m, qi, a, cut, si)] for si, s in enumerate(q["samples"][a]) if s["cut"] == cut]
                    cut_ds.append(pair_cos_dist(np.stack(vecs)))
                q_arm[a].append(float(np.mean(cut_ds)))
        out["expB_l3"][m] = {
            "n_questions": len(qs),
            "arms": {a: bci(q_arm[a]) for a in arms},
            "deltas_vs_base": {a: bci([q_arm[a][i] - q_arm["base"][i] for i in range(len(qs))]) for a in arms if a != "base"},
            "vext_minus_rand_norm": bci([q_arm["supp_vext"][i] - q_arm["supp_rand_norm"][i] for i in range(len(qs))]),
            "vext_minus_vtotal": bci([q_arm["supp_vext"][i] - q_arm["supp_vtotal"][i] for i in range(len(qs))]),
        }

    for m, items in gsm_data.items():
        q_g = {g: [] for g in ("fire", "nofire", "nofire_suppress")}
        for qi, it in enumerate(items):
            grp = {g: [] for g in ("fire", "nofire", "nofire_suppress")}
            for pi_pt, pt in enumerate(it["points"]):
                vecs = np.stack([lookup[("gsm8k", m, qi, pi_pt, si)] for si in range(len(pt["samples"]))])
                grp[pt["group"]].append(pair_cos_dist(vecs))
            for g in grp:
                q_g[g].append(float(np.mean(grp[g])))
        n = len(items)
        out["gsm8k_l3"][m] = {
            "n_questions": n,
            "fire": bci(q_g["fire"]),
            "nofire": bci(q_g["nofire"]),
            "nofire_suppress": bci(q_g["nofire_suppress"]),
            "delta_hi_lo": bci([q_g["fire"][i] - q_g["nofire"][i] for i in range(n)]),
            "delta_supp_lo": bci([q_g["nofire_suppress"][i] - q_g["nofire"][i] for i in range(n)]),
        }

    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"DONE expA2_l3_extra -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
