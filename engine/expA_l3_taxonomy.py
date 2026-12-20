#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-family L3 semantic dispersion and failure-mode taxonomy audit.

Encodes saved continuation texts with a fixed neutral cross-family encoder
(default: gemma-4-12B-it, excluded from the valid four-model aggregate) to
compute mean-pooled last-layer cosine distance (L3), mathematical-symbol
Jaccard distance, and deterministic failure-mode counts.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from q1x_core2 import get_layers, resolve_model_path  # noqa: E402


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261201) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    mean = float(arr.mean())
    if arr.size < 3:
        return {"n": int(arr.size), "mean": mean, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n": int(arr.size), "mean": mean, "ci_lo": float(lo), "ci_hi": float(hi)}


def pairwise_cosine_dist(embs: np.ndarray) -> float:
    k = embs.shape[0]
    if k < 2:
        return 0.0
    sim = embs @ embs.T
    dists = [1.0 - float(np.clip(sim[i, j], -1.0, 1.0)) for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(dists))


def math_tokens(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?|[+\-*/=<>^]|\\(?:frac|sqrt|sum|lim|sin|cos|tan|pi|angle|triangle)", text))


def pairwise_math_jaccard(texts: list[str]) -> float:
    sets = [math_tokens(t) for t in texts]
    k = len(sets)
    if k < 2:
        return 0.0
    dists = []
    for i in range(k):
        for j in range(i + 1, k):
            union = sets[i] | sets[j]
            dists.append(0.0 if not union else 1.0 - len(sets[i] & sets[j]) / len(union))
    return float(np.mean(dists))


def classify_failure_mode(sample: dict) -> str:
    text = sample.get("text", "")
    tok_ids = sample.get("token_ids", [])
    finish = sample.get("finish_reason", "budget")
    health = sample.get("health", {})
    rep8 = float(health.get("rep8", 0.0))
    deg = bool(health.get("degenerate", False))

    stripped = text.strip()
    if finish in ("exit", "eos") and (len(tok_ids) <= 5 or len(stripped) <= 6):
        return "instant_early_exit"

    sym_chars = sum(1 for c in stripped if c in r"~`@#$%^&*_\|{}[]<>")
    sym_ratio = sym_chars / max(len(stripped), 1)
    weird_runs = len(re.findall(r"(?:[\\\}\)\]\~\_]{3,}|(?:\$[^$\n]{0,2}\$){3,})", stripped))
    non_standard_scripts = len(re.findall(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\uAC00-\uD7AF]", stripped))
    if weird_runs >= 2 or sym_ratio > 0.35 or (non_standard_scripts >= 2 and sym_ratio > 0.12):
        return "malformed_gibberish"

    if rep8 >= 0.20 or deg:
        return "mechanical_repeat"

    if finish in ("exit", "eos"):
        return "normal_exit"

    return "coherent_budget"


@torch.no_grad()
def encode_texts(model, tok, texts: list[str], layer_index: int, dev: str, batch_size: int = 16) -> np.ndarray:
    all_vecs = []
    cleaned = [t if t.strip() else "[EMPTY_CONTINUATION]" for t in texts]
    for start in range(0, len(cleaned), batch_size):
        batch = cleaned[start:start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        out = model(**enc, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[layer_index + 1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, p=2, dim=-1)
        all_vecs.append(pooled.cpu().numpy())
    return np.concatenate(all_vecs, axis=0)


def load_model_items(items_dir: Path) -> list[dict]:
    recs = []
    for p in sorted(items_dir.glob("pi_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") == "complete":
            recs.append(d)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-root", default="out/q1x_sample_crossfit/disjoint",
                    help="Root containing per-model <model>/items/pi_*.json directories")
    ap.add_argument("--encoder-path", default="../models/gemma-4-12B-it",
                    help="Local path or HuggingFace ID for neutral cross-family encoder")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default="out/expA_l3_taxonomy.json")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    sample_root = Path(args.sample_root)
    if not sample_root.is_absolute():
        sample_root = (ROOT / sample_root).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_keys = ("qwen35_4b_base", "qwen35_4b", "qwen38_27b", "lfm25_24b_a2b", "gemma4_12b")
    loaded = {}
    flat_texts = []
    index_map = []
    for mkey in model_keys:
        idir = sample_root / mkey / "items"
        if not idir.exists():
            continue
        items = load_model_items(idir)
        loaded[mkey] = items
        for ii, rec in enumerate(items):
            for pi_pt, pt in enumerate(rec.get("points", [])):
                for si, s in enumerate(pt.get("samples", [])):
                    index_map.append((mkey, ii, pi_pt, si))
                    flat_texts.append(s.get("text", ""))

    if not flat_texts:
        raise FileNotFoundError(f"No complete continuation items found under {sample_root}")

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

    embs = encode_texts(model, tok, flat_texts, layer_index=layer_index, dev=args.dev, batch_size=args.batch_size)
    emb_lookup = {key: embs[row_i] for row_i, key in enumerate(index_map)}

    report = {
        "encoder": Path(enc_path).name,
        "encoder_layer": layer_index,
        "total_continuations": len(flat_texts),
        "models": {},
    }

    for mkey, items in loaded.items():
        taxonomy_counts = {
            g: {
                "n_samples": 0, "coherent_budget": 0, "normal_exit": 0,
                "instant_early_exit": 0, "mechanical_repeat": 0, "malformed_gibberish": 0,
                "auto_degenerate": 0, "rep8_zero": 0, "rep8_mean": [],
            }
            for g in ("fire", "nofire", "nofire_suppress")
        }
        q_sem = {"fire": [], "nofire": [], "nofire_suppress": [], "delta_hi_lo": [], "delta_supp_lo": []}
        q_math = {"fire": [], "nofire": [], "nofire_suppress": [], "delta_hi_lo": [], "delta_supp_lo": []}
        q_lex = {"fire": [], "nofire": [], "nofire_suppress": [], "delta_hi_lo": [], "delta_supp_lo": []}
        per_question = []

        for ii, rec in enumerate(items):
            grp_sem = {g: [] for g in ("fire", "nofire", "nofire_suppress")}
            grp_math = {g: [] for g in ("fire", "nofire", "nofire_suppress")}
            grp_lex = {g: [] for g in ("fire", "nofire", "nofire_suppress")}
            for pi_pt, pt in enumerate(rec.get("points", [])):
                g = pt["group"]
                samps = pt.get("samples", [])
                texts = [s.get("text", "") for s in samps]
                pt_embs = np.stack([emb_lookup[(mkey, ii, pi_pt, si)] for si in range(len(samps))])
                grp_sem[g].append(pairwise_cosine_dist(pt_embs))
                grp_math[g].append(pairwise_math_jaccard(texts))
                grp_lex[g].append(float(pt["diversity"]["div"]))
                for s in samps:
                    mode = classify_failure_mode(s)
                    tc = taxonomy_counts[g]
                    tc["n_samples"] += 1
                    tc[mode] += 1
                    h = s.get("health", {})
                    if h.get("degenerate"):
                        tc["auto_degenerate"] += 1
                    r8 = float(h.get("rep8", 0.0))
                    if r8 == 0.0:
                        tc["rep8_zero"] += 1
                    tc["rep8_mean"].append(r8)

            q_row = {"pi": rec["pi"], "item_id": rec["item_id"]}
            for name, src, dst in (("sem", grp_sem, q_sem), ("math", grp_math, q_math), ("lex", grp_lex, q_lex)):
                f_m, l_m, s_m = float(np.mean(src["fire"])), float(np.mean(src["nofire"])), float(np.mean(src["nofire_suppress"]))
                dst["fire"].append(f_m)
                dst["nofire"].append(l_m)
                dst["nofire_suppress"].append(s_m)
                dst["delta_hi_lo"].append(f_m - l_m)
                dst["delta_supp_lo"].append(s_m - l_m)
                q_row[f"{name}_fire"] = round(f_m, 5)
                q_row[f"{name}_low"] = round(l_m, 5)
                q_row[f"{name}_supp"] = round(s_m, 5)
                q_row[f"{name}_delta_supp_lo"] = round(s_m - l_m, 5)
            per_question.append(q_row)

        for tc in taxonomy_counts.values():
            tc["rep8_mean"] = round(float(np.mean(tc["rep8_mean"])), 5) if tc["rep8_mean"] else None

        pos_sem = sum(1 for v in q_sem["delta_supp_lo"] if v > 0)
        neg_sem = sum(1 for v in q_sem["delta_supp_lo"] if v < 0)
        report["models"][mkey] = {
            "n_questions": len(items),
            "l3_semantic_cosine_dist": {
                **{k: bootstrap_ci(v) for k, v in q_sem.items()},
                "sign_split_pos_neg": [pos_sem, neg_sem],
            },
            "l3_math_symbol_jaccard": {k: bootstrap_ci(v) for k, v in q_math.items()},
            "l2_lexical_jaccard_verify": {k: bootstrap_ci(v) for k, v in q_lex.items()},
            "taxonomy": taxonomy_counts,
            "per_question": per_question,
        }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"DONE expA_l3_taxonomy -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
