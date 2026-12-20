#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full N=24 2x2 Calibration Audit (single counterfactual replay pass per model).

Executes the q1x_core2 greedy + stride-3 counterfactual replay once per model
and evaluates all four 2x2 calibration cells:
  (legacy-in-sample, legacy-overlap), (legacy-in-sample, disjoint),
  (crossfit, legacy-overlap), (crossfit, disjoint),
reporting raw sp_ext, sp_total, sp_rand, cut-partial, joint (cut + ||h||)
partial Spearman correlations, and 10,000-resample 95% bootstrap CIs.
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

from ecot.q1_provenance import stable_item_id  # noqa: E402
from ecot.q1x_crossfit import (  # noqa: E402
    fit_in_sample,
    fit_loqo_fold,
    partial_spearman,
    partial_spearman_multi,
    spearman,
)
from q1x_core2 import REGISTRY, get_layers, resolve_model_path  # noqa: E402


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


def evaluate_cell(raw_items: list[dict], analysis: str, te_partition: str,
                  te_q: float = 0.75, n_rand: int = 3, seed: int = 11) -> dict:
    per_item = []
    for index, item in enumerate(raw_items):
        if analysis == "crossfit":
            fold = fit_loqo_fold(raw_items, index, te_q=te_q, te_partition=te_partition, n_rand=n_rand, seed=seed)
        else:
            fold = fit_in_sample(item, te_q=te_q, te_partition=te_partition, n_rand=n_rand, seed=seed + item["pi"])
        if not fold["ext_valid"]:
            per_item.append({"pi": item["pi"], "item_id": item["item_id"], "status": "invalid"})
            continue
        hh = np.asarray(item["h"], dtype=np.float64)
        cuts = np.asarray(item["cut"], dtype=np.float64)
        entropy = np.asarray(item["H"], dtype=np.float64)
        hnorm = np.linalg.norm(hh, axis=1)

        v_ext = np.asarray(fold["v_ext"], dtype=np.float64)
        v_tot = np.asarray(fold["v_total"], dtype=np.float64) if fold["total_valid"] else None
        rdirs = np.asarray(fold["random_directions"], dtype=np.float64)

        pe = hh @ v_ext
        pt = hh @ v_tot if v_tot is not None else None
        pr = np.mean(hh @ rdirs.T, axis=1)

        sp_ext = spearman(pe, entropy)
        sp_tot = spearman(pt, entropy) if pt is not None else float("nan")
        sp_rand = spearman(pr, entropy)
        sp_part_cut = partial_spearman(pe, entropy, cuts)
        sp_part_joint = partial_spearman_multi(pe, entropy, np.column_stack([cuts, hnorm]))
        cos_et = float(v_ext @ v_tot) if v_tot is not None else float("nan")

        per_item.append({
            "pi": item["pi"], "item_id": item["item_id"], "status": "complete", "n_cuts": int(cuts.size),
            "sp_ext": round(sp_ext, 5) if np.isfinite(sp_ext) else None,
            "sp_total": round(sp_tot, 5) if np.isfinite(sp_tot) else None,
            "sp_rand": round(sp_rand, 5) if np.isfinite(sp_rand) else None,
            "sp_ext_partial_cut": round(sp_part_cut, 5) if np.isfinite(sp_part_cut) else None,
            "sp_ext_partial_cut_hnorm": round(sp_part_joint, 5) if np.isfinite(sp_part_joint) else None,
            "cos_ext_total": round(cos_et, 5) if np.isfinite(cos_et) else None,
        })

    valid = [x for x in per_item if x["status"] == "complete"]
    return {
        "analysis": analysis, "te_partition": te_partition, "n_valid": len(valid),
        "sp_ext": bootstrap_ci([x["sp_ext"] for x in valid]),
        "sp_ext_partial_cut": bootstrap_ci([x["sp_ext_partial_cut"] for x in valid]),
        "sp_ext_partial_cut_hnorm": bootstrap_ci([x["sp_ext_partial_cut_hnorm"] for x in valid]),
        "sp_total": bootstrap_ci([x["sp_total"] for x in valid]),
        "sp_rand": bootstrap_ci([x["sp_rand"] for x in valid]),
        "cos_ext_total": bootstrap_ci([x["cos_ext_total"] for x in valid]),
        "items": per_item,
    }


def collect_raw_items(name: str, model_path: str, probs_path: Path, n: int,
                      max_body: int, stride: int, seed: int, dev: str):
    import transformers

    torch.manual_seed(seed)
    spec = REGISTRY[name]
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = getattr(transformers, spec["cls"]).from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": dev}, attn_implementation="eager"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    layers = get_layers(model)
    layer_index = len(layers) - 1
    emb = model.get_input_embeddings()
    exit_ids = tok(spec["exit_tok"], add_special_tokens=False)["input_ids"]
    open_ids = tok(spec["open_tok"], add_special_tokens=False)["input_ids"]
    excl = set(exit_ids) | set(open_ids) | {tok.eos_token_id}
    for text in spec["extra_excl"]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            excl.add(ids[0])
    excl_t = torch.tensor(sorted(x for x in excl if x is not None), device=dev)

    probs = json.loads(probs_path.read_text(encoding="utf-8"))
    raw_items, skipped = [], []
    for pi in range(min(n, len(probs))):
        item_id = stable_item_id(probs[pi], pi)
        pre = tok.apply_chat_template([{"role": "user", "content": probs[pi]["q"]}],
                                      tokenize=False, add_generation_prompt=True)
        pid = tok(pre, add_special_tokens=False)["input_ids"]
        p_ext = [j for j in range(len(pid)) if tok.decode([pid[j]]).strip().isdigit()]

        gen_ids, past, nt = [], None, None
        with torch.no_grad():
            for _ in range(max_body):
                out = model(input_ids=torch.tensor([pid], device=dev), use_cache=True) if past is None else \
                      model(input_ids=torch.tensor([[nt]], device=dev), past_key_values=past, use_cache=True)
                past = out.past_key_values
                nt = int(out.logits[0, -1].argmax())
                gen_ids.append(nt)
                if nt in exit_ids or nt == tok.eos_token_id:
                    break
        lo = 0
        for j in range(len(gen_ids) - len(open_ids) + 1):
            if gen_ids[j:j + len(open_ids)] == open_ids:
                lo = j + len(open_ids)
                break
        hi = len(gen_ids)
        for j in range(lo, len(gen_ids)):
            if gen_ids[j] in exit_ids:
                hi = j
                break
        if hi - lo < 60:
            skipped.append({"item_id": item_id, "pi": pi, "reason": f"think_region_too_short:{hi - lo}"})
            continue
        full = pid + gen_ids
        exited = bool(gen_ids and gen_ids[-1] in exit_ids)
        cuts = list(range(len(pid) + lo + 5, len(pid) + hi, stride))
        pts = []
        for cut in cuts:
            ids_t = torch.tensor([full[:cut]], device=dev)
            with torch.no_grad():
                out = model(input_ids=ids_t, use_cache=False, output_hidden_states=True)
                embeds = emb(ids_t)
                embeds_ab = embeds.clone()
                if p_ext:
                    embeds_ab[0, p_ext] = 0
                out_ab = model(inputs_embeds=embeds_ab, use_cache=False, output_hidden_states=True)
            h = out.hidden_states[layer_index + 1][0, -1].float().cpu().numpy()
            h_ab = out_ab.hidden_states[layer_index + 1][0, -1].float().cpu().numpy()
            logits = out.logits[0, -1].float()
            te = float(F.softmax(logits, -1)[exit_ids].sum())
            logits_excl = logits.clone()
            logits_excl[excl_t] = float("-inf")
            probs_excl = F.softmax(logits_excl, -1)
            pts.append((
                cut, h, h_ab, te,
                float(-(probs_excl * torch.log(probs_excl + 1e-12)).sum()),
                float((probs_excl ** 2).sum()),
                int((probs_excl > 0.05).sum()),
            ))
        if len(pts) < 30:
            skipped.append({"item_id": item_id, "pi": pi, "reason": f"insufficient_points:{len(pts)}"})
            continue
        raw_items.append({
            "item_id": item_id, "pi": pi, "think_len": hi - lo, "exited": exited,
            "cut": np.asarray([x[0] for x in pts], dtype=np.int64),
            "h": np.stack([x[1] for x in pts]), "h_ab": np.stack([x[2] for x in pts]),
            "te": np.asarray([x[3] for x in pts], dtype=np.float64),
            "H": np.asarray([x[4] for x in pts], dtype=np.float64),
            "phi": np.asarray([x[5] for x in pts], dtype=np.float64),
            "supp": np.asarray([x[6] for x in pts], dtype=np.int64),
        })
    return raw_items, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--model-path", default="", help="Optional override for model path or HF ID")
    ap.add_argument("--probs", default="data/seeds/multipart_gen.json")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-body", type=int, default=700)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--te-q", type=float, default=0.75)
    ap.add_argument("--n-rand", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    name = args.model
    out_path = Path(args.out) if args.out else ROOT / f"out/expD_cal2x2_n24_{name}.json"
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    probs_path = Path(args.probs)
    if not probs_path.is_absolute():
        probs_path = (ROOT / probs_path).resolve()
    model_path = resolve_model_path(args.model_path or str((ROOT / REGISTRY[name]["path"])))

    raw_items, skipped = collect_raw_items(name, model_path, probs_path, args.n, args.max_body, args.stride, args.seed, args.dev)
    cells = {}
    for analysis in ("legacy-in-sample", "crossfit"):
        for part in ("legacy-overlap", "disjoint"):
            cells[f"{analysis}__{part}"] = evaluate_cell(raw_items, analysis, part, te_q=args.te_q, n_rand=args.n_rand, seed=args.seed)

    result = {
        "model": name, "probs": args.probs, "n_requested": args.n,
        "n_collected": len(raw_items), "skipped": skipped, "cells": cells,
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"DONE expD_cal2x2_n24 {name} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
