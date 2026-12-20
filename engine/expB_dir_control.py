#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Matched-Prefix Four-Arm Direction Control and Proposition 2(2) Exact Finite
Logit Perturbation Bound Verification.

Part 1 (Single-step matched-prefix bound verification on high- and low-proj cuts):
  Compares base, supp_vext, supp_rand_proj, supp_rand_norm (exact step-norm match
  to supp_vext along an orthogonal random direction), and supp_vtotal, logging
  realized ||delta_h||_2, control-free logit oscillation span d(Delta ell),
  exact Shannon entropy H(ell), and ratio |ln(H_int / H_base)| / d(Delta ell) <= 1.

Part 2 (Multi-step 40-token continuation direction control on low-proj cuts):
  Compares base, supp_vext, supp_rand_norm, and supp_vtotal under identical
  matched seeds, logging L2 Jaccard diversity, bootstrap CIs, engagement, and health.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from ecot.health import scan as health_scan  # noqa: E402
from ecot.q1_records import (  # noqa: E402
    derived_seed,
    make_sample_record,
    merge_target_engagement,
    sample_diversity,
    summarize_projection_trace,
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


def make_orth_random(u_raw: np.ndarray, v_ext: np.ndarray, v_total: np.ndarray) -> np.ndarray:
    u = u_raw.astype(np.float64).copy()
    for basis in (v_ext, v_total):
        b = basis.astype(np.float64)
        bn = np.linalg.norm(b)
        if bn > 1e-12:
            b = b / bn
            u = u - float(u @ b) * b
    un = np.linalg.norm(u)
    assert un > 1e-8, "degenerate orthogonal random vector"
    return (u / un).astype(np.float32)


def control_free_stats(logits_1d: torch.Tensor, keep_mask: torch.Tensor):
    ell = logits_1d[keep_mask].to(torch.float64)
    log_p = F.log_softmax(ell, dim=-1)
    p = torch.exp(log_p)
    h_exact = float(-(p * log_p).sum().item())
    h_legacy = float(-(p * torch.log(p + 1e-12)).sum().item())
    phi = float((p * p).sum().item())
    supp = int((p > 0.05).sum().item())
    return ell, h_exact, h_legacy, phi, supp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--model-path", default="", help="Optional override for model path or HF ID")
    ap.add_argument("--sample-dir", default="", help="Directory of LOQO q1x_sample output for <model>")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gen", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    name = args.model
    sample_dir = Path(args.sample_dir) if args.sample_dir else ROOT / f"out/q1x_sample_crossfit/disjoint/{name}"
    if not sample_dir.is_absolute():
        sample_dir = (ROOT / sample_dir).resolve()
    out_path = Path(args.out) if args.out else ROOT / f"out/expB_dir_control_{name}.json"
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import transformers

    spec = REGISTRY[name]
    model_path = resolve_model_path(args.model_path or str((ROOT / spec["path"])))
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = getattr(transformers, spec["cls"]).from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": args.dev}, attn_implementation="eager"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    layers = get_layers(model)
    layer_index = len(layers) - 1

    exit_ids = tok(spec["exit_tok"], add_special_tokens=False)["input_ids"]
    open_ids = tok(spec["open_tok"], add_special_tokens=False)["input_ids"]
    excl = set(exit_ids) | set(open_ids) | {tok.eos_token_id}
    for text in spec["extra_excl"]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            excl.add(ids[0])
    excl = sorted(x for x in excl if x is not None)
    excl_t = torch.tensor(excl, device=args.dev)
    keep_mask = None

    items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((sample_dir / "items").glob("pi_*.json"))]
    items = [it for it in items if it.get("status") == "complete"]

    single_step_rows = []
    cont_arms = ("base", "supp_vext", "supp_rand_norm", "supp_vtotal")
    cont_question_rows = []

    def run_single_step_with_hook(prefix_ids, arm, v_ext_t, v_tot_t, u_rand_t, u_orth_t):
        cap = {}

        def hook(mod, hook_args, out):
            h = out[0] if isinstance(out, tuple) else out
            cur = h[:, -1].float()
            cap["h_before"] = cur[0].detach().clone()
            if arm == "base":
                cap["h_after"] = cur[0].detach().clone()
                return out
            nh = h.clone()
            if arm == "supp_vext":
                nh[:, -1] = (cur - (cur @ v_ext_t).unsqueeze(-1) * v_ext_t).to(nh.dtype)
            elif arm == "supp_vtotal":
                nh[:, -1] = (cur - (cur @ v_tot_t).unsqueeze(-1) * v_tot_t).to(nh.dtype)
            elif arm == "supp_rand_proj":
                nh[:, -1] = (cur - (cur @ u_rand_t).unsqueeze(-1) * u_rand_t).to(nh.dtype)
            elif arm == "supp_rand_norm":
                nh[:, -1] = (cur - (cur @ v_ext_t).unsqueeze(-1) * u_orth_t).to(nh.dtype)
            else:
                raise ValueError(arm)
            cap["h_after"] = nh[:, -1].float()[0].detach().clone()
            return (nh,) + out[1:] if isinstance(out, tuple) else nh

        handle = layers[layer_index].register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = model(input_ids=torch.tensor([prefix_ids], device=args.dev), use_cache=False)
                logits = out.logits[0, -1].detach()
        finally:
            handle.remove()
        return logits, cap["h_before"], cap["h_after"]

    def run_continuations(item_id, pi, full_ids, cut, arm, v_ext_t, v_tot_t, u_orth_t):
        prefix_ids = full_ids[:cut]
        records = []
        for si in range(args.k):
            sample_seed = derived_seed(args.seed, item_id, cut, "nofire_matched", si)
            torch.manual_seed(sample_seed)
            if str(args.dev).startswith("cuda"):
                torch.cuda.manual_seed_all(sample_seed)
            trace, handler, hook_reg, hook_rem = [], None, False, False
            new, finish_reason = [], "budget"
            if arm != "base":
                def hook(mod, hook_args, out, tr=trace):
                    h = out[0] if isinstance(out, tuple) else out
                    cur = h[:, -1].float()
                    nh = h.clone()
                    if arm == "supp_vext":
                        proj = cur @ v_ext_t
                        nh[:, -1] = (cur - proj.unsqueeze(-1) * v_ext_t).to(nh.dtype)
                        after = nh[:, -1].float() @ v_ext_t
                    elif arm == "supp_vtotal":
                        proj = cur @ v_tot_t
                        nh[:, -1] = (cur - proj.unsqueeze(-1) * v_tot_t).to(nh.dtype)
                        after = nh[:, -1].float() @ v_tot_t
                    elif arm == "supp_rand_norm":
                        proj = cur @ v_ext_t
                        nh[:, -1] = (cur - proj.unsqueeze(-1) * u_orth_t).to(nh.dtype)
                        after = nh[:, -1].float() @ v_ext_t
                    else:
                        raise ValueError(arm)
                    phase = "prefill" if not new else "generation"
                    tr.append({
                        "step": len(tr), "phase": phase,
                        "generation_step": None if phase == "prefill" else len(new),
                        "proj_before": float(proj[0]), "proj_after": float(after[0]),
                    })
                    return (nh,) + out[1:] if isinstance(out, tuple) else nh

                handler = layers[layer_index].register_forward_hook(hook)
                hook_reg = True
            try:
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([prefix_ids], device=args.dev), use_cache=True)
                    past = out.past_key_values
                    for _ in range(args.gen):
                        logits = out.logits[0, -1].float() / max(args.temp, 1e-5)
                        nid = int(torch.multinomial(F.softmax(logits, -1), 1))
                        new.append(nid)
                        if nid in exit_ids or nid == tok.eos_token_id:
                            finish_reason = "exit" if nid in exit_ids else "eos"
                            break
                        out = model(input_ids=torch.tensor([[nid]], device=args.dev),
                                    past_key_values=past, use_cache=True)
                        past = out.past_key_values
            finally:
                if handler is not None:
                    handler.remove()
                    reg = handler.hooks_dict_ref()
                    hook_rem = bool(reg is not None and handler.id not in reg)

            eng = None if arm == "base" else summarize_projection_trace(
                trace, hook_registered=hook_reg, hook_removed=hook_rem, expected_forward_count=max(1, len(new))
            )
            text = tok.decode(new, skip_special_tokens=True)
            rec = make_sample_record(
                model=name, item_id=item_id, pi=pi, cut=cut, group=arm,
                sample_index=si, temperature=args.temp, seed=sample_seed,
                top_p=None, top_k=None, intervention_strength=0.0 if arm == "base" else 1.0,
                text=text, text_with_special_tokens=tok.decode(new, skip_special_tokens=False),
                token_ids=new, finish_reason=finish_reason, projection_trace=trace, target_engagement=eng,
            )
            rec["health"] = health_scan(text)
            records.append(rec)
        return records

    for rec in items:
        pi, item_id = rec["pi"], rec["item_id"]
        calib = np.load(sample_dir / "calibration" / Path(rec["calibration_path"]).name)
        fold = np.load(sample_dir / "folds" / Path(rec["fold"]["artifact_path"]).name)
        full_ids = calib["full"].tolist()
        v_ext = fold["v_ext"].astype(np.float32)
        v_tot = fold["v_total"].astype(np.float32)
        u_rand = fold["random_directions"][0].astype(np.float32)
        u_orth = make_orth_random(u_rand, v_ext, v_tot)

        v_ext_t = torch.as_tensor(v_ext, dtype=torch.float32, device=args.dev)
        v_tot_t = torch.as_tensor(v_tot, dtype=torch.float32, device=args.dev)
        u_rand_t = torch.as_tensor(u_rand, dtype=torch.float32, device=args.dev)
        u_orth_t = torch.as_tensor(u_orth, dtype=torch.float32, device=args.dev)

        fire_cuts = [int(p["cut"]) for p in rec["points"] if p["group"] == "fire"]
        nofire_cuts = [int(p["cut"]) for p in rec["points"] if p["group"] == "nofire"]

        for group_label, cut_list in (("high_proj", fire_cuts), ("low_proj", nofire_cuts)):
            for cut in cut_list:
                prefix_ids = full_ids[:cut]
                logits0, h0, _ = run_single_step_with_hook(prefix_ids, "base", v_ext_t, v_tot_t, u_rand_t, u_orth_t)
                if keep_mask is None:
                    keep_mask = torch.ones(logits0.shape[-1], dtype=torch.bool, device=args.dev)
                    keep_mask[excl_t] = False
                ell0, h_ex0, h_leg0, phi0, supp0 = control_free_stats(logits0, keep_mask)
                proj_ext0, proj_tot0 = float((h0 @ v_ext_t).item()), float((h0 @ v_tot_t).item())

                for arm in ("supp_vext", "supp_rand_proj", "supp_rand_norm", "supp_vtotal"):
                    logits1, _, h1 = run_single_step_with_hook(prefix_ids, arm, v_ext_t, v_tot_t, u_rand_t, u_orth_t)
                    ell1, h_ex1, h_leg1, phi1, supp1 = control_free_stats(logits1, keep_mask)
                    dh_norm = float(torch.linalg.norm(h1 - h0).item())
                    d_ell = ell1 - ell0
                    d_span = float((d_ell.max() - d_ell.min()).item())
                    abs_log_ratio = abs(math.log(h_ex1 / h_ex0)) if (h_ex0 > 1e-30 and h_ex1 > 1e-30) else 0.0
                    bound_ratio = abs_log_ratio / d_span if d_span > 1e-12 else 0.0
                    single_step_rows.append({
                        "pi": pi, "item_id": item_id, "group": group_label, "cut": cut, "arm": arm,
                        "proj_ext_base": proj_ext0, "proj_tot_base": proj_tot0,
                        "dh_norm": dh_norm, "d_logit_span": d_span,
                        "H_base_exact": h_ex0, "H_int_exact": h_ex1, "delta_H_exact": h_ex1 - h_ex0,
                        "H_base_legacy": h_leg0, "H_int_legacy": h_leg1,
                        "phi_base": phi0, "phi_int": phi1, "supp_base": supp0, "supp_int": supp1,
                        "abs_log_H_ratio": abs_log_ratio, "prop2_ratio": bound_ratio,
                        "prop2_violated": bool(abs_log_ratio > d_span + 1e-5),
                    })

        q_arm_divs = {a: [] for a in cont_arms}
        q_arm_deg = {a: 0 for a in cont_arms}
        q_arm_exit = {a: 0 for a in cont_arms}
        q_arm_eng = {a: [] for a in cont_arms}
        q_arm_samples = {a: [] for a in cont_arms}
        for cut in nofire_cuts:
            for arm in cont_arms:
                samps = run_continuations(item_id, pi, full_ids, cut, arm, v_ext_t, v_tot_t, u_orth_t)
                q_arm_divs[arm].append(float(sample_diversity(samps)["div"]))
                for s in samps:
                    if s["health"]["degenerate"]:
                        q_arm_deg[arm] += 1
                    if s["finish_reason"] in ("exit", "eos") and len(s["token_ids"]) <= 5:
                        q_arm_exit[arm] += 1
                    if s["target_engagement"] is not None:
                        q_arm_eng[arm].append(s["target_engagement"])
                    q_arm_samples[arm].append({
                        "cut": cut, "sample_index": s["sample_index"], "finish_reason": s["finish_reason"],
                        "n_tokens": len(s["token_ids"]), "rep8": s["health"]["rep8"],
                        "degenerate": s["health"]["degenerate"], "text": s["text"],
                    })

        cont_question_rows.append({
            "pi": pi, "item_id": item_id, "cuts": nofire_cuts,
            "div": {a: float(np.mean(q_arm_divs[a])) for a in cont_arms},
            "delta_vs_base": {a: float(np.mean(q_arm_divs[a]) - np.mean(q_arm_divs["base"])) for a in cont_arms if a != "base"},
            "degenerate_count": q_arm_deg, "instant_exit_count": q_arm_exit,
            "engagement": {a: merge_target_engagement(q_arm_eng[a]) if q_arm_eng[a] else None for a in cont_arms},
            "samples": q_arm_samples,
        })

    ss_summary = {}
    for group_label in ("high_proj", "low_proj"):
        for arm in ("supp_vext", "supp_rand_proj", "supp_rand_norm", "supp_vtotal"):
            sub = [r for r in single_step_rows if r["group"] == group_label and r["arm"] == arm]
            ss_summary[f"{group_label}__{arm}"] = {
                "n": len(sub),
                "dh_norm_mean": float(np.mean([r["dh_norm"] for r in sub])),
                "d_logit_span_mean": float(np.mean([r["d_logit_span"] for r in sub])),
                "d_logit_span_median": float(np.median([r["d_logit_span"] for r in sub])),
                "d_logit_span_p95": float(np.quantile([r["d_logit_span"] for r in sub], 0.95)),
                "H_base_mean": float(np.mean([r["H_base_exact"] for r in sub])),
                "H_int_mean": float(np.mean([r["H_int_exact"] for r in sub])),
                "delta_H_mean": float(np.mean([r["delta_H_exact"] for r in sub])),
                "abs_log_H_ratio_mean": float(np.mean([r["abs_log_H_ratio"] for r in sub])),
                "prop2_ratio_mean": float(np.mean([r["prop2_ratio"] for r in sub])),
                "prop2_ratio_max": float(np.max([r["prop2_ratio"] for r in sub])),
                "prop2_violations": sum(1 for r in sub if r["prop2_violated"]),
            }

    cont_summary = {
        "n_questions": len(cont_question_rows),
        "arms": {},
        "deltas_vs_base": {},
        "pair_diff_vext_minus_rand_norm": bootstrap_ci([q["div"]["supp_vext"] - q["div"]["supp_rand_norm"] for q in cont_question_rows]),
        "pair_diff_vext_minus_vtotal": bootstrap_ci([q["div"]["supp_vext"] - q["div"]["supp_vtotal"] for q in cont_question_rows]),
    }
    for arm in cont_arms:
        cont_summary["arms"][arm] = {
            "div": bootstrap_ci([q["div"][arm] for q in cont_question_rows]),
            "degenerate_total": sum(q["degenerate_count"][arm] for q in cont_question_rows),
            "instant_exit_total": sum(q["instant_exit_count"][arm] for q in cont_question_rows),
            "engagement": None if arm == "base" else merge_target_engagement(
                [q["engagement"][arm] for q in cont_question_rows if q["engagement"][arm]]
            ),
        }
        if arm != "base":
            vals = [q["delta_vs_base"][arm] for q in cont_question_rows]
            cont_summary["deltas_vs_base"][arm] = {
                **bootstrap_ci(vals), "pos_neg_split": [sum(1 for v in vals if v > 0), sum(1 for v in vals if v < 0)],
            }

    result = {
        "model": name,
        "sample_dir": f"out/q1x_sample_crossfit/disjoint/{name}",
        "single_step_total_checks": len(single_step_rows),
        "single_step_prop2_total_violations": sum(1 for r in single_step_rows if r["prop2_violated"]),
        "single_step_summary": ss_summary,
        "continuation_summary": cont_summary,
        "single_step_rows": single_step_rows,
        "continuation_questions": cont_question_rows,
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"DONE expB_dir_control {name} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
