#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q1X：跨模型状态读数、混杂对照与显式方向标定口径。

``legacy-in-sample`` 只复现旧的在同题拟合再评价定位；
``crossfit`` 使用 leave-one-question-out：held-out 题不参与方向、随机方向或阈值标定。
两种口径都以 average-rank Spearman 为主指标；双重 argsort 仅保存在显式诊断字段。

分位由必填 ``--te-partition`` 明确选择，默认输出按 analysis × partition 隔离。

用法示例：
  python engine/q1x_core2.py \
    --model qwen35_4b_base --model-path <MODEL_PATH> --analysis crossfit --te-partition disjoint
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

from ecot.q1_provenance import build_provenance, stable_item_id  # noqa: E402
from ecot.q1x_crossfit import (STATISTICS_SCHEMA, TE_PARTITIONS, fit_in_sample,  # noqa: E402
                               fit_loqo_fold, fold_metadata, legacy_double_argsort_spearman,
                               partial_spearman, save_fold_npz, spearman)
from ecot.utils.io import sha256_file, sha256_text, write_json  # noqa: E402

REGISTRY = {
    "qwen35_4b_base": dict(
        path="../models/Qwen3.5-4B-Base", cls="Qwen3_5ForConditionalGeneration",
        exit_tok="</think>", open_tok="<think>",
        extra_excl=["<|im_end|>", "<|endoftext|>", "<|im_start|>"]),
    "qwen35_4b": dict(
        path="../models/Qwen3.5-4B", cls="Qwen3_5ForConditionalGeneration",
        exit_tok="</think>", open_tok="<think>",
        extra_excl=["<|im_end|>", "<|endoftext|>", "<|im_start|>"]),
    "qwen38_27b": dict(
        path="../models/Qwen3.8-27B-BF16", cls="Qwen3_5ForConditionalGeneration",
        exit_tok="</think>", open_tok="<think>",
        extra_excl=["<|im_end|>", "<|endoftext|>", "<|im_start|>"]),
    "gemma4_12b": dict(
        path="../models/gemma-4-12B-it", cls="Gemma4UnifiedForConditionalGeneration",
        exit_tok="<channel|>", open_tok="<|channel>",
        extra_excl=["<turn|>", "<bos>", "<eos>", "<|channel>", "<|think|>"]),
    "lfm25_24b_a2b": dict(
        path="../models/LFM2.5-24B-A2B-ms", cls="Lfm2MoeForCausalLM",
        exit_tok="</think>", open_tok="<think>",
        extra_excl=["<|im_end|>", "<|endoftext|>", "<|startoftext|>", "<|im_start|>"]),
}


def get_layers(model):
    if hasattr(model, "peft_config"):
        return model.base_model.model.model.language_model.layers
    return model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers


def resolve_model_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.exists():
        return str(candidate.resolve())
    return raw_path


def rounded(value, nd=4):
    value = float(value)
    return round(value, nd) if np.isfinite(value) else None


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def output_path_for(args) -> Path:
    default = "q1x2_crossfit" if args.analysis == "crossfit" else "q1x2_legacy"
    relative = args.out or f"out/{default}/{args.te_partition}/{args.model}.json"
    path = (ROOT / relative).resolve()
    historical = (ROOT / "out/q1x2").resolve()
    if path == historical or historical in path.parents:
        raise ValueError("禁止覆盖历史 out/q1x2；请使用 out/q1x2_crossfit 或 q1x2_legacy")
    if path.exists():
        raise FileExistsError(f"不覆盖已有结果: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


RANK_KEYS = ("sp_ext", "sp_total", "sp_rand", "sp_hnorm", "sp_cut_H",
             "sp_cut_ext", "sp_ext_vs_hnorm")
LEGACY_RANK_KEYS = RANK_KEYS


def rank_metric_groups(*, proj_ext=None, proj_total=None, proj_rand=None,
                       entropy, cuts, hnorm) -> dict:
    """同一组点序列同时计算主指标和旧秩诊断，不混入偏相关。"""
    average, legacy = {}, {}
    pairs = {
        "sp_ext": (proj_ext, entropy),
        "sp_total": (proj_total, entropy),
        "sp_rand": (proj_rand, entropy),
        "sp_hnorm": (hnorm, entropy),
        "sp_cut_H": (cuts, entropy),
        "sp_cut_ext": (cuts, proj_ext),
        "sp_ext_vs_hnorm": (proj_ext, hnorm),
    }
    for key, (x, y) in pairs.items():
        if x is None or y is None:
            average[key] = legacy[key] = None
        else:
            average[key] = rounded(spearman(x, y))
            legacy[key] = rounded(legacy_double_argsort_spearman(x, y))
    average["sp_ext_partial"] = (rounded(partial_spearman(proj_ext, entropy, cuts))
                                 if proj_ext is not None else None)
    return {"average_ties": average, "legacy_double_argsort_diagnostic": legacy}


def evaluate_item(item: dict, fold: dict, *, artifact_path=None, artifact_sha=None) -> dict:
    status = "complete" if fold["ext_valid"] else ("total_only" if fold["total_valid"] else "invalid")
    rec = {"item_id": item["item_id"], "pi": item["pi"], "n": len(item["te"]),
           "think_len": item["think_len"], "exited": item["exited"], "status": status,
           "fold": fold_metadata(fold, artifact_path, artifact_sha)}
    cuts = np.asarray(item["cut"], dtype=float)
    hh = np.asarray(item["h"], dtype=float)
    entropy = np.asarray(item["H"], dtype=float)
    te = np.asarray(item["te"], dtype=float)
    hnorm = np.linalg.norm(hh, axis=1)
    rec["series"] = [dict(cut=int(cuts[i]), step=i, H=float(entropy[i]),
                          te=float(te[i]), hn=float(hnorm[i]),
                          phi=float(item["phi"][i]), supp=int(item["supp"][i]),
                          pe=None, pt=None, pr=None)
                     for i in range(cuts.size)]
    metric_keys = (*RANK_KEYS, "sp_ext_partial", "cos_ext_total",
                   "pearson_ext", "proj_ext_frac", "H_pos", "H_neg")
    rec.update({key: None for key in metric_keys})
    rec["te_max"] = float(te.max()) if te.size else None
    if not fold["valid"]:
        rec["metric_groups"] = rank_metric_groups(
            proj_rand=None, entropy=entropy, cuts=cuts, hnorm=hnorm)
        # 整个 fold 无效时不报任何秩读数，包括仅与位置/范数有关的诊断。
        for group in rec["metric_groups"].values():
            for key in group:
                group[key] = None
        return rec

    proj_ext = hh @ np.asarray(fold["v_ext"], dtype=float) if fold["ext_valid"] else None
    proj_total = hh @ np.asarray(fold["v_total"], dtype=float) if fold["total_valid"] else None
    random_directions = np.asarray(fold["random_directions"], dtype=float)
    proj_rand = np.mean(hh @ random_directions.T, axis=1)
    for i in range(cuts.size):
        if proj_ext is not None:
            rec["series"][i]["pe"] = float(proj_ext[i])
        if proj_total is not None:
            rec["series"][i]["pt"] = float(proj_total[i])
        rec["series"][i]["pr"] = float(proj_rand[i])
    rec["metric_groups"] = rank_metric_groups(
        proj_ext=proj_ext, proj_total=proj_total, proj_rand=proj_rand,
        entropy=entropy, cuts=cuts, hnorm=hnorm)
    rec.update(rec["metric_groups"]["average_ties"])
    if fold["ext_valid"] and fold["total_valid"]:
        rec["cos_ext_total"] = rounded(np.asarray(fold["v_ext"]) @ np.asarray(fold["v_total"]))
    if proj_ext is not None:
        pos = proj_ext > 0
        rec.update(pearson_ext=rounded(correlation(proj_ext, entropy)),
                   proj_ext_frac=round(float(pos.mean()), 4),
                   H_pos=float(entropy[pos].mean()) if pos.any() else None,
                   H_neg=float(entropy[~pos].mean()) if (~pos).any() else None)
    return rec


def mean_metric(items, key, nd=4):
    vals = [it[key] for it in items if it.get(key) is not None]
    return round(float(np.mean(vals)), nd) if vals else None


def pooled_metrics(items) -> dict:
    rows = [s for it in items for s in it["series"] if s.get("pe") is not None]
    if not rows:
        return {"n_points": 0}
    def col(key):
        return np.asarray([r[key] for r in rows], dtype=float)
    def optional_col(key):
        return None if any(r.get(key) is None for r in rows) else col(key)
    pe, pr = col("pe"), col("pr")
    pt = optional_col("pt")
    entropy, cuts, hn = col("H"), col("cut"), col("hn")
    groups = rank_metric_groups(proj_ext=pe, proj_total=pt, proj_rand=pr,
                                entropy=entropy, cuts=cuts, hnorm=hn)
    result = {"n_points": len(rows), **groups["average_ties"],
              "pearson_ext": rounded(correlation(pe, entropy)),
              "H_pos": float(entropy[pe > 0].mean()) if (pe > 0).any() else None,
              "H_neg": float(entropy[pe <= 0].mean()) if (pe <= 0).any() else None,
              "metric_groups": groups}
    return result


def mean_group_metric(items, group, key, nd=4):
    vals = [it.get("metric_groups", {}).get(group, {}).get(key) for it in items]
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), nd) if vals else None


def summarize(model_name: str, analysis: str, te_partition: str, items: list[dict]) -> dict:
    # 主判断只使用 ext 可评价题；total-only 不伪装成 ext 数据，也不计作双方向均无效。
    valid = [it for it in items if it["status"] == "complete"]
    total_only = [it for it in items if it["status"] == "total_only"]
    invalid = [it for it in items if it["status"] == "invalid"]
    ext_values = [it["sp_ext"] for it in valid if it.get("sp_ext") is not None]
    partial_values = [it["sp_ext_partial"] for it in valid if it.get("sp_ext_partial") is not None]
    average_group = {key: mean_group_metric(valid, "average_ties", key)
                     for key in (*RANK_KEYS, "sp_ext_partial")}
    legacy_group = {key: mean_group_metric(valid, "legacy_double_argsort_diagnostic", key)
                    for key in LEGACY_RANK_KEYS}
    return {
        "model": model_name, "analysis": analysis, "te_partition": te_partition,
        "primary_metric": "average_ties", "n_items": len(valid),
        "n_items_effective_ext": len(ext_values),
        "n_items_collected": len(items), "n_items_invalid": len(invalid),
        "n_items_total_only": len(total_only),
        "cross_model_direction_eligible": len(ext_values) >= 3,
        "primary_design": analysis == "crossfit" and te_partition == "disjoint",
        "n_points": sum(it["n"] for it in valid),
        "exit_frac": round(float(np.mean([it["exited"] for it in valid])), 4) if valid else None,
        "think_len_mean": round(float(np.mean([it["think_len"] for it in valid])), 2) if valid else None,
        **average_group,
        "pearson_ext": mean_metric(valid, "pearson_ext"),
        "cos_ext_total": mean_metric(valid, "cos_ext_total"),
        "ext_all_neg": bool(ext_values) and all(v < 0 for v in ext_values),
        "partial_all_neg": bool(partial_values) and all(v < 0 for v in partial_values),
        "H_pos": mean_metric(valid, "H_pos"), "H_neg": mean_metric(valid, "H_neg"),
        "proj_ext_frac": mean_metric(valid, "proj_ext_frac"),
        "metric_groups": {"average_ties": average_group,
                          "legacy_double_argsort_diagnostic": legacy_group},
        "pooled": pooled_metrics(valid),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--analysis", required=True, choices=["legacy-in-sample", "crossfit"])
    ap.add_argument("--probs", default="data/seeds/multipart_gen.json")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-body", type=int, default=700)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--te-q", type=float, default=0.75)
    ap.add_argument("--te-partition", required=True, choices=list(TE_PARTITIONS),
                    help="legacy-overlap: high=Q(1-q),low=Q(q)；disjoint: high=Q(q),low=Q(1-q)")
    ap.add_argument("--n-rand", type=int, default=3, help="held-out 评价用随机方向个数")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--model-path", default="", help="本地模型目录或 HuggingFace 模型 ID；留空则使用 REGISTRY 默认相对路径")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    DEV = args.dev
    torch.manual_seed(args.seed)
    name = args.model
    out_path = output_path_for(args)

    import transformers

    spec = REGISTRY[name]
    model_path = resolve_model_path(args.model_path) if args.model_path else str((ROOT / spec["path"]).resolve())
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = getattr(transformers, spec["cls"]).from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": DEV}, attn_implementation="eager")
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()

    layers = get_layers(model)
    layer_index = len(layers) - 1
    emb = model.get_input_embeddings()
    exit_ids = tok(spec["exit_tok"], add_special_tokens=False)["input_ids"]
    open_ids = tok(spec["open_tok"], add_special_tokens=False)["input_ids"]
    excl = set(exit_ids) | set(open_ids) | {tok.eos_token_id}
    requested_excluded = [spec["exit_tok"], spec["open_tok"], tok.eos_token] + spec["extra_excl"]
    for text in spec["extra_excl"]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            excl.add(ids[0])
    excl = sorted(x for x in excl if x is not None)
    excluded = {"strings": requested_excluded, "ids": excl,
                "decoded_by_id": {str(i): tok.decode([i]) for i in excl}}
    print(f"[{name}] layers={len(layers)} L={layer_index} exit={exit_ids} excl={excl}", flush=True)

    provenance = build_provenance(
        args, source_files=[__file__, ROOT / "ecot/q1x_crossfit.py",
                            ROOT / "ecot/q1_provenance.py", ROOT / "ecot/utils/io.py"],
        question_path=args.probs, model_path=model_path, tokenizer=tok, model=model,
        seed=args.seed, stride=args.stride, budget=args.max_body, common_len=None,
        te_q=args.te_q, k=None, gen=args.max_body, excluded_tokens=excluded,
        te_partition=args.te_partition)

    with open(ROOT / args.probs, encoding="utf-8") as f:
        probs = json.load(f)
    raw_items, skipped = [], []
    for pi in range(min(args.n, len(probs))):
        item_id = stable_item_id(probs[pi], pi)
        q = probs[pi]["q"]
        try:
            pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                          add_generation_prompt=True)
        except Exception as exc:
            reason = f"template:{type(exc).__name__}: {exc}"
            skipped.append({"item_id": item_id, "pi": pi, "reason": reason})
            print(f"[pi{pi}] {reason}", flush=True)
            continue
        pid = tok(pre, add_special_tokens=False)["input_ids"]
        p_ext = [j for j in range(len(pid)) if tok.decode([pid[j]]).strip().isdigit()]

        gen_ids, past, nt = [], None, None
        with torch.no_grad():
            for _ in range(args.max_body):
                if past is None:
                    out = model(input_ids=torch.tensor([pid], device=DEV), use_cache=True)
                else:
                    out = model(input_ids=torch.tensor([[nt]], device=DEV),
                                past_key_values=past, use_cache=True)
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
            reason = f"think_region_too_short:{hi - lo}"
            skipped.append({"item_id": item_id, "pi": pi, "reason": reason})
            print(f"[pi{pi}] {reason}", flush=True)
            continue
        full = pid + gen_ids
        exited = bool(gen_ids and gen_ids[-1] in exit_ids)
        cuts = list(range(len(pid) + lo + 5, len(pid) + hi, args.stride))
        pts = []
        for cut in cuts:
            ids_t = torch.tensor([full[:cut]], device=DEV)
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
            logits_excl[torch.tensor(excl, device=DEV)] = float("-inf")
            probs_excl = F.softmax(logits_excl, -1)
            pts.append(dict(cut=cut, h=h, h_ab=h_ab, te=te,
                            H=float(-(probs_excl * torch.log(probs_excl + 1e-12)).sum()),
                            phi=float((probs_excl ** 2).sum()),
                            supp=int((probs_excl > 0.05).sum())))
        if len(pts) < 30:
            reason = f"insufficient_points:{len(pts)}"
            skipped.append({"item_id": item_id, "pi": pi, "reason": reason})
            print(f"[pi{pi}] {reason}", flush=True)
            continue
        raw_items.append({
            "item_id": item_id, "pi": pi, "think_len": hi - lo, "exited": exited,
            "cut": np.asarray([x["cut"] for x in pts], dtype=np.int64),
            "h": np.stack([x["h"] for x in pts]),
            "h_ab": np.stack([x["h_ab"] for x in pts]),
            "te": np.asarray([x["te"] for x in pts], dtype=float),
            "H": np.asarray([x["H"] for x in pts], dtype=float),
            "phi": np.asarray([x["phi"] for x in pts], dtype=float),
            "supp": np.asarray([x["supp"] for x in pts], dtype=int),
        })

    items = []
    fold_dir = out_path.parent / f"{out_path.stem}_folds"
    for index, item in enumerate(raw_items):
        if args.analysis == "crossfit":
            fold = fit_loqo_fold(raw_items, index, te_q=args.te_q,
                                 te_partition=args.te_partition,
                                 n_rand=args.n_rand, seed=args.seed)
        else:
            fold = fit_in_sample(item, te_q=args.te_q, te_partition=args.te_partition,
                                 n_rand=args.n_rand, seed=args.seed + item["pi"])
        artifact_rel = artifact_sha = None
        if fold["valid"]:
            artifact = fold_dir / f"pi_{item['pi']:04d}_{sha256_text(item['item_id'])[:16]}.npz"
            save_fold_npz(fold, artifact)
            artifact_rel = artifact.relative_to(ROOT).as_posix()
            artifact_sha = sha256_file(str(artifact))
        rec = evaluate_item(item, fold, artifact_path=artifact_rel, artifact_sha=artifact_sha)
        items.append(rec)
        print(f"[{name}|{item['item_id']}|pi{item['pi']}] {rec['status']} "
              f"n{rec['n']} EXT={rec['sp_ext']} partial={rec['sp_ext_partial']} "
              f"rand={rec['sp_rand']} train={fold['n_train_used']}", flush=True)

    summ = summarize(name, args.analysis, args.te_partition, items)
    invalid = [{"item_id": it["item_id"], "pi": it["pi"], "reason": it["fold"]["reason"]}
               for it in items if it["status"] == "invalid"]
    total_only = [{"item_id": it["item_id"], "pi": it["pi"],
                   "ext_reason": it["fold"]["ext_reason"]}
                  for it in items if it["status"] == "total_only"]
    included = [{"item_id": it["item_id"], "pi": it["pi"], "status": it["status"]}
                for it in items]
    result = {"schema_version": "q1x-core.v2", "analysis": args.analysis,
              "te_partition": args.te_partition, "primary_metric": "average_ties",
              "statistics_schema": STATISTICS_SCHEMA, "provenance": provenance,
              "included": included, "skipped": skipped, "invalid": invalid,
              "total_only": total_only, "summ": summ, "items": items}
    write_json(str(out_path), result)
    print(f"\n[{name}] SUMM {json.dumps(summ, ensure_ascii=False)}", flush=True)
    print(f"DONE q1x_core2 {name} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()