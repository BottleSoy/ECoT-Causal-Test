#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q1X 采样级多样性：三臂不变，完整文本逐题原子落盘。

``crossfit`` 与 q1x_core2 共用 leave-one-question-out 方向来源；held-out 题只用于
选评价 cut 和生成，不参与方向、随机方向或 te 阈值标定。
``legacy-in-sample`` 仅保留旧方向定位作显式对照。两种口径均写入新目录。
若干预弱组不升，只说明低投影点在当前操作下未提高该指标；不提供承诺形成后的时间归因。

用法示例：
  python engine/q1x_sample.py \
    --model lfm25_24b_a2b --model-path <MODEL_PATH> --analysis crossfit --te-partition disjoint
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

from ecot.health import scan as health_scan  # noqa: E402
from ecot.q1_provenance import build_provenance, stable_item_id  # noqa: E402
from ecot.q1_records import (ITEM_SCHEMA, SAMPLE_SCHEMA, QuestionStore, derived_seed,  # noqa: E402
                             diversity, jaccard_dist, make_sample_record,
                             merge_target_engagement, sample_diversity,
                             summarize_projection_trace)
from ecot.q1x_crossfit import (TE_PARTITIONS, atomic_savez, fit_in_sample, fit_loqo_fold,  # noqa: E402
                               fold_metadata, save_fold_npz)
from ecot.utils.io import read_json, sha256_file, sha256_text, write_json  # noqa: E402
from q1x_core2 import REGISTRY, get_layers, resolve_model_path  # noqa: E402

GROUPS = ("fire", "nofire", "nofire_suppress")


class SkipItem(Exception):
    pass


def output_dir_for(args) -> Path:
    default = "q1x_sample_crossfit" if args.analysis == "crossfit" else "q1x_sample_legacy"
    relative = args.out or f"out/{default}/{args.te_partition}/{args.model}"
    path = (ROOT / relative).resolve()
    historical = (ROOT / "out/q1x_sample").resolve()
    if path == historical or historical in path.parents:
        raise ValueError("禁止覆盖历史 out/q1x_sample；请使用 crossfit/legacy 新目录")
    path.mkdir(parents=True, exist_ok=True)
    return path


def group_summary(points: list[dict], group: str) -> dict:
    selected = [p for p in points if p["group"] == group]
    ds = [p["diversity"] for p in selected]
    return {
        "n_cuts": len(selected), "n_samples": sum(d["n_samples"] for d in ds),
        "div": float(np.mean([d["div"] for d in ds])) if ds else None,
        "uniq_num": float(np.mean([d["uniq_first_num"] for d in ds])) if ds else None,
        "len": float(np.mean([d["len_mean"] for d in ds])) if ds else None,
        "cuts": [int(p["cut"]) for p in selected],
    }


def update_item_target_engagement(rec: dict) -> None:
    samples = [sample for point in rec.get("points", [])
               if point.get("group") == "nofire_suppress"
               for sample in point.get("samples", [])]
    rec["target_engagement"] = merge_target_engagement(
        [sample.get("target_engagement") for sample in samples])


def compact_item(rec: dict) -> dict:
    return {"item_id": rec["item_id"], "pi": rec["pi"], "status": rec["status"],
            "reason": rec.get("reason"), "body": rec.get("body"),
            "groups": rec.get("groups", {}), "fold": rec.get("fold"),
            "target_engagement": rec.get("target_engagement"),
            "record_path": rec["_path"]}


def write_run_result(store: QuestionStore, args, provenance: dict) -> dict:
    values = {(group, key): [] for group in GROUPS for key in ("div", "uniq_num", "len")}
    by_status = {status: [] for status in
                 ("complete", "skipped", "invalid", "failed", "in_progress", "total_only")}
    index, compact, engagements = [], [], []
    n_complete = 0
    # 逐文件流式读，避免在末尾汇总时同时驻留全部完整文本。
    for rec in store.iter_records():
        if rec.get("status") == "complete":
            n_complete += 1
            for group in GROUPS:
                for key in ("div", "uniq_num", "len"):
                    value = rec.get("groups", {}).get(group, {}).get(key)
                    if value is not None:
                        values[(group, key)].append(value)
        if rec.get("target_engagement") is not None:
            engagements.append(rec["target_engagement"])
        entry = {"item_id": rec["item_id"], "pi": rec["pi"], "reason": rec.get("reason")}
        by_status.setdefault(rec["status"], []).append(entry)
        path = store.directory / rec["_path"]
        index.append({"item_id": rec["item_id"], "pi": rec["pi"],
                      "status": rec["status"], "path": rec["_path"],
                      "sha256": sha256_file(str(path))})
        compact.append(compact_item(rec))
    summary = {"model": args.model, "analysis": args.analysis,
               "te_partition": args.te_partition, "n_items": n_complete,
               "target_engagement": merge_target_engagement(engagements)}
    for (group, key), vals in values.items():
        summary[f"{group}_{key}"] = float(np.mean(vals)) if vals else None
    fire, nofire = summary["fire_div"], summary["nofire_div"]
    suppress = summary["nofire_suppress_div"]
    summary["delta_fire_minus_nofire"] = fire - nofire if fire is not None and nofire is not None else None
    summary["delta_suppress_minus_nofire"] = suppress - nofire if suppress is not None and nofire is not None else None
    result = {
        "schema_version": "q1x-sample-run.v3", "analysis": args.analysis,
        "te_partition": args.te_partition, "sample_schema": SAMPLE_SCHEMA,
        "provenance": provenance, "summ": summary, "items": compact,
        "item_index": index, "included": by_status["complete"], "skipped": by_status["skipped"],
        "invalid": by_status["invalid"], "failed": by_status["failed"],
        "in_progress": by_status["in_progress"], "total_only": by_status["total_only"],
        "full_text_location": "items/pi_*.json -> points[].samples[]（两种文本均完整、不截断）",
    }
    write_json(str(store.directory / "result.json"), result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--analysis", required=True, choices=["legacy-in-sample", "crossfit"])
    ap.add_argument("--probs", default="data/seeds/multipart_gen.json")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-body", type=int, default=700)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--cuts-per-group", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gen", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--te-q", type=float, default=0.75)
    ap.add_argument("--te-partition", required=True, choices=list(TE_PARTITIONS),
                    help="与 core2 相同；四格默认目录按 analysis/partition 隔离")
    ap.add_argument("--n-rand", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--model-path", default="", help="本地模型目录或 HuggingFace 模型 ID；留空则使用 REGISTRY 默认相对路径")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.k < 1 or args.gen < 1 or args.cuts_per_group < 1:
        raise ValueError("k/gen/cuts-per-group 必须 >=1")
    DEV = args.dev
    torch.manual_seed(args.seed)
    name = args.model
    out_dir = output_dir_for(args)
    store = QuestionStore(out_dir)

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
    provenance = build_provenance(
        args, source_files=[__file__, ROOT / "engine/q1x_core2.py",
                            ROOT / "ecot/q1x_crossfit.py", ROOT / "ecot/q1_records.py",
                            ROOT / "ecot/q1_provenance.py", ROOT / "ecot/utils/io.py",
                            ROOT / "ecot/health.py"],
        question_path=args.probs, model_path=model_path, tokenizer=tok, model=model,
        seed=args.seed, stride=args.stride, budget=args.max_body, common_len=None,
        te_q=args.te_q, k=args.k, gen=args.gen,
        excluded_tokens={"strings": [], "ids": [], "note": "采样使用完整词表，未排除 token"},
        te_partition=args.te_partition)
    old_result = out_dir / "result.json"
    if old_result.exists():
        previous = read_json(str(old_result))
        old_prov = previous.get("provenance", {})
        if old_prov.get("cli", {}).get("args") != vars(args) or previous.get("analysis") != args.analysis:
            raise ValueError("已有 result.json 的 CLI/analysis 不同，禁止混合恢复")
        if old_prov.get("code", {}).get("source_files") != provenance["code"]["source_files"]:
            raise ValueError("已有 result.json 的源码 sha 不同，禁止混合恢复")
        for key in ("question_source", "model", "packages"):
            if old_prov.get(key) != provenance.get(key):
                raise ValueError(f"已有 result.json 的 {key} 不同，禁止混合恢复")

    with open(ROOT / args.probs, encoding="utf-8") as f:
        probs = json.load(f)

    def sample_at(raw, cut, group, v_ext=None):
        prefix_ids = raw["full"][:cut]
        scale = 1.0 if group == "nofire_suppress" else 0.0
        records = []
        for sample_index in range(args.k):
            sample_seed = derived_seed(args.seed, raw["item_id"], cut, group, sample_index)
            torch.manual_seed(sample_seed)
            if str(DEV).startswith("cuda"):
                torch.cuda.manual_seed_all(sample_seed)
            handler = None
            hook_registered = False
            hook_removed = False
            projection_trace = []
            direction = None if v_ext is None else torch.as_tensor(
                v_ext, dtype=torch.float32, device=DEV)
            if direction is not None:
                def hook(mod, hook_args, out, v=direction, sc=scale, trace=projection_trace):
                    h = out[0] if isinstance(out, tuple) else out
                    cur = h[:, -1].float()
                    proj = cur @ v
                    nh = h.clone()
                    nh[:, -1] = (cur - sc * proj.unsqueeze(-1) * v).to(nh.dtype)
                    # 从实际写回且转换过 dtype 的隐状态读 after，避免只记录理论值。
                    after = nh[:, -1].float() @ v
                    phase = "prefill" if not new else "generation"
                    trace.append({
                        "step": len(trace), "phase": phase,
                        "generation_step": None if phase == "prefill" else len(new),
                        "proj_before": float(proj[0]), "proj_after": float(after[0]),
                    })
                    return (nh,) + out[1:] if isinstance(out, tuple) else nh
                handler = layers[layer_index].register_forward_hook(hook)
                hook_registered = True
            new, finish_reason = [], "budget"
            try:
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([prefix_ids], device=DEV), use_cache=True)
                    past = out.past_key_values
                    for _ in range(args.gen):
                        logits = out.logits[0, -1].float() / max(args.temp, 1e-5)
                        nid = int(torch.multinomial(F.softmax(logits, -1), 1))
                        new.append(nid)
                        if nid in exit_ids or nid == tok.eos_token_id:
                            finish_reason = "exit" if nid in exit_ids else "eos"
                            break
                        out = model(input_ids=torch.tensor([[nid]], device=DEV),
                                    past_key_values=past, use_cache=True)
                        past = out.past_key_values
            finally:
                if handler is not None:
                    handler.remove()
                    registry = handler.hooks_dict_ref()
                    # 直接核对 hook id 已离开注册表；无注册表时保守标 False。
                    hook_removed = bool(registry is not None and handler.id not in registry)
            target_engagement = None
            if direction is not None:
                target_engagement = summarize_projection_trace(
                    projection_trace, hook_registered=hook_registered,
                    hook_removed=hook_removed,
                    expected_forward_count=max(1, len(new)))
            # diversity 继续使用旧口径 text；特殊 token 文本仅供全文审计。
            text = tok.decode(new, skip_special_tokens=True)
            text_with_special_tokens = tok.decode(new, skip_special_tokens=False)
            sample = make_sample_record(
                model=name, item_id=raw["item_id"], pi=raw["pi"], cut=cut, group=group,
                sample_index=sample_index, temperature=args.temp, seed=sample_seed,
                top_p=None, top_k=None, intervention_strength=scale, text=text,
                text_with_special_tokens=text_with_special_tokens,
                token_ids=new, finish_reason=finish_reason,
                projection_trace=projection_trace if direction is not None else [],
                target_engagement=target_engagement)
            sample["health"] = health_scan(text)
            records.append(sample)
        return records

    def collect_item(pi, source):
        item_id = stable_item_id(source, pi)
        try:
            pre = tok.apply_chat_template([{"role": "user", "content": source["q"]}],
                                          tokenize=False, add_generation_prompt=True)
        except Exception as exc:
            raise SkipItem(f"template:{type(exc).__name__}: {exc}") from exc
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
        if hi - lo < 100:
            raise SkipItem(f"think_region_too_short:{hi - lo}")
        full = pid + gen_ids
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
            pts.append({
                "cut": cut,
                "h": out.hidden_states[layer_index + 1][0, -1].float().cpu().numpy(),
                "h_ab": out_ab.hidden_states[layer_index + 1][0, -1].float().cpu().numpy(),
                "te": float(F.softmax(out.logits[0, -1].float(), -1)[exit_ids].sum()),
            })
        if len(pts) < 2 * args.cuts_per_group:
            raise SkipItem(f"insufficient_points:{len(pts)}")
        return {"item_id": item_id, "pi": pi, "body": hi - lo, "full": full,
                "cut": np.asarray([p["cut"] for p in pts], dtype=np.int64),
                "h": np.stack([p["h"] for p in pts]),
                "h_ab": np.stack([p["h_ab"] for p in pts]),
                "te": np.asarray([p["te"] for p in pts], dtype=float)}

    completed_records = {(r["pi"], r["item_id"]): r for r in store.iter_records()
                         if r.get("status") == "complete"}

    def calibration_path(pi, item_id):
        return out_dir / "calibration" / f"pi_{pi:04d}_{sha256_text(item_id)[:16]}.npz"

    def save_calibration(raw):
        path = calibration_path(raw["pi"], raw["item_id"])
        atomic_savez(path, h=raw["h"], h_ab=raw["h_ab"], te=raw["te"], cut=raw["cut"],
                     full=np.asarray(raw["full"], dtype=np.int64))
        raw["calibration_path"] = path.relative_to(ROOT).as_posix()
        raw["calibration_sha256"] = sha256_file(str(path))

    def load_calibration(rec):
        path = ROOT / rec["calibration_path"]
        if sha256_file(str(path)) != rec["calibration_sha256"]:
            raise ValueError(f"校准文件 sha 漂移: {path}")
        with np.load(path) as data:
            raw = {"item_id": rec["item_id"], "pi": rec["pi"], "body": rec["body"],
                   "h": data["h"], "h_ab": data["h_ab"], "te": data["te"],
                   "cut": data["cut"], "full": data["full"].tolist(),
                   "calibration_path": rec["calibration_path"],
                   "calibration_sha256": rec["calibration_sha256"], "resumed": True}
        return raw

    raw_items = []
    for pi in range(min(args.n, len(probs))):
        item_id = stable_item_id(probs[pi], pi)
        if (pi, item_id) in completed_records:
            raw_items.append(load_calibration(completed_records[(pi, item_id)]))
            print(f"[{name}|{item_id}] 已从完整题目与校准文件恢复", flush=True)
            continue
        try:
            raw = collect_item(pi, probs[pi])
            save_calibration(raw)
            raw_items.append(raw)
        except SkipItem as exc:
            rec = {"schema_version": ITEM_SCHEMA, "model": name, "analysis": args.analysis,
                   "item_id": item_id, "pi": pi, "status": "skipped", "reason": str(exc),
                   "groups": {}, "points": []}
            store.save(rec)
            write_run_result(store, args, provenance)
            print(f"[{name}|{item_id}] skipped: {exc}", flush=True)
        except Exception as exc:
            reason = f"collection:{type(exc).__name__}: {exc}"
            rec = {"schema_version": ITEM_SCHEMA, "model": name, "analysis": args.analysis,
                   "item_id": item_id, "pi": pi, "status": "failed", "reason": reason,
                   "groups": {}, "points": []}
            store.save(rec)
            write_run_result(store, args, provenance)
            print(f"[{name}|{item_id}] failed: {reason}", flush=True)

    # 若恢复后可用题集合改变，旧 complete fold 与新 fold 不再属于同一 LOQO 划分。
    current_ids = {raw["item_id"] for raw in raw_items}
    if args.analysis == "crossfit":
        for previous_item in completed_records.values():
            previous_fold = previous_item.get("fold", {})
            expected_ids = {previous_fold.get("test", {}).get("item_id")}
            expected_ids.update(d.get("item_id") for d in previous_fold.get("train", []))
            expected_ids.discard(None)
            if expected_ids != current_ids:
                raise ValueError("恢复后可用题集合改变，禁止混用旧 fold；请使用新 --out 目录")

    # 已恢复题重新进入 raw_items 供其他 fold 训练，但自身采样不重复执行。
    fold_dir = out_dir / "folds"
    for index, raw in enumerate(raw_items):
        if raw.get("resumed"):
            continue
        if args.analysis == "crossfit":
            fold = fit_loqo_fold(raw_items, index, te_q=args.te_q,
                                 te_partition=args.te_partition,
                                 n_rand=args.n_rand, seed=args.seed)
        else:
            fold = fit_in_sample(raw, te_q=args.te_q, te_partition=args.te_partition,
                                 n_rand=args.n_rand, seed=args.seed + raw["pi"])
        artifact_rel = artifact_sha = None
        if fold["valid"]:
            artifact = fold_dir / f"pi_{raw['pi']:04d}_{sha256_text(raw['item_id'])[:16]}.npz"
            save_fold_npz(fold, artifact)
            artifact_rel = artifact.relative_to(ROOT).as_posix()
            artifact_sha = sha256_file(str(artifact))
        status = ("in_progress" if fold["ext_valid"]
                  else ("total_only" if fold["total_valid"] else "invalid"))
        reason = fold["reason"] if status == "invalid" else fold["ext_reason"]
        rec = {"schema_version": ITEM_SCHEMA, "model": name, "analysis": args.analysis,
               "te_partition": args.te_partition,
               "item_id": raw["item_id"], "pi": raw["pi"], "body": raw["body"],
               "status": status, "reason": reason,
               "fold": fold_metadata(fold, artifact_rel, artifact_sha),
               "calibration_path": raw["calibration_path"],
               "calibration_sha256": raw["calibration_sha256"],
               "points": [], "groups": {}, "target_engagement": None}
        if status != "in_progress":
            store.save(rec)
            write_run_result(store, args, provenance)
            print(f"[{name}|{raw['item_id']}] {status}: {reason}", flush=True)
            continue
        v_ext = np.asarray(fold["v_ext"], dtype=float)
        projections = np.asarray(raw["h"], dtype=float) @ v_ext
        order = np.argsort(-projections, kind="mergesort")
        fire_positions = order[:args.cuts_per_group]
        nofire_positions = order[-args.cuts_per_group:]
        try:
            for group, positions in (("fire", fire_positions), ("nofire", nofire_positions),
                                     ("nofire_suppress", nofire_positions)):
                for pos in positions:
                    cut = int(raw["cut"][pos])
                    samples = sample_at(raw, cut, group,
                                        v_ext=v_ext if group == "nofire_suppress" else None)
                    rec["points"].append({
                        "cut": cut, "group": group, "projection": float(projections[pos]),
                        "samples": samples, "diversity": sample_diversity(samples),
                    })
                    update_item_target_engagement(rec)
                    # 每个点也单独原子写一次；题目级文件始终包含已完成的全部点。
                    store.save(rec)
            rec["groups"] = {group: group_summary(rec["points"], group) for group in GROUPS}
            rec["status"] = "complete"
            store.save(rec)
        except Exception as exc:
            rec["status"] = "failed"
            rec["reason"] = f"sampling:{type(exc).__name__}: {exc}"
            rec["groups"] = {group: group_summary(rec["points"], group) for group in GROUPS}
            store.save(rec)
            print(f"[{name}|{raw['item_id']}] failed: {rec['reason']}", flush=True)
        write_run_result(store, args, provenance)
        if rec["status"] == "complete":
            print(f"[{name}|{raw['item_id']}] saved {len(rec['points'])} points", flush=True)

    result = write_run_result(store, args, provenance)
    print(f"\n[{name}] SUMM {json.dumps(result['summ'], ensure_ascii=False)}", flush=True)
    print(f"DONE q1x_sample {name} -> {out_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()