#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""采样记录 schema、多样性计算与逐题原子恢复；不依赖模型或 torch。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import numpy as np

from ecot.utils.io import sha256_text, write_json

SAMPLE_SCHEMA = "q1x-sample.v2"
ITEM_SCHEMA = "q1x-sample-item.v2"
SAMPLE_REQUIRED = (
    "schema_version", "model", "item_id", "pi", "cut", "group", "sample_index",
    "temperature", "seed", "top_p", "top_k", "intervention_strength", "text",
    "text_with_special_tokens", "token_ids", "finish_reason", "projection_trace",
    "target_engagement",
)

TOK_RE = re.compile(r"[A-Za-z]+|[\u4e00-\u9fff]|\d+(?:\.\d+)?")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def jaccard_dist(a, b):
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / max(1, len(a | b))


def diversity(texts):
    """采样多样性口径；只接受文本，不接触模型。"""
    sets = [set(TOK_RE.findall(t)) for t in texts]
    pairs = [jaccard_dist(sets[i], sets[j])
             for i in range(len(sets)) for j in range(i + 1, len(sets))]
    nums = []
    for text in texts:
        match = NUM_RE.findall(text)
        nums.append(match[0] if match else None)
    return {
        "div": float(np.mean(pairs)) if pairs else 0.0,
        "uniq_first_num": len(set(nums)) / max(1, len(nums)),
        "len_mean": float(np.mean([len(TOK_RE.findall(t)) for t in texts])) if texts else 0.0,
        "n_samples": len(texts),
    }


def sample_diversity(samples: list[dict]) -> dict:
    """legacy diversity 只读 text，不读特殊 token 审计字段。"""
    return diversity([sample["text"] for sample in samples])


def make_sample_record(*, model: str, item_id: str, pi: int, cut: int, group: str,
                       sample_index: int, temperature: float, seed: int,
                       top_p: float | None, top_k: int | None,
                       intervention_strength: float, text: str,
                       text_with_special_tokens: str,
                       token_ids: list[int], finish_reason: str,
                       projection_trace: list[dict] | None = None,
                       target_engagement: dict | None = None) -> dict:
    rec = dict(schema_version=SAMPLE_SCHEMA, model=str(model), item_id=str(item_id),
               pi=int(pi), cut=int(cut), group=str(group), sample_index=int(sample_index),
               temperature=float(temperature), seed=int(seed), top_p=top_p, top_k=top_k,
               intervention_strength=float(intervention_strength), text=str(text),
               text_with_special_tokens=str(text_with_special_tokens),
               token_ids=[int(v) for v in token_ids], finish_reason=str(finish_reason),
               projection_trace=list(projection_trace or []),
               target_engagement=target_engagement)
    validate_sample_record(rec)
    return rec


def validate_sample_record(rec: dict) -> None:
    missing = [key for key in SAMPLE_REQUIRED if key not in rec]
    if missing:
        raise ValueError("采样记录缺字段: " + ",".join(missing))
    if rec["schema_version"] != SAMPLE_SCHEMA:
        raise ValueError("采样 schema 不匹配")
    if not all(isinstance(rec[key], str)
               for key in ("text", "text_with_special_tokens")):
        raise ValueError("两种完整文本字段类型错误")
    if not isinstance(rec["token_ids"], list) or not isinstance(rec["projection_trace"], list):
        raise ValueError("token_ids 和 projection_trace 必须是列表")
    if rec["top_p"] is not None and not 0 < float(rec["top_p"]) <= 1:
        raise ValueError("top_p 必须在 (0,1] 或为 null")
    if rec["top_k"] is not None and int(rec["top_k"]) < 1:
        raise ValueError("top_k 必须 >=1 或为 null")


def summarize_projection_trace(trace: list[dict], *, hook_registered: bool,
                               hook_removed: bool, expected_forward_count: int,
                               near_zero_threshold: float = 1e-5) -> dict:
    """汇总一次抑制采样的逐前向投影；空轨迹不伪造零均值。"""
    before = [abs(float(row["proj_before"])) for row in trace]
    after = [abs(float(row["proj_after"])) for row in trace]
    n = len(trace)
    near_count = sum(value <= near_zero_threshold for value in after)
    return {
        "n_samples": 1, "n_forwards": n,
        "n_prefill": sum(row.get("phase") == "prefill" for row in trace),
        "n_generation": sum(row.get("phase") == "generation" for row in trace),
        "before_abs_sum": float(sum(before)) if n else 0.0,
        "after_abs_sum": float(sum(after)) if n else 0.0,
        "before_abs_mean": float(sum(before) / n) if n else None,
        "after_abs_mean": float(sum(after) / n) if n else None,
        "before_abs_max": max(before) if before else None,
        "after_abs_max": max(after) if after else None,
        "max_after": max(after) if after else None,
        "near_zero_threshold": float(near_zero_threshold),
        "near_zero_count": int(near_count),
        "after_near_zero": bool(n and near_count == n),
        "hook_registered": bool(hook_registered),
        "hook_removed": bool(hook_removed),
        "expected_forward_count": int(expected_forward_count),
        "observed_forward_count": n,
        "forward_count_matches": n == int(expected_forward_count),
    }


def merge_target_engagement(summaries: list[dict | None]) -> dict | None:
    """合并样本、题目或 run 级汇总；无干预记录时返回 None。"""
    present = [s for s in summaries if s is not None]
    if not present:
        return None
    n_samples = sum(int(s["n_samples"]) for s in present)
    n_forwards = sum(int(s["n_forwards"]) for s in present)
    before_sum = sum(float(s["before_abs_sum"]) for s in present)
    after_sum = sum(float(s["after_abs_sum"]) for s in present)
    near_count = sum(int(s["near_zero_count"]) for s in present)
    max_after_values = [float(s["max_after"]) for s in present if s["max_after"] is not None]
    before_max_values = [float(s["before_abs_max"]) for s in present
                         if s.get("before_abs_max") is not None]
    thresholds = {float(s["near_zero_threshold"]) for s in present}
    registered_count = sum(int(s.get("hook_registered_count",
                                      bool(s.get("hook_registered", False)))) for s in present)
    removed_count = sum(int(s.get("hook_removed_count",
                                   bool(s.get("hook_removed", False)))) for s in present)
    mismatch_count = sum(int(s.get("forward_mismatch_count",
                                   not s.get("forward_count_matches", False))) for s in present)
    return {
        "n_samples": n_samples, "n_forwards": n_forwards,
        "n_prefill": sum(int(s.get("n_prefill", 0)) for s in present),
        "n_generation": sum(int(s.get("n_generation", 0)) for s in present),
        "before_abs_sum": before_sum, "after_abs_sum": after_sum,
        "before_abs_mean": before_sum / n_forwards if n_forwards else None,
        "after_abs_mean": after_sum / n_forwards if n_forwards else None,
        "before_abs_max": max(before_max_values) if before_max_values else None,
        "after_abs_max": max(max_after_values) if max_after_values else None,
        "max_after": max(max_after_values) if max_after_values else None,
        "near_zero_threshold": min(thresholds) if len(thresholds) == 1 else None,
        "near_zero_count": near_count,
        "after_near_zero": bool(n_forwards and near_count == n_forwards),
        "hook_registered_count": registered_count,
        "hook_removed_count": removed_count,
        "all_hooks_registered": registered_count == n_samples,
        "all_hooks_removed": removed_count == n_samples,
        "forward_mismatch_count": mismatch_count,
    }


def derived_seed(base_seed: int, *parts) -> int:
    payload = "|".join([str(base_seed), *(str(p) for p in parts)])
    return int.from_bytes(bytes.fromhex(sha256_text(payload))[:8], "big") & 0x7FFFFFFF


class QuestionStore:
    """一题一个 JSON；只把 complete 题视为可恢复，失败题可在下次重试。"""

    def __init__(self, directory: str | os.PathLike):
        self.directory = Path(directory)
        self.items_dir = self.directory / "items"
        self.items_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, pi: int, item_id: str) -> Path:
        digest = sha256_text(str(item_id))[:16]
        return self.items_dir / f"pi_{int(pi):04d}_{digest}.json"

    def save(self, rec: dict) -> Path:
        if rec.get("schema_version") != ITEM_SCHEMA:
            raise ValueError("题目 schema 不匹配")
        for point in rec.get("points", []):
            for sample in point.get("samples", []):
                validate_sample_record(sample)
        path = self.path_for(rec["pi"], rec["item_id"])
        write_json(str(path), rec)
        return path

    def iter_records(self):
        for path in sorted(self.items_dir.glob("pi_*.json")):
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            rec["_path"] = path.relative_to(self.directory).as_posix()
            yield rec

    def load_all(self) -> list[dict]:
        return sorted(self.iter_records(), key=lambda r: (r["pi"], r["item_id"]))

    def completed_keys(self) -> set[tuple[int, str]]:
        return {(r["pi"], r["item_id"]) for r in self.iter_records()
                if r.get("status") == "complete"}