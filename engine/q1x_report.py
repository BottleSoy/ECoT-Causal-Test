#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage0 纯离线报告：只读 core/sample JSON，不写回或修改输入。

统计单位始终是题；bootstrap 不把 token、cut 或单条采样当作独立题。
健康字段和已知 invalid 仅机械汇总，语义有效性不在本报告器内判定。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecot.q1_provenance import resolve_path, source_records  # noqa: E402
from ecot.q1_records import derived_seed, sample_diversity  # noqa: E402
from ecot.q1x_crossfit import partial_spearman_multi  # noqa: E402
from ecot.utils.io import sha256_file  # noqa: E402

ANALYSES = ("legacy", "crossfit")
PARTITIONS = ("legacy-overlap", "disjoint")
GROUPS = ("fire", "nofire", "nofire_suppress")
CORE_METRICS = ("sp_ext", "sp_ext_partial")
JOINT_METRIC = "sp_ext_partial_cut_hnorm"
CONFIDENCE = 0.95
MIN_QUESTIONS = 3

SEMANTIC_REVIEW_BOUNDARY = {
    "semantic_validity_assessed": False,
    "health_use": "health 与 invalid 只机械汇总；rep8 低、clean=true 或 degenerate=false 均不等于语义有效。",
    "gemma_historical_intervention_cells": "known_invalid",
    "gemma_current_intervention_cells": "requires_manual_semantic_review",
    "gemma_note": "gemma 历史干预格已知作废；当前高 div 不得直接解释为探索。",
    "reporter_actions": "不修改读数，不自动判定 gemma 或任何其他模型语义有效。",
}


def finite_float(value) -> float | None:
    """只接受有限数值；bool、字符串、NaN 和 Inf 均不进入统计。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def strict_int(value) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def item_key(item_id, pi) -> tuple[str, int] | None:
    pi = strict_int(pi)
    return (item_id, pi) if isinstance(item_id, str) and item_id and pi is not None else None


def key_record(key: tuple[str, int]) -> dict:
    return {"item_id": key[0], "pi": key[1]}


def display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def bootstrap_mean_ci(values, *, n_boot: int = 10000, seed: int = 0,
                      confidence: float = CONFIDENCE) -> dict:
    """题级有放回 bootstrap 的 percentile 均值区间；调用方负责最小题数门槛。"""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("bootstrap 输入必须是一维非空有限数值")
    if n_boot < 1 or not 0 < confidence < 1:
        raise ValueError("n_boot 必须 >=1，confidence 必须在 (0,1)")
    rng = np.random.default_rng(int(seed))
    boot = np.empty(n_boot, dtype=float)
    # 分批避免把 n_boot×n_questions 的索引矩阵一次性放入内存。
    for start in range(0, n_boot, 512):
        stop = min(n_boot, start + 512)
        indices = rng.integers(0, array.size, size=(stop - start, array.size))
        boot[start:stop] = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return {"low": float(low), "high": float(high)}


def question_summary(values, *, n_boot: int, seed: int) -> dict:
    vals = [value for value in (finite_float(v) for v in values) if value is not None]
    result = {
        "n_questions": len(vals),
        "mean": float(np.mean(vals)) if vals else None,
        "ci95": None,
        "ci_status": "insufficient_questions",
    }
    if len(vals) >= MIN_QUESTIONS:
        result["ci95"] = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
        result["ci_status"] = "ok"
    return result


def core_metric_summary(values, *, n_boot: int, seed: int) -> dict:
    vals = [value for value in (finite_float(v) for v in values) if value is not None]
    result = question_summary(vals, n_boot=n_boot, seed=seed)
    result["n_valid_questions"] = len(vals)
    result["sign_counts"] = {
        "negative": sum(v < 0 for v in vals),
        "zero": sum(v == 0 for v in vals),
        "positive": sum(v > 0 for v in vals),
    }
    return result


def joint_control_from_series(series) -> tuple[float | None, str | None]:
    """只派生联合控制指标；失败原因单列，不改变原 ext 题的资格。"""
    if not isinstance(series, list) or not series:
        return None, "missing_or_empty_series"
    if any(not isinstance(row, dict) for row in series):
        return None, "invalid_series_row"
    columns = {}
    for key in ("pe", "H", "cut", "hn"):
        values = [finite_float(row.get(key)) for row in series]
        if any(value is None for value in values):
            return None, f"{key}_missing_or_nonfinite"
        columns[key] = values
    value = finite_float(partial_spearman_multi(
        columns["pe"], columns["H"], np.column_stack((columns["cut"], columns["hn"]))))
    return (value, None) if value is not None else (None, "invalid_or_insufficient_partial")


class SourceLedger:
    """登记实际读取的文件、原产物内嵌源码 sha 和机械数据问题。"""

    def __init__(self, root: Path):
        self.root = root
        self.inputs: list[dict] = []
        self.issues: list[dict] = []
        self.known_invalid: list[dict] = []
        self.origin_code: dict[str, dict] = {}
        self.origin_artifacts: dict[tuple, dict] = {}

    def issue(self, kind: str, path: Path | str | None, reason: str) -> None:
        if path is None:
            shown = None
        else:
            candidate = Path(path)
            shown = candidate.as_posix() if not candidate.is_absolute() else display_path(
                candidate, self.root)
        self.issues.append({"kind": kind, "path": shown, "reason": reason})

    def _origin_code(self, provenance: dict, reported_by: str) -> None:
        sources = provenance.get("code", {}).get("source_files", {})
        if not isinstance(sources, dict):
            return
        for path, record in sources.items():
            entry = self.origin_code.setdefault(str(path), {
                "path": str(path), "sha256_values": set(), "reported_by": set(),
                "missing_sha256_from": set(),
            })
            entry["reported_by"].add(reported_by)
            sha = record.get("sha256") if isinstance(record, dict) else None
            if isinstance(sha, str) and sha:
                entry["sha256_values"].add(sha)
            else:
                entry["missing_sha256_from"].add(reported_by)

    def _origin_artifact(self, role: str, record: dict, reported_by: str) -> None:
        if not isinstance(record, dict):
            return
        key = (role, str(record.get("path")), record.get("sha256"))
        entry = self.origin_artifacts.setdefault(key, {
            "role": role, "path": key[1], "sha256": key[2], "reported_by": set(),
        })
        entry["reported_by"].add(reported_by)

    def collect_origin(self, obj: dict, reported_by: str) -> None:
        provenance = obj.get("provenance", {})
        if not isinstance(provenance, dict):
            return
        self._origin_code(provenance, reported_by)
        self._origin_artifact("question_source", provenance.get("question_source"), reported_by)
        artifacts = provenance.get("input_artifacts", {})
        if isinstance(artifacts, dict):
            for role, record in artifacts.items():
                self._origin_artifact(str(role), record, reported_by)

    def load(self, path: Path, kind: str) -> tuple[dict | None, dict]:
        record = {"path": display_path(path, self.root), "kind": kind}
        if not path.is_file():
            record.update(exists=False, sha256=None)
            self.issue("missing_input", path, f"缺少 {kind}")
            return None, record
        record.update(exists=True, size_bytes=path.stat().st_size,
                      sha256=sha256_file(str(path)))
        self.inputs.append(record)
        try:
            with open(path, encoding="utf-8") as handle:
                obj = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self.issue("unreadable_input", path, f"{type(exc).__name__}: {exc}")
            return None, record
        if not isinstance(obj, dict):
            self.issue("invalid_input_shape", path, "顶层 JSON 必须是对象")
            return None, record
        self.collect_origin(obj, record["path"])
        return obj, record

    def provenance(self, parameters: dict) -> dict:
        source_files = []
        for path in sorted(self.origin_code):
            entry = self.origin_code[path]
            source_files.append({
                "path": path,
                "sha256_values": sorted(entry["sha256_values"]),
                "consistent_sha256": len(entry["sha256_values"]) == 1,
                "reported_by": sorted(entry["reported_by"]),
                "missing_sha256_from": sorted(entry["missing_sha256_from"]),
            })
        artifacts = []
        for key in sorted(self.origin_artifacts, key=lambda value: tuple(str(v) for v in value)):
            entry = self.origin_artifacts[key]
            artifacts.append({**{k: v for k, v in entry.items() if k != "reported_by"},
                              "reported_by": sorted(entry["reported_by"])})
        analysis_paths = [
            Path(__file__), ROOT / "ecot/q1_records.py", ROOT / "ecot/q1x_crossfit.py",
            ROOT / "ecot/q1_provenance.py", ROOT / "ecot/utils/io.py",
        ]
        return {
            "input_root": display_path(self.root, ROOT),
            "input_files": sorted(self.inputs, key=lambda row: (row["path"], row["kind"])),
            "source_files": source_files,
            "source_artifacts": artifacts,
            "analysis_code": {"source_files": source_records(analysis_paths)},
            "parameters": parameters,
        }


def core_cell(ledger: SourceLedger, obj: dict, source: dict, *, analysis: str,
              partition: str, model: str, n_boot: int, seed: int) -> dict:
    raw_items = obj.get("items", [])
    if not isinstance(raw_items, list):
        ledger.issue("invalid_core_items", Path(source["path"]), "items 必须是列表")
        raw_items = []
    rows = []
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            ledger.issue("invalid_core_item", Path(source["path"]), f"items[{index}] 不是对象")
            continue
        key = item_key(item.get("item_id"), item.get("pi"))
        status = item.get("status")
        metric_issues = []
        values = {}
        for metric in CORE_METRICS:
            raw_value = item.get(metric)
            value = finite_float(raw_value) if status == "complete" else None
            values[metric] = value
            if status == "complete" and value is None:
                metric_issues.append(f"{metric}_missing_or_nonfinite")
        joint_value, joint_issue = (joint_control_from_series(item.get("series"))
                                    if status == "complete" else (None, None))
        values[JOINT_METRIC] = joint_value
        rows.append({
            **(key_record(key) if key is not None else {
                "item_id": item.get("item_id"), "pi": item.get("pi")}),
            "status": status, "eligible_question": bool(key is not None and status == "complete"),
            "duplicate_key": False, **values, "metric_issues": metric_issues,
            "joint_control_issue": joint_issue,
        })
    counts = Counter(key for row in rows
                     if (key := item_key(row.get("item_id"), row.get("pi"))) is not None)
    for row in rows:
        key = item_key(row.get("item_id"), row.get("pi"))
        row["duplicate_key"] = bool(key is not None and counts[key] > 1)
        if row["duplicate_key"] or key is None:
            row["eligible_question"] = False
        if key is not None and counts[key] > 1:
            ledger.issue("duplicate_core_question", Path(source["path"]),
                         f"重复 item_id/pi: {key[0]}/{key[1]}")
    eligible = [row for row in rows if row["eligible_question"]]
    metrics = {}
    for metric in (*CORE_METRICS, JOINT_METRIC):
        metric_seed = derived_seed(seed, "core", analysis, partition, model, metric)
        metrics[metric] = core_metric_summary(
            [row[metric] for row in eligible], n_boot=n_boot, seed=metric_seed)
    cell = {
        "analysis": analysis, "partition": partition, "model": model,
        "source_path": source["path"], "source_sha256": source.get("sha256"),
        "reported_analysis": obj.get("analysis"), "reported_partition": obj.get("te_partition"),
        "n_items": len(rows), "n_eligible_items": len(eligible),
        "items": rows, "metrics": metrics,
    }
    for field in ("invalid", "total_only", "skipped"):
        entries = obj.get(field, [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict):
                ledger.known_invalid.append({
                    "source": "core", "known_invalid_kind": field,
                    "analysis": analysis, "partition": partition, "model": model,
                    "item_id": entry.get("item_id"), "pi": entry.get("pi"),
                    "reason": entry.get("reason", entry.get("ext_reason")),
                    "source_path": source["path"],
                })
    return cell


def collect_core(ledger: SourceLedger, *, n_boot: int, seed: int) -> tuple[list, dict]:
    cells = {}
    for analysis in ANALYSES:
        for partition in PARTITIONS:
            directory = ledger.root / f"q1x2_{analysis}" / partition
            if not directory.is_dir():
                ledger.issue("missing_core_directory", directory, "缺少 core 四格目录")
                continue
            for path in sorted(directory.glob("*.json")):
                obj, source = ledger.load(path, "core")
                if obj is None:
                    continue
                model = path.stem
                cell = core_cell(ledger, obj, source, analysis=analysis, partition=partition,
                                 model=model, n_boot=n_boot, seed=seed)
                cells[(analysis, partition, model)] = cell
    return list(cells.values()), cells


def core_item_map(cell: dict | None) -> dict[tuple[str, int], dict]:
    if cell is None:
        return {}
    result = {}
    for row in cell["items"]:
        key = item_key(row.get("item_id"), row.get("pi"))
        if key is not None and not row["duplicate_key"]:
            result[key] = row
    return result


def paired_core(baseline: dict | None, target: dict | None, *, comparison: str,
                model: str, metric: str, n_boot: int, seed: int, **labels) -> dict:
    left, right = core_item_map(baseline), core_item_map(target)
    pairs, missing = [], []
    for key in sorted(set(left) | set(right), key=lambda value: (value[1], value[0])):
        left_row, right_row = left.get(key), right.get(key)
        if left_row is None or right_row is None:
            missing.append({**key_record(key), "reason": "missing_question",
                            "baseline_present": left_row is not None,
                            "target_present": right_row is not None})
            continue
        left_value = finite_float(left_row.get(metric)) if left_row["eligible_question"] else None
        right_value = finite_float(right_row.get(metric)) if right_row["eligible_question"] else None
        if left_value is None or right_value is None:
            missing.append({**key_record(key), "reason": "missing_metric_or_ineligible_question",
                            "baseline_value": left_value, "target_value": right_value})
            continue
        pairs.append({**key_record(key), "baseline": left_value,
                      "target": right_value, "delta": right_value - left_value})
    summary = question_summary([row["delta"] for row in pairs], n_boot=n_boot, seed=seed)
    return {"comparison": comparison, "model": model, "metric": metric, **labels,
            "pairs": pairs, "missing": missing, "n_missing": len(missing), **summary}


def core_comparisons(cells: dict, *, n_boot: int, seed: int) -> list:
    models = sorted({model for _, _, model in cells})
    output = []
    for model in models:
        for partition in PARTITIONS:
            baseline = cells.get(("legacy", partition, model))
            target = cells.get(("crossfit", partition, model))
            if baseline is None and target is None:
                continue
            for metric in CORE_METRICS:
                pair_seed = derived_seed(seed, "core-pair", "crossfit-minus-legacy",
                                         partition, model, metric)
                output.append(paired_core(
                    baseline, target, comparison="crossfit_minus_legacy", model=model,
                    metric=metric, n_boot=n_boot, seed=pair_seed, partition=partition))
        for analysis in ANALYSES:
            baseline = cells.get((analysis, "legacy-overlap", model))
            target = cells.get((analysis, "disjoint", model))
            if baseline is None and target is None:
                continue
            for metric in CORE_METRICS:
                pair_seed = derived_seed(seed, "core-pair", "disjoint-minus-overlap",
                                         analysis, model, metric)
                output.append(paired_core(
                    baseline, target, comparison="disjoint_minus_legacy-overlap", model=model,
                    metric=metric, n_boot=n_boot, seed=pair_seed, analysis=analysis))
    return output


def validate_sample(sample: dict, *, point: dict, group: str, item: dict,
                    expected_k: int) -> list[str]:
    errors = []
    required = ("text", "text_with_special_tokens", "token_ids", "seed", "cut", "group",
                "sample_index")
    for field in required:
        if field not in sample or sample[field] is None:
            errors.append(f"missing_{field}")
    for field in ("text", "text_with_special_tokens"):
        if field in sample and not isinstance(sample[field], str):
            errors.append(f"invalid_{field}")
    if "token_ids" in sample and (not isinstance(sample["token_ids"], list)
                                  or any(strict_int(v) is None for v in sample["token_ids"])):
        errors.append("invalid_token_ids")
    for field in ("seed", "cut", "sample_index"):
        if field in sample and strict_int(sample[field]) is None:
            errors.append(f"invalid_{field}")
    if "group" in sample and sample["group"] != group:
        errors.append("sample_group_mismatch")
    if "cut" in sample and sample["cut"] != point.get("cut"):
        errors.append("sample_cut_mismatch")
    for field in ("item_id", "pi"):
        if field in sample and sample[field] != item.get(field):
            errors.append(f"sample_{field}_mismatch")
    return errors


def recompute_engagement(sample: dict, *, item_id=None, pi=None) -> dict:
    """从 token_ids 与原始 trace 重算；旧 expected 只读作审计，不参与公式。"""
    token_ids = sample.get("token_ids")
    trace = sample.get("projection_trace")
    token_ids_valid = isinstance(token_ids, list) and all(strict_int(v) is not None for v in token_ids)
    trace_valid = isinstance(trace, list)
    n_tokens = len(token_ids) if isinstance(token_ids, list) else None
    finish = sample.get("finish_reason") if isinstance(sample.get("finish_reason"), str) else None
    termination = "early_exit" if finish in ("exit", "eos") else (
        "budget" if finish == "budget" else "other")
    if n_tokens is None or finish not in ("exit", "eos", "budget"):
        expected = None
    elif finish in ("exit", "eos"):
        expected = n_tokens
    else:
        expected = n_tokens + 1
    observed = len(trace) if trace_valid else None
    errors = []
    if finish not in ("exit", "eos", "budget"):
        errors.append("unknown_finish_reason")
    if not token_ids_valid:
        errors.append("invalid_or_missing_token_ids")
    if not trace_valid:
        errors.append("invalid_or_missing_projection_trace")
    forwards = []
    if trace_valid:
        for index, row in enumerate(trace):
            if not isinstance(row, dict):
                errors.append(f"invalid_trace_row_{index}")
                forwards.append({"trace_index": index, "phase": None, "before_abs": None,
                                 "after_abs": None, "after_over_before_abs": None,
                                 "zero_before": None})
                continue
            before = finite_float(row.get("proj_before"))
            after = finite_float(row.get("proj_after"))
            if before is None or after is None:
                errors.append(f"nonfinite_or_missing_projection_{index}")
            before_abs = abs(before) if before is not None else None
            after_abs = abs(after) if after is not None else None
            zero_before = before_abs == 0 if before_abs is not None else None
            ratio = (after_abs / before_abs
                     if after_abs is not None and before_abs not in (None, 0) else None)
            forwards.append({
                "trace_index": index,
                "phase": row.get("phase") if isinstance(row.get("phase"), str) else None,
                "before_abs": before_abs, "after_abs": after_abs,
                "after_over_before_abs": ratio, "zero_before": zero_before,
            })
    before_values = [row["before_abs"] for row in forwards if row["before_abs"] is not None]
    after_values = [row["after_abs"] for row in forwards if row["after_abs"] is not None]
    ratios = [row["after_over_before_abs"] for row in forwards
              if row["after_over_before_abs"] is not None]
    before_sum = float(sum(before_values)) if before_values else None
    after_sum = float(sum(after_values)) if after_values else None
    recorded = sample.get("target_engagement")
    recorded = recorded if isinstance(recorded, dict) else {}
    return {
        "item_id": item_id if item_id is not None else sample.get("item_id"),
        "pi": pi if pi is not None else sample.get("pi"),
        "cut": sample.get("cut"), "sample_index": sample.get("sample_index"),
        "finish_reason": finish, "termination_class": termination,
        "n_tokens": n_tokens, "expected_forward_count": expected,
        "observed_forward_count": observed,
        "forward_count_matches": expected == observed if expected is not None and observed is not None else None,
        "n_prefill": sum(row["phase"] == "prefill" for row in forwards),
        "n_generation": sum(row["phase"] == "generation" for row in forwards),
        "n_unknown_phase": sum(row["phase"] not in ("prefill", "generation") for row in forwards),
        "before_abs_sum": before_sum, "after_abs_sum": after_sum,
        "before_abs_mean": float(np.mean(before_values)) if before_values else None,
        "after_abs_mean": float(np.mean(after_values)) if after_values else None,
        "after_abs_sum_over_before_abs_sum": (
            after_sum / before_sum if after_sum is not None and before_sum not in (None, 0) else None),
        "after_over_before_abs_per_forward_mean": float(np.mean(ratios)) if ratios else None,
        "ratio_denominator_zero": before_sum == 0 if before_sum is not None else None,
        "zero_before_count": sum(row["zero_before"] is True for row in forwards),
        "hook_registered": recorded.get("hook_registered") if isinstance(
            recorded.get("hook_registered"), bool) else None,
        "hook_removed": recorded.get("hook_removed") if isinstance(
            recorded.get("hook_removed"), bool) else None,
        "recorded_expected_forward_count_not_used": recorded.get("expected_forward_count"),
        "recorded_forward_count_matches_not_used": recorded.get("forward_count_matches"),
        "per_forward": forwards, "recompute_complete": not errors,
        "recompute_issues": errors,
    }


def engagement_summary(samples: list[dict]) -> dict:
    counted = [row for row in samples if row["expected_forward_count"] is not None
               and row["observed_forward_count"] is not None]
    forwards = [forward for row in samples for forward in row["per_forward"]]
    before_values = [row["before_abs"] for row in forwards if row["before_abs"] is not None]
    after_values = [row["after_abs"] for row in forwards if row["after_abs"] is not None]
    ratios = [row["after_over_before_abs"] for row in forwards
              if row["after_over_before_abs"] is not None]
    before_sum = float(sum(before_values)) if before_values else None
    after_sum = float(sum(after_values)) if after_values else None
    by_termination = {}
    for termination in ("early_exit", "budget", "other"):
        rows = [row for row in counted if row["termination_class"] == termination]
        by_termination[termination] = {
            "n_samples": len(rows),
            "n_tokens": sum(row["n_tokens"] for row in rows),
            "expected_forward_count": sum(row["expected_forward_count"] for row in rows),
            "observed_forward_count": sum(row["observed_forward_count"] for row in rows),
            "forward_count_matches": sum(row["forward_count_matches"] is True for row in rows),
            "forward_count_mismatches": sum(row["forward_count_matches"] is False for row in rows),
        }
    return {
        "expected_forward_rule": "exit/eos: len(token_ids)；budget: len(token_ids)+1；未知 finish_reason: null（不猜测）",
        "n_samples": len(samples), "n_recomputed_counts": len(counted),
        "n_recompute_complete": sum(row["recompute_complete"] for row in samples),
        "expected_forward_count_sum": sum(row["expected_forward_count"] for row in counted),
        "observed_forward_count_sum": sum(row["observed_forward_count"] for row in counted),
        "forward_count_matches": sum(row["forward_count_matches"] is True for row in counted),
        "forward_count_mismatches": sum(row["forward_count_matches"] is False for row in counted),
        "n_prefill": sum(row["n_prefill"] for row in samples),
        "n_generation": sum(row["n_generation"] for row in samples),
        "n_unknown_phase": sum(row["n_unknown_phase"] for row in samples),
        "before_abs_sum": before_sum, "after_abs_sum": after_sum,
        "before_abs_mean": float(np.mean(before_values)) if before_values else None,
        "after_abs_mean": float(np.mean(after_values)) if after_values else None,
        "after_abs_sum_over_before_abs_sum": (
            after_sum / before_sum if after_sum is not None and before_sum not in (None, 0) else None),
        "after_over_before_abs_per_forward_mean": float(np.mean(ratios)) if ratios else None,
        "ratio_denominator_zero": before_sum == 0 if before_sum is not None else None,
        "zero_before_forward_count": sum(value == 0 for value in before_values),
        "hook_registered_true": sum(row["hook_registered"] is True for row in samples),
        "hook_registered_false": sum(row["hook_registered"] is False for row in samples),
        "hook_registered_missing": sum(row["hook_registered"] is None for row in samples),
        "hook_removed_true": sum(row["hook_removed"] is True for row in samples),
        "hook_removed_false": sum(row["hook_removed"] is False for row in samples),
        "hook_removed_missing": sum(row["hook_removed"] is None for row in samples),
        "all_hooks_registered": (all(row["hook_registered"] is True for row in samples)
                                 if samples else None),
        "all_hooks_removed": (all(row["hook_removed"] is True for row in samples)
                              if samples else None),
        "by_termination": by_termination,
    }


def one_health_summary(entries: list[dict]) -> dict:
    records = [entry.get("health") for entry in entries]
    present = [record for record in records if isinstance(record, dict)]
    reasons = Counter(reason for record in present
                      for reason in record.get("degenerate_reasons", [])
                      if isinstance(reason, str))
    rep8 = [value for value in (finite_float(record.get("rep8")) for record in present)
            if value is not None]
    return {
        "n_samples": len(records), "n_health_records": len(present),
        "n_health_missing_or_invalid": len(records) - len(present),
        "n_degenerate_true": sum(record.get("degenerate") is True for record in present),
        "n_degenerate_false": sum(record.get("degenerate") is False for record in present),
        "n_clean_true": sum(record.get("clean") is True for record in present),
        "n_clean_false": sum(record.get("clean") is False for record in present),
        "degenerate_reason_counts": dict(sorted(reasons.items())),
        "rep8": {"n": len(rep8), "mean": float(np.mean(rep8)) if rep8 else None,
                 "min": min(rep8) if rep8 else None, "max": max(rep8) if rep8 else None},
    }


def health_summary(entries: list[dict]) -> dict:
    return {
        "interpretation": "mechanical_only_not_semantic_validity",
        "all": one_health_summary(entries),
        "by_group": {group: one_health_summary(
            [entry for entry in entries if entry["group"] == group]) for group in GROUPS},
    }


def sample_item(ledger: SourceLedger, rec: dict, source_path: str, *, expected_k: int):
    item = {"item_id": rec.get("item_id"), "pi": rec.get("pi"), "status": rec.get("status"),
            "source_path": source_path, "duplicate_key": False}
    points = rec.get("points", [])
    if not isinstance(points, list):
        points = []
    health_entries, engagements = [], []
    for point_index, point in enumerate(points):
        if not isinstance(point, dict):
            continue
        samples = point.get("samples", [])
        if not isinstance(samples, list):
            continue
        for sample_index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                continue
            health_entries.append({"group": point.get("group"), "health": sample.get("health")})
            if point.get("group") == "nofire_suppress":
                engagement = recompute_engagement(
                    sample, item_id=rec.get("item_id"), pi=rec.get("pi"))
                engagements.append(engagement)
                if engagement["termination_class"] == "other":
                    ledger.issue(
                        "unknown_finish_reason", Path(source_path),
                        f"item_id={rec.get('item_id')}, pi={rec.get('pi')}, "
                        f"cut={sample.get('cut')}, sample_index={sample.get('sample_index')}, "
                        f"finish_reason={sample.get('finish_reason')!r}; expected_forward_count=null")
    groups, item_issues = {}, []
    for group in GROUPS:
        selected = [point for point in points
                    if isinstance(point, dict) and point.get("group") == group]
        point_rows, group_issues, point_divs = [], [], []
        if not selected:
            group_issues.append("missing_group")
        for point_index, point in enumerate(selected):
            cut = strict_int(point.get("cut"))
            samples = point.get("samples")
            errors = []
            if cut is None:
                errors.append("invalid_or_missing_point_cut")
            if not isinstance(samples, list):
                errors.append("invalid_or_missing_samples")
                samples = []
            if len(samples) != expected_k:
                errors.append(f"K_incomplete:expected_{expected_k}:observed_{len(samples)}")
            sample_errors = []
            for sample in samples:
                if not isinstance(sample, dict):
                    sample_errors.append(["sample_not_object"])
                    continue
                sample_errors.append(validate_sample(
                    sample, point=point, group=group, item=rec, expected_k=expected_k))
            for sample_index, errors_for_sample in enumerate(sample_errors):
                errors.extend(f"sample_{sample_index}:{error}" for error in errors_for_sample)
            indices = [sample.get("sample_index") for sample in samples if isinstance(sample, dict)]
            if all(strict_int(index) is not None for index in indices):
                if sorted(indices) != list(range(expected_k)):
                    errors.append("sample_index_set_incomplete")
            div = None
            if not errors:
                div = finite_float(sample_diversity(samples)["div"])
                if div is None:
                    errors.append("nonfinite_diversity")
            if div is not None:
                point_divs.append(div)
            point_rows.append({"cut": point.get("cut"), "div": div,
                               "n_samples": len(samples), "complete": not errors,
                               "issues": errors})
            group_issues.extend(f"point_{point_index}:{error}" for error in errors)
        complete = bool(selected) and not group_issues
        groups[group] = {
            "div": float(np.mean(point_divs)) if complete and len(point_divs) == len(selected) else None,
            "n_cuts": len(selected),
            "n_samples": sum(row["n_samples"] for row in point_rows),
            "complete": complete, "issues": group_issues, "points": point_rows,
        }
        item_issues.extend(f"{group}:{issue}" for issue in group_issues)
    key = item_key(rec.get("item_id"), rec.get("pi"))
    if key is None:
        item_issues.append("invalid_or_missing_item_id_pi")
    if rec.get("status") != "complete":
        item_issues.append("item_status_not_complete")
    complete = not item_issues
    fire = groups["fire"]["div"]
    nofire = groups["nofire"]["div"]
    suppress = groups["nofire_suppress"]["div"]
    item.update({
        "diversity_complete": complete, "issues": item_issues, "groups": groups,
        "delta_fire_minus_nofire": fire - nofire if complete else None,
        "delta_suppress_minus_nofire": suppress - nofire if complete else None,
    })
    if not complete:
        ledger.issue("sample_item_incomplete", Path(source_path), ";".join(item_issues))
    if rec.get("status") != "complete":
        ledger.known_invalid.append({
            "source": "sample", "known_invalid_kind": rec.get("status"),
            "item_id": rec.get("item_id"), "pi": rec.get("pi"),
            "reason": rec.get("reason"), "source_path": source_path,
        })
    return item, engagements, health_entries


def sample_cell(ledger: SourceLedger, item_records: list[tuple[dict, dict]], *,
                analysis: str, partition: str, model: str, expected_k: int,
                n_boot: int, seed: int) -> dict:
    items, engagements, health_entries = [], [], []
    for rec, source in item_records:
        item, item_engagements, item_health = sample_item(
            ledger, rec, source["path"], expected_k=expected_k)
        items.append(item)
        engagements.extend(item_engagements)
        health_entries.extend(item_health)
    counts = Counter(key for row in items
                     if (key := item_key(row.get("item_id"), row.get("pi"))) is not None)
    for row in items:
        key = item_key(row.get("item_id"), row.get("pi"))
        if key is not None and counts[key] > 1:
            row["duplicate_key"] = True
            row["diversity_complete"] = False
            row["delta_fire_minus_nofire"] = row["delta_suppress_minus_nofire"] = None
            ledger.issue("duplicate_sample_question", Path(row["source_path"]),
                         f"重复 item_id/pi: {key[0]}/{key[1]}")
    complete = [row for row in items if row["diversity_complete"]]
    diversity = {}
    for group in GROUPS:
        metric_seed = derived_seed(seed, "sample", analysis, partition, model, group)
        diversity[group] = question_summary(
            [row["groups"][group]["div"] for row in complete],
            n_boot=n_boot, seed=metric_seed)
    deltas = {}
    for metric in ("delta_fire_minus_nofire", "delta_suppress_minus_nofire"):
        metric_seed = derived_seed(seed, "sample", analysis, partition, model, metric)
        deltas[metric] = question_summary([row[metric] for row in complete],
                                          n_boot=n_boot, seed=metric_seed)
    return {
        "analysis": analysis, "partition": partition, "model": model,
        "expected_k": expected_k, "n_item_files": len(items),
        "n_status_complete_items": sum(row["status"] == "complete" for row in items),
        "n_diversity_complete_items": len(complete), "items": items,
        "diversity": diversity, "deltas": deltas,
        "engagement": {"summary": engagement_summary(engagements), "samples": engagements},
        "health": health_summary(health_entries),
    }


def collect_samples(ledger: SourceLedger, *, expected_k: int, n_boot: int, seed: int) -> list:
    cells = []
    for analysis in ANALYSES:
        for partition in PARTITIONS:
            base = ledger.root / f"q1x_sample_{analysis}" / partition
            if not base.is_dir():
                ledger.issue("missing_sample_directory", base, "缺少 sample 四格目录")
                continue
            for model_dir in sorted(path for path in base.iterdir() if path.is_dir()):
                result_path = model_dir / "result.json"
                if result_path.is_file():
                    # result 只提供原运行谱系；所有统计均从 items 重算。
                    ledger.load(result_path, "sample_run_provenance")
                items_dir = model_dir / "items"
                if not items_dir.is_dir():
                    ledger.issue("missing_sample_items", items_dir, "缺少 items 目录")
                records = []
                for path in sorted(items_dir.glob("pi_*.json")):
                    obj, source = ledger.load(path, "sample_item")
                    if obj is not None:
                        records.append((obj, source))
                cells.append(sample_cell(
                    ledger, records, analysis=analysis, partition=partition,
                    model=model_dir.name, expected_k=expected_k, n_boot=n_boot, seed=seed))
    return cells


def build_report(input_root, *, bootstrap_samples: int = 10000,
                 bootstrap_seed: int = 20261201, expected_k: int = 4) -> dict:
    if bootstrap_samples < 1 or expected_k < 1:
        raise ValueError("bootstrap_samples 和 expected_k 必须 >=1")
    root = resolve_path(input_root)
    ledger = SourceLedger(root)
    core_rows, core_cells = collect_core(ledger, n_boot=bootstrap_samples, seed=bootstrap_seed)
    paired = core_comparisons(core_cells, n_boot=bootstrap_samples, seed=bootstrap_seed)
    samples = collect_samples(ledger, expected_k=expected_k, n_boot=bootstrap_samples,
                              seed=bootstrap_seed)
    parameters = {
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": bootstrap_seed,
        "bootstrap_unit": "question", "bootstrap_method": "percentile",
        "confidence_level": CONFIDENCE, "min_questions_for_ci": MIN_QUESTIONS,
        "seed_derivation": "ecot.q1_records.derived_seed(base_seed, stable cell/metric labels)",
        "expected_k": expected_k,
        "core_effective_question": "status=complete、item_id/pi 唯一且对应指标有限",
        "sample_diversity_question": "status=complete、item_id/pi 唯一、三臂全部点 K 与必填字段完整",
    }
    report = {
        "schema_version": "stage0-report.v1",
        "parameters": parameters,
        "core": {"cells": core_rows, "paired_comparisons": paired},
        "statistical_controls": {
            JOINT_METRIC: {
                "source": "core series: pe, H, cut, hn",
                "covariates": ["cut", "hnorm"],
                "method": "average-rank ties + intercept + linear residuals (np.linalg.lstsq)",
                "interpretation": "联合控制仍为描述性，不等于因果识别",
            },
        },
        "samples": {"cells": samples},
        "health_and_invalid": {
            "known_invalid": ledger.known_invalid,
            "note": "仅复制已知 invalid/status 记录；health 见各 sample cell，不作语义有效性推断。",
        },
        "semantic_review_boundary": SEMANTIC_REVIEW_BOUNDARY,
        "data_issues": ledger.issues,
        "provenance": ledger.provenance(parameters),
    }
    return json_safe(report)


def json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_new_json(path, report: dict) -> Path:
    """同目录临时文件 + 硬链接排他落盘；目标存在时绝不覆盖。"""
    path = resolve_path(path)
    if path.exists():
        raise FileExistsError(f"不覆盖已有报告: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(json_safe(report), ensure_ascii=False, indent=1,
                         allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp_stage0_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FileExistsError(f"不覆盖已有报告: {path}") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", "--root", dest="input_root",
                        default="out/raw", help="四格 core/sample 产物根目录")
    parser.add_argument("--output", default="out/analysis/stage0_report.json",
                        help="唯一新报告；已存在即失败，不覆盖")
    parser.add_argument("--bootstrap-samples", type=int, default=10000,
                        help="每题有放回重采样次数（默认 10000）")
    parser.add_argument("--bootstrap-seed", type=int, default=20261201,
                        help="固定随机种子；各格由稳定标签派生子种子")
    parser.add_argument("--expected-k", type=int, default=4,
                        help="每个 cut/group 必须完整的采样数 K（默认 4）")
    return parser


def main(argv=None) -> Path:
    args = build_parser().parse_args(argv)
    if args.bootstrap_samples < 1 or args.expected_k < 1:
        raise ValueError("bootstrap-samples 和 expected-k 必须 >=1")
    output = resolve_path(args.output)
    if output.exists():
        raise FileExistsError(f"不覆盖已有报告: {output}")
    report = build_report(args.input_root, bootstrap_samples=args.bootstrap_samples,
                          bootstrap_seed=args.bootstrap_seed, expected_k=args.expected_k)
    shown_output = display_path(output, ROOT)
    report["parameters"]["output"] = shown_output
    report["provenance"]["parameters"]["output"] = shown_output
    report["cli"] = {"argv": sys.argv if argv is None else [sys.argv[0], *argv],
                     "args": vars(args).copy()}
    write_new_json(output, report)
    print(f"[save] {output}")
    return output


if __name__ == "__main__":
    main()