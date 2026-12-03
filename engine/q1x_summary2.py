#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q1X 汇总：保留逐题级联字段，并将 reported 与平均秩重算显式分列。

只读 JSON，不加载模型。旧产物缺 statistics_schema 时标为 legacy-double-argsort，
不与 average-ties 修正指标混写。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecot.q1_provenance import git_record, package_records, source_records  # noqa: E402
from ecot.q1x_crossfit import (STATISTICS_SCHEMA, legacy_double_argsort_spearman,  # noqa: E402
                               partial_spearman, partial_spearman_multi, spearman)

from ecot.utils.io import sha256_file, write_json  # noqa: E402

ORDER = ["qwen35_4b_base", "qwen35_4b", "qwen38_27b", "gemma4_12b", "lfm25_24b_a2b"]
FAMILY = {"qwen35_4b_base": "Qwen3.5-4B (dense, base)",
          "qwen35_4b": "Qwen3.5-4B (dense, it)",
          "qwen38_27b": "Qwen3.8-27B (dense)",
          "gemma4_12b": "gemma-4-12B (dense, tie)",
          "lfm25_24b_a2b": "LFM2.5-24B-A2B (MoE, tie)"}


def f(value, nd=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:+.{nd}f}"
    return str(value)


def rounded(value):
    return float(value) if np.isfinite(value) else None


def recompute_item(item: dict) -> dict:
    series = [s for s in item.get("series", [])
              if any(s.get(k) is not None for k in ("pe", "pt", "pr"))]
    if not series:
        return {"n_points": 0}
    def col(key):
        return None if any(s.get(key) is None for s in series) else np.asarray(
            [s[key] for s in series], dtype=float)
    pe, pt, pr = col("pe"), col("pt"), col("pr")
    entropy, cut, hn = col("H"), col("cut"), col("hn")
    pairs = {"sp_ext": (pe, entropy), "sp_total": (pt, entropy),
             "sp_rand": (pr, entropy), "sp_hnorm": (hn, entropy),
             "sp_cut_H": (cut, entropy), "sp_cut_ext": (cut, pe),
             "sp_ext_vs_hnorm": (pe, hn)}
    average, legacy = {}, {}
    for key, (x, y) in pairs.items():
        if x is None or y is None:
            average[key] = legacy[key] = None
        else:
            average[key] = rounded(spearman(x, y))
            legacy[key] = rounded(legacy_double_argsort_spearman(x, y))
    average["sp_ext_partial"] = (
        rounded(partial_spearman(pe, entropy, cut))
        if all(value is not None for value in (pe, entropy, cut)) else None)
    average["sp_ext_partial_cut_hnorm"] = (
        rounded(partial_spearman_multi(pe, entropy, np.column_stack((cut, hn))))
        if all(value is not None for value in (pe, entropy, cut, hn)) else None)
    return {"n_points": len(series), **average,
            "metric_groups": {"average_ties": average,
                              "legacy_double_argsort_diagnostic": legacy}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out/q1x2_crossfit")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    directory = (ROOT / args.dir).resolve()
    json_out = (ROOT / (args.json_out or f"out/{directory.name}_summary.json")).resolve()
    if json_out == (ROOT / "out/q1x2_summary.json").resolve():
        raise ValueError("禁止覆盖历史 out/q1x2_summary.json")
    if json_out.exists():
        raise FileExistsError(f"不覆盖已有汇总: {json_out}")
    got, sources, records = {}, {}, {}
    for fp in sorted(directory.glob("*.json")):
        try:
            with open(fp, encoding="utf-8") as f_in:
                obj = json.load(f_in)
        except (OSError, json.JSONDecodeError):
            continue
        summary = obj.get("summ", {})
        if not summary.get("model"):
            continue
        name = summary["model"]
        got[name] = summary
        sources[name] = {
            "path": fp.relative_to(ROOT).as_posix() if fp.is_relative_to(ROOT) else str(fp),
            "sha256": sha256_file(str(fp)), "analysis": obj.get("analysis", "legacy-in-sample"),
            "te_partition": obj.get("te_partition", "legacy-overlap"),
            "cross_model_direction_eligible": summary.get("cross_model_direction_eligible"),
            "primary_design": summary.get("primary_design"),
            "statistics_schema": obj.get("statistics_schema",
                                         {"spearman": "legacy-double-argsort"}),
            "provenance": obj.get("provenance"),
            "included": obj.get("included"), "skipped": obj.get("skipped"),
            "invalid": obj.get("invalid"),
        }
        records[name] = [{**item, "recomputed": recompute_item(item)}
                         for item in obj.get("items", [])]
    if not got:
        print("没有可用读数")
        return
    names = [n for n in ORDER if n in got] + [n for n in got if n not in ORDER]

    print(f"\n=== Q1X 跨模型（reported，schema 见 sources） n={len(names)} ===\n")
    header = (f"{'model':26s} {'items':>5s} {'exit':>5s} {'think':>6s} "
              f"{'EXT':>7s} {'partial':>8s} {'TOT':>7s} | {'cut~H':>7s} "
              f"{'cut~EXT':>8s} | {'‖h‖':>7s} {'rand':>7s}")
    print(header)
    print("-" * len(header))
    for name in names:
        s = got[name]
        print(f"{FAMILY.get(name, name):26s} {s['n_items']:5d} {f(s.get('exit_frac')):>5s} "
              f"{f(s.get('think_len_mean')):>6s} {f(s.get('sp_ext')):>7s} "
              f"{f(s.get('sp_ext_partial')):>8s} {f(s.get('sp_total')):>7s} | "
              f"{f(s.get('sp_cut_H')):>7s} {f(s.get('sp_cut_ext')):>8s} | "
              f"{f(s.get('sp_hnorm')):>7s} {f(s.get('sp_rand')):>7s}")

    metric_keys = ("sp_ext", "sp_ext_partial", "sp_total", "sp_cut_H", "sp_cut_ext",
                   "sp_hnorm", "sp_rand", "pearson_ext", "H_pos", "H_neg")
    cross_model = {}
    for key in metric_keys:
        per_model = {name: got[name].get(key) for name in names if got[name].get(key) is not None}
        vals = [v for v in per_model.values() if np.isfinite(v)]
        cross_model[key] = {"per_model": per_model, "n_models": len(vals),
                            "mean": float(np.mean(vals)) if vals else None,
                            "min": float(np.min(vals)) if vals else None,
                            "max": float(np.max(vals)) if vals else None}
        print(f"{key}: {cross_model[key]}")

    eligible_models = [name for name in names
                       if got[name].get("primary_design")
                       and got[name].get("cross_model_direction_eligible")]
    direction_excluded = {}
    for name in names:
        if name in eligible_models:
            continue
        direction_excluded[name] = ("fewer_than_3_valid_heldout_questions"
                                    if got[name].get("primary_design")
                                    else "not_primary_crossfit_disjoint")
    direction_metrics = {}
    for key in ("sp_ext", "sp_ext_partial", "sp_total", "sp_rand", "sp_hnorm"):
        vals = [got[name].get(key) for name in eligible_models if got[name].get(key) is not None]
        direction_metrics[key] = {"per_model": {name: got[name].get(key) for name in eligible_models},
                                  "n_models": len(vals),
                                  "mean": float(np.mean(vals)) if vals else None}
    direction_judgment = {
        "primary": "crossfit + disjoint + average-ties",
        "status": "eligible" if eligible_models else "insufficient_data",
        "eligible_models": eligible_models, "excluded": direction_excluded,
        "metrics": direction_metrics,
    }
    rank_diagnostics = {}
    for group in ("average_ties", "legacy_double_argsort_diagnostic"):
        rank_diagnostics[group] = {}
        for key in ("sp_ext", "sp_total", "sp_rand", "sp_cut_H", "sp_cut_ext"):
            per_model = {}
            for name in names:
                vals = [item["recomputed"].get("metric_groups", {}).get(group, {}).get(key)
                        for item in records[name]]
                vals = [v for v in vals if v is not None]
                per_model[name] = {"n_items": len(vals),
                                   "mean": float(np.mean(vals)) if vals else None}
            rank_diagnostics[group][key] = per_model
    print("主表：默认 average-ties；旧输入按 sources 保留 legacy 标记")
    print("legacy-double-argsort 仅在诊断/重算分组中呈现，不作为修正结论")
    print(f"方向判断 eligible={eligible_models} excluded={direction_excluded}")

    summary_source_files = source_records([__file__, ROOT / "ecot/q1x_crossfit.py",
                                           ROOT / "ecot/q1_provenance.py", ROOT / "ecot/utils/io.py"])
    result = {
        "schema_version": "q1x-summary.v2",
        "statistics_schema": STATISTICS_SCHEMA,
        "primary_metric": "average_ties",
        "metric_namespaces": {"summ": "各输入原样 reported；新运行为 average-ties，旧输入见 sources",
                              "model_records[].items[].recomputed.metric_groups":
                                  "同一 series 的 average-ties 与 legacy-double-argsort 重算"},
        "cli": {"argv": sys.argv, "args": vars(args).copy()},
        "code": {"git": git_record(source_paths=summary_source_files.keys()),
                 "source_files": summary_source_files},
        "packages": package_records(), "models": names, "summ": got,
        "sources": sources, "model_records": {name: {"summary": got[name],
                                                       "items": records[name]}
                                               for name in names},
        "included": [{"model": name, **entry} for name in names
                     for entry in (sources[name].get("included") or [])],
        "skipped": [{"model": name, **entry} for name in names
                    for entry in (sources[name].get("skipped") or [])],
        "invalid": [{"model": name, **entry} for name in names
                    for entry in (sources[name].get("invalid") or [])],
        "cross_model": cross_model,
        "cross_model_direction_judgment": direction_judgment,
        "rank_diagnostics": rank_diagnostics,
    }
    write_json(str(json_out), result)
    print(f"\n[save] {json_out}")


if __name__ == "__main__":
    main()