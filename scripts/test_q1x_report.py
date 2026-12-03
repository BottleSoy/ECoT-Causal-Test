#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""q1x_report 纯 CPU 合成夹具测试；不读取真实产物。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

import q1x_report as report  # noqa: E402


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def provenance(source_path: str, sha: str) -> dict:
    return {
        "code": {"source_files": {source_path: {"path": source_path, "sha256": sha}}},
        "question_source": {"path": "data/seeds/synthetic.json", "sha256": "question-sha"},
        "input_artifacts": {},
    }


def core_item(pi: int, sp_ext, sp_ext_partial=None, status: str = "complete") -> dict:
    return {"item_id": f"q{pi}", "pi": pi, "status": status,
            "sp_ext": sp_ext,
            "sp_ext_partial": sp_ext / 2 if sp_ext_partial is None else sp_ext_partial}


def core_payload(items, invalid=None) -> dict:
    return {"schema_version": "q1x-core.v2", "analysis": "legacy-in-sample",
            "te_partition": "legacy-overlap", "items": items,
            "invalid": invalid or [], "total_only": [], "skipped": [],
            "provenance": provenance("engine/q1x_core2.py", "core-source-sha")}


def make_core_fixture(root: Path) -> None:
    values = {
        ("legacy", "legacy-overlap"): [core_item(0, -0.3), core_item(1, 0.0),
                                       core_item(2, 0.3)],
        ("legacy", "disjoint"): [core_item(0, -0.1), core_item(1, 0.1),
                                 core_item(2, 0.2)],
        # crossfit/overlap 故意缺 q2；partial 的 q1 为非有限值，不能进入统计。
        ("crossfit", "legacy-overlap"): [core_item(0, -0.2),
                                         core_item(1, 0.1, float("inf"))],
        ("crossfit", "disjoint"): [core_item(0, 0.0), core_item(1, 0.2),
                                   core_item(2, 0.3), core_item(3, 0.9, status="invalid")],
    }
    for (analysis, partition), items in values.items():
        invalid = ([{"item_id": "q3", "pi": 3, "reason": "synthetic_invalid"}]
                   if (analysis, partition) == ("crossfit", "disjoint") else [])
        dump(root / f"q1x2_{analysis}" / partition / "toy.json",
             core_payload(items, invalid))


def trace_rows(n: int, before=2.0, after=1.0) -> list[dict]:
    rows = []
    for index in range(n):
        rows.append({"step": index, "phase": "prefill" if index == 0 else "generation",
                     "proj_before": before, "proj_after": after})
    return rows


def synthetic_sample(group: str, sample_index: int, *, item_id: str, pi: int,
                     model: str = "gemma4_12b", cut: int = 100,
                     finish_reason: str = "budget", token_ids=None,
                     projection_trace=None, old_expected: int = 40,
                     health=None) -> dict:
    token_ids = [10 + sample_index, 20 + sample_index] if token_ids is None else token_ids
    if group == "fire":
        text = f"fire{sample_index} value{sample_index}"
    elif group == "nofire_suppress":
        text = f"explore{sample_index} option{sample_index}"
    else:
        text = "same 1"
    if projection_trace is None:
        projection_trace = (trace_rows(len(token_ids) + 1)
                            if group == "nofire_suppress" else [])
    return {
        "schema_version": "q1x-sample.v2", "model": model,
        "item_id": item_id, "pi": pi, "cut": cut, "group": group,
        "sample_index": sample_index, "temperature": 0.9, "seed": 1000 + sample_index,
        "top_p": None, "top_k": None,
        "intervention_strength": 1.0 if group == "nofire_suppress" else 0.0,
        "text": text, "text_with_special_tokens": text + "</think>",
        "token_ids": token_ids, "finish_reason": finish_reason,
        "projection_trace": projection_trace,
        "target_engagement": ({
            "hook_registered": True, "hook_removed": True,
            "expected_forward_count": old_expected,
            "forward_count_matches": True,
        } if group == "nofire_suppress" else None),
        "health": health if health is not None else {
            "degenerate": False, "degenerate_reasons": [], "rep8": 0.0,
            "angle_run": 0, "tag_spam_run": 0, "clean": True,
        },
    }


def synthetic_item(pi: int, *, incomplete_k: bool = False, missing_field: bool = False,
                   status: str = "complete") -> dict:
    item_id = f"q{pi}"
    points = []
    for group in report.GROUPS:
        samples = [synthetic_sample(group, index, item_id=item_id, pi=pi)
                   for index in range(4)]
        if incomplete_k and group == "nofire_suppress":
            samples = samples[:-1]
        if missing_field and group == "fire":
            samples[0].pop("text_with_special_tokens")
        points.append({"cut": 100, "group": group, "samples": samples})
    return {"schema_version": "q1x-sample-item.v2", "model": "gemma4_12b",
            "analysis": "legacy-in-sample", "te_partition": "legacy-overlap",
            "item_id": item_id, "pi": pi, "status": status,
            "reason": "synthetic_invalid" if status == "invalid" else None,
            "groups": {}, "points": points}


class BootstrapTest(unittest.TestCase):
    def test_reproducible_percentile_ci_and_insufficient_questions(self):
        first = report.bootstrap_mean_ci([0.0, 1.0, 2.0], n_boot=500, seed=42)
        second = report.bootstrap_mean_ci([0.0, 1.0, 2.0], n_boot=500, seed=42)
        self.assertEqual(first, second)
        self.assertLess(first["low"], first["high"])
        self.assertGreaterEqual(first["low"], 0.0)
        self.assertLessEqual(first["high"], 2.0)
        constant = report.bootstrap_mean_ci([2.0, 2.0, 2.0], n_boot=100, seed=7)
        self.assertEqual(constant, {"low": 2.0, "high": 2.0})
        short = report.question_summary([0.1, 0.2], n_boot=100, seed=7)
        self.assertEqual(short["ci_status"], "insufficient_questions")
        self.assertIsNone(short["ci95"])
        with self.assertRaises(ValueError):
            report.bootstrap_mean_ci([], n_boot=100, seed=7)


class CoreReportTest(unittest.TestCase):
    def test_four_grid_signs_paired_missing_and_strict_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_core_fixture(root)
            result = report.build_report(root, bootstrap_samples=200, bootstrap_seed=5)
            self.assertEqual(len(result["core"]["cells"]), 4)
            legacy = next(cell for cell in result["core"]["cells"]
                          if cell["analysis"] == "legacy"
                          and cell["partition"] == "legacy-overlap")
            metric = legacy["metrics"]["sp_ext"]
            self.assertAlmostEqual(metric["mean"], 0.0)
            self.assertEqual(metric["sign_counts"], {"negative": 1, "zero": 1, "positive": 1})
            self.assertEqual(metric["n_valid_questions"], 3)
            self.assertEqual(metric["ci_status"], "ok")
            paired = next(row for row in result["core"]["paired_comparisons"]
                          if row["comparison"] == "crossfit_minus_legacy"
                          and row["partition"] == "legacy-overlap"
                          and row["metric"] == "sp_ext")
            self.assertEqual(paired["n_questions"], 2)
            self.assertAlmostEqual(paired["mean"], 0.1)
            self.assertIsNone(paired["ci95"])
            self.assertEqual(paired["missing"], [{
                "item_id": "q2", "pi": 2, "reason": "missing_question",
                "baseline_present": True, "target_present": False,
            }])
            self.assertEqual(result["health_and_invalid"]["known_invalid"][0]["reason"],
                             "synthetic_invalid")
            self.assertTrue(all(len(row["sha256"]) == 64
                                for row in result["provenance"]["input_files"]))
            source = next(row for row in result["provenance"]["source_files"]
                          if row["path"] == "engine/q1x_core2.py")
            self.assertEqual(source["sha256_values"], ["core-source-sha"])
            self.assertTrue(source["consistent_sha256"])
            # 非有限 partial 不得漏入 JSON，也不得伪造有效题。
            self.assertEqual(result["core"]["paired_comparisons"][1]["n_questions"], 1)
            json.dumps(result, allow_nan=False)

    def test_joint_control_recompute_summary_and_missing_fields(self):
        pe = [0.2, -0.1, 0.5, 0.4, -0.3, 0.8, 0.1]
        entropy = [0.3, 0.2, 0.1, 0.7, 0.4, 0.9, 0.0]
        cut = [10, 11, 12, 13, 14, 15, 16]
        hn = [1.0, 1.4, 0.7, 2.0, 1.1, 0.3, 1.8]

        def series():
            return [{"pe": pe[i], "H": entropy[i], "cut": cut[i], "hn": hn[i]}
                    for i in range(len(pe))]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for pi, sp_ext in enumerate((0.8, 0.7, 0.6, 0.5)):
                item = core_item(pi, sp_ext)
                item["series"] = series()
                if pi == 1:
                    item["series"][0].pop("hn")
                items.append(item)
            dump(root / "q1x2_legacy/legacy-overlap/toy.json", core_payload(items))
            result = report.build_report(root, bootstrap_samples=100, bootstrap_seed=5)
            cell = result["core"]["cells"][0]
            expected = report.partial_spearman_multi(pe, entropy, [cut, hn])
            self.assertIsNotNone(expected)
            self.assertAlmostEqual(cell["items"][0][report.JOINT_METRIC], expected, places=12)
            self.assertIsNone(cell["items"][1][report.JOINT_METRIC])
            self.assertEqual(cell["items"][1]["joint_control_issue"], "hn_missing_or_nonfinite")
            self.assertEqual(cell["items"][1]["sp_ext"], 0.7)
            self.assertEqual(cell["metrics"]["sp_ext"]["n_valid_questions"], 4)
            self.assertAlmostEqual(cell["metrics"]["sp_ext"]["mean"], 0.65)
            joint = cell["metrics"][report.JOINT_METRIC]
            self.assertEqual(joint["n_valid_questions"], 3)
            self.assertAlmostEqual(joint["mean"], expected, places=12)
            self.assertEqual(joint["ci_status"], "ok")
            self.assertTrue(all(row["metric"] != report.JOINT_METRIC
                                for row in result["core"]["paired_comparisons"]))
            control = result["statistical_controls"][report.JOINT_METRIC]
            self.assertEqual(control["covariates"], ["cut", "hnorm"])
            self.assertEqual(control["interpretation"], "联合控制仍为描述性，不等于因果识别")
            self.assertIn("ecot/q1x_crossfit.py",
                          result["provenance"]["analysis_code"]["source_files"])
            json.dumps(result, allow_nan=False)


class EngagementTest(unittest.TestCase):
    def test_exit_eos_budget_unknown_and_zero_before(self):
        early = synthetic_sample("nofire_suppress", 0, item_id="q0", pi=0,
                                 finish_reason="exit", token_ids=[9],
                                 projection_trace=trace_rows(1), old_expected=40)
        early_out = report.recompute_engagement(early)
        self.assertEqual(early_out["expected_forward_count"], 1)
        self.assertEqual(early_out["observed_forward_count"], 1)
        self.assertTrue(early_out["forward_count_matches"])
        self.assertEqual(early_out["termination_class"], "early_exit")
        self.assertEqual(early_out["n_prefill"], 1)
        self.assertEqual(early_out["n_generation"], 0)
        self.assertEqual(early_out["recorded_expected_forward_count_not_used"], 40)
        self.assertAlmostEqual(early_out["per_forward"][0]["after_over_before_abs"], 0.5)

        eos_trace = trace_rows(2)
        eos_trace[1]["proj_before"] = 0.0
        eos_trace[1]["proj_after"] = 3.0
        eos = synthetic_sample("nofire_suppress", 0, item_id="q0e", pi=0,
                               finish_reason="eos", token_ids=[8, 9],
                               projection_trace=eos_trace, old_expected=40)
        eos_out = report.recompute_engagement(eos)
        self.assertEqual(eos_out["expected_forward_count"], 2)
        self.assertEqual(eos_out["observed_forward_count"], 2)
        self.assertTrue(eos_out["forward_count_matches"])
        self.assertEqual(eos_out["termination_class"], "early_exit")
        self.assertIsNone(eos_out["per_forward"][1]["after_over_before_abs"])
        self.assertTrue(eos_out["per_forward"][1]["zero_before"])
        self.assertEqual(eos_out["zero_before_count"], 1)
        self.assertAlmostEqual(eos_out["after_over_before_abs_per_forward_mean"], 0.5)
        self.assertAlmostEqual(eos_out["after_abs_sum_over_before_abs_sum"], 2.0)

        budget = synthetic_sample("nofire_suppress", 1, item_id="q1", pi=1,
                                  finish_reason="budget", token_ids=[1, 2, 3],
                                  projection_trace=trace_rows(4, before=4.0, after=2.0),
                                  old_expected=40)
        budget_out = report.recompute_engagement(budget)
        self.assertEqual(budget_out["expected_forward_count"], 4)
        self.assertEqual(budget_out["termination_class"], "budget")
        self.assertAlmostEqual(budget_out["after_abs_sum_over_before_abs_sum"], 0.5)

        unknown = synthetic_sample("nofire_suppress", 2, item_id="q2", pi=2,
                                   finish_reason="mystery", token_ids=[1, 2],
                                   projection_trace=trace_rows(3), old_expected=40)
        unknown_out = report.recompute_engagement(unknown)
        self.assertIsNone(unknown_out["expected_forward_count"])
        self.assertEqual(unknown_out["observed_forward_count"], 3)
        self.assertIsNone(unknown_out["forward_count_matches"])
        self.assertEqual(unknown_out["termination_class"], "other")
        self.assertIn("unknown_finish_reason", unknown_out["recompute_issues"])
        self.assertFalse(unknown_out["recompute_complete"])

        summary = report.engagement_summary([early_out, eos_out, budget_out, unknown_out])
        self.assertEqual(summary["expected_forward_rule"],
                         "exit/eos: len(token_ids)；budget: len(token_ids)+1；未知 finish_reason: null（不猜测）")
        self.assertEqual(summary["n_samples"], 4)
        self.assertEqual(summary["n_recomputed_counts"], 3)
        self.assertEqual(summary["by_termination"]["early_exit"]["expected_forward_count"], 3)
        self.assertEqual(summary["by_termination"]["budget"]["expected_forward_count"], 4)
        self.assertEqual(summary["forward_count_mismatches"], 0)
        self.assertTrue(summary["all_hooks_registered"])
        self.assertTrue(summary["all_hooks_removed"])
        self.assertEqual(summary["zero_before_forward_count"], 1)

    def test_unknown_finish_reason_reaches_data_issues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "q1x_sample_legacy/legacy-overlap/toy"
            item = synthetic_item(0)
            suppress_point = next(point for point in item["points"]
                                  if point["group"] == "nofire_suppress")
            suppress_point["samples"][0]["finish_reason"] = "mystery"
            dump(model_dir / "items/pi_0000_a.json", item)
            result = report.build_report(root, bootstrap_samples=20, bootstrap_seed=9)
            cell = result["samples"]["cells"][0]
            unknown = next(row for row in cell["engagement"]["samples"]
                           if row["sample_index"] == 0)
            self.assertIsNone(unknown["expected_forward_count"])
            self.assertIsNone(unknown["forward_count_matches"])
            self.assertEqual(cell["engagement"]["summary"]["n_recomputed_counts"], 3)
            issue = next(issue for issue in result["data_issues"]
                         if issue["kind"] == "unknown_finish_reason")
            self.assertIn("pi_0000_a.json", issue["path"])
            self.assertIn("mystery", issue["reason"])
            self.assertIn("expected_forward_count=null", issue["reason"])
            json.dumps(result, allow_nan=False)


class SampleReportTest(unittest.TestCase):
    def test_missing_k_fields_health_boundary_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "q1x_sample_legacy/legacy-overlap/gemma4_12b"
            dump(model_dir / "items/pi_0000_a.json", synthetic_item(0))
            dump(model_dir / "items/pi_0001_b.json", synthetic_item(1, incomplete_k=True))
            dump(model_dir / "items/pi_0002_c.json", synthetic_item(2, missing_field=True))
            dump(model_dir / "items/pi_0003_d.json", synthetic_item(3, status="invalid"))
            dump(model_dir / "result.json", {
                "provenance": provenance("engine/q1x_sample.py", "sample-source-sha")})
            result = report.build_report(root, bootstrap_samples=100, bootstrap_seed=9)
            cell = result["samples"]["cells"][0]
            self.assertEqual(cell["n_item_files"], 4)
            self.assertEqual(cell["n_status_complete_items"], 3)
            self.assertEqual(cell["n_diversity_complete_items"], 1)
            complete = cell["items"][0]
            self.assertTrue(complete["diversity_complete"])
            self.assertGreater(complete["delta_fire_minus_nofire"], 0)
            self.assertGreater(complete["delta_suppress_minus_nofire"], 0)
            self.assertIn("K_incomplete", ";".join(cell["items"][1]["issues"]))
            incomplete_issue = next(issue for issue in result["data_issues"]
                                    if issue["kind"] == "sample_item_incomplete"
                                    and "pi_0001_b.json" in issue["path"])
            self.assertFalse(Path(incomplete_issue["path"]).is_absolute())
            self.assertIn("missing_text_with_special_tokens",
                          ";".join(cell["items"][2]["issues"]))
            self.assertIsNone(cell["items"][1]["delta_suppress_minus_nofire"])
            self.assertEqual(cell["diversity"]["fire"]["n_questions"], 1)
            self.assertIsNone(cell["diversity"]["fire"]["ci95"])
            self.assertEqual(cell["engagement"]["summary"]["n_samples"], 15)
            self.assertTrue(all(row["expected_forward_count"] == 3
                                for row in cell["engagement"]["samples"]))
            # 所有 health 都显示 clean/rep8=0，也不能推出 gemma 或高 div 语义有效。
            self.assertEqual(cell["health"]["all"]["n_clean_true"], 47)
            self.assertEqual(cell["health"]["all"]["rep8"]["max"], 0.0)
            self.assertNotIn("semantic_valid", cell)
            boundary = result["semantic_review_boundary"]
            self.assertFalse(boundary["semantic_validity_assessed"])
            self.assertEqual(boundary["gemma_historical_intervention_cells"], "known_invalid")
            self.assertEqual(boundary["gemma_current_intervention_cells"],
                             "requires_manual_semantic_review")
            self.assertEqual(len(result["health_and_invalid"]["known_invalid"]), 1)
            source = next(row for row in result["provenance"]["source_files"]
                          if row["path"] == "engine/q1x_sample.py")
            self.assertEqual(source["sha256_values"], ["sample-source-sha"])
            self.assertIn("engine/q1x_report.py",
                          result["provenance"]["analysis_code"]["source_files"])
            json.dumps(result, allow_nan=False)


class OutputTest(unittest.TestCase):
    def test_exclusive_output_and_nonfinite_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "analysis/stage0_report.json"
            report.main(["--input-root", str(root / "empty"), "--output", str(output),
                         "--bootstrap-samples", "10"])
            self.assertTrue(output.is_file())
            written = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(written["schema_version"], "stage0-report.v1")
            original = output.read_bytes()
            with self.assertRaises(FileExistsError):
                report.main(["--input-root", str(root / "empty"), "--output", str(output),
                             "--bootstrap-samples", "10"])
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(output.parent.iterdir()), [output])
            json.dumps(written, allow_nan=False)

    def test_defaults(self):
        args = report.build_parser().parse_args([])
        self.assertEqual(args.input_root, "out/raw")
        self.assertEqual(args.output, "out/analysis/stage0_report.json")
        self.assertEqual(args.bootstrap_samples, 10000)
        self.assertEqual(args.expected_k, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)