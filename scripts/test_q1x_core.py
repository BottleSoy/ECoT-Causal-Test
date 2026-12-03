#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯 CPU/临时目录单测：统计、LOQO、采样 schema 与恢复。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from ecot.q1_provenance import (file_record, git_record, model_record,  # noqa: E402
                                stable_item_id)
from ecot.q1_records import (ITEM_SCHEMA, SAMPLE_REQUIRED, QuestionStore,  # noqa: E402
                             make_sample_record, merge_target_engagement,
                             summarize_projection_trace, validate_sample_record)
from ecot.q1x_crossfit import (average_rank, fit_in_sample, fit_loqo_fold,  # noqa: E402
                               fold_metadata, legacy_double_argsort_spearman,
                               partial_spearman, partial_spearman_multi,
                               save_fold_npz, spearman)
from q1x_core2 import evaluate_item, summarize  # noqa: E402
from q1x_summary2 import recompute_item  # noqa: E402
import q1x_core2 as core_module  # noqa: E402
import q1x_sample as sample_module  # noqa: E402


def synthetic_item(item_id, pi, n, delta, high_value):
    h = np.full((n, 2), 100.0)
    h[:max(3, n // 4), 0] = 0.0
    h[-max(3, n // 4):, 0] = float(high_value)
    delta = np.asarray(delta, dtype=float)
    return {"item_id": item_id, "pi": pi, "h": h, "h_ab": h - delta,
            "te": np.arange(n, dtype=float), "cut": 1000 + np.arange(n),
            "H": np.linspace(0.1, 1.0, n), "phi": np.linspace(0.2, 0.3, n),
            "supp": np.arange(n), "think_len": n, "exited": True}


def sample(**overrides):
    values = dict(model="m", item_id="q0", pi=0, cut=123, group="fire",
                  sample_index=0, temperature=0.9, seed=7, top_p=None, top_k=None,
                  intervention_strength=0.0, text="完整文本",
                  text_with_special_tokens="完整文本</think>",
                  token_ids=[1, 2, 3], finish_reason="budget")
    values.update(overrides)
    return make_sample_record(**values)


class StatisticsTest(unittest.TestCase):
    def test_average_rank_ties_and_known_spearman(self):
        np.testing.assert_array_equal(average_rank([1, 2, 2, 4]), [1, 2.5, 2.5, 4])
        value = spearman([1, 2, 2, 4], [1, 3, 2, 4], min_n=1)
        self.assertAlmostEqual(value, 0.9486832980505139, places=12)
        legacy = np.corrcoef(np.argsort(np.argsort([1, 2, 2, 4])),
                             np.argsort(np.argsort([1, 3, 2, 4])))[0, 1]
        self.assertNotAlmostEqual(value, legacy)

    def test_both_rank_methods_recompute_same_tied_sequence(self):
        x = np.asarray([1, 2, 2, 4, 5], dtype=float)
        y = np.asarray([1, 3, 2, 4, 6], dtype=float)
        average = spearman(x, y)
        legacy = legacy_double_argsort_spearman(x, y)
        self.assertAlmostEqual(average, 0.9746794344808964, places=12)
        self.assertAlmostEqual(legacy, 0.9, places=12)
        item = {"series": [{"pe": x[i], "pt": x[i], "pr": x[i], "H": y[i],
                            "cut": i, "hn": 1.0} for i in range(5)]}
        recomputed = recompute_item(item)["metric_groups"]
        self.assertAlmostEqual(recomputed["average_ties"]["sp_ext"], average, places=12)
        self.assertAlmostEqual(recomputed["legacy_double_argsort_diagnostic"]["sp_ext"],
                               legacy, places=12)

    def test_constant_empty_short_and_bad_inputs(self):
        self.assertTrue(np.isnan(spearman([1, 1, 1, 1, 1], [1, 2, 3, 4, 5])))
        self.assertTrue(np.isnan(spearman([], [])))
        self.assertTrue(np.isnan(spearman([1, 2, 3, 4], [1, 2, 3, 4])))
        self.assertEqual(average_rank([]).size, 0)
        with self.assertRaises(ValueError):
            spearman([1, 2], [1])
        with self.assertRaises(ValueError):
            average_rank([1, np.nan])

    def test_partial_multi_single_covariate_matches_existing(self):
        x = np.asarray([1, 2, 2, 4, 5, 8, 7, 9], dtype=float)
        y = np.asarray([2, 1, 3, 4, 8, 7, 9, 10], dtype=float)
        cut = np.arange(8, dtype=float)
        self.assertAlmostEqual(partial_spearman_multi(x, y, cut),
                               partial_spearman(x, y, cut), places=12)
        self.assertAlmostEqual(partial_spearman_multi(x, y, [cut]),
                               partial_spearman(x, y, cut), places=12)

    def test_partial_multi_cut_hnorm_matches_manual_residuals(self):
        x = np.asarray([1, 2, 2, 4, 5, 8, 7, 9], dtype=float)
        y = np.asarray([2, 1, 3, 4, 8, 7, 9, 10], dtype=float)
        cut = np.arange(8, dtype=float)
        hn = np.asarray([1, 0, 2, 1, 4, 3, 5, 2], dtype=float)
        design = np.column_stack([np.ones(8), average_rank(cut), average_rank(hn)])
        rx, ry = average_rank(x), average_rank(y)
        rx = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
        ry = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
        expected = float(np.corrcoef(rx, ry)[0, 1])
        got = partial_spearman_multi(x, y, np.column_stack((cut, hn)))
        self.assertAlmostEqual(got, expected, places=12)

    def test_partial_multi_collinear_constant_short_and_invalid(self):
        x = np.asarray([1, 2, 2, 4, 5, 8, 7, 9], dtype=float)
        y = np.asarray([2, 1, 3, 4, 8, 7, 9, 10], dtype=float)
        cut = np.arange(8, dtype=float)
        collinear = np.column_stack((cut, 2 * cut, np.ones(8)))
        self.assertAlmostEqual(partial_spearman_multi(x, y, collinear),
                               partial_spearman(x, y, cut), places=12)
        self.assertAlmostEqual(partial_spearman_multi(x, y, np.ones(8)),
                               spearman(x, y), places=12)
        self.assertTrue(np.isnan(partial_spearman_multi(np.ones(8), y, cut)))
        self.assertTrue(np.isnan(partial_spearman_multi(x[:4], y[:4], cut[:4])))
        self.assertTrue(np.isnan(partial_spearman_multi(x, y, np.full(8, np.nan))))
        self.assertTrue(np.isnan(partial_spearman_multi(x, y, np.ones(3))))


class CrossfitTest(unittest.TestCase):
    def setUp(self):
        self.items = [synthetic_item("held", 0, 12, [100, 0], 999),
                      synthetic_item("short", 1, 12, [2, 0], 10),
                      synthetic_item("long", 2, 40, [0, 4], 30)]

    def test_loqo_no_heldout_leak_and_random_seed(self):
        fold = fit_loqo_fold(self.items, 0, te_q=0.25, n_rand=4, seed=19)
        self.assertTrue(fold["valid"])
        self.assertEqual(fold["test"], {"item_id": "held", "pi": 0})
        self.assertEqual({d["item_id"] for d in fold["train"]}, {"short", "long"})
        changed = copy.deepcopy(self.items)
        changed[0]["h"][:] = 1e12
        changed[0]["h_ab"][:] = -1e12
        changed[0]["te"] = -np.arange(12)
        changed[0]["cut"][:] = -7
        fold2 = fit_loqo_fold(changed, 0, te_q=0.25, n_rand=4, seed=19)
        np.testing.assert_array_equal(fold["v_ext"], fold2["v_ext"])
        np.testing.assert_array_equal(fold["v_total"], fold2["v_total"])
        np.testing.assert_array_equal(fold["random_directions"], fold2["random_directions"])
        fold3 = fit_loqo_fold(self.items, 0, te_q=0.25, n_rand=4, seed=20)
        self.assertFalse(np.array_equal(fold["random_directions"], fold3["random_directions"]))

    def test_questions_equal_weight_not_points(self):
        fold = fit_loqo_fold(self.items, 0, te_q=0.25)
        # 每题 ext 均值分别 [2,0] / [0,4]，跨题等权后为 [1,2]。
        expected_ext = np.asarray([1.0, 2.0]) / np.sqrt(5.0)
        np.testing.assert_allclose(fold["v_ext"], expected_ext, atol=1e-12)
        # 每题 high-low 分别 10 / 30，跨题等权为 20，而非长题点云支配的 330/13。
        expected_total = np.asarray([20.0, 0.0])
        expected_total /= np.linalg.norm(expected_total)
        np.testing.assert_allclose(fold["v_total"], expected_total, atol=1e-12)
        point_weighted_ext = np.asarray([3 * 2 / 13, 10 * 4 / 13])
        point_weighted_ext /= np.linalg.norm(point_weighted_ext)
        self.assertFalse(np.allclose(fold["v_ext"], point_weighted_ext))
        used = [d for d in fold["train"] if d["valid"]]
        self.assertTrue(all(len(d["high_cuts"]) >= 3 and len(d["low_cuts"]) >= 3
                            for d in used))
        self.assertEqual(used[0]["high_cuts"], [1009, 1010, 1011])

    def test_empty_insufficient_and_zero_direction(self):
        one = fit_loqo_fold(self.items[:2], 0, te_q=0.25)
        self.assertFalse(one["valid"])
        self.assertEqual(one["reason"], "fewer_than_2_usable_training_questions")
        empty = {"item_id": "empty", "pi": 3, "h": np.empty((0, 2)),
                 "h_ab": np.empty((0, 2)), "te": np.empty(0), "cut": np.empty(0)}
        insufficient = fit_loqo_fold([self.items[0], self.items[1], empty], 0, te_q=0.25)
        self.assertFalse(insufficient["valid"])
        self.assertIsNone(insufficient["v_ext"])
        self.assertIsNone(insufficient["random_directions"])
        ext_zeros = [self.items[0], synthetic_item("z1", 1, 12, [0, 0], 10),
                     synthetic_item("z2", 2, 12, [0, 0], 20)]
        total_only = fit_loqo_fold(ext_zeros, 0, te_q=0.25)
        self.assertTrue(total_only["valid"])
        self.assertFalse(total_only["ext_valid"])
        self.assertTrue(total_only["total_valid"])
        both_zero = [synthetic_item("z0", 0, 12, [0, 0], 0),
                     synthetic_item("z1", 1, 12, [0, 0], 0),
                     synthetic_item("z2", 2, 12, [0, 0], 0)]
        zero_fold = fit_loqo_fold(both_zero, 0, te_q=0.25)
        self.assertFalse(zero_fold["valid"])
        self.assertEqual(zero_fold["reason"], "both_core_directions_invalid")

    def test_partition_exact_thresholds_and_cuts(self):
        legacy = fit_in_sample(self.items[0], te_q=0.75, te_partition="legacy-overlap")
        detail = legacy["train"][0]
        self.assertEqual((detail["high_quantile"], detail["low_quantile"]), (0.25, 0.75))
        self.assertEqual((detail["high_threshold"], detail["low_threshold"]), (2.75, 8.25))
        self.assertEqual(detail["high_cuts"], list(range(1003, 1012)))
        self.assertEqual(detail["low_cuts"], list(range(1000, 1009)))
        disjoint = fit_in_sample(self.items[0], te_q=0.75, te_partition="disjoint")
        detail = disjoint["train"][0]
        self.assertEqual((detail["high_quantile"], detail["low_quantile"]), (0.75, 0.25))
        self.assertEqual((detail["high_threshold"], detail["low_threshold"]), (8.25, 2.75))
        self.assertEqual(detail["high_cuts"], [1009, 1010, 1011])
        self.assertEqual(detail["low_cuts"], [1000, 1001, 1002])
        self.assertEqual(fold_metadata(disjoint)["te_partition"], "disjoint")

    def test_total_zero_keeps_ext_evaluation_and_artifact(self):
        items = []
        for pi in range(3):
            item = synthetic_item(f"sym{pi}", pi, 12, [2, 0], 0)
            item["h"][:, 0] = np.tile([0.0, 1.0, 2.0], 4)
            item["h_ab"] = item["h"] - np.asarray([2.0, 0.0])
            items.append(item)
        fold = fit_loqo_fold(items, 0, te_q=0.75, te_partition="disjoint")
        self.assertTrue(fold["valid"] and fold["ext_valid"])
        self.assertFalse(fold["total_valid"])
        rec = evaluate_item(items[0], fold)
        self.assertEqual(rec["status"], "complete")
        self.assertIsNotNone(rec["sp_ext"])
        self.assertIsNone(rec["sp_total"])
        self.assertEqual(rec["fold"]["total_reason"], "zero_or_nonfinite_v_total")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.npz"
            save_fold_npz(fold, path)
            with np.load(path) as data:
                self.assertGreater(data["v_ext"].size, 0)
                self.assertEqual(data["v_total"].size, 0)
                self.assertFalse(bool(data["total_valid"]))

    def test_fold_artifact_and_json_metadata(self):
        folds = [("crossfit", fit_loqo_fold(self.items, 0, te_q=0.25)),
                 ("legacy-in-sample", fit_in_sample(self.items[0], te_q=0.25))]
        with tempfile.TemporaryDirectory() as tmp:
            for method, fold in folds:
                path = Path(tmp) / f"{method}.npz"
                save_fold_npz(fold, path)
                with np.load(path) as data:
                    np.testing.assert_array_equal(data["v_ext"], fold["v_ext"])
                    np.testing.assert_array_equal(data["v_total"], fold["v_total"])
                    np.testing.assert_array_equal(data["random_directions"],
                                                  fold["random_directions"])
                metadata = fold_metadata(fold, path.name, "abc")
                json.dumps(metadata, allow_nan=False)
                self.assertEqual(metadata["artifact_path"], path.name)
                expected_method = ("leave-one-question-out" if method == "crossfit"
                                   else "legacy-in-sample")
                self.assertEqual(metadata["method"], expected_method)
                self.assertEqual(metadata["te_partition"], "legacy-overlap")


class SamplingRecordTest(unittest.TestCase):
    def test_complete_schema_and_untruncated_text(self):
        text = "很长的完整文本" * 500
        text_with_special = text + "</think>" + "特殊标记后的完整尾部" * 500
        rec = sample(text=text, text_with_special_tokens=text_with_special,
                     top_p=None, top_k=None)
        self.assertEqual(set(SAMPLE_REQUIRED) - set(rec), set())
        self.assertEqual(rec["text"], text)
        self.assertEqual(rec["text_with_special_tokens"], text_with_special)
        self.assertIsNone(rec["top_p"])
        self.assertIsNone(rec["top_k"])
        with self.assertRaises(ValueError):
            bad = dict(rec)
            bad.pop("seed")
            validate_sample_record(bad)

    def test_diversity_uses_only_legacy_text_field(self):
        a = sample(text="1 2", text_with_special_tokens="1 2</think>")
        b = sample(text="1 3", text_with_special_tokens="1 3<|im_end|>")
        expected = sample_module.diversity([a["text"], b["text"]])
        self.assertEqual(sample_module.sample_diversity([a, b]), expected)
        with_special = sample_module.diversity([a["text_with_special_tokens"],
                                                b["text_with_special_tokens"]])
        self.assertNotEqual(expected["div"], with_special["div"])

    def test_projection_trace_near_zero_hook_audit_and_empty_records(self):
        trace = []
        for step, (phase, before) in enumerate((("prefill", 3.0), ("generation", -2.0))):
            h = np.asarray([before, 2.0])
            v = np.asarray([1.0, 0.0])
            after = float((h - before * v) @ v)
            trace.append({"step": step, "phase": phase,
                          "generation_step": None if phase == "prefill" else 1,
                          "proj_before": before, "proj_after": after})
        engagement = summarize_projection_trace(
            trace, hook_registered=True, hook_removed=True, expected_forward_count=2)
        self.assertTrue(engagement["after_near_zero"])
        self.assertEqual(engagement["max_after"], 0.0)
        self.assertTrue(engagement["forward_count_matches"])
        rec = sample(group="nofire_suppress", intervention_strength=1.0,
                     projection_trace=trace, target_engagement=engagement)
        validate_sample_record(rec)
        item = {"points": [{"group": "nofire_suppress", "samples": [rec]}]}
        sample_module.update_item_target_engagement(item)
        run = merge_target_engagement([item["target_engagement"]])
        self.assertTrue(run["after_near_zero"])
        self.assertTrue(run["all_hooks_registered"] and run["all_hooks_removed"])
        self.assertEqual(run["n_forwards"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            store = QuestionStore(tmp)
            complete_item = {"schema_version": ITEM_SCHEMA, "model": "m",
                             "analysis": "crossfit", "te_partition": "disjoint",
                             "item_id": "q0", "pi": 0, "status": "complete",
                             "reason": None, "groups": {}, "points": item["points"]}
            sample_module.update_item_target_engagement(complete_item)
            store.save(complete_item)
            args = SimpleNamespace(model="m", analysis="crossfit", te_partition="disjoint")
            written = sample_module.write_run_result(store, args, {})
            engagement_out = written["summ"]["target_engagement"]
            self.assertTrue(engagement_out["after_near_zero"])
            self.assertEqual(engagement_out["n_forwards"], 2)
            self.assertEqual(engagement_out["forward_mismatch_count"], 0)

        missing_hook = summarize_projection_trace(
            [], hook_registered=False, hook_removed=False, expected_forward_count=1)
        self.assertFalse(missing_hook["forward_count_matches"])
        self.assertIsNone(missing_hook["after_abs_mean"])
        plain = sample(group="fire")
        self.assertEqual(plain["projection_trace"], [])
        self.assertIsNone(plain["target_engagement"])
        self.assertIsNone(merge_target_engagement([plain["target_engagement"]]))

    def test_atomic_question_write_resume_and_failure_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = QuestionStore(tmp)
            rec = {"schema_version": ITEM_SCHEMA, "model": "m", "item_id": "q0", "pi": 0,
                   "status": "in_progress", "reason": None,
                   "points": [{"cut": 123, "group": "fire", "samples": [sample()]}]}
            store.save(rec)
            self.assertEqual(QuestionStore(tmp).completed_keys(), set())
            rec["status"] = "complete"
            store.save(rec)
            failed = {"schema_version": ITEM_SCHEMA, "model": "m", "item_id": "q1", "pi": 1,
                      "status": "failed", "reason": "sampling:OutOfMemoryError: synthetic",
                      "points": []}
            store.save(failed)
            resumed = QuestionStore(tmp)
            self.assertEqual(resumed.completed_keys(), {(0, "q0")})
            loaded = {r["item_id"]: r for r in resumed.iter_records()}
            self.assertEqual(loaded["q0"]["points"][0]["samples"][0]["text"], "完整文本")
            self.assertIn("OutOfMemoryError", loaded["q1"]["reason"])
            self.assertFalse(list((Path(tmp) / "items").glob(".tmp_*")))

    def test_stable_item_id(self):
        self.assertEqual(stable_item_id({"id": "gen:0", "q": "x"}, 0), "gen:0")
        a = stable_item_id({"q": "完整题面"}, 4)
        b = stable_item_id({"q": "完整题面"}, 9)
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("qsha256:"))


class AuditAndSummaryTest(unittest.TestCase):
    def test_four_grid_default_paths_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_core_root, old_sample_root = core_module.ROOT, sample_module.ROOT
            core_module.ROOT = sample_module.ROOT = Path(tmp)
            try:
                core_paths, sample_paths = [], []
                for analysis in ("legacy-in-sample", "crossfit"):
                    for partition in ("legacy-overlap", "disjoint"):
                        args = SimpleNamespace(analysis=analysis, te_partition=partition,
                                               model="toy", out="")
                        core_paths.append(core_module.output_path_for(args))
                        sample_paths.append(sample_module.output_dir_for(args))
                self.assertEqual(len(set(core_paths)), 4)
                self.assertEqual(len(set(sample_paths)), 4)
                for path in core_paths + sample_paths:
                    self.assertIn(path.parts[-2], ("legacy-overlap", "disjoint"))
            finally:
                core_module.ROOT, sample_module.ROOT = old_core_root, old_sample_root

    def test_git_record_does_not_dump_full_repository_status(self):
        rec = git_record(source_paths=["ecot/q1_provenance.py"])
        self.assertNotIn("status_entries", rec)
        self.assertIsInstance(rec["status_entry_count"], int)
        self.assertIn("dirty", rec)
        self.assertTrue(all("ecot/q1_provenance.py" in line
                            for line in rec["source_status_entries"]))

    def test_file_record_distinguishes_directory_from_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = file_record(tmp)
            self.assertTrue(rec["exists"])
            self.assertEqual(rec["type"], "directory")
            self.assertNotIn("sha256", rec)
            missing = file_record(Path(tmp) / "missing")
            self.assertFalse(missing["exists"])
            self.assertEqual(missing["type"], "missing")

    def test_model_config_is_not_called_weights_sha(self):
        class Config:
            model_type = "toy"
            architectures = ["Toy"]
            def to_dict(self):
                return {"model_type": "toy", "hidden_size": 2}
        class Model:
            config = Config()
        class Tokenizer:
            name_or_path = "toy"
            vocab_size = 3
            init_kwargs = {"do_lower_case": False}
            def __len__(self):
                return 3
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "config.json").write_text('{"model_type":"toy"}', encoding="utf-8")
            rec = model_record(tmp, tokenizer=Tokenizer(), model=Model())
            self.assertIsNone(rec["weights_sha256"])
            self.assertIn("config.json", rec["files"])
            self.assertIn("不代表整模型", rec["weights_fingerprint_note"])

    def test_summary_recomputes_from_point_series(self):
        pe = np.asarray([1, 2, 2, 4, 5], dtype=float)
        entropy = np.asarray([1, 3, 2, 4, 6], dtype=float)
        item = {"series": [{"pe": float(pe[i]), "pt": float(pe[i]), "pr": float(pe[i]),
                            "H": float(entropy[i]), "cut": i, "hn": 1.0}
                           for i in range(5)]}
        got = recompute_item(item)
        self.assertAlmostEqual(got["sp_ext"], spearman(pe, entropy), places=12)
        self.assertIsNone(got["sp_hnorm"])
        expected_joint = partial_spearman_multi(
            pe, entropy, np.column_stack((np.arange(5, dtype=float), np.ones(5))))
        self.assertAlmostEqual(got["sp_ext_partial_cut_hnorm"], expected_joint, places=12)
        self.assertAlmostEqual(got["metric_groups"]["average_ties"]["sp_ext_partial_cut_hnorm"],
                               expected_joint, places=12)
        missing = copy.deepcopy(item)
        missing["series"][0].pop("hn")
        missing_got = recompute_item(missing)
        self.assertIsNone(missing_got["sp_ext_partial_cut_hnorm"])
        self.assertAlmostEqual(missing_got["sp_ext"], got["sp_ext"], places=12)
        json.dumps(missing_got, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)