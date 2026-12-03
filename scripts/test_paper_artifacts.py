#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文图表纯 CPU 合成测试；不读取真实报告，不写正式产物。"""
from __future__ import annotations


import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAPER_SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PAPER_SCRIPTS))

import make_figures as figures  # noqa: E402
import make_tables as tables  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def point(mean: float, low: float, high: float, n: int = 4) -> dict:
    return {"n_questions": n, "n_valid_questions": n, "mean": mean,
            "ci95": {"low": low, "high": high}, "ci_status": "ok",
            "sign_counts": {"negative": int(mean < 0), "zero": int(mean == 0),
                            "positive": int(mean > 0)}}


def parameters() -> dict:
    return {"bootstrap_samples": 100, "bootstrap_seed": 7, "bootstrap_unit": "question",
            "bootstrap_method": "percentile", "confidence_level": 0.95,
            "min_questions_for_ci": 3}


def canonical_fixture() -> dict:
    means = {
        "qwen35_4b_base": (-0.60, -0.40),
        "qwen35_4b": (-0.50, -0.30),
        "qwen38_27b": (-0.20, -0.10),
        "gemma4_12b": (0.00, 0.10),
        "lfm25_24b_a2b": (0.20, 0.30),
    }
    core = []
    samples = []
    for index, model in enumerate(figures.MODEL_ORDER):
        sp, joint = means[model]
        core.append({"analysis": "crossfit", "partition": "disjoint", "model": model,
                     "metrics": {"sp_ext": point(sp, sp - 0.12, sp + 0.06, n=4 + index),
                                 figures.JOINT_METRIC: point(joint, joint - 0.08, joint + 0.08,
                                                             n=3 + index)}})
        if model == figures.GEMMA_MODEL:
            continue
        delta = -0.12 + index * 0.06
        samples.append({"analysis": "crossfit", "partition": "disjoint", "model": model,
                        "deltas": {figures.SAMPLING_METRIC: point(delta, delta - 0.04,
                                                                  delta + 0.04, n=12)},
                        "health": {"all": {"n_samples": 40 + index,
                                           "n_degenerate_true": 9 if model == "qwen35_4b_base" else 0}}})
    return {"schema_version": "stage0-report.v1", "parameters": parameters(),
            "core": {"cells": core}, "samples": {"cells": samples},
            "semantic_review_boundary": {"gemma_historical_intervention_cells": "known_invalid"}}


def small_sample_fixture() -> dict:
    cells = []
    for model_index, model in enumerate(figures.MODEL_ORDER):
        for cell_index, (analysis, partition) in enumerate(
                (a, p) for a in figures.ANALYSES for p in figures.PARTITIONS):
            mean = -0.75 + model_index * 0.10 + cell_index * 0.025
            cells.append({"analysis": analysis, "partition": partition, "model": model,
                          "metrics": {"sp_ext": point(mean, mean - 0.05, mean + 0.05, n=4)}})
    return {"schema_version": "stage0-report.v1", "parameters": parameters(),
            "core": {"cells": cells}}


def q1_fixture() -> dict:
    norm = {}
    for arm_index, arm in enumerate(tables.NORM_ARMS):
        for condition_index, condition in enumerate(tables.NORM_CONDITIONS):
            offset = arm_index * 2 + condition_index
            norm[f"{arm}_{condition}"] = {
                "n": 10 + offset, "H": 0.01 + offset, "phi": 0.20 + offset,
                "supp": 1.0 + offset, "base_H": 0.50 + offset, "digit_top": 0.60 + offset,
            }
    probe = {}
    for index, arm in enumerate(tables.PROBE_ARMS):
        probe[arm] = {"mark_fired": float(index), "body_len": 100.0 + index,
                      "terminated": 0.10 + index, "rep": 0.20 + index,
                      "H_common": 0.30 + index, "n_common": 80.0 + index,
                      "post_H": None if index < 2 else 2.0 + index,
                      "post_rep": None if index < 2 else 0.40 + index,
                      "post_token_mean": 60.0 + index}
    return {"schema": "q1-single-model-summary.v1", "model": "Toy_Qwen",
            "urge": {"n": 641, "average_ties": -0.123456, "legacy_double_argsort": -0.223456,
                     "pearson": -0.323456},
            "norm_control": norm, "probe_four_arms": probe}


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


class MappingTest(unittest.TestCase):
    def test_primary_ci_and_fixed_model_mapping(self):
        report = canonical_fixture()
        rows = figures.primary_rows(report)
        self.assertEqual([row["label"] for row in rows], ["base", "it", "27B", "gemma", "LFM"])
        base = rows[0]
        self.assertEqual(base["sp_ext"]["n"], 4)
        self.assertEqual(base["joint"]["n"], 3)
        # 合成区间故意不对称，防止误改成均值加减同一个误差。
        ci_low, ci_high = figures.ci_errors(base["sp_ext"])
        self.assertAlmostEqual(ci_low, 0.12)
        self.assertAlmostEqual(ci_high, 0.06)
        raw_lfm = next(cell for cell in report["core"]["cells"] if cell["model"] == "lfm25_24b_a2b")
        self.assertEqual(rows[-1]["joint"]["mean"],
                         raw_lfm["metrics"][figures.JOINT_METRIC]["mean"])
        rendered = tables.render_primary(rows)
        self.assertIn("base & 4 & $-0.600\\;[-0.720,-0.540]$ & 3", rendered)
        self.assertLess(rendered.index("base &"), rendered.index("LFM &"))

    def test_calibration_columns_and_sampling_invalid(self):
        small = small_sample_fixture()
        matrix = figures.calibration_rows(small)
        self.assertEqual(len(matrix), 5)
        self.assertTrue(all(len(row["values"]) == 4 for row in matrix))
        raw = next(cell for cell in small["core"]["cells"]
                   if cell["model"] == "qwen38_27b" and cell["analysis"] == "crossfit"
                   and cell["partition"] == "disjoint")
        self.assertEqual(matrix[2]["values"][3]["mean"], raw["metrics"]["sp_ext"]["mean"])
        self.assertIn("27B &", tables.render_calibration(matrix))

        canonical = canonical_fixture()
        # 故意提供 gemma 数值，验证它仍被排除而不是进入效应排名。
        canonical["samples"]["cells"].append({
            "analysis": "crossfit", "partition": "disjoint", "model": "gemma4_12b",
            "deltas": {figures.SAMPLING_METRIC: point(99.0, 98.0, 100.0)},
            "health": {"all": {"n_samples": 1, "n_degenerate_true": 0}},
        })
        rows = figures.sampling_rows(canonical)
        self.assertEqual([row["label"] for row in rows], ["base", "it", "27B", "LFM", "gemma"])
        self.assertTrue(all(row["valid"] for row in rows[:-1]))
        self.assertFalse(rows[-1]["valid"])
        self.assertNotIn("delta", rows[-1])
        self.assertEqual(rows[0]["health"]["n_degenerate"], 9)
        self.assertEqual(rows[0]["health"]["n_samples"], 40)


class FigureSemanticsTest(unittest.TestCase):
    def test_zero_centred_heatmap_and_annotations(self):
        rows = figures.calibration_rows(small_sample_fixture())
        fig = figures.calibration_figure(rows)
        try:
            image = fig.axes[0].images[0]
            self.assertEqual(image.norm.vcenter, 0.0)
            self.assertAlmostEqual(image.norm.vmin, -image.norm.vmax)
            annotations = [text.get_text() for text in fig.axes[0].texts]
            self.assertEqual(len(annotations), 20)
            self.assertIn("-0.750\n(n=4)", annotations)
        finally:
            figures._pyplot().close(fig)

    def test_sampling_gemma_grey_and_base_health_annotation(self):
        rows = figures.sampling_rows(canonical_fixture())
        fig = figures.sampling_figure(rows)
        try:
            ax = fig.axes[0]
            labels = ax.get_yticklabels()
            self.assertIn("degenerate=9/40 samples", labels[0].get_text())
            self.assertEqual(labels[-1].get_text(), "gemma  (invalid; excluded)")
            self.assertEqual(labels[-1].get_color(), "#777777")
            self.assertFalse(any(text.get_text() == "invalid; excluded" for text in ax.texts))
            self.assertGreater(ax.get_ylim()[0], len(rows) - 1 + 0.50)
            self.assertLess(ax.get_ylim()[1], 0.0)
        finally:
            figures._pyplot().close(fig)


class MissingInvalidTest(unittest.TestCase):
    def test_missing_heatmap_cell_is_explicit_not_imputed(self):
        report = small_sample_fixture()
        report["core"]["cells"] = [cell for cell in report["core"]["cells"]
                                   if not (cell["model"] == "qwen35_4b"
                                           and cell["analysis"] == "legacy"
                                           and cell["partition"] == "disjoint")]
        rows = figures.calibration_rows(report)
        self.assertIsNone(rows[1]["values"][1])
        self.assertIn("it &", tables.render_calibration(rows))
        self.assertIn("--", tables.render_calibration(rows))

    def test_invalid_metric_ci_and_missing_required_cell_fail(self):
        report = canonical_fixture()
        report["core"]["cells"][0]["metrics"]["sp_ext"]["ci95"] = None
        with self.assertRaisesRegex(ValueError, "95% CI"):
            figures.primary_rows(report)

        report = small_sample_fixture()
        report["core"]["cells"][0]["metrics"]["sp_ext"]["mean"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "有限数值"):
            figures.calibration_rows(report)

        report = canonical_fixture()
        report["samples"]["cells"] = [cell for cell in report["samples"]["cells"]
                                      if cell["model"] != "lfm25_24b_a2b"]
        with self.assertRaisesRegex(ValueError, "缺少单元"):
            figures.sampling_rows(report)

    def test_q1_null_is_dash_but_missing_field_fails(self):
        report = q1_fixture()
        rendered = tables.render_q1_behavior(report)
        self.assertEqual(rendered.count(r"\begin{tabular}"), 3)
        self.assertIn("Toy\\_Qwen", rendered)
        self.assertIn("-0.123456", rendered)
        self.assertIn("replace & nofire & 11 & 1.010000", rendered)
        self.assertIn("base & 0.0000 & 100.0000", rendered)
        self.assertIn("--", rendered)
        del report["norm_control"]["replace_fire"]["H"]
        with self.assertRaisesRegex(ValueError, "replace_fire.H"):
            tables.render_q1_behavior(report)

    def test_q1_tradeoffs_single_table_and_nulls(self):
        report = q1_fixture()
        rendered = tables.render_q1_tradeoffs(report)
        self.assertEqual(len(tables.TABLE_NAMES), 4)
        self.assertEqual(tables.TABLE_NAMES[-1], "q1_tradeoffs.tex")
        self.assertEqual(rendered.count(r"\begin{tabular}"), 1)
        self.assertEqual(rendered.count(r"\end{tabular}"), 1)
        self.assertIn(r"Arm & body\_len & terminated & rep & H\_common & post\_H & post\_rep", rendered)
        self.assertNotIn("Average-ties", rendered)
        self.assertNotIn("Condition", rendered)
        self.assertNotIn("mark fired", rendered)
        self.assertNotIn("post tokens", rendered)
        for arm in tables.PROBE_ARMS:
            self.assertEqual(rendered.count(f"{arm} &"), 1)
        self.assertIn("base & 100.0000 & 0.1000 & 0.2000 & 0.3000 & -- & --", rendered)
        self.assertIn("redirect & 102.0000 & 2.1000 & 2.2000 & 2.3000 & 4.0000 & 2.4000", rendered)
        del report["probe_four_arms"]["base"]["body_len"]
        with self.assertRaisesRegex(ValueError, "tradeoffs.base.body_len"):
            tables.render_q1_tradeoffs(report)


class ArtifactIntegrationTest(unittest.TestCase):
    def make_inputs(self, root: Path) -> tuple[Path, Path, Path]:
        canonical, small, q1 = root / "canonical.json", root / "small.json", root / "q1.json"
        dump(canonical, canonical_fixture())
        dump(small, small_sample_fixture())
        dump(q1, q1_fixture())
        return canonical, small, q1

    def check_manifest(self, manifest_path: Path, inputs: tuple[Path, ...], output_names: tuple[str, ...],
                       code_paths: tuple[Path, ...]) -> dict:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual([row["sha256"] for row in manifest["inputs"]],
                         [sha256(path) for path in inputs])
        self.assertEqual(len(manifest["outputs"]), len(output_names))
        for record, name in zip(manifest["outputs"], output_names):
            self.assertEqual(record["sha256"], sha256(manifest_path.parent / name))
            self.assertEqual(record["size_bytes"], (manifest_path.parent / name).stat().st_size)
        self.assertEqual({row["sha256"] for row in manifest["code"]},
                         {sha256(path) for path in code_paths})
        return manifest

    def test_synthetic_outputs_no_overwrite_and_input_immutability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = self.make_inputs(root)
            before = {path: sha256(path) for path in inputs}
            figure_dir = root / "figures"
            figure_manifest = figures.main(["--canonical", str(inputs[0]),
                                            "--small-sample", str(inputs[1]),
                                            "--output-dir", str(figure_dir), "--dpi", "72"])
            for stem in figures.FIGURE_STEMS:
                self.assertTrue((figure_dir / f"{stem}.pdf").read_bytes().startswith(b"%PDF"))
                self.assertTrue((figure_dir / f"{stem}.png").read_bytes().startswith(b"\x89PNG"))
            manifest = self.check_manifest(figure_manifest, inputs[:2], figures.ARTIFACT_NAMES,
                                           (Path(figures.__file__).resolve(),))
            self.assertEqual(manifest["parameters"]["gemma_sampling_status"], "invalid_excluded")
            snapshot = {path.name: sha256(path) for path in figure_dir.iterdir() if path.is_file()}
            with self.assertRaises(FileExistsError):
                figures.main(["--canonical", str(inputs[0]), "--small-sample", str(inputs[1]),
                              "--output-dir", str(figure_dir), "--dpi", "72"])
            self.assertEqual(snapshot, {path.name: sha256(path) for path in figure_dir.iterdir()
                                        if path.is_file()})
            self.assertFalse(any(path.name.startswith(".paper_stage_") for path in figure_dir.iterdir()))

            table_dir = root / "tables"
            table_manifest = tables.main(["--canonical", str(inputs[0]), "--small-sample", str(inputs[1]),
                                          "--q1-summary", str(inputs[2]), "--output-dir", str(table_dir)])
            self.check_manifest(table_manifest, inputs, tables.TABLE_NAMES,
                                (Path(tables.__file__).resolve(), Path(figures.__file__).resolve()))
            self.assertIn("-0.600", (table_dir / "primary_results.tex").read_text(encoding="utf-8"))
            self.assertIn("Toy\\_Qwen", (table_dir / "q1_behavior.tex").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                tables.main(["--canonical", str(inputs[0]), "--small-sample", str(inputs[1]),
                             "--q1-summary", str(inputs[2]), "--output-dir", str(table_dir)])
            self.assertEqual(before, {path: sha256(path) for path in inputs})

    def test_defaults_are_public_relative_paths(self):
        figure_args = figures.build_parser().parse_args([])
        self.assertEqual(figure_args.canonical, figures.DEFAULT_CANONICAL)
        self.assertEqual(figure_args.small_sample, figures.DEFAULT_SMALL_SAMPLE)
        self.assertEqual(figure_args.output_dir, "out/figures")
        table_args = tables.build_parser().parse_args([])
        self.assertEqual(table_args.q1_summary, tables.DEFAULT_Q1_SUMMARY)
        self.assertEqual(table_args.output_dir, "out/tables")


if __name__ == "__main__":
    unittest.main(verbosity=2)