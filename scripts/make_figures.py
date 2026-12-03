#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从离线报告生成论文图；只读输入，统计与 CI 不在本层重算。"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecot.utils.io import sha256_file  # noqa: E402

DEFAULT_CANONICAL = "data/results/stage0_expanded_report_v2.json"
DEFAULT_SMALL_SAMPLE = "data/results/stage0_report_v2.json"
DEFAULT_OUTPUT_DIR = "out/figures"
MANIFEST_NAME = "manifest.json"
JOINT_METRIC = "sp_ext_partial_cut_hnorm"
SAMPLING_METRIC = "delta_suppress_minus_nofire"
PRIMARY_CELL = {"analysis": "crossfit", "partition": "disjoint"}
ANALYSES = ("legacy", "crossfit")
PARTITIONS = ("legacy-overlap", "disjoint")
MODEL_ORDER = ("qwen35_4b_base", "qwen35_4b", "qwen38_27b", "gemma4_12b", "lfm25_24b_a2b")
MODEL_LABELS = {
    "qwen35_4b_base": "base",
    "qwen35_4b": "it",
    "qwen38_27b": "27B",
    "gemma4_12b": "gemma",
    "lfm25_24b_a2b": "LFM",
}
GEMMA_MODEL = "gemma4_12b"
SAMPLING_ORDER = tuple(model for model in MODEL_ORDER if model != GEMMA_MODEL) + (GEMMA_MODEL,)
FIGURE_STEMS = ("fig2_primary_forest", "fig3_calibration_heatmap", "fig4_sampling_delta")
ARTIFACT_NAMES = tuple(f"{stem}.{extension}" for stem in FIGURE_STEMS for extension in ("pdf", "png"))


def repo_path(value: str | os.PathLike[str]) -> Path:
    """相对路径统一相对仓库根目录，避免依赖调用时的 cwd。"""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def public_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _reject_json_constant(value: str):
    raise ValueError(f"JSON 含非有限常量: {value}")


def load_json(path: str | os.PathLike[str]) -> dict:
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=_reject_json_constant)
    if not isinstance(payload, dict):
        raise ValueError(f"顶层 JSON 必须是对象: {path}")
    return payload


def load_stage0(path: str | os.PathLike[str]) -> dict:
    payload = load_json(path)
    if payload.get("schema_version") != "stage0-report.v1":
        raise ValueError(f"不支持的 stage0 schema: {payload.get('schema_version')!r}")
    parameters = payload.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("stage0 缺少 parameters")
    expected = {"bootstrap_unit": "question", "bootstrap_method": "percentile", "confidence_level": 0.95}
    for key, value in expected.items():
        if parameters.get(key) != value:
            raise ValueError(f"stage0 参数 {key} 应为 {value!r}，实际为 {parameters.get(key)!r}")
    return payload


def finite_number(value, *, context: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} 必须是有限数值")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} 必须是有限数值")
    return result


def nonnegative_int(value, *, context: str = "value", positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} 必须是整数")
    if value < (1 if positive else 0):
        raise ValueError(f"{context} 超出允许范围")
    return value


def matching_cells(report: dict, section: str, **criteria: str) -> list[dict]:
    container = report.get(section)
    cells = container.get("cells") if isinstance(container, dict) else None
    if not isinstance(cells, list):
        raise ValueError(f"{section}.cells 必须是列表")
    if any(not isinstance(cell, dict) for cell in cells):
        raise ValueError(f"{section}.cells 含非对象记录")
    return [cell for cell in cells if all(cell.get(key) == value for key, value in criteria.items())]


def one_cell(report: dict, section: str, *, required: bool = True, **criteria: str) -> dict | None:
    matches = matching_cells(report, section, **criteria)
    if len(matches) > 1:
        raise ValueError(f"单元不唯一: {section} {criteria}")
    if not matches:
        if required:
            raise ValueError(f"缺少单元: {section} {criteria}")
        return None
    return matches[0]


def read_metric(cell: dict, metric: str) -> dict:
    metrics = cell.get("metrics")
    summary = metrics.get(metric) if isinstance(metrics, dict) else None
    if not isinstance(summary, dict):
        raise ValueError(f"模型 {cell.get('model')} 缺少指标 {metric}")
    context = f"{cell.get('model')}/{metric}"
    n = nonnegative_int(summary.get("n_questions"), context=f"{context}.n_questions", positive=True)
    mean = finite_number(summary.get("mean"), context=f"{context}.mean")
    ci = summary.get("ci95")
    if summary.get("ci_status") != "ok" or not isinstance(ci, dict):
        raise ValueError(f"{context} 缺少有效 95% CI")
    low = finite_number(ci.get("low"), context=f"{context}.ci95.low")
    high = finite_number(ci.get("high"), context=f"{context}.ci95.high")
    if not low <= mean <= high:
        raise ValueError(f"{context} 的均值不在 CI 内或 CI 次序非法")
    return {"n": n, "mean": mean, "low": low, "high": high}


def ci_errors(point: dict) -> tuple[float, float]:
    """保留 canonical 的非对称 bootstrap CI，不改用标准误或正态区间。"""
    return point["mean"] - point["low"], point["high"] - point["mean"]


def primary_rows(report: dict) -> list[dict]:
    rows = []
    for model in MODEL_ORDER:
        cell = one_cell(report, "core", model=model, **PRIMARY_CELL)
        rows.append({
            "model": model,
            "label": MODEL_LABELS[model],
            "sp_ext": read_metric(cell, "sp_ext"),
            "joint": read_metric(cell, JOINT_METRIC),
        })
    return rows


def calibration_rows(report: dict) -> list[dict]:
    rows = []
    for model in MODEL_ORDER:
        values = []
        for analysis in ANALYSES:
            for partition in PARTITIONS:
                cell = one_cell(report, "core", required=False, model=model,
                                analysis=analysis, partition=partition)
                values.append(read_metric(cell, "sp_ext") if cell is not None else None)
        rows.append({"model": model, "label": MODEL_LABELS[model], "values": values})
    return rows


def read_health(cell: dict) -> dict:
    health = cell.get("health")
    summary = health.get("all") if isinstance(health, dict) else None
    if not isinstance(summary, dict):
        raise ValueError(f"模型 {cell.get('model')} 缺少 health.all")
    n_samples = nonnegative_int(summary.get("n_samples"), context="health.n_samples", positive=True)
    n_degenerate = nonnegative_int(summary.get("n_degenerate_true"), context="health.n_degenerate_true")
    if n_degenerate > n_samples:
        raise ValueError("退化样本数不能超过总样本数")
    return {"n_samples": n_samples, "n_degenerate": n_degenerate}


def sampling_rows(report: dict) -> list[dict]:
    """gemma 固定灰显为无效；即使误给数值也不纳入效应点或排序。"""
    rows = []
    for model in SAMPLING_ORDER:
        if model == GEMMA_MODEL:
            matches = matching_cells(report, "samples", model=model, **PRIMARY_CELL)
            if len(matches) > 1:
                raise ValueError("gemma 采样单元不唯一")
            rows.append({"model": model, "label": MODEL_LABELS[model], "valid": False,
                         "reason": "known invalid historical intervention cell"})
            continue
        cell = one_cell(report, "samples", model=model, **PRIMARY_CELL)
        deltas = cell.get("deltas")
        if not isinstance(deltas, dict):
            raise ValueError(f"模型 {model} 缺少 deltas")
        metric_cell = {"model": model, "metrics": {SAMPLING_METRIC: deltas.get(SAMPLING_METRIC)}}
        rows.append({"model": model, "label": MODEL_LABELS[model], "valid": True,
                     "delta": read_metric(metric_cell, SAMPLING_METRIC), "health": read_health(cell)})
    return rows


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _zero_limits(points: list[dict]) -> tuple[float, float]:
    low = min([0.0] + [point["low"] for point in points])
    high = max([0.0] + [point["high"] for point in points])
    span = high - low
    if span == 0:
        span = 1.0
    return low - 0.05 * span, high + 0.05 * span


def primary_figure(rows: list[dict]):
    plt = _pyplot()
    import numpy as np

    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        y = np.arange(len(rows), dtype=float)
        specifications = (
            ("sp_ext", -0.16, "o", "#2166ac", "sp_ext"),
            ("joint", 0.16, "s", "#b2182b", "joint control: cut + hnorm"),
        )
        for key, offset, marker, color, label in specifications:
            points = [row[key] for row in rows]
            means = np.array([point["mean"] for point in points])
            errors = np.array([ci_errors(point) for point in points]).T
            ax.errorbar(means, y + offset, xerr=errors, fmt=marker, color=color,
                        ecolor=color, elinewidth=1.2, capsize=3, markersize=4.5,
                        linestyle="none", label=label)
        ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--", zorder=0)
        ax.set_yticks(y, [f"{row['label']}  (n={row['sp_ext']['n']}/{row['joint']['n']})"
                          for row in rows])
        ax.invert_yaxis()
        ax.set_xlim(*_zero_limits([row[key] for row in rows for key in ("sp_ext", "joint")]))
        ax.set_xlabel("Mean Spearman correlation; 95% question-bootstrap CI")
        ax.set_ylabel("Model (n: sp_ext / joint control)")
        ax.set_title("Primary correlations (crossfit / disjoint)")
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
    return fig


def calibration_figure(rows: list[dict]):
    plt = _pyplot()
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm

    values = np.full((len(rows), len(ANALYSES) * len(PARTITIONS)), np.nan)
    for i, row in enumerate(rows):
        for j, point in enumerate(row["values"]):
            if point is not None:
                values[i, j] = point["mean"]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("四格热图没有任何有效 sp_ext")
    limit = max(float(np.max(np.abs(finite))), 1e-12)
    # 色标始终关于零对称；即使样本全为负，也不把最小负值误当中性色。
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e5e5e5")
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
        labels = [f"{analysis}\n{partition}" for analysis in ANALYSES for partition in PARTITIONS]
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_yticks(np.arange(len(rows)), [row["label"] for row in rows])
        for i, row in enumerate(rows):
            for j, point in enumerate(row["values"]):
                if point is None:
                    ax.text(j, i, "n/a", ha="center", va="center", color="#666666")
                    continue
                color = "white" if abs(point["mean"]) > 0.6 * limit else "black"
                ax.text(j, i, f"{point['mean']:.3f}\n(n={point['n']})",
                        ha="center", va="center", color=color)
        ax.set_xlabel("Analysis x partition")
        ax.set_ylabel("Model")
        ax.set_title("Four-cell sp_ext means (small-sample report)")
        colorbar = fig.colorbar(image, ax=ax, shrink=0.88)
        colorbar.set_label("sp_ext mean (zero-centred scale)")
        fig.tight_layout()
    return fig


def sampling_figure(rows: list[dict]):
    plt = _pyplot()
    import numpy as np

    valid = [row for row in rows if row["valid"]]
    if not valid:
        raise ValueError("采样效应图没有有效模型")
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        y = np.arange(len(rows), dtype=float)
        for index, row in enumerate(rows):
            if not row["valid"]:
                continue
            point = row["delta"]
            ax.errorbar([point["mean"]], [index], xerr=np.array([ci_errors(point)]).T,
                        fmt="o", color="#2166ac", ecolor="#2166ac", capsize=3,
                        elinewidth=1.2, markersize=4.5, linestyle="none")
        labels = []
        for row in rows:
            if not row["valid"]:
                labels.append("gemma  (invalid; excluded)")
            elif row["model"] == "qwen35_4b_base":
                health = row["health"]
                labels.append(f"base  (n={row['delta']['n']}; degenerate="
                              f"{health['n_degenerate']}/{health['n_samples']} samples)")
            else:
                labels.append(f"{row['label']}  (n={row['delta']['n']})")
        ax.set_yticks(y, labels)
        for tick, row in zip(ax.get_yticklabels(), rows):
            if not row["valid"]:
                tick.set_color("#777777")
        # 无效行只保留灰色刻度标签；底部留白避免与零线或坐标区争夺空间。
        ax.set_ylim(len(rows) - 1 + 0.75, -0.50)
        ax.axhline(len(rows) - 1.5, color="#bbbbbb", linewidth=0.8)
        ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--", zorder=0)
        ax.set_xlim(*_zero_limits([row["delta"] for row in valid]))
        ax.set_xlabel("Delta diversity: suppress - nofire\nMean; 95% question-bootstrap CI")
        ax.set_ylabel("Model (fixed order; no effect ranking)")
        ax.set_title("Sampling deltas (crossfit / disjoint)")
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)
        fig.tight_layout()
    return fig


def save_figure(fig, stage: Path, stem: str, *, dpi: int) -> None:
    # PDF 去除创建时间，避免相同输入仅因时间戳产生不同 SHA。
    fig.savefig(stage / f"{stem}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(stage / f"{stem}.png", bbox_inches="tight", dpi=dpi,
                metadata={"Software": "scripts/make_figures.py"})


def file_record(path: Path, *, content_path: Path | None = None) -> dict:
    content_path = content_path or path
    return {"path": public_path(path), "sha256": sha256_file(str(content_path)),
            "size_bytes": content_path.stat().st_size}


def _assert_new_outputs(output_dir: Path, names: tuple[str, ...]) -> None:
    existing = [output_dir / name for name in names if os.path.lexists(output_dir / name)]
    if existing:
        raise FileExistsError("不覆盖已有论文产物: " + ", ".join(str(path) for path in existing))


def publish_artifacts(output_dir: Path, artifact_names: tuple[str, ...], *,
                      input_paths: tuple[Path, ...], code_paths: tuple[Path, ...],
                      parameters: dict, render: Callable[[Path], None]) -> Path:
    """先在临时目录完整渲染，再排他硬链接发布；manifest 不包含自身哈希。"""
    all_names = artifact_names + (MANIFEST_NAME,)
    _assert_new_outputs(output_dir, all_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper_stage_", dir=output_dir) as temporary:
        stage = Path(temporary)
        render(stage)
        missing = [name for name in artifact_names if not (stage / name).is_file()]
        if missing:
            raise RuntimeError(f"渲染缺少产物: {missing}")
        manifest = {
            "schema_version": "paper-artifacts-manifest.v1",
            "inputs": [file_record(path) for path in input_paths],
            "outputs": [file_record(output_dir / name, content_path=stage / name)
                        for name in artifact_names],
            "code": [file_record(path) for path in code_paths],
            "parameters": parameters,
            "note": "outputs 列出全部内容产物；manifest 自身不递归记录 SHA。",
        }
        with (stage / MANIFEST_NAME).open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        published = []
        try:
            for name in all_names:
                target = output_dir / name
                os.link(stage / name, target)
                published.append(target)
        except BaseException:
            for path in reversed(published):
                path.unlink(missing_ok=True)
            raise
    return output_dir / MANIFEST_NAME


def generate_figures(canonical_path: Path, small_sample_path: Path, output_dir: Path, *, dpi: int = 300) -> Path:
    if dpi < 1:
        raise ValueError("dpi 必须 >=1")
    canonical = load_stage0(canonical_path)
    small_sample = load_stage0(small_sample_path)
    primary = primary_rows(canonical)
    calibration = calibration_rows(small_sample)
    sampling = sampling_rows(canonical)

    def render(stage: Path) -> None:
        plt = _pyplot()
        for stem, factory, rows in (
            ("fig2_primary_forest", primary_figure, primary),
            ("fig3_calibration_heatmap", calibration_figure, calibration),
            ("fig4_sampling_delta", sampling_figure, sampling),
        ):
            fig = factory(rows)
            try:
                save_figure(fig, stage, stem, dpi=dpi)
            finally:
                plt.close(fig)

    parameters = {
        "primary_cell": PRIMARY_CELL,
        "primary_metrics": ["sp_ext", JOINT_METRIC],
        "calibration_metric": "sp_ext",
        "calibration_columns": [{"analysis": analysis, "partition": partition}
                                for analysis in ANALYSES for partition in PARTITIONS],
        "sampling_metric": SAMPLING_METRIC,
        "model_order": list(MODEL_ORDER),
        "sampling_order": list(SAMPLING_ORDER),
        "gemma_sampling_status": "invalid_excluded",
        "ci_source": "canonical question-level percentile bootstrap; not recomputed",
        "dpi": dpi,
    }
    return publish_artifacts(output_dir, ARTIFACT_NAMES,
                             input_paths=(canonical_path, small_sample_path),
                             code_paths=(Path(__file__).resolve(),), parameters=parameters, render=render)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", default=DEFAULT_CANONICAL, help="扩展 canonical stage0 JSON")
    parser.add_argument("--small-sample", default=DEFAULT_SMALL_SAMPLE, help="四格小样本 stage0 JSON")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="新产物目录；已有目标文件即失败")
    parser.add_argument("--dpi", type=int, default=300, help="PNG 分辨率（默认 300）")
    return parser


def main(argv=None) -> Path:
    args = build_parser().parse_args(argv)
    manifest = generate_figures(repo_path(args.canonical), repo_path(args.small_sample),
                                repo_path(args.output_dir), dpi=args.dpi)
    print(f"[save] {manifest}")
    return manifest


if __name__ == "__main__":
    main()