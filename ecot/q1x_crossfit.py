#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q1X 共享统计与 leave-one-question-out 方向标定（纯 NumPy）。"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np

TE_PARTITIONS = ("legacy-overlap", "disjoint")

STATISTICS_SCHEMA = {
    "primary": "average_rank_ties_pearson",
    "diagnostic": "legacy_double_argsort_spearman",
    "rank_base": 1,
    "min_points": 5,
    "constant_or_insufficient": None,
    "legacy_is_conclusion": False,
}


def average_rank(values) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("rank 输入必须是一维")
    if not np.isfinite(x).all():
        raise ValueError("rank 输入含 NaN/inf")
    if x.size == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    start = 0
    while start < x.size:
        end = start + 1
        while end < x.size and sx[end] == sx[start]:
            end += 1
        # 1-based 平均秩；整组平移不改变相关系数。
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def spearman(x, y, *, min_n: int = 5) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("spearman 输入必须是等长一维数组")
    if a.size < min_n:
        return float("nan")
    rx, ry = average_rank(a), average_rank(b)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def legacy_double_argsort_spearman(x, y, *, min_n: int = 5) -> float:
    """旧双重 argsort 秩相关，仅作历史诊断；ties 不按平均秩处理。"""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("legacy spearman 输入必须是等长一维数组")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("legacy spearman 输入含 NaN/inf")
    if a.size < min_n:
        return float("nan")
    rx = np.argsort(np.argsort(a)).astype(float)
    ry = np.argsort(np.argsort(b)).astype(float)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman_multi(x, y, covariates) -> float:
    """平均秩后的多协变量偏相关；协变量可为向量、向量序列或 n×k 矩阵。"""
    try:
        a = np.asarray(x, dtype=np.float64)
        b = np.asarray(y, dtype=np.float64)
        if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size < 5:
            return float("nan")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return float("nan")
        c = np.asarray(covariates, dtype=np.float64)
        if c.ndim == 1:
            if c.size != a.size:
                return float("nan")
            c = c[:, None]
        elif c.ndim == 2:
            if c.shape[0] != a.size:
                if c.shape[1] == a.size:
                    c = c.T
                else:
                    return float("nan")
        else:
            return float("nan")
        if c.shape[0] != a.size or c.shape[1] < 1 or not np.isfinite(c).all():
            return float("nan")
        ranked_covariates = [average_rank(c[:, index]) for index in range(c.shape[1])]
        design = np.column_stack([np.ones(a.size), *ranked_covariates])
        rx, ry = average_rank(a), average_rank(b)
        rx = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
        ry = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
        if rx.std() < 1e-12 or ry.std() < 1e-12:
            return float("nan")
        value = float(np.corrcoef(rx, ry)[0, 1])
        return value if np.isfinite(value) else float("nan")
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return float("nan")


def partial_spearman(x, y, z) -> float:
    return partial_spearman_multi(x, y, z)


def _identity(item: dict, fallback: int = 0) -> dict:
    return {"item_id": str(item.get("item_id", item.get("id", fallback))),
            "pi": int(item.get("pi", fallback))}


def _calibrate_item(item: dict, te_q: float, index: int,
                    te_partition: str = "legacy-overlap") -> dict:
    if te_partition not in TE_PARTITIONS:
        raise ValueError(f"未知 te_partition: {te_partition}")
    high_q = 1.0 - te_q if te_partition == "legacy-overlap" else te_q
    low_q = te_q if te_partition == "legacy-overlap" else 1.0 - te_q
    ident = _identity(item, index)
    h = np.asarray(item.get("h", []), dtype=np.float64)
    h_ab = np.asarray(item.get("h_ab", []), dtype=np.float64)
    te = np.asarray(item.get("te", []), dtype=np.float64)
    cuts = np.asarray(item.get("cut", np.arange(te.size)), dtype=np.int64)
    base = {**ident, "valid": False, "reason": None,
            "n_points": int(te.size), "te_partition": te_partition,
            "high_quantile": high_q, "low_quantile": low_q,
            "high_threshold": None, "low_threshold": None,
            "high_cuts": [], "low_cuts": []}
    if h.ndim != 2 or h_ab.shape != h.shape or te.ndim != 1 or te.size != h.shape[0]:
        base["reason"] = "invalid_shapes"
        return base
    if cuts.shape != te.shape or te.size == 0 or not np.isfinite(h).all() \
            or not np.isfinite(h_ab).all() or not np.isfinite(te).all():
        base["reason"] = "empty_or_nonfinite"
        return base
    hi_thr = float(np.quantile(te, high_q))
    lo_thr = float(np.quantile(te, low_q))
    hi = np.flatnonzero(te >= hi_thr)
    lo = np.flatnonzero(te <= lo_thr)
    base.update(high_threshold=hi_thr, low_threshold=lo_thr,
                high_cuts=[int(v) for v in cuts[hi]],
                low_cuts=[int(v) for v in cuts[lo]],
                n_high=int(hi.size), n_low=int(lo.size))
    if hi.size < 3 or lo.size < 3:
        base["reason"] = "fewer_than_3_points_in_high_or_low_group"
        return base
    base.update(valid=True,
                ext_mean=(h[hi] - h_ab[hi]).mean(axis=0),
                total_high_mean=h[hi].mean(axis=0),
                total_low_mean=h[lo].mean(axis=0))
    return base


def _unit(v: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(v))
    return v / norm if np.isfinite(norm) and norm > 1e-12 else None


def _random_directions(dim: int, n_rand: int, seed: int) -> np.ndarray:
    if n_rand < 1:
        raise ValueError("n_rand 必须 >= 1")
    rng = np.random.default_rng(int(seed))
    raw = rng.standard_normal((int(n_rand), int(dim)))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError("随机方向出现零范数")
    return raw / norms


def _finish_fit(train_details: list[dict], *, te_q: float, te_partition: str,
                n_rand: int, seed: int, require_two: bool) -> dict:
    usable = [d for d in train_details if d["valid"]]
    result = {"valid": False, "reason": None, "train": train_details,
              "n_train_candidates": len(train_details), "n_train_used": len(usable),
              "te_q": float(te_q), "te_partition": te_partition,
              "n_rand": int(n_rand), "random_seed": int(seed),
              "ext_valid": False, "total_valid": False,
              "ext_reason": "not_fitted", "total_reason": "not_fitted",
              "v_ext": None, "v_total": None, "random_directions": None}
    if require_two and len(usable) < 2:
        result["reason"] = "fewer_than_2_usable_training_questions"
        return result
    if not usable:
        result["reason"] = "no_usable_training_question"
        return result
    # 先在每题内部分别求等权点均值，再对题取等权均值；不拼接点云。
    ext = np.mean(np.stack([d["ext_mean"] for d in usable]), axis=0)
    total = np.mean(np.stack([d["total_high_mean"] - d["total_low_mean"]
                              for d in usable]), axis=0)
    v_ext, v_total = _unit(ext), _unit(total)
    result.update(ext_valid=v_ext is not None, total_valid=v_total is not None,
                  ext_reason=None if v_ext is not None else "zero_or_nonfinite_v_ext",
                  total_reason=None if v_total is not None else "zero_or_nonfinite_v_total",
                  v_ext=v_ext, v_total=v_total)
    if v_ext is None and v_total is None:
        result["reason"] = "both_core_directions_invalid"
        return result
    dim = v_ext.size if v_ext is not None else v_total.size
    result.update(valid=True, random_directions=_random_directions(dim, n_rand, seed))
    return result


def fit_loqo_fold(items: list[dict], held_out_index: int, *, te_q: float = 0.75,
                  te_partition: str = "legacy-overlap", n_rand: int = 3,
                  seed: int = 11) -> dict:
    """held-out 题只写入 test 标识；其 h/te/cut 从不进入标定计算。"""
    if not 0 <= held_out_index < len(items):
        raise IndexError("held_out_index 越界")
    if not 0.0 <= te_q <= 1.0:
        raise ValueError("te_q 必须在 [0,1]")
    if te_partition not in TE_PARTITIONS:
        raise ValueError(f"未知 te_partition: {te_partition}")
    held = items[held_out_index]
    held_id = _identity(held, held_out_index)["item_id"]
    train = [item for i, item in enumerate(items)
             if i != held_out_index and _identity(item, i)["item_id"] != held_id]
    details = [_calibrate_item(item, te_q, i, te_partition)
               for i, item in enumerate(train)]
    fold = _finish_fit(details, te_q=te_q, te_partition=te_partition, n_rand=n_rand,
                       seed=seed + held_out_index, require_two=True)
    fold["test"] = _identity(held, held_out_index)
    fold["held_out_index"] = int(held_out_index)
    return fold


def fit_in_sample(item: dict, *, te_q: float = 0.75,
                  te_partition: str = "legacy-overlap", n_rand: int = 3,
                  seed: int = 11) -> dict:
    """旧 in-sample 方向，只用于显式 legacy-in-sample 对照。"""
    details = [_calibrate_item(item, te_q, 0, te_partition)]
    fold = _finish_fit(details, te_q=te_q, te_partition=te_partition, n_rand=n_rand,
                       seed=seed, require_two=False)
    fold["test"] = _identity(item)
    fold["held_out_index"] = None
    return fold


def fold_metadata(fold: dict, artifact_path: str | None = None,
                  artifact_sha256: str | None = None) -> dict:
    """剔除 ndarray，只把可 JSON 化的 fold 元数据写入主结果。"""
    train = []
    for d in fold["train"]:
        train.append({k: v for k, v in d.items()
                      if k not in {"ext_mean", "total_high_mean", "total_low_mean"}})
    return {"method": "leave-one-question-out" if fold["held_out_index"] is not None
                      else "legacy-in-sample",
            "valid": bool(fold["valid"]), "reason": fold["reason"],
            "ext_valid": bool(fold["ext_valid"]), "total_valid": bool(fold["total_valid"]),
            "ext_reason": fold["ext_reason"], "total_reason": fold["total_reason"],
            "test": fold["test"], "train": train,
            "n_train_candidates": fold["n_train_candidates"],
            "n_train_used": fold["n_train_used"], "te_q": fold["te_q"],
            "te_partition": fold["te_partition"],
            "n_rand": fold["n_rand"], "random_seed": fold["random_seed"],
            "artifact_path": artifact_path, "artifact_sha256": artifact_sha256}


def atomic_savez(path: str | os.PathLike, **arrays) -> None:
    """npz 同样原子替换，避免 fold 向量留下半截文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

def save_fold_npz(fold: dict, path: str | os.PathLike) -> None:
    """统一保存两类 analysis 的 fold；无效方向用空数组而非省略字段。"""
    empty = np.empty(0, dtype=np.float64)
    atomic_savez(
        path,
        v_ext=fold["v_ext"] if fold["v_ext"] is not None else empty,
        v_total=fold["v_total"] if fold["v_total"] is not None else empty,
        random_directions=(fold["random_directions"]
                           if fold["random_directions"] is not None else empty),
        ext_valid=np.asarray(bool(fold["ext_valid"])),
        total_valid=np.asarray(bool(fold["total_valid"])),
        te_partition=np.asarray(fold["te_partition"]),
    )