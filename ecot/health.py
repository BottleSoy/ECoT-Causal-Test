#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""输出文本退化健康扫描（纯 Python，不依赖 torch）。"""
from __future__ import annotations

import re

__all__ = [
    "scan", "summary_line", "rep8_ratio",
    "ANGLE_RUN_DEG", "REP8_DEG", "TAG_SPAM_LINES", "MIN_ALNUM",
]

# ============================== 退化阈值 ==============================
ANGLE_RUN_DEG = 8      # 连续 `<`（含空白分隔）≥ 8 即退化
REP8_DEG = 0.5         # 8-gram 复读率 ≥ 0.5 即退化
TAG_SPAM_LINES = 8     # 连续"纯标签/`<`碎片"行 ≥ 8 即退化
MIN_ALNUM = 8          # 少于该数量的字母数字+CJK 字符 → blank

_ALNUM = re.compile(r"[0-9A-Za-z]")
_ANGLE_RUN = re.compile(r"(?:<\s*){8,}")


def _is_blank_like(text: str) -> bool:
    """空白判据：拉丁/数字与 CJK 都近乎为零才算 blank。"""
    latin = len(_ALNUM.findall(text))
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return (latin + cjk) < MIN_ALNUM


def rep8_ratio(t: str) -> float:
    """复读率：去空白后 8-gram 的非唯一占比（1.0 = 全重复）。"""
    t2 = re.sub(r"\s+", "", t)
    if len(t2) < 16:
        return 0.0
    seen = {}
    n = len(t2) - 7
    for i in range(n):
        g = t2[i:i + 8]
        seen[g] = seen.get(g, 0) + 1
    dup = sum(c - 1 for c in seen.values() if c > 1)
    return round(dup / n, 4)


def _tag_spam_run(text: str) -> int:
    """最长"纯标签碎片行"连续段长度（行 strip 后只含尖括号碎片/空白且非空）。"""
    best = cur = 0
    for line in text.split("\n"):
        s = line.strip()
        if s and re.fullmatch(r"(?:<[^>]{0,12}>|<|>|\s)+", s) and "<" in s:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def scan(text: str, allow_short: bool = False) -> dict:
    """文本退化健康扫描。

    返回 `{degenerate, degenerate_reasons, rep8, angle_run, tag_spam_run, clean}`。
    `allow_short=True` 时豁免 blank 检查，其余退化规则仍生效。
    """
    rep8 = rep8_ratio(text)
    angle_match = _ANGLE_RUN.search(text)
    angle_run = (angle_match.end() - angle_match.start()) if angle_match else 0
    tag_spam = _tag_spam_run(text)
    reasons = []
    if angle_run:
        reasons.append(f"angle_spam({angle_run})")
    if rep8 >= REP8_DEG:
        reasons.append(f"rep8({rep8})")
    if tag_spam >= TAG_SPAM_LINES:
        reasons.append(f"tag_spam_lines({tag_spam})")
    if not allow_short and _is_blank_like(text):
        reasons.append(f"blank(latin={len(_ALNUM.findall(text))})")
    return {
        "degenerate": bool(reasons),
        "degenerate_reasons": reasons,
        "rep8": rep8,
        "angle_run": angle_run,
        "tag_spam_run": tag_spam,
        "clean": not reasons,
    }


def summary_line(rep: dict) -> str:
    """一行速览（日志/报告用）。"""
    deg = ",".join(rep["degenerate_reasons"]) or "no"
    return (f"clean={rep['clean']} deg={deg} | rep8={rep['rep8']} "
            f"| angle_run={rep['angle_run']} tag_spam={rep['tag_spam_run']}")
