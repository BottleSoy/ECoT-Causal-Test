#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""I/O 工具：jsonl/json 读写、原子落盘、哈希与目录准备。"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Iterable

__all__ = ["read_jsonl", "write_jsonl", "write_json", "read_json",
           "sha12_file", "sha12_text", "sha256_file", "sha256_text",
           "manifest", "atomic_write", "ensure_dir"]


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i} 非法 JSON：{e}") from e
    return rows


def atomic_write(path: str, text: str) -> None:
    """写临时文件再原子 rename（同目录，保证同一文件系统）。"""
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def write_json(path: str, obj: Any, *, indent: int = 1) -> None:
    atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=indent) + "\n")


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha12_text(text: str) -> str:
    return sha256_text(text)[:12]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha12_file(path: str) -> str:
    return sha256_file(path)[:12]


def manifest(data_path: str, **extra) -> dict:
    """语料指纹：路径 + 行数 + sha12 + 自定义字段。"""
    rows = read_jsonl(data_path)
    m = {"data": data_path, "n_rows": len(rows), "sha12": sha12_file(data_path)}
    m.update(extra)
    return m


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
