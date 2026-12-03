#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行谱系：只记录可核验事实，不把配置指纹冒充权重指纹。"""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable

from ecot.utils.io import sha256_file, sha256_text

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | os.PathLike) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def stable_item_id(item: dict, pi: int) -> str:
    """优先沿用题源 id；缺 id 时由完整题面生成稳定指纹。"""
    if item.get("id") not in (None, ""):
        return str(item["id"])
    return "qsha256:" + sha256_text(str(item.get("q", "")))[:16]


def file_record(path: str | os.PathLike) -> dict:
    p = resolve_path(path)
    try:
        shown = p.relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(p)
    rec = {"path": shown, "exists": p.exists(),
           "type": "file" if p.is_file() else ("directory" if p.is_dir() else "missing")}
    if p.is_file():
        rec.update(sha256=sha256_file(str(p)), size_bytes=p.stat().st_size)
    return rec


def source_records(paths: Iterable[str | os.PathLike]) -> dict[str, dict]:
    out = {}
    for path in paths:
        p = resolve_path(path)
        try:
            key = p.relative_to(ROOT).as_posix()
        except ValueError:
            key = str(p)
        out[key] = file_record(p)
    return out


def _git(root: Path, args: list[str]) -> dict:
    try:
        cp = subprocess.run(["git", *args], cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=20, check=False)
        return {"returncode": cp.returncode, "stdout": cp.stdout,
                "stderr": cp.stderr.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": None, "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}"}


def git_record(root: Path = ROOT, source_paths: Iterable[str] = ()) -> dict:
    head = _git(root, ["rev-parse", "HEAD"])
    status = _git(root, ["status", "--porcelain=v1", "--untracked-files=all"])
    entries = status["stdout"].splitlines() if status["returncode"] == 0 else []
    wanted = {str(p).replace("\\", "/") for p in source_paths}
    relevant = []
    for line in entries:
        entry_paths = line[3:].split(" -> ")
        if any(path in entry_paths for path in wanted):
            relevant.append(line)
    return {
        "root": "." if root.resolve() == ROOT.resolve() else root.name,
        "head": head["stdout"].strip() if head["returncode"] == 0 else None,
        "head_error": head["stderr"] or None,
        "status_returncode": status["returncode"],
        "status_error": status["stderr"] or None,
        "dirty": bool(entries) if status["returncode"] == 0 else None,
        "status_entry_count": len(entries),
        "source_status_entries": relevant,
    }


def package_records() -> dict[str, str | None]:
    names = ("numpy", "torch", "transformers", "peft", "safetensors", "accelerate")
    out = {"python": platform.python_version()}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _canonical_sha(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                  default=str, separators=(",", ":")))


def model_record(model_path: str | os.PathLike, tokenizer=None, model=None) -> dict:
    """配置/分词器按文件和规范化内容记 sha；显式声明未计算整模型权重 sha。"""
    p = resolve_path(model_path)
    names = {
        "config.json", "generation_config.json", "tokenizer_config.json",
        "tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json",
        "added_tokens.json", "chat_template.json", "chat_template.jinja",
    }
    files = {}
    if p.is_dir():
        for fp in sorted(p.iterdir()):
            if fp.is_file() and fp.name in names:
                files[fp.name] = {"sha256": sha256_file(str(fp)),
                                  "size_bytes": fp.stat().st_size}
    rec = {
        "path": str(p),
        "exists": p.exists(),
        "files": files,
        "weights_sha256": None,
        "weights_fingerprint_note": "未计算整模型权重 sha；配置或单个文件 sha 不代表整模型。",
    }
    if model is not None and getattr(model, "config", None) is not None:
        cfg = model.config.to_dict()
        rec["runtime_config"] = {"model_type": getattr(model.config, "model_type", None),
                                 "architectures": getattr(model.config, "architectures", None),
                                 "canonical_sha256": _canonical_sha(cfg)}
    if tokenizer is not None:
        rec["tokenizer"] = {
            "class": type(tokenizer).__name__,
            "name_or_path": getattr(tokenizer, "name_or_path", None),
            "vocab_size": getattr(tokenizer, "vocab_size", None),
            "len": len(tokenizer),
        }
        init_kwargs = getattr(tokenizer, "init_kwargs", None)
        if init_kwargs is not None:
            rec["tokenizer"]["init_kwargs_canonical_sha256"] = _canonical_sha(init_kwargs)
    return rec


def build_provenance(args, *, source_files: Iterable[str | os.PathLike],
                     question_path: str | os.PathLike, model_path: str | os.PathLike,
                     tokenizer=None, model=None, seed: int,
                     stride: int | None, budget: int | None,
                     common_len: int | None, te_q: float | None,
                     k: int | None, gen: int | None,
                     excluded_tokens: dict | None = None,
                     input_artifacts: dict[str, str] | None = None,
                     te_partition: str | None = None) -> dict:
    q = file_record(question_path)
    try:
        with open(resolve_path(question_path), encoding="utf-8") as f:
            data = json.load(f)
        q["n_items"] = len(data) if isinstance(data, list) else None
    except (OSError, json.JSONDecodeError):
        q["n_items"] = None
    sources = source_records(source_files)
    return {
        "schema_version": "provenance.v1",
        "cli": {"argv": list(sys.argv), "args": vars(args).copy()},
        "code": {"git": git_record(source_paths=sources.keys()), "source_files": sources},
        "question_source": q,
        "model": model_record(model_path, tokenizer=tokenizer, model=model),
        "packages": package_records(),
        "seed": int(seed),
        "experiment": {"seed": int(seed), "stride": stride, "budget": budget,
                       "common_len": common_len, "te_q": te_q,
                       "te_partition": te_partition, "k": k, "gen": gen},
        "excluded_tokens": excluded_tokens or {"strings": [], "ids": []},
        "input_artifacts": {name: file_record(path)
                            for name, path in (input_artifacts or {}).items()},
    }