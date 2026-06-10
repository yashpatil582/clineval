"""Shared JSONL / resume / metadata plumbing for the Phase 2 pipeline stages.

Every stage reads a JSONL input, optionally caps it to the first ``--limit``
rows, skips rows already present in its own output (``--resume``), processes
the remainder, and writes a ``<stage>.run.json`` sidecar. This module factors
out that common plumbing so each runner only implements its own per-record
work (mirrors the resume pattern established in ``synth/dialogue_gen``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def done_keys(path: Path, key: Callable[[dict], str]) -> set[str]:
    """Keys already present in a stage's output file (for ``--resume``)."""
    return {key(rec) for rec in read_jsonl(path)}


def select_remaining(
    items: list[T],
    *,
    key: Callable[[T], str],
    done: set[str],
    limit: int | None,
    resume: bool,
) -> list[T]:
    """Apply ``--limit`` (first N, stable order) then resume filtering.

    Limiting happens *before* resume filtering so a ``--limit N`` pass always
    targets the same N inputs and stays aligned across stages.
    """
    if limit is not None:
        items = items[:limit]
    if resume:
        items = [it for it in items if key(it) not in done]
    return items


def write_run_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2) + "\n")


def append_jsonl(fh, records: Iterable[dict]) -> None:
    for rec in records:
        fh.write(json.dumps(rec) + "\n")
