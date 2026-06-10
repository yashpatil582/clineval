"""Failure taxonomy: classify each flagged claim into a FailureCategory.

Only claims the grounding judge marked ``unsupported`` or ``contradicted`` are
classified — the taxonomy explains *how* the grounded note went wrong. Each
dialogue's flagged claims are sent in a single batched LLM call (temperature 0)
that maps claim indices to one of the six ``FailureCategory`` values, with the
same index-validation + bounded-retry contract as the grounding judge.

This is the only Phase 3 stage that needs live tokens; it is integration-marked
in the tests and run as a separate step before ``report.py`` (which only reads
its committed output).

Reads ``judgments.jsonl`` (for verdicts) + ``claims.jsonl`` (for claim text);
writes one ``FailureCase`` per flagged claim to ``taxonomy.jsonl`` plus an
aggregate ``taxonomy.json``. Resumable (per claim) and ``--limit``-able.

CLI:
    python -m clineval.metrics.taxonomy \\
        --judgments data/pipeline/judgments.jsonl \\
        --claims data/pipeline/claims.jsonl \\
        --out data/pipeline/ --model llama-3.3-70b-versatile [--limit N] [--resume]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import get_args

from clineval import runio
from clineval.judges.grounding_judge import dialogue_id_of
from clineval.judges.prompts import (
    TAXONOMY_PROMPT_VERSION,
    taxonomy_system_prompt,
    taxonomy_user_prompt,
)
from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth.schemas import Claim, FailureCase, FailureCategory, Judgment

logger = logging.getLogger("clineval.taxonomy")

TAXONOMY_TEMPERATURE = 0.0
_FLAGGED = ("unsupported", "contradicted")
_VALID_CATEGORIES = frozenset(get_args(FailureCategory))


class TaxonomyError(Exception):
    def __init__(self, dialogue_id: str, last_err: Exception) -> None:
        super().__init__(f"{dialogue_id}: {type(last_err).__name__}: {last_err}")
        self.dialogue_id = dialogue_id
        self.last_err = last_err


def flagged_items(
    judgments: list[Judgment], claims: list[Claim]
) -> list[dict]:
    """Join flagged judgments to claim text, in claims-file order."""
    rationale_by_id = {j.claim_id: j.rationale for j in judgments}
    flagged = {j.claim_id: j.verdict for j in judgments if j.verdict in _FLAGGED}
    return [
        {
            "claim_id": c.id,
            "section": c.section,
            "verdict": flagged[c.id],
            "text": c.text,
            "rationale": rationale_by_id.get(c.id, ""),
        }
        for c in claims
        if c.id in flagged
    ]


def classify_claims(
    items: list[dict], client: ChatClient, *, max_retries: int = 3
) -> list[FailureCase]:
    """Classify one dialogue's flagged claims into failure categories."""
    messages: list[Message] = [
        {"role": "system", "content": taxonomy_system_prompt()},
        {"role": "user", "content": taxonomy_user_prompt(items)},
    ]
    last_err: Exception = RuntimeError("no attempts made")
    for attempt in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=TAXONOMY_TEMPERATURE, timeout=30.0
        )
        try:
            entries = json.loads(raw)["classifications"]
            if len(entries) != len(items):
                raise ValueError(
                    f"expected exactly {len(items)} classifications, got {len(entries)}"
                )
            by_index = {int(e["index"]): e for e in entries}
            if set(by_index) != set(range(len(items))):
                raise ValueError(
                    f"expected indices 0..{len(items) - 1}, got {sorted(by_index)}"
                )
            for e in by_index.values():
                if e["category"] not in _VALID_CATEGORIES:
                    raise ValueError(f"unknown category {e['category']!r}")
            return [
                FailureCase(claim_id=items[i]["claim_id"], category=by_index[i]["category"])
                for i in range(len(items))
            ]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            last_err = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply failed validation: {e!s}. Reply "
                        'again with ONLY {"classifications": [{"index": <int>, '
                        '"category": <one of the six categories>}, ...]} — exactly '
                        "one entry per claim index."
                    ),
                }
            )
            logger.warning(
                "taxonomy failed for %s on attempt %d: %s",
                dialogue_id_of(items[0]["claim_id"]),
                attempt + 1,
                e,
            )
    raise TaxonomyError(dialogue_id_of(items[0]["claim_id"]), last_err)


def aggregate(cases: list[dict]) -> list[dict]:
    """Counts + shares per category, ordered by descending count."""
    counts = Counter(c["category"] for c in cases)
    total = sum(counts.values())
    return [
        {"category": cat, "count": n, "share": n / total if total else 0.0}
        for cat, n in counts.most_common()
    ]


def _group_by_dialogue(items: list[dict]) -> OrderedDict[str, list[dict]]:
    batches: OrderedDict[str, list[dict]] = OrderedDict()
    for it in items:
        batches.setdefault(dialogue_id_of(it["claim_id"]), []).append(it)
    return batches


def run(
    judgments_path: Path,
    claims_path: Path,
    out_dir: Path,
    *,
    model: str,
    workers: int,
    max_retries: int = 3,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    taxonomy_jsonl = out_dir / "taxonomy.jsonl"
    taxonomy_json = out_dir / "taxonomy.json"

    judgments = [Judgment.model_validate(r) for r in runio.read_jsonl(judgments_path)]
    claims = [Claim.model_validate(r) for r in runio.read_jsonl(claims_path)]
    items = flagged_items(judgments, claims)

    batches = list(_group_by_dialogue(items).items())  # [(dialogue_id, [items])]
    if resume:
        done = runio.done_keys(taxonomy_jsonl, lambda r: r["claim_id"])
        batches = [
            (did, [it for it in its if it["claim_id"] not in done])
            for did, its in batches
        ]
        batches = [(did, its) for did, its in batches if its]
    if limit is not None:
        batches = batches[:limit]
    logger.info(
        "taxonomy: %d flagged claims across %d dialogues to classify",
        sum(len(its) for _, its in batches),
        len(batches),
    )

    client = make_client(provider="groq", model=model)
    mode = "a" if resume else "w"
    write_lock = threading.Lock()
    n_failed = 0

    with (
        taxonomy_jsonl.open(mode) as fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(batch: tuple[str, list[dict]]) -> list[FailureCase]:
            _, its = batch
            return classify_claims(its, client, max_retries=max_retries)

        futures = {pool.submit(task, b): b[0] for b in batches}
        for fut in as_completed(futures):
            did = futures[fut]
            try:
                cases = fut.result()
            except Exception as e:
                n_failed += 1
                logger.error("taxonomy failed for %s: %s", did, e)
                continue
            with write_lock:
                runio.append_jsonl(fh, (c.model_dump() for c in cases))

    all_cases = runio.read_jsonl(taxonomy_jsonl)
    summary = {
        "n_classified": len(all_cases),
        "by_category": aggregate(all_cases),
        "n_failed_last_run": n_failed,
        "model": model,
        "prompt_version": TAXONOMY_PROMPT_VERSION,
        "temperature": TAXONOMY_TEMPERATURE,
        "limit": limit,
        "resumed": resume,
        "generated_at": runio.now_iso(),
    }
    runio.write_run_meta(taxonomy_json, summary)
    logger.info("taxonomy: classified %d claims (%d failed)", len(all_cases), n_failed)
    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.metrics.taxonomy")
    p.add_argument("--judgments", dest="judgments_path", type=Path,
                   default=Path("data/pipeline/judgments.jsonl"))
    p.add_argument("--claims", dest="claims_path", type=Path,
                   default=Path("data/pipeline/claims.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--limit", type=int, default=None,
                   help="classify only the first N dialogues (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip claims already in taxonomy.jsonl and append the rest")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    n_failed = run(
        args.judgments_path,
        args.claims_path,
        args.out,
        model=args.model,
        workers=args.workers,
        max_retries=args.max_retries,
        limit=args.limit,
        resume=args.resume,
    )
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
