"""Planted-fact recall: did the note capture the facts we injected?

For each dialogue we know the exact clinical facts that were seeded into the
transcript (``data/synthetic/seed_facts.jsonl``). Recall measures the fraction
of those facts the generated note actually states. Matching is HYBRID:

1. deterministic ``textmatch.fact_recalled`` first (free, reproducible);
2. only on a deterministic miss, an optional LLM entailment fallback
   (``--no-llm-fallback`` disables it for offline / cheap passes).

Per-dialogue results are written to ``recall.jsonl`` (the resume artifact) and
aggregated into ``recall.json``.

CLI:
    python -m clineval.metrics.recall \\
        --seed-facts data/synthetic/seed_facts.jsonl \\
        --notes data/pipeline/notes.jsonl \\
        --out data/pipeline/ --model llama-3.3-70b-versatile \\
        [--no-llm-fallback] [--limit N] [--resume]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from clineval import runio
from clineval.judges.prompts import (
    JUDGE_PROMPT_VERSION,
    recall_entailment_system_prompt,
    recall_entailment_user_prompt,
)
from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth.schemas import GeneratedNote
from clineval.textmatch import fact_recalled

logger = logging.getLogger("clineval.recall")

RECALL_TEMPERATURE = 0.0


def _note_text(note: GeneratedNote) -> str:
    s = note.soap
    return "\n".join([s.subjective, s.objective, s.assessment, s.plan])


def _llm_recalled(
    fact: str, note_text: str, client: ChatClient, *, max_retries: int = 2
) -> bool:
    messages: list[Message] = [
        {"role": "system", "content": recall_entailment_system_prompt()},
        {"role": "user", "content": recall_entailment_user_prompt(fact, note_text)},
    ]
    for _ in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=RECALL_TEMPERATURE, timeout=30.0
        )
        try:
            return bool(json.loads(raw)["recalled"])
        except (json.JSONDecodeError, KeyError, TypeError):
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {"role": "user", "content": 'Reply ONLY {"recalled": true|false}.'}
            )
    return False  # conservative: an unparseable verdict counts as not recalled


def check_recall(
    facts: list[str],
    note_text: str,
    client: ChatClient | None,
    *,
    llm_fallback: bool,
    max_retries: int = 2,
) -> dict:
    """Per-dialogue recall record over its seed facts."""
    results = []
    recalled = 0
    for fact in facts:
        if fact_recalled(fact, note_text):
            ok, method = True, "deterministic"
        elif llm_fallback and client is not None:
            ok = _llm_recalled(fact, note_text, client, max_retries=max_retries)
            method = "llm"
        else:
            ok, method = False, "missed"
        recalled += int(ok)
        results.append({"fact": fact, "recalled": ok, "method": method})
    return {"n_facts": len(facts), "recalled": recalled, "facts": results}


def aggregate(records: list[dict]) -> dict:
    n_facts = sum(r["n_facts"] for r in records)
    n_recalled = sum(r["recalled"] for r in records)
    by_method = Counter(
        f["method"] for r in records for f in r["facts"] if f["recalled"]
    )
    per_dialogue = [
        {
            "dialogue_id": r["dialogue_id"],
            "n_facts": r["n_facts"],
            "recalled": r["recalled"],
            "recall": r["recalled"] / r["n_facts"] if r["n_facts"] else 0.0,
        }
        for r in records
    ]
    return {
        "planted_fact_recall": n_recalled / n_facts if n_facts else 0.0,
        "n_facts": n_facts,
        "n_recalled": n_recalled,
        "by_method": dict(by_method),
        "per_dialogue": per_dialogue,
    }


def run(
    seed_facts_path: Path,
    notes_path: Path,
    out_dir: Path,
    *,
    model: str,
    workers: int,
    llm_fallback: bool = True,
    max_retries: int = 2,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    recall_jsonl = out_dir / "recall.jsonl"
    recall_json = out_dir / "recall.json"

    note_text_by_id = {
        n.dialogue_id: _note_text(n)
        for n in (
            GeneratedNote.model_validate(rec) for rec in runio.read_jsonl(notes_path)
        )
    }
    seed_records = runio.read_jsonl(seed_facts_path)
    if limit is not None:
        seed_records = seed_records[:limit]
    candidates = [r for r in seed_records if r["dialogue_id"] in note_text_by_id]
    if resume:
        done = runio.done_keys(recall_jsonl, lambda r: r["dialogue_id"])
        candidates = [r for r in candidates if r["dialogue_id"] not in done]
    logger.info(
        "recall: %d dialogues with facts+notes, %d to score (llm_fallback=%s)",
        len([r for r in seed_records if r["dialogue_id"] in note_text_by_id]),
        len(candidates),
        llm_fallback,
    )

    client = make_client(provider="groq", model=model) if llm_fallback else None
    mode = "a" if resume else "w"
    write_lock = threading.Lock()

    with (
        recall_jsonl.open(mode) as fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(rec: dict) -> dict:
            did = rec["dialogue_id"]
            out = check_recall(
                rec["facts"], note_text_by_id[did], client,
                llm_fallback=llm_fallback, max_retries=max_retries,
            )
            return {"dialogue_id": did, **out}

        futures = {pool.submit(task, r): r["dialogue_id"] for r in candidates}
        for fut in as_completed(futures):
            did = futures[fut]
            try:
                record = fut.result()
            except Exception as e:
                logger.error("recall failed for %s: %s", did, e)
                continue
            with write_lock:
                fh.write(json.dumps(record) + "\n")

    all_records = runio.read_jsonl(recall_jsonl)
    summary = aggregate(all_records)
    summary["generated_at"] = runio.now_iso()
    summary["prompt_version"] = JUDGE_PROMPT_VERSION
    summary["llm_fallback"] = llm_fallback
    summary["limit"] = limit
    runio.write_run_meta(recall_json, summary)
    logger.info(
        "recall: planted_fact_recall=%.3f over %d facts",
        summary["planted_fact_recall"],
        summary["n_facts"],
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.metrics.recall")
    p.add_argument("--seed-facts", dest="seed_facts_path", type=Path,
                   default=Path("data/synthetic/seed_facts.jsonl"))
    p.add_argument("--notes", dest="notes_path", type=Path,
                   default=Path("data/pipeline/notes.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-llm-fallback", dest="llm_fallback", action="store_false",
                   help="deterministic matching only (offline / cheap)")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--limit", type=int, default=None,
                   help="score only the first N dialogues (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip dialogues already in recall.jsonl and append the rest")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(
        args.seed_facts_path,
        args.notes_path,
        args.out,
        model=args.model,
        workers=args.workers,
        llm_fallback=args.llm_fallback,
        max_retries=args.max_retries,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
