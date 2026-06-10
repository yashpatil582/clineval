"""Decompose each generated note into atomic, SOAP-tagged claims.

Reads ``data/pipeline/notes.jsonl`` and writes one ``Claim`` per line to
``data/pipeline/claims.jsonl``. Resumable and ``--limit``-able.

CLI:
    python -m clineval.judges.claim_extractor \\
        --in data/pipeline/notes.jsonl --out data/pipeline/ \\
        --model llama-3.3-70b-versatile --workers 4 [--limit N] [--resume]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import ValidationError

from clineval import runio
from clineval.judges.prompts import (
    JUDGE_PROMPT_VERSION,
    claim_extraction_system_prompt,
    claim_extraction_user_prompt,
)
from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth.schemas import Claim, GeneratedNote

logger = logging.getLogger("clineval.claim_extractor")

CLAIM_TEMPERATURE = 0.0


class ClaimExtractError(Exception):
    def __init__(self, note_id: str, last_err: Exception) -> None:
        super().__init__(f"{note_id}: {type(last_err).__name__}: {last_err}")
        self.note_id = note_id
        self.last_err = last_err


def note_id_for(note: GeneratedNote) -> str:
    """Phase 2 is single-model, so the note key is just its dialogue id."""
    return note.dialogue_id


def extract_claims(
    note: GeneratedNote,
    client: ChatClient,
    *,
    max_retries: int = 3,
) -> list[Claim]:
    note_id = note_id_for(note)
    messages: list[Message] = [
        {"role": "system", "content": claim_extraction_system_prompt()},
        {"role": "user", "content": claim_extraction_user_prompt(note)},
    ]
    last_err: Exception = RuntimeError("no attempts made")
    for attempt in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=CLAIM_TEMPERATURE, timeout=30.0
        )
        try:
            parsed = json.loads(raw)
            claims = [
                Claim(
                    id=f"{note_id}-c{idx:02d}",
                    note_id=note_id,
                    section=item["section"],
                    text=item["text"],
                )
                for idx, item in enumerate(parsed["claims"])
            ]
            if not claims:
                raise ValueError("no claims extracted")
            return claims
        except (
            json.JSONDecodeError,
            ValidationError,
            KeyError,
            TypeError,
            ValueError,
        ) as e:
            last_err = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply failed validation: {e!s}. Reply "
                        'again with ONLY {"claims": [{"section": "S"|"O"|"A"|"P"'
                        ', "text": "..."}, ...]} and at least one claim.'
                    ),
                }
            )
            logger.warning(
                "claim extraction failed for %s on attempt %d: %s",
                note_id,
                attempt + 1,
                e,
            )
    raise ClaimExtractError(note_id, last_err)


def run(
    in_path: Path,
    out_dir: Path,
    *,
    model: str,
    workers: int,
    max_retries: int,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    claims_path = out_dir / "claims.jsonl"
    run_path = out_dir / "claims.run.json"

    notes = [GeneratedNote.model_validate(rec) for rec in runio.read_jsonl(in_path)]
    done = runio.done_keys(claims_path, lambda r: r["note_id"]) if resume else set()
    remaining = runio.select_remaining(
        notes, key=note_id_for, done=done, limit=limit, resume=resume
    )
    logger.info("claims: %d notes, %d to extract", len(notes), len(remaining))

    client = make_client(provider="groq", model=model)
    mode = "a" if resume else "w"
    write_lock = threading.Lock()
    n_succeeded = 0
    n_failed = 0
    n_claims = 0

    with (
        claims_path.open(mode) as claims_fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(note: GeneratedNote) -> list[Claim]:
            return extract_claims(note, client, max_retries=max_retries)

        futures = {pool.submit(task, n): note_id_for(n) for n in remaining}
        for fut in as_completed(futures):
            note_id = futures[fut]
            try:
                claims = fut.result()
            except Exception as e:
                n_failed += 1
                logger.error("claim extraction failed for %s: %s", note_id, e)
                continue
            with write_lock:
                runio.append_jsonl(claims_fh, (c.model_dump() for c in claims))
                n_succeeded += 1
                n_claims += len(claims)
                logger.info(
                    "(%d/%d) %s -> %d claims",
                    n_succeeded + n_failed,
                    len(remaining),
                    note_id,
                    len(claims),
                )

    total_notes = len({r["note_id"] for r in runio.read_jsonl(claims_path)})
    runio.write_run_meta(
        run_path,
        {
            "model": model,
            "n_in": len(notes),
            "n_succeeded": total_notes,
            "n_failed_last_run": n_failed,
            "n_claims": len(runio.read_jsonl(claims_path)),
            "generated_at": runio.now_iso(),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "temperature": CLAIM_TEMPERATURE,
            "limit": limit,
            "resumed": resume,
        },
    )
    logger.info(
        "done: %d notes extracted this run (%d claims)", n_succeeded, n_claims
    )
    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.judges.claim_extractor")
    p.add_argument("--in", dest="in_path", type=Path,
                   default=Path("data/pipeline/notes.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--limit", type=int, default=None,
                   help="process only the first N notes (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip notes already in claims.jsonl and append the rest")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    n_failed = run(
        args.in_path,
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
