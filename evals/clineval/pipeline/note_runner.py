"""Generate a SOAP note + ICD-10 codes per dialogue — the system under test.

Reads ``data/synthetic/dialogues.jsonl`` and writes one ``GeneratedNote`` per
dialogue to ``data/pipeline/notes.jsonl``. Resumable and ``--limit``-able.

CLI:
    python -m clineval.pipeline.note_runner \\
        --in data/synthetic/dialogues.jsonl --out data/pipeline/ \\
        --model llama-3.3-70b-versatile --workers 4 --max-retries 3 \\
        [--limit N] [--resume]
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
from clineval.judges.prompts import JUDGE_PROMPT_VERSION
from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth.schemas import Dialogue, GeneratedNote

logger = logging.getLogger("clineval.note_runner")

NOTE_TEMPERATURE = 0.2  # low, for reproducibility of the regenerable pipeline


class NoteGenError(Exception):
    def __init__(self, dialogue_id: str, last_err: Exception) -> None:
        super().__init__(f"{dialogue_id}: {type(last_err).__name__}: {last_err}")
        self.dialogue_id = dialogue_id
        self.last_err = last_err


def note_system_prompt() -> str:
    return (
        "You are a clinical scribe. Given a doctor-patient transcript, write a "
        "concise SOAP note and assign ICD-10 codes. Base the note only on what "
        "the transcript supports; do not invent findings, medications, doses, "
        "or dates. Use standard SOAP structure."
    )


def note_user_prompt(dialogue: Dialogue) -> str:
    transcript = "\n".join(f"  {t.role}: {t.text}" for t in dialogue.turns)
    return (
        "Transcript:\n"
        f"{transcript}\n\n"
        "Return ONLY this JSON object, no prose:\n"
        '{"soap": {"subjective": "...", "objective": "...", '
        '"assessment": "...", "plan": "..."}, "icd_codes": ["E11.9", ...]}\n'
        "No markdown, no code fences — just the JSON object."
    )


def generate_note(
    dialogue: Dialogue,
    client: ChatClient,
    *,
    model: str,
    max_retries: int = 3,
) -> GeneratedNote:
    messages: list[Message] = [
        {"role": "system", "content": note_system_prompt()},
        {"role": "user", "content": note_user_prompt(dialogue)},
    ]
    last_err: Exception = RuntimeError("no attempts made")
    for attempt in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=NOTE_TEMPERATURE, timeout=30.0
        )
        try:
            parsed = json.loads(raw)
            return GeneratedNote(
                dialogue_id=dialogue.id,
                model=model,
                soap=parsed["soap"],
                icd_codes=parsed["icd_codes"],
            )
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError) as e:
            last_err = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply failed validation: {e!s}. Reply "
                        "again with ONLY a valid JSON object of the shape "
                        '{"soap": {"subjective","objective","assessment",'
                        '"plan"}, "icd_codes": [...]}.'
                    ),
                }
            )
            logger.warning(
                "note validation failed for %s on attempt %d: %s",
                dialogue.id,
                attempt + 1,
                e,
            )
    raise NoteGenError(dialogue.id, last_err)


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
    notes_path = out_dir / "notes.jsonl"
    run_path = out_dir / "notes.run.json"

    dialogues = [Dialogue.model_validate(rec) for rec in runio.read_jsonl(in_path)]
    done = runio.done_keys(notes_path, lambda r: r["dialogue_id"]) if resume else set()
    remaining = runio.select_remaining(
        dialogues, key=lambda d: d.id, done=done, limit=limit, resume=resume
    )
    logger.info("notes: %d input, %d to generate", len(dialogues), len(remaining))

    client = make_client(provider="groq", model=model)
    mode = "a" if resume else "w"
    write_lock = threading.Lock()
    n_succeeded = 0
    n_failed = 0

    with (
        notes_path.open(mode) as notes_fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(dialogue: Dialogue) -> GeneratedNote:
            return generate_note(
                dialogue, client, model=model, max_retries=max_retries
            )

        futures = {pool.submit(task, d): d.id for d in remaining}
        for fut in as_completed(futures):
            dialogue_id = futures[fut]
            try:
                note = fut.result()
            except Exception as e:
                n_failed += 1
                logger.error("note generation failed for %s: %s", dialogue_id, e)
                continue
            with write_lock:
                notes_fh.write(note.model_dump_json() + "\n")
                n_succeeded += 1
                logger.info(
                    "(%d/%d) wrote note for %s",
                    n_succeeded + n_failed,
                    len(remaining),
                    note.dialogue_id,
                )

    total = len(runio.read_jsonl(notes_path))
    runio.write_run_meta(
        run_path,
        {
            "model": model,
            "n_in": len(dialogues),
            "n_succeeded": total,
            "n_failed_last_run": n_failed,
            "generated_at": runio.now_iso(),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "temperature": NOTE_TEMPERATURE,
            "limit": limit,
            "resumed": resume,
        },
    )
    logger.info("done: %d new, %d total notes", n_succeeded, total)
    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.pipeline.note_runner")
    p.add_argument("--in", dest="in_path", type=Path,
                   default=Path("data/synthetic/dialogues.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--limit", type=int, default=None,
                   help="process only the first N dialogues (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip dialogues already in notes.jsonl and append the rest")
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
