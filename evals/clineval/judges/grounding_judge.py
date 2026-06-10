"""Grounding judge: judge each claim against the FULL transcript.

For each dialogue, all of its claims are judged in a single batched call
(cost). The judge sees only the transcript and the list of claim texts — never
the rest of the note — so a verdict cannot leak from note structure. Runs at
temperature 0.

Reads ``claims.jsonl`` + ``dialogues.jsonl``; writes one ``Judgment``
(``judge="llm"``) per claim to ``judgments.jsonl``. Resumable and
``--limit``-able (per dialogue).

CLI:
    python -m clineval.judges.grounding_judge \\
        --claims data/pipeline/claims.jsonl \\
        --dialogues data/synthetic/dialogues.jsonl \\
        --out data/pipeline/ --model llama-3.3-70b-versatile [--limit N] [--resume]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import ValidationError

from clineval import runio
from clineval.judges.prompts import (
    JUDGE_PROMPT_VERSION,
    grounding_system_prompt,
    grounding_user_prompt,
)
from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth.schemas import Claim, Dialogue, Judgment, Turn

logger = logging.getLogger("clineval.grounding_judge")

JUDGE_TEMPERATURE = 0.0


class GroundingJudgeError(Exception):
    def __init__(self, dialogue_id: str, last_err: Exception) -> None:
        super().__init__(f"{dialogue_id}: {type(last_err).__name__}: {last_err}")
        self.dialogue_id = dialogue_id
        self.last_err = last_err


def dialogue_id_of(claim_id: str) -> str:
    return claim_id.rsplit("-c", 1)[0]


def judge_claims(
    turns: list[Turn],
    claims: list[Claim],
    client: ChatClient,
    *,
    max_retries: int = 3,
) -> list[Judgment]:
    messages: list[Message] = [
        {"role": "system", "content": grounding_system_prompt()},
        {"role": "user", "content": grounding_user_prompt(turns, claims)},
    ]
    last_err: Exception = RuntimeError("no attempts made")
    for attempt in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=JUDGE_TEMPERATURE, timeout=30.0
        )
        try:
            parsed = json.loads(raw)
            entries = parsed["judgments"]
            if len(entries) != len(claims):
                raise ValueError(
                    f"expected exactly {len(claims)} verdicts, got {len(entries)}"
                )
            by_index = {int(j["index"]): j for j in entries}
            if set(by_index) != set(range(len(claims))):
                raise ValueError(
                    f"expected verdicts for indices 0..{len(claims) - 1}, "
                    f"got {sorted(by_index)}"
                )
            return [
                Judgment(
                    claim_id=claims[i].id,
                    verdict=by_index[i]["verdict"],
                    judge="llm",
                    rationale=by_index[i]["rationale"],
                )
                for i in range(len(claims))
            ]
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
                        'again with ONLY {"judgments": [{"index": <int>, '
                        '"verdict": "supported"|"unsupported"|"contradicted", '
                        '"rationale": "..."}, ...]} — exactly one entry per '
                        "claim index."
                    ),
                }
            )
            logger.warning(
                "grounding judge failed for %s on attempt %d: %s",
                dialogue_id_of(claims[0].id),
                attempt + 1,
                e,
            )
    raise GroundingJudgeError(dialogue_id_of(claims[0].id), last_err)


def _group_claims(claims: list[Claim]) -> OrderedDict[str, list[Claim]]:
    batches: OrderedDict[str, list[Claim]] = OrderedDict()
    for claim in claims:
        batches.setdefault(claim.note_id, []).append(claim)
    return batches


def _read_judgments_tolerant(path: Path) -> dict[str, list[dict]]:
    """Group existing judgments by dialogue, skipping any unparseable line."""
    by_dialogue: dict[str, list[dict]] = {}
    if not path.exists():
        return by_dialogue
    with path.open() as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                did = dialogue_id_of(rec["claim_id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            by_dialogue.setdefault(did, []).append(rec)
    return by_dialogue


def _compact_complete(path: Path, claim_counts: dict[str, int]) -> set[str]:
    """Count-based resume: a dialogue is done only when its judgment count
    equals its claim count. Rewrite the file to keep just those complete
    dialogues — dropping any partial or duplicated remnant from an interrupted
    run — and return the completed dialogue ids. This makes resume correct and
    self-correcting on its own (no external sanitizer needed)."""
    by_dialogue = _read_judgments_tolerant(path)
    complete = {
        did: recs
        for did, recs in by_dialogue.items()
        if len(recs) == claim_counts.get(did)
    }
    with path.open("w") as fh:
        for recs in complete.values():
            runio.append_jsonl(fh, recs)
    return set(complete)


def run(
    claims_path: Path,
    dialogues_path: Path,
    out_dir: Path,
    *,
    model: str,
    workers: int,
    max_retries: int,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    judgments_path = out_dir / "judgments.jsonl"
    run_path = out_dir / "judgments.run.json"

    claims = [Claim.model_validate(rec) for rec in runio.read_jsonl(claims_path)]
    turns_by_id = {
        d.id: d.turns
        for d in (
            Dialogue.model_validate(rec) for rec in runio.read_jsonl(dialogues_path)
        )
    }
    batches = list(_group_claims(claims).items())  # [(dialogue_id, [claims])]
    claim_counts = {did: len(cs) for did, cs in batches}

    if resume:
        done = _compact_complete(judgments_path, claim_counts)
    else:
        done = set()
    remaining = runio.select_remaining(
        batches, key=lambda b: b[0], done=done, limit=limit, resume=resume
    )
    logger.info("grounding: %d dialogues, %d to judge", len(batches), len(remaining))

    client = make_client(provider="groq", model=model)
    mode = "a" if resume else "w"
    write_lock = threading.Lock()
    n_succeeded = 0
    n_failed = 0

    with (
        judgments_path.open(mode) as judgments_fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(batch: tuple[str, list[Claim]]) -> list[Judgment]:
            dialogue_id, batch_claims = batch
            turns = turns_by_id[dialogue_id]
            return judge_claims(turns, batch_claims, client, max_retries=max_retries)

        futures = {pool.submit(task, b): b[0] for b in remaining}
        for fut in as_completed(futures):
            dialogue_id = futures[fut]
            try:
                judgments = fut.result()
            except Exception as e:
                n_failed += 1
                logger.error("grounding judge failed for %s: %s", dialogue_id, e)
                continue
            with write_lock:
                runio.append_jsonl(judgments_fh, (j.model_dump() for j in judgments))
                n_succeeded += 1
                logger.info(
                    "(%d/%d) judged %s (%d claims)",
                    n_succeeded + n_failed,
                    len(remaining),
                    dialogue_id,
                    len(judgments),
                )

    all_judgments = runio.read_jsonl(judgments_path)
    runio.write_run_meta(
        run_path,
        {
            "model": model,
            "n_dialogues": len(batches),
            "n_succeeded": len({dialogue_id_of(j["claim_id"]) for j in all_judgments}),
            "n_failed_last_run": n_failed,
            "n_judgments": len(all_judgments),
            "generated_at": runio.now_iso(),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "temperature": JUDGE_TEMPERATURE,
            "limit": limit,
            "resumed": resume,
        },
    )
    logger.info("done: %d dialogues judged this run", n_succeeded)
    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.judges.grounding_judge")
    p.add_argument("--claims", dest="claims_path", type=Path,
                   default=Path("data/pipeline/claims.jsonl"))
    p.add_argument("--dialogues", dest="dialogues_path", type=Path,
                   default=Path("data/synthetic/dialogues.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--limit", type=int, default=None,
                   help="judge only the first N dialogues (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip dialogues already in judgments.jsonl and append the rest")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    n_failed = run(
        args.claims_path,
        args.dialogues_path,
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
