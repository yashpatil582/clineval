"""Generate ~80 schema-valid doctor-patient dialogues via Groq.

CLI:
    python -m clineval.synth.dialogue_gen \\
        --n 80 --out data/synthetic/ --seed 42 \\
        --model llama-3.3-70b-versatile --workers 4 --max-retries 3
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from clineval.llm import DEFAULT_MODEL, ChatClient, Message, make_client
from clineval.synth import personas as personas_mod
from clineval.synth.prompts import (
    PROMPT_VERSION,
    sample_seed_facts,
    system_prompt_for,
    user_prompt_for,
)
from clineval.synth.schemas import Dialogue, Persona

logger = logging.getLogger("clineval.dialogue_gen")

TEMPERATURE = 0.7


class DialogueGenError(Exception):
    def __init__(self, persona_id: str, last_err: Exception) -> None:
        super().__init__(f"{persona_id}: {type(last_err).__name__}: {last_err}")
        self.persona_id = persona_id
        self.last_err = last_err


def generate_dialogue(
    persona: Persona,
    client: ChatClient,
    rng: random.Random,
    *,
    max_retries: int = 3,
) -> tuple[Dialogue, list[str]]:
    seed_facts = sample_seed_facts(persona, rng)
    messages: list[Message] = [
        {"role": "system", "content": system_prompt_for(persona)},
        {"role": "user", "content": user_prompt_for(persona, seed_facts)},
    ]

    last_err: Exception = RuntimeError("no attempts made")
    for attempt in range(max_retries):
        raw = client.complete(
            messages, json_mode=True, temperature=TEMPERATURE, timeout=30.0
        )
        try:
            parsed = json.loads(raw)
            dialogue = Dialogue(
                id=f"d-{persona.id.removeprefix('p-')}",
                persona=persona,
                turns=parsed["turns"],
            )
            return dialogue, seed_facts
        except (json.JSONDecodeError, ValidationError, KeyError, TypeError) as e:
            last_err = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply failed validation: {e!s}. "
                        "Reply again with ONLY a valid JSON object of the "
                        'shape {"turns": [{"role": "doctor"|"patient", '
                        '"text": "..."}, ...]}.'
                    ),
                }
            )
            logger.warning(
                "validation failed for %s on attempt %d: %s",
                persona.id,
                attempt + 1,
                e,
            )

    raise DialogueGenError(persona.id, last_err)


def _existing_persona_ids(dialogues_path: Path) -> set[str]:
    if not dialogues_path.exists():
        return set()
    ids: set[str] = set()
    with dialogues_path.open() as fh:
        for line in fh:
            ids.add(json.loads(line)["persona"]["id"])
    return ids


def run(
    n: int,
    out_dir: Path,
    *,
    seed: int,
    model: str,
    workers: int,
    max_retries: int,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    sampled = personas_mod.sample(n, seed=seed)

    dialogues_path = out_dir / "dialogues.jsonl"
    facts_path = out_dir / "seed_facts.jsonl"
    run_path = out_dir / "run.json"

    if resume:
        already_done = _existing_persona_ids(dialogues_path)
        remaining = [
            (idx, p) for idx, p in enumerate(sampled) if p.id not in already_done
        ]
        logger.info(
            "resume: %d/%d already done, %d remaining",
            len(already_done),
            n,
            len(remaining),
        )
    else:
        remaining = list(enumerate(sampled))

    client = make_client(provider="groq", model=model)
    mode = "a" if resume else "w"
    write_lock = threading.Lock()
    n_succeeded = 0
    n_failed = 0

    with (
        dialogues_path.open(mode) as dialogues_fh,
        facts_path.open(mode) as facts_fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):

        def task(idx_persona: tuple[int, Persona]) -> tuple[Dialogue, list[str]]:
            idx, persona = idx_persona
            rng = random.Random(seed + idx)
            return generate_dialogue(persona, client, rng, max_retries=max_retries)

        futures = {pool.submit(task, ip): ip[1].id for ip in remaining}
        for fut in as_completed(futures):
            persona_id = futures[fut]
            try:
                dialogue, facts = fut.result()
            except Exception as e:
                n_failed += 1
                logger.error("dialogue generation failed for %s: %s", persona_id, e)
                continue
            with write_lock:
                dialogues_fh.write(dialogue.model_dump_json() + "\n")
                facts_fh.write(
                    json.dumps({"dialogue_id": dialogue.id, "facts": facts}) + "\n"
                )
                n_succeeded += 1
                logger.info(
                    "(%d/%d) wrote %s",
                    n_succeeded + n_failed,
                    len(remaining),
                    dialogue.id,
                )

    total_succeeded = (
        sum(1 for _ in dialogues_path.open()) if dialogues_path.exists() else 0
    )
    run_meta = {
        "seed": seed,
        "model": model,
        "n": n,
        "n_succeeded": total_succeeded,
        "n_failed_last_run": n_failed,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "prompt_version": PROMPT_VERSION,
        "temperature": TEMPERATURE,
        "resumed": resume,
    }
    run_path.write_text(json.dumps(run_meta, indent=2) + "\n")

    logger.info(
        "done: %d new this run, %d total succeeded (target %d)",
        n_succeeded,
        total_succeeded,
        n,
    )
    return n_failed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.synth.dialogue_gen")
    p.add_argument("--n", type=int, default=80, help="number of dialogues")
    p.add_argument(
        "--out", type=Path, default=Path("data/synthetic/"), help="output directory"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip personas whose dialogue already exists in --out and append the rest",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    n_failed = run(
        args.n,
        args.out,
        seed=args.seed,
        model=args.model,
        workers=args.workers,
        max_retries=args.max_retries,
        resume=args.resume,
    )
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
