"""Sample a verdict-stratified set of grounding judgments for a human hand-audit.

The audit validates the LLM grounding judge against a human. A *uniform* sample of
26 of 904 claims would contain only ~1 flagged claim (52 of 904 are flagged), so it
would re-validate the supported side only — the known blind spot of the v1 smoke-pass
audit. We instead draw a balanced sample: half supported, half from the flagged pool.

Output is ``data/audit/hand_audit.csv`` with the LLM verdict + rationale filled in and
empty ``human_verdict`` / ``agree`` columns for the auditor to complete. Deterministic
(fixed seed) so the sampled rows are reproducible.

CLI:
    python evals/scripts/make_audit_sample.py [--n 26] [--seed 7]
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from clineval import runio
from clineval.judges.grounding_judge import dialogue_id_of
from clineval.report import _FLAGGED, _best_excerpt
from clineval.synth.schemas import Claim, Dialogue, Judgment

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = REPO_ROOT / "data" / "pipeline"
DIALOGUES_PATH = REPO_ROOT / "data" / "synthetic" / "dialogues.jsonl"
OUTPUT_PATH = REPO_ROOT / "data" / "audit" / "hand_audit.csv"

FIELDS = [
    "claim_id",
    "dialogue_id",
    "section",
    "claim_text",
    "transcript_excerpt",
    "llm_verdict",
    "llm_rationale",
    "human_verdict",
    "agree",
]


def sample_rows(
    judgments: list[Judgment],
    claims: list[Claim],
    dialogues: list[Dialogue],
    *,
    n: int,
    seed: int,
) -> list[dict]:
    claim_by_id = {c.id: c for c in claims}
    dialogue_by_id = {d.id: d for d in dialogues}

    supported = [j for j in judgments if j.verdict == "supported"]
    flagged = [j for j in judgments if j.verdict in _FLAGGED]

    rng = random.Random(seed)
    n_flagged = min(n // 2, len(flagged))
    n_supported = min(n - n_flagged, len(supported))
    picked = rng.sample(flagged, n_flagged) + rng.sample(supported, n_supported)
    picked.sort(key=lambda j: j.claim_id)

    rows: list[dict] = []
    for j in picked:
        claim = claim_by_id.get(j.claim_id)
        dialogue = dialogue_by_id.get(dialogue_id_of(j.claim_id))
        if claim is None or dialogue is None:
            continue
        rows.append(
            {
                "claim_id": j.claim_id,
                "dialogue_id": dialogue.id,
                "section": claim.section,
                "claim_text": claim.text,
                "transcript_excerpt": _best_excerpt(claim.text, dialogue),
                "llm_verdict": j.verdict,
                "llm_rationale": j.rationale,
                "human_verdict": "",
                "agree": "",
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="make_audit_sample")
    p.add_argument("--n", type=int, default=26, help="total claims to sample")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=OUTPUT_PATH)
    args = p.parse_args(argv)

    judgments = [
        Judgment.model_validate(r) for r in runio.read_jsonl(PIPELINE_DIR / "judgments.jsonl")
    ]
    claims = [Claim.model_validate(r) for r in runio.read_jsonl(PIPELINE_DIR / "claims.jsonl")]
    dialogues = [Dialogue.model_validate(r) for r in runio.read_jsonl(DIALOGUES_PATH)]

    rows = sample_rows(judgments, claims, dialogues, n=args.n, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    n_flagged = sum(1 for r in rows if r["llm_verdict"] in _FLAGGED)
    print(
        f"wrote {args.out.relative_to(REPO_ROOT)} — {len(rows)} claims "
        f"({n_flagged} flagged + {len(rows) - n_flagged} supported), seed={args.seed}"
    )


if __name__ == "__main__":
    main()
