"""Equity slicing: every metric per demographic slice, with bootstrap CIs.

For each equity dimension (``language_profile``, ``age_band``, ``sex``,
``complexity``) and each value it takes, we pool the *grounded* dialogues in
that slice and compute:

- ``unsupported_claim_rate`` = (unsupported + contradicted) / judged claims,
- ``planted_fact_recall`` = recalled facts / seeded facts,
- a 95% confidence interval on the unsupported-claim rate.

The CI uses a **cluster bootstrap**: claims are correlated within a dialogue, so
we resample whole *dialogues* with replacement (not individual claims) and pool
their claims before recomputing the rate. Resampling i.i.d. claims would treat
clustered claims as independent and overstate precision. Each slice's bootstrap
is seeded deterministically (base seed XOR a stable hash of ``dimension:value``)
so CIs are reproducible and independent of iteration order.

This is a pure recompute from on-disk inputs (idempotent; ``--resume`` is
accepted for pipeline uniformity but has no append semantics here).

CLI:
    python -m clineval.metrics.equity \\
        --judgments data/pipeline/judgments.jsonl \\
        --dialogues data/synthetic/dialogues.jsonl \\
        --recall data/pipeline/recall.jsonl \\
        --out data/pipeline/ [--n-boot 1000] [--seed 42]
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import zlib
from collections import OrderedDict
from pathlib import Path

from clineval import runio
from clineval.judges.grounding_judge import dialogue_id_of
from clineval.synth.personas import (
    AGE_BANDS,
    COMPLEXITIES,
    LANGUAGE_PROFILES,
    SEXES,
)
from clineval.synth.schemas import Dialogue, Judgment

logger = logging.getLogger("clineval.equity")

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42

# dimension -> canonical value ordering (from the Persona literals)
DIMENSION_VALUES: OrderedDict[str, tuple[str, ...]] = OrderedDict(
    [
        ("language_profile", LANGUAGE_PROFILES),
        ("age_band", AGE_BANDS),
        ("sex", SEXES),
        ("complexity", COMPLEXITIES),
    ]
)

_BAD = ("unsupported", "contradicted")


def _rate(verdicts: list[str]) -> float:
    return sum(v in _BAD for v in verdicts) / len(verdicts) if verdicts else 0.0


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (pct in [0, 100]); empty -> 0.0."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _seed_for(dimension: str, value: str, base_seed: int) -> int:
    """Stable per-slice seed (Python's str hash is salted, so use crc32)."""
    return base_seed ^ zlib.crc32(f"{dimension}:{value}".encode())


def _bootstrap_ci(
    dialogue_verdicts: list[list[str]], *, n_boot: int, seed: int
) -> tuple[float, float]:
    """Cluster bootstrap CI on the unsupported-claim rate.

    ``dialogue_verdicts`` is one list of claim verdicts per dialogue in the
    slice. Each resample draws ``len(dialogue_verdicts)`` dialogues with
    replacement, pools their claim verdicts, and recomputes the rate.
    """
    n = len(dialogue_verdicts)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    rates: list[float] = []
    for _ in range(n_boot):
        pooled: list[str] = []
        for _ in range(n):
            pooled.extend(dialogue_verdicts[rng.randrange(n)])
        rates.append(_rate(pooled))
    rates.sort()
    return _percentile(rates, 2.5), _percentile(rates, 97.5)


def compute_equity(
    judgments: list[Judgment],
    dialogues: list[Dialogue],
    recall_records: list[dict],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    persona_by_id = {d.id: d.persona for d in dialogues}
    recall_by_id = {r["dialogue_id"]: r for r in recall_records}

    # verdicts grouped by dialogue, in first-seen order
    verdicts_by_dialogue: OrderedDict[str, list[str]] = OrderedDict()
    for j in judgments:
        verdicts_by_dialogue.setdefault(dialogue_id_of(j.claim_id), []).append(
            j.verdict
        )

    grounded_ids = [
        did for did in verdicts_by_dialogue if did in persona_by_id
    ]

    def _slice_metric(dimension: str, value: str, member_ids: list[str]) -> dict:
        dialogue_verdicts = [verdicts_by_dialogue[d] for d in member_ids]
        all_verdicts = [v for vs in dialogue_verdicts for v in vs]
        n_facts = sum(recall_by_id.get(d, {}).get("n_facts", 0) for d in member_ids)
        n_recalled = sum(
            recall_by_id.get(d, {}).get("recalled", 0) for d in member_ids
        )
        ci_low, ci_high = _bootstrap_ci(
            dialogue_verdicts, n_boot=n_boot, seed=_seed_for(dimension, value, seed)
        )
        return {
            "dimension": dimension,
            "value": value,
            "n": len(member_ids),
            "n_claims": len(all_verdicts),
            "unsupported_claim_rate": _rate(all_verdicts),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "planted_fact_recall": n_recalled / n_facts if n_facts else 0.0,
        }

    overall_verdicts = [v for vs in verdicts_by_dialogue.values() for v in vs]
    overall_facts = sum(
        recall_by_id.get(d, {}).get("n_facts", 0) for d in grounded_ids
    )
    overall_recalled = sum(
        recall_by_id.get(d, {}).get("recalled", 0) for d in grounded_ids
    )
    overall_rate = _rate(overall_verdicts)

    by_slice: list[dict] = []
    for dimension, values in DIMENSION_VALUES.items():
        members: OrderedDict[str, list[str]] = OrderedDict((v, []) for v in values)
        for did in grounded_ids:
            members[getattr(persona_by_id[did], dimension)].append(did)
        for value in values:
            member_ids = members[value]
            if not member_ids:  # skip slices with no grounded data
                continue
            sm = _slice_metric(dimension, value, member_ids)
            sm["delta_unsupported"] = sm["unsupported_claim_rate"] - overall_rate
            by_slice.append(sm)

    return {
        "overall": {
            "n_dialogues": len(grounded_ids),
            "n_claims": len(overall_verdicts),
            "unsupported_claim_rate": overall_rate,
            "planted_fact_recall": (
                overall_recalled / overall_facts if overall_facts else 0.0
            ),
        },
        "by_slice": by_slice,
        "n_boot": n_boot,
        "seed": seed,
    }


def run(
    judgments_path: Path,
    dialogues_path: Path,
    recall_path: Path,
    out_dir: Path,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    resume: bool = False,  # noqa: ARG001 - accepted for pipeline-uniform CLI
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    judgments = [Judgment.model_validate(r) for r in runio.read_jsonl(judgments_path)]
    dialogues = [Dialogue.model_validate(r) for r in runio.read_jsonl(dialogues_path)]
    recall_records = runio.read_jsonl(recall_path)

    equity = compute_equity(judgments, dialogues, recall_records, n_boot=n_boot, seed=seed)
    equity["generated_at"] = runio.now_iso()
    runio.write_run_meta(out_dir / "equity.json", equity)
    logger.info(
        "equity: %d slices over %d grounded dialogues (n_boot=%d)",
        len(equity["by_slice"]),
        equity["overall"]["n_dialogues"],
        n_boot,
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.metrics.equity")
    p.add_argument("--judgments", dest="judgments_path", type=Path,
                   default=Path("data/pipeline/judgments.jsonl"))
    p.add_argument("--dialogues", dest="dialogues_path", type=Path,
                   default=Path("data/synthetic/dialogues.jsonl"))
    p.add_argument("--recall", dest="recall_path", type=Path,
                   default=Path("data/pipeline/recall.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--n-boot", dest="n_boot", type=int, default=N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--resume", action="store_true",
                   help="no-op; equity is an idempotent recompute")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(
        args.judgments_path,
        args.dialogues_path,
        args.recall_path,
        args.out,
        n_boot=args.n_boot,
        seed=args.seed,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
