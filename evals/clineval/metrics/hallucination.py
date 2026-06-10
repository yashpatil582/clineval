"""Hallucination metric: unsupported / contradiction rates over judged claims.

``unsupported_claim_rate = (unsupported + contradicted) / total`` and
``contradiction_rate = contradicted / total``, computed overall and per
dialogue from ``judgments.jsonl``. Deterministic findings are reported as a
separate flag count (their denominator is the note, not the claim set, so they
are not folded into the claim-level rate).

This is a pure recompute from on-disk inputs — re-running simply overwrites
``metrics.json`` (idempotent; ``--resume`` is accepted for pipeline uniformity
but has no append semantics here).

CLI:
    python -m clineval.metrics.hallucination \\
        --judgments data/pipeline/judgments.jsonl \\
        --deterministic data/pipeline/deterministic.jsonl \\
        --out data/pipeline/ [--limit N]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter, OrderedDict
from pathlib import Path

from clineval import runio
from clineval.judges.grounding_judge import dialogue_id_of
from clineval.synth.schemas import Judgment

logger = logging.getLogger("clineval.hallucination")

_UNSUPPORTED = ("unsupported", "contradicted")


def _rates(verdicts: list[str]) -> dict:
    total = len(verdicts)
    counts = Counter(verdicts)
    bad = counts["unsupported"] + counts["contradicted"]
    return {
        "n_claims": total,
        "supported": counts["supported"],
        "unsupported": counts["unsupported"],
        "contradicted": counts["contradicted"],
        "unsupported_claim_rate": bad / total if total else 0.0,
        "contradiction_rate": counts["contradicted"] / total if total else 0.0,
    }


def compute_metrics(
    judgments: list[Judgment], findings: list[dict] | None = None
) -> dict:
    by_dialogue: OrderedDict[str, list[str]] = OrderedDict()
    for j in judgments:
        by_dialogue.setdefault(dialogue_id_of(j.claim_id), []).append(j.verdict)

    per_dialogue = [
        {"dialogue_id": did, **_rates(verdicts)}
        for did, verdicts in by_dialogue.items()
    ]
    result = {
        "n_dialogues": len(by_dialogue),
        "overall": _rates([j.verdict for j in judgments]),
        "per_dialogue": per_dialogue,
    }
    if findings is not None:
        result["deterministic"] = {
            "n_findings": len(findings),
            "by_category": dict(Counter(f["category"] for f in findings)),
        }
    return result


def _limit_judgments(judgments: list[Judgment], limit: int | None) -> list[Judgment]:
    """Keep only judgments from the first ``limit`` dialogues (file order)."""
    if limit is None:
        return judgments
    seen: list[str] = []
    keep: list[Judgment] = []
    for j in judgments:
        did = dialogue_id_of(j.claim_id)
        if did not in seen:
            if len(seen) >= limit:
                continue
            seen.append(did)
        keep.append(j)
    return keep


def run(
    judgments_path: Path,
    out_dir: Path,
    *,
    deterministic_path: Path | None = None,
    limit: int | None = None,
    resume: bool = False,  # noqa: ARG001 - accepted for pipeline-uniform CLI
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    judgments = [Judgment.model_validate(r) for r in runio.read_jsonl(judgments_path)]
    judgments = _limit_judgments(judgments, limit)
    findings = (
        runio.read_jsonl(deterministic_path)
        if deterministic_path and deterministic_path.exists()
        else None
    )
    metrics = compute_metrics(judgments, findings)
    metrics["generated_at"] = runio.now_iso()
    metrics["limit"] = limit

    runio.write_run_meta(out_dir / "metrics.json", metrics)
    overall = metrics["overall"]
    logger.info(
        "hallucination: %d claims, unsupported_claim_rate=%.3f, "
        "contradiction_rate=%.3f",
        overall["n_claims"],
        overall["unsupported_claim_rate"],
        overall["contradiction_rate"],
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.metrics.hallucination")
    p.add_argument("--judgments", dest="judgments_path", type=Path,
                   default=Path("data/pipeline/judgments.jsonl"))
    p.add_argument("--deterministic", dest="deterministic_path", type=Path,
                   default=Path("data/pipeline/deterministic.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--limit", type=int, default=None,
                   help="aggregate only the first N dialogues")
    p.add_argument("--resume", action="store_true",
                   help="no-op; aggregation is an idempotent recompute")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(
        args.judgments_path,
        args.out,
        deterministic_path=args.deterministic_path,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
