"""Assemble the dashboard's ``results.json`` from the pipeline artifacts.

``report.py`` is a pure, offline aggregator — it calls no LLM. It reads the
committed Phase 2 outputs (notes/claims/judgments/deterministic/recall) plus the
Phase 3 ``taxonomy.jsonl``, builds a ``Results`` (contract v2) document, validates
it against the strict Pydantic model, and writes it to
``data/results/results.json`` and ``dashboard/public/results.json``.

**Coverage gate.** Equity slices computed from a partial grounding run are
misleading (per-slice rates over a handful of dialogues are noise), so the report
*refuses* unless every dialogue is fully grounded — judged-claim count equals
claim count for all of them. It prints the coverage and exits non-zero. A
``--allow-partial`` escape hatch is provided for local dashboard development: it
emits to ``data/results/`` only (never ``dashboard/public/``) and drops a
``results.partial.json`` marker, so partial data can never masquerade as a real
result.

CLI:
    python -m clineval.report --models llama-3.3-70b-versatile [--allow-partial]
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter
from pathlib import Path

from clineval import runio
from clineval.judges.grounding_judge import dialogue_id_of
from clineval.metrics import equity
from clineval.metrics.hallucination import compute_metrics
from clineval.synth.schemas import (
    CONTRACT_VERSION,
    Claim,
    Dialogue,
    Headline,
    Judgment,
    Results,
    SliceMetric,
    TaxonomyEntry,
    WorstCase,
)

logger = logging.getLogger("clineval.report")

MAX_WORST_CASES = 15
_FLAGGED = ("unsupported", "contradicted")
_WORD = re.compile(r"[a-z0-9]+")


# --- coverage gate ----------------------------------------------------------

def coverage(
    dialogues: list[Dialogue], claims: list[Claim], judgments: list[Judgment]
) -> tuple[int, int, list[str]]:
    """Return (n_grounded, n_total, missing_ids).

    A dialogue is grounded only when it has claims and every one of them has a
    judgment (count-based, matching the grounding judge's resume contract).
    """
    claim_counts: Counter[str] = Counter(c.note_id for c in claims)
    judged_counts: Counter[str] = Counter(dialogue_id_of(j.claim_id) for j in judgments)
    total_ids = [d.id for d in dialogues]
    missing = [
        did
        for did in total_ids
        if claim_counts.get(did, 0) == 0 or judged_counts.get(did) != claim_counts[did]
    ]
    return len(total_ids) - len(missing), len(total_ids), missing


# --- assembly ---------------------------------------------------------------

def _best_excerpt(claim_text: str, dialogue: Dialogue, *, max_len: int = 240) -> str:
    """Transcript turn with the most word overlap with the claim (deterministic)."""
    claim_words = set(_WORD.findall(claim_text.lower()))
    best_turn = None
    best_score = -1
    for turn in dialogue.turns:
        score = len(claim_words & set(_WORD.findall(turn.text.lower())))
        if score > best_score:
            best_score, best_turn = score, turn
    if best_turn is None:
        return ""
    text = f"{best_turn.role}: {best_turn.text}"
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def _by_category(records: list[dict]) -> list[TaxonomyEntry]:
    counts = Counter(r["category"] for r in records)
    total = sum(counts.values())
    return [
        TaxonomyEntry(category=cat, count=n, share=n / total if total else 0.0)
        for cat, n in counts.most_common()
    ]


def _worst_cases(
    judgments: list[Judgment],
    claims: list[Claim],
    dialogues: list[Dialogue],
    taxonomy_records: list[dict],
    *,
    limit: int = MAX_WORST_CASES,
) -> list[WorstCase]:
    claim_by_id = {c.id: c for c in claims}
    dialogue_by_id = {d.id: d for d in dialogues}
    category_by_id = {r["claim_id"]: r["category"] for r in taxonomy_records}

    flagged = [j for j in judgments if j.verdict in _FLAGGED]
    # contradicted before unsupported; stable within each group
    flagged.sort(key=lambda j: 0 if j.verdict == "contradicted" else 1)

    cases: list[WorstCase] = []
    for j in flagged[:limit]:
        claim = claim_by_id.get(j.claim_id)
        did = dialogue_id_of(j.claim_id)
        dialogue = dialogue_by_id.get(did)
        if claim is None or dialogue is None:
            continue
        cases.append(
            WorstCase(
                dialogue_id=did,
                claim=claim.text,
                verdict=j.verdict,
                category=category_by_id.get(j.claim_id, "unclassified"),
                transcript_excerpt=_best_excerpt(claim.text, dialogue),
                rationale=j.rationale,
            )
        )
    return cases


def build_results(
    *,
    models: list[str],
    dialogues: list[Dialogue],
    claims: list[Claim],
    judgments: list[Judgment],
    findings: list[dict],
    recall_records: list[dict],
    taxonomy_records: list[dict],
    n_boot: int = equity.N_BOOTSTRAP,
    seed: int = equity.BOOTSTRAP_SEED,
) -> Results:
    metrics = compute_metrics(judgments, findings)
    overall = metrics["overall"]
    n_facts = sum(r["n_facts"] for r in recall_records)
    n_recalled = sum(r["recalled"] for r in recall_records)

    headline = Headline(
        n_dialogues=metrics["n_dialogues"],
        n_claims=overall["n_claims"],
        unsupported_claim_rate=overall["unsupported_claim_rate"],
        contradiction_rate=overall["contradiction_rate"],
        planted_fact_recall=n_recalled / n_facts if n_facts else 0.0,
        n_deterministic_findings=len(findings),
    )

    eq = equity.compute_equity(judgments, dialogues, recall_records, n_boot=n_boot, seed=seed)
    by_slice = [
        SliceMetric(
            dimension=s["dimension"],
            value=s["value"],
            n=s["n"],
            n_claims=s["n_claims"],
            unsupported_claim_rate=s["unsupported_claim_rate"],
            ci_low=s["ci_low"],
            ci_high=s["ci_high"],
            planted_fact_recall=s["planted_fact_recall"],
        )
        for s in eq["by_slice"]
    ]

    return Results(
        contract_version=CONTRACT_VERSION,
        generated_at=runio.now_iso(),
        models=models,
        headline=headline,
        by_slice=by_slice,
        taxonomy=_by_category(taxonomy_records),
        deterministic_findings=_by_category(findings),
        worst_cases=_worst_cases(judgments, claims, dialogues, taxonomy_records),
    )


# --- orchestration ----------------------------------------------------------

def run(
    *,
    models: list[str],
    pipeline_dir: Path,
    dialogues_path: Path,
    results_path: Path,
    dashboard_path: Path,
    allow_partial: bool = False,
    n_boot: int = equity.N_BOOTSTRAP,
    seed: int = equity.BOOTSTRAP_SEED,
) -> int:
    dialogues = [Dialogue.model_validate(r) for r in runio.read_jsonl(dialogues_path)]
    claims = [Claim.model_validate(r) for r in runio.read_jsonl(pipeline_dir / "claims.jsonl")]
    judgments = [
        Judgment.model_validate(r)
        for r in runio.read_jsonl(pipeline_dir / "judgments.jsonl")
    ]
    findings = runio.read_jsonl(pipeline_dir / "deterministic.jsonl")
    recall_records = runio.read_jsonl(pipeline_dir / "recall.jsonl")
    taxonomy_records = runio.read_jsonl(pipeline_dir / "taxonomy.jsonl")

    n_grounded, n_total, missing = coverage(dialogues, claims, judgments)
    pct = 100.0 * n_grounded / n_total if n_total else 0.0

    if n_grounded < n_total:
        logger.warning(
            "Grounding coverage: %d/%d dialogues (%.1f%%); %d not fully grounded.",
            n_grounded, n_total, pct, len(missing),
        )
        if not allow_partial:
            print(
                f"Grounding coverage: {n_grounded}/{n_total} dialogues ({pct:.1f}%)\n"
                "REFUSING: equity slices from partial data are misleading.\n"
                "Re-run grounding to full coverage (see data/pipeline/STATUS.md), "
                "or pass --allow-partial for a local dev preview.",
                file=sys.stderr,
            )
            return 2
        logger.warning(
            "--allow-partial: writing a PARTIAL preview to %s only (not the "
            "dashboard). Do not publish this.",
            results_path,
        )

    results = build_results(
        models=models,
        dialogues=dialogues,
        claims=claims,
        judgments=judgments,
        findings=findings,
        recall_records=recall_records,
        taxonomy_records=taxonomy_records,
        n_boot=n_boot,
        seed=seed,
    )
    payload = results.model_dump_json(indent=2) + "\n"

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(payload)
    logger.info("wrote %s", results_path)

    if n_grounded < n_total:
        # partial preview: mark it and never touch the published dashboard copy
        marker = results_path.parent / "results.partial.json"
        runio.write_run_meta(
            marker,
            {
                "partial": True,
                "n_grounded": n_grounded,
                "n_total": n_total,
                "coverage_pct": pct,
                "n_missing": len(missing),
                "generated_at": runio.now_iso(),
            },
        )
        logger.warning("wrote partial marker %s; skipped dashboard copy", marker)
        return 0

    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_path.write_text(payload)
    logger.info("copied results to %s", dashboard_path)
    # a clean run supersedes any stale partial marker
    (results_path.parent / "results.partial.json").unlink(missing_ok=True)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.report")
    p.add_argument("--models", nargs="+", default=["llama-3.3-70b-versatile"])
    p.add_argument("--pipeline-dir", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--dialogues", dest="dialogues_path", type=Path,
                   default=Path("data/synthetic/dialogues.jsonl"))
    p.add_argument("--results", dest="results_path", type=Path,
                   default=Path("data/results/results.json"))
    p.add_argument("--dashboard", dest="dashboard_path", type=Path,
                   default=Path("dashboard/public/results.json"))
    p.add_argument("--allow-partial", action="store_true",
                   help="dev only: emit a partial preview to data/results/ "
                        "(never the dashboard) instead of refusing")
    p.add_argument("--n-boot", dest="n_boot", type=int, default=equity.N_BOOTSTRAP)
    p.add_argument("--seed", type=int, default=equity.BOOTSTRAP_SEED)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(
        models=args.models,
        pipeline_dir=args.pipeline_dir,
        dialogues_path=args.dialogues_path,
        results_path=args.results_path,
        dashboard_path=args.dashboard_path,
        allow_partial=args.allow_partial,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    sys.exit(main())
