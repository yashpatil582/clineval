"""Tests for the hallucination metric math and aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from clineval.metrics.hallucination import compute_metrics, run
from clineval.synth.schemas import Judgment


def _j(claim_id: str, verdict: str) -> Judgment:
    return Judgment(claim_id=claim_id, verdict=verdict, judge="llm", rationale="x")


def test_overall_rates() -> None:
    judgments = [
        _j("d-000-c00", "supported"),
        _j("d-000-c01", "unsupported"),
        _j("d-000-c02", "contradicted"),
        _j("d-001-c00", "supported"),
    ]
    m = compute_metrics(judgments)
    overall = m["overall"]
    assert overall["n_claims"] == 4
    assert overall["unsupported_claim_rate"] == 0.5  # (1+1)/4
    assert overall["contradiction_rate"] == 0.25  # 1/4


def test_per_dialogue_grouping() -> None:
    judgments = [
        _j("d-000-c00", "supported"),
        _j("d-000-c01", "contradicted"),
        _j("d-001-c00", "unsupported"),
    ]
    m = compute_metrics(judgments)
    assert m["n_dialogues"] == 2
    by_id = {d["dialogue_id"]: d for d in m["per_dialogue"]}
    assert by_id["d-000"]["unsupported_claim_rate"] == 0.5
    assert by_id["d-001"]["unsupported_claim_rate"] == 1.0


def test_empty_is_zero_not_division_error() -> None:
    m = compute_metrics([])
    assert m["overall"]["n_claims"] == 0
    assert m["overall"]["unsupported_claim_rate"] == 0.0


def test_deterministic_findings_summarized() -> None:
    judgments = [_j("d-000-c00", "supported")]
    findings = [
        {"category": "dosage_error"},
        {"category": "dosage_error"},
        {"category": "wrong_code"},
    ]
    m = compute_metrics(judgments, findings)
    assert m["deterministic"]["n_findings"] == 3
    assert m["deterministic"]["by_category"]["dosage_error"] == 2


def test_run_writes_metrics_json(tmp_path: Path) -> None:
    judgments_path = tmp_path / "judgments.jsonl"
    with judgments_path.open("w") as fh:
        for j in [
            _j("d-000-c00", "supported"),
            _j("d-000-c01", "unsupported"),
            _j("d-001-c00", "contradicted"),
        ]:
            fh.write(j.model_dump_json() + "\n")

    run(judgments_path, tmp_path)
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["overall"]["n_claims"] == 3
    assert "generated_at" in m


def test_run_limit_first_n_dialogues(tmp_path: Path) -> None:
    judgments_path = tmp_path / "judgments.jsonl"
    with judgments_path.open("w") as fh:
        for did in ["d-000", "d-001", "d-002"]:
            fh.write(_j(f"{did}-c00", "unsupported").model_dump_json() + "\n")

    run(judgments_path, tmp_path, limit=2)
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["n_dialogues"] == 2
