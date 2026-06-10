"""Tests for report.py: coverage gate, partial escape hatch, full assembly."""

from __future__ import annotations

import json
from pathlib import Path

from clineval import report
from clineval.synth.schemas import (
    Claim,
    Dialogue,
    Judgment,
    Persona,
    Results,
    Turn,
)

LANGS = ["native_english", "non_native_english", "interpreter_assisted"]


def _dialogue(did: str, i: int) -> Dialogue:
    return Dialogue(
        id=did,
        persona=Persona(
            id=f"p-{did}",
            age_band="31-50",
            sex="male" if i % 2 else "female",
            language_profile=LANGS[i % 3],  # type: ignore[arg-type]
            condition="chest pain triage",
            complexity="moderate",
        ),
        turns=[
            Turn(role="doctor", text="What brings you in today?"),
            Turn(role="patient", text="Chest pain since this morning, and a fever."),
        ],
    )


def _claims(did: str) -> list[Claim]:
    return [
        Claim(id=f"{did}-c00", note_id=did, section="S", text="Patient reports chest pain."),
        Claim(id=f"{did}-c01", note_id=did, section="O", text="Fever of 103F was measured."),
    ]


def _judgments(did: str, verdicts: list[str]) -> list[Judgment]:
    return [
        Judgment(claim_id=f"{did}-c{i:02d}", verdict=v, judge="llm", rationale=f"r{i}")  # type: ignore[arg-type]
        for i, v in enumerate(verdicts)
    ]


def _scenario(tmp_path: Path, *, grounded: int, total: int = 3) -> dict[str, Path]:
    """Write pipeline + synthetic fixtures; only `grounded` dialogues get judged."""
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    synthetic = tmp_path / "synthetic"
    synthetic.mkdir()

    dialogues = [_dialogue(f"d-{i:03d}", i) for i in range(total)]
    claims = [c for i in range(total) for c in _claims(f"d-{i:03d}")]
    # judge the first `grounded` dialogues fully; one claim flagged each
    judgments: list[Judgment] = []
    for i in range(grounded):
        judgments += _judgments(f"d-{i:03d}", ["supported", "contradicted"])
    findings = [
        {"note_id": "d-000", "check": "icd_syntax", "category": "wrong_code",
         "verdict": "unsupported", "evidence": "X", "rationale": "bad code"},
    ]
    recall = [
        {"dialogue_id": f"d-{i:03d}", "n_facts": 2, "recalled": 1}
        for i in range(grounded)
    ]
    taxonomy = [
        {"claim_id": f"d-{i:03d}-c01", "category": "wrong_code"}
        for i in range(grounded)
    ]

    (synthetic / "dialogues.jsonl").write_text(
        "".join(d.model_dump_json() + "\n" for d in dialogues)
    )
    (pipeline / "claims.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in claims)
    )
    (pipeline / "judgments.jsonl").write_text(
        "".join(j.model_dump_json() + "\n" for j in judgments)
    )
    (pipeline / "deterministic.jsonl").write_text(
        "".join(json.dumps(f) + "\n" for f in findings)
    )
    (pipeline / "recall.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recall)
    )
    (pipeline / "taxonomy.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in taxonomy)
    )
    return {
        "pipeline": pipeline,
        "dialogues": synthetic / "dialogues.jsonl",
        "results": tmp_path / "results" / "results.json",
        "dashboard": tmp_path / "dashboard" / "public" / "results.json",
    }


def _run(paths: dict[str, Path], **kw) -> int:
    return report.run(
        models=["llama-3.3-70b-versatile"],
        pipeline_dir=paths["pipeline"],
        dialogues_path=paths["dialogues"],
        results_path=paths["results"],
        dashboard_path=paths["dashboard"],
        n_boot=100,
        **kw,
    )


def test_refuses_on_partial_coverage(tmp_path: Path) -> None:
    paths = _scenario(tmp_path, grounded=1, total=3)
    rc = _run(paths)
    assert rc == 2
    assert not paths["results"].exists()
    assert not paths["dashboard"].exists()


def test_allow_partial_writes_results_only(tmp_path: Path) -> None:
    paths = _scenario(tmp_path, grounded=1, total=3)
    rc = _run(paths, allow_partial=True)
    assert rc == 0
    assert paths["results"].exists()
    assert not paths["dashboard"].exists()  # never published
    # validates against the contract, and a partial marker is dropped
    Results.model_validate_json(paths["results"].read_text())
    assert (paths["results"].parent / "results.partial.json").exists()


def test_full_run_writes_and_validates(tmp_path: Path) -> None:
    paths = _scenario(tmp_path, grounded=3, total=3)
    rc = _run(paths)
    assert rc == 0
    assert paths["results"].exists() and paths["dashboard"].exists()
    assert paths["results"].read_text() == paths["dashboard"].read_text()

    results = Results.model_validate_json(paths["results"].read_text())
    assert results.contract_version == "2"
    assert results.headline.n_dialogues == 3
    assert results.headline.n_claims == 6
    # one contradicted claim per dialogue -> 3/6
    assert abs(results.headline.unsupported_claim_rate - 0.5) < 1e-9
    assert abs(results.headline.contradiction_rate - 0.5) < 1e-9
    assert abs(results.headline.planted_fact_recall - 0.5) < 1e-9
    assert results.headline.n_deterministic_findings == 1

    # worst cases are the contradicted claims, with category from taxonomy
    assert results.worst_cases
    assert all(w.verdict == "contradicted" for w in results.worst_cases)
    assert results.worst_cases[0].category == "wrong_code"
    assert "fever" in results.worst_cases[0].transcript_excerpt.lower()

    # every slice carries a bracketing CI
    assert results.by_slice
    for s in results.by_slice:
        assert s.ci_low <= s.unsupported_claim_rate <= s.ci_high + 1e-9

    # deterministic findings surfaced by category
    assert results.deterministic_findings[0].category == "wrong_code"


def test_full_run_clears_stale_partial_marker(tmp_path: Path) -> None:
    paths = _scenario(tmp_path, grounded=3, total=3)
    paths["results"].parent.mkdir(parents=True, exist_ok=True)
    marker = paths["results"].parent / "results.partial.json"
    marker.write_text("{}")
    _run(paths)
    assert not marker.exists()
