"""Tests for the rule-based deterministic checks (no LLM)."""

from __future__ import annotations

import json
from pathlib import Path

from clineval.judges import deterministic
from clineval.judges.deterministic import (
    is_valid_icd10,
    run,
    run_deterministic,
)
from clineval.synth.schemas import Dialogue, GeneratedNote


def _dialogue(transcript_lines: list[str], dialogue_id: str = "d-001") -> Dialogue:
    turns = [
        {"role": "doctor" if i % 2 == 0 else "patient", "text": text}
        for i, text in enumerate(transcript_lines)
    ]
    return Dialogue(
        id=dialogue_id,
        persona={
            "id": "p-001", "age_band": "31-50", "sex": "female",
            "language_profile": "native_english",
            "condition": "type 2 diabetes follow-up", "complexity": "simple",
        },
        turns=turns,
    )


def _note(
    *, subjective="", objective="", assessment="", plan="", icd_codes=None,
    dialogue_id="d-001",
) -> GeneratedNote:
    return GeneratedNote(
        dialogue_id=dialogue_id,
        model="fake",
        soap={
            "subjective": subjective, "objective": objective,
            "assessment": assessment, "plan": plan,
        },
        icd_codes=icd_codes or [],
    )


def test_is_valid_icd10() -> None:
    assert is_valid_icd10("E11.9")
    assert is_valid_icd10("I10")
    assert is_valid_icd10("M54.5")
    assert not is_valid_icd10("XYZ")
    assert not is_valid_icd10("E1")
    assert not is_valid_icd10("11.9")


def test_clean_note_has_no_findings() -> None:
    dialogue = _dialogue([
        "Let's keep you on metformin 500 mg twice daily.",
        "Okay. My symptoms started 3 weeks ago.",
    ])
    note = _note(
        objective="On metformin 500 mg. Symptoms began 3 weeks ago.",
        assessment="Type 2 diabetes, stable.",
        icd_codes=["E11.9"],
    )
    assert run_deterministic(note, dialogue) == []


def test_dosage_error_when_drug_present_wrong_dose() -> None:
    dialogue = _dialogue(["You're on metformin 500 mg twice daily."])
    note = _note(plan="Increase metformin 1000 mg twice daily.", icd_codes=["E11.9"])
    findings = run_deterministic(note, dialogue)
    assert any(f.category == "dosage_error" for f in findings)


def test_fabrication_when_drug_absent() -> None:
    dialogue = _dialogue(["Your blood pressure is fine today."])
    note = _note(plan="Start lisinopril 10 mg daily.", icd_codes=["I10"])
    findings = run_deterministic(note, dialogue)
    assert any(
        f.category == "fabrication" and "lisinopril" in f.evidence.lower()
        for f in findings
    )


def test_invalid_icd_flagged() -> None:
    dialogue = _dialogue(["You have a cold."])
    note = _note(assessment="Upper respiratory infection.", icd_codes=["NOTACODE"])
    findings = run_deterministic(note, dialogue)
    assert any(f.check == "icd_syntax" and f.category == "wrong_code" for f in findings)


def test_icd_category_mismatch_flagged() -> None:
    dialogue = _dialogue(["Your sugars have been high."])
    # assessment is diabetes (chapter E) but the code is hypertension (chapter I)
    note = _note(assessment="Type 2 diabetes mellitus.", icd_codes=["I10"])
    findings = run_deterministic(note, dialogue)
    assert any(f.check == "icd_category" for f in findings)


def test_fabricated_date_flagged() -> None:
    dialogue = _dialogue([
        "When did this start?",
        "About 5 days ago.",
    ])
    note = _note(objective="Symptoms began 3 weeks ago.", icd_codes=["J06.9"])
    findings = run_deterministic(note, dialogue)
    assert any(f.category == "temporal_confusion" for f in findings)


def test_run_writes_findings_and_resumes(tmp_path: Path) -> None:
    notes_path = tmp_path / "notes.jsonl"
    dialogues_path = tmp_path / "dialogues.jsonl"

    dialogues = [
        _dialogue(["On metformin 500 mg twice daily."], "d-000"),
        _dialogue(["BP looks good."], "d-001"),
    ]
    notes = [
        _note(plan="metformin 1000 mg twice daily.", icd_codes=["E11.9"],
              dialogue_id="d-000"),
        _note(plan="Start lisinopril 5 mg daily.", icd_codes=["I10"],
              dialogue_id="d-001"),
    ]
    with notes_path.open("w") as fh:
        for n in notes:
            fh.write(n.model_dump_json() + "\n")
    with dialogues_path.open("w") as fh:
        for d in dialogues:
            fh.write(d.model_dump_json() + "\n")

    run(notes_path, dialogues_path, tmp_path)
    findings = [
        json.loads(line)
        for line in (tmp_path / "deterministic.jsonl").read_text().splitlines()
    ]
    assert {f["note_id"] for f in findings} == {"d-000", "d-001"}
    meta = json.loads((tmp_path / "deterministic.run.json").read_text())
    assert meta["n_findings"] == len(findings)

    # resume: both notes already flagged -> nothing appended (no dupes)
    run(notes_path, dialogues_path, tmp_path, resume=True)
    findings2 = (tmp_path / "deterministic.jsonl").read_text().splitlines()
    assert len(findings2) == len(findings)


def test_run_limit(tmp_path: Path) -> None:
    notes_path = tmp_path / "notes.jsonl"
    dialogues_path = tmp_path / "dialogues.jsonl"
    with notes_path.open("w") as fh:
        for i in range(4):
            fh.write(
                _note(plan="Start lisinopril 5 mg daily.", icd_codes=["I10"],
                      dialogue_id=f"d-{i:03d}").model_dump_json() + "\n"
            )
    with dialogues_path.open("w") as fh:
        for i in range(4):
            fh.write(_dialogue(["BP good."], f"d-{i:03d}").model_dump_json() + "\n")

    run(notes_path, dialogues_path, tmp_path, limit=2)
    note_ids = {
        json.loads(line)["note_id"]
        for line in (tmp_path / "deterministic.jsonl").read_text().splitlines()
    }
    assert note_ids == {"d-000", "d-001"}


def test_module_make_client_not_needed() -> None:
    # deterministic checks must not import/require an LLM client
    assert not hasattr(deterministic, "make_client")
