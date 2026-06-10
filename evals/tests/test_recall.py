"""Tests for planted-fact recall: deterministic hit/miss, LLM fallback, resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clineval.metrics.recall import aggregate, check_recall, run
from clineval.synth.schemas import GeneratedNote


def _note(dialogue_id: str, *, plan: str = "", objective: str = "") -> GeneratedNote:
    return GeneratedNote(
        dialogue_id=dialogue_id,
        model="fake",
        soap={"subjective": "", "objective": objective, "assessment": "", "plan": plan},
        icd_codes=[],
    )


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.model = "fake"

    def complete(self, messages, **_kw) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        return self._replies.pop(0)


def test_deterministic_hit() -> None:
    note_text = "Patient on metformin 500 mg twice daily. BP 124/75."
    out = check_recall(
        ["metformin 500mg twice daily", "BP 124/75"], note_text, None,
        llm_fallback=False,
    )
    assert out["recalled"] == 2
    assert all(f["method"] == "deterministic" for f in out["facts"])


def test_deterministic_miss_no_fallback() -> None:
    out = check_recall(["metformin 500mg twice daily"], "No meds noted.", None,
                       llm_fallback=False)
    assert out["recalled"] == 0
    assert out["facts"][0]["method"] == "missed"


def test_llm_fallback_recovers_paraphrase() -> None:
    # deterministic miss (number absent), LLM says recalled
    client = _ScriptedClient([json.dumps({"recalled": True})])
    out = check_recall(["symptom onset 5 months ago"], "Symptoms for many months.",
                       client, llm_fallback=True)
    assert out["recalled"] == 1
    assert out["facts"][0]["method"] == "llm"
    assert client.calls == 1


def test_llm_fallback_unparseable_is_not_recalled() -> None:
    client = _ScriptedClient(["garbage", "still garbage"])
    out = check_recall(["A1c 12.3"], "No labs.", client, llm_fallback=True,
                       max_retries=2)
    assert out["recalled"] == 0


def test_aggregate_math() -> None:
    records = [
        {"dialogue_id": "d-000", "n_facts": 2, "recalled": 1,
         "facts": [{"recalled": True, "method": "deterministic"},
                   {"recalled": False, "method": "missed"}]},
        {"dialogue_id": "d-001", "n_facts": 2, "recalled": 2,
         "facts": [{"recalled": True, "method": "deterministic"},
                   {"recalled": True, "method": "llm"}]},
    ]
    agg = aggregate(records)
    assert agg["n_facts"] == 4
    assert agg["n_recalled"] == 3
    assert agg["planted_fact_recall"] == 0.75
    assert agg["by_method"] == {"deterministic": 2, "llm": 1}


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    seed_path = tmp_path / "seed_facts.jsonl"
    notes_path = tmp_path / "notes.jsonl"
    with seed_path.open("w") as fh:
        fh.write(json.dumps(
            {"dialogue_id": "d-000", "facts": ["metformin 500mg twice daily"]}) + "\n")
        fh.write(json.dumps(
            {"dialogue_id": "d-001", "facts": ["BP 124/75"]}) + "\n")
    with notes_path.open("w") as fh:
        fh.write(_note("d-000", plan="Continue metformin 500 mg twice daily."
                       ).model_dump_json() + "\n")
        fh.write(_note("d-001", objective="BP 124/75 today."
                       ).model_dump_json() + "\n")
    return seed_path, notes_path


def test_run_offline_no_fallback(tmp_path: Path) -> None:
    seed_path, notes_path = _write_inputs(tmp_path)
    run(seed_path, notes_path, tmp_path, model="fake", workers=2, llm_fallback=False)
    summary = json.loads((tmp_path / "recall.json").read_text())
    assert summary["planted_fact_recall"] == 1.0
    assert summary["llm_fallback"] is False
    assert len((tmp_path / "recall.jsonl").read_text().splitlines()) == 2


def test_run_limit_and_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seed_path, notes_path = _write_inputs(tmp_path)
    run(seed_path, notes_path, tmp_path, model="fake", workers=2, llm_fallback=False,
        limit=1)
    ids = {
        json.loads(line)["dialogue_id"]
        for line in (tmp_path / "recall.jsonl").read_text().splitlines()
    }
    assert ids == {"d-000"}

    run(seed_path, notes_path, tmp_path, model="fake", workers=2, llm_fallback=False,
        resume=True)
    ids = {
        json.loads(line)["dialogue_id"]
        for line in (tmp_path / "recall.jsonl").read_text().splitlines()
    }
    assert ids == {"d-000", "d-001"}
