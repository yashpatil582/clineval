"""Tests for the note runner (SUT): generation, resume, --limit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clineval.pipeline import note_runner
from clineval.pipeline.note_runner import NoteGenError, generate_note, run
from clineval.synth.personas import build_grid
from clineval.synth.schemas import Dialogue, GeneratedNote


def _valid_note() -> str:
    return json.dumps(
        {
            "soap": {
                "subjective": "Patient reports fatigue.",
                "objective": "BP 120/80.",
                "assessment": "Type 2 diabetes, stable.",
                "plan": "Continue metformin.",
            },
            "icd_codes": ["E11.9"],
        }
    )


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.model = "fake-model"

    def complete(self, messages, **_kw) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        return self._replies.pop(0)


def _dialogue(i: int) -> Dialogue:
    persona = build_grid()[i]
    return Dialogue(
        id=f"d-{persona.id.removeprefix('p-')}",
        persona=persona,
        turns=[
            {"role": "doctor", "text": "How are you?"},
            {"role": "patient", "text": "Tired."},
        ],
    )


def _write_dialogues(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for i in range(n):
            fh.write(_dialogue(i).model_dump_json() + "\n")


def test_generate_note_happy_path() -> None:
    client = _ScriptedClient([_valid_note()])
    note = generate_note(_dialogue(0), client, model="fake")
    assert isinstance(note, GeneratedNote)
    assert note.dialogue_id == "d-000"
    assert note.model == "fake"
    assert note.icd_codes == ["E11.9"]


def test_generate_note_retries_then_valid() -> None:
    client = _ScriptedClient(["not json", json.dumps({"soap": {}}), _valid_note()])
    note = generate_note(_dialogue(0), client, model="fake", max_retries=3)
    assert client.calls == 3
    assert isinstance(note, GeneratedNote)


def test_generate_note_exhausts_retries() -> None:
    client = _ScriptedClient(["nope", "still nope"])
    with pytest.raises(NoteGenError):
        generate_note(_dialogue(0), client, model="fake", max_retries=2)


def test_run_writes_notes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        note_runner, "make_client", lambda **_: _ScriptedClient([_valid_note()] * 1000)
    )
    in_path = tmp_path / "dialogues.jsonl"
    _write_dialogues(in_path, 6)

    n_failed = run(in_path, tmp_path, model="fake", workers=2, max_retries=3)
    assert n_failed == 0

    notes = [
        GeneratedNote.model_validate_json(line)
        for line in (tmp_path / "notes.jsonl").read_text().splitlines()
    ]
    assert len(notes) == 6
    meta = json.loads((tmp_path / "notes.run.json").read_text())
    assert meta["n_succeeded"] == 6
    assert meta["prompt_version"]


def test_run_limit_caps_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        note_runner, "make_client", lambda **_: _ScriptedClient([_valid_note()] * 1000)
    )
    in_path = tmp_path / "dialogues.jsonl"
    _write_dialogues(in_path, 6)

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3, limit=3)
    assert len((tmp_path / "notes.jsonl").read_text().splitlines()) == 3


def test_run_resume_skips_done_and_appends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        note_runner, "make_client", lambda **_: _ScriptedClient([_valid_note()] * 1000)
    )
    in_path = tmp_path / "dialogues.jsonl"
    _write_dialogues(in_path, 6)

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3)
    notes_path = tmp_path / "notes.jsonl"
    keep = notes_path.read_text().splitlines()[:4]
    notes_path.write_text("\n".join(keep) + "\n")

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3, resume=True)
    ids = {
        GeneratedNote.model_validate_json(line).dialogue_id
        for line in notes_path.read_text().splitlines()
    }
    assert len(ids) == 6  # no dupes, tail filled


def test_run_records_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        note_runner, "make_client", lambda **_: _ScriptedClient(["bad"] * 10_000)
    )
    in_path = tmp_path / "dialogues.jsonl"
    _write_dialogues(in_path, 3)

    n_failed = run(in_path, tmp_path, model="fake", workers=1, max_retries=2)
    assert n_failed == 3
    assert (tmp_path / "notes.jsonl").read_text() == ""
