"""Tests for dialogue generation: retry loop and end-to-end run."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from clineval.synth import dialogue_gen
from clineval.synth.dialogue_gen import (
    DialogueGenError,
    generate_dialogue,
    run,
)
from clineval.synth.personas import build_grid
from clineval.synth.schemas import Dialogue


def _valid_payload(n_turns: int = 8) -> str:
    turns = [
        {"role": "doctor" if i % 2 == 0 else "patient", "text": f"line {i}"}
        for i in range(n_turns)
    ]
    return json.dumps({"turns": turns})


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.model = "fake-model"

    def complete(self, messages, **_kw) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        return self._replies.pop(0)


def _persona():
    return build_grid()[0]


def test_generate_dialogue_happy_path() -> None:
    client = _ScriptedClient([_valid_payload(10)])
    rng = random.Random(0)
    dialogue, facts = generate_dialogue(_persona(), client, rng)
    assert isinstance(dialogue, Dialogue)
    assert dialogue.id == "d-000"
    assert len(dialogue.turns) == 10
    assert 2 <= len(facts) <= 4
    # round-trip survives
    assert Dialogue.model_validate_json(dialogue.model_dump_json()) == dialogue


def test_generate_dialogue_retries_until_valid() -> None:
    client = _ScriptedClient(
        ["not json", json.dumps({"oops": []}), _valid_payload(8)]
    )
    rng = random.Random(0)
    dialogue, _ = generate_dialogue(_persona(), client, rng, max_retries=3)
    assert client.calls == 3
    assert isinstance(dialogue, Dialogue)


def test_generate_dialogue_exhausts_retries() -> None:
    client = _ScriptedClient(["nope", "still nope", "no good"])
    rng = random.Random(0)
    with pytest.raises(DialogueGenError):
        generate_dialogue(_persona(), client, rng, max_retries=3)
    assert client.calls == 3


def test_generate_dialogue_rejects_bad_turn_role() -> None:
    bad = json.dumps({"turns": [{"role": "nurse", "text": "hi"}]})
    client = _ScriptedClient([bad, bad, _valid_payload(8)])
    rng = random.Random(0)
    dialogue, _ = generate_dialogue(_persona(), client, rng, max_retries=3)
    assert client.calls == 3
    assert isinstance(dialogue, Dialogue)


def test_run_writes_expected_jsonl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Always-OK client for all 12 dialogues
    monkeypatch.setattr(
        dialogue_gen,
        "make_client",
        lambda **_: _ScriptedClient([_valid_payload(8)] * 1000),
    )

    n_failed = run(
        n=12, out_dir=tmp_path, seed=7, model="fake", workers=2, max_retries=3
    )
    assert n_failed == 0

    dialogues_lines = (tmp_path / "dialogues.jsonl").read_text().splitlines()
    facts_lines = (tmp_path / "seed_facts.jsonl").read_text().splitlines()
    assert len(dialogues_lines) == 12
    assert len(facts_lines) == 12

    dialogue_ids = set()
    for line in dialogues_lines:
        d = Dialogue.model_validate_json(line)
        dialogue_ids.add(d.id)
    assert len(dialogue_ids) == 12

    facts_ids = {json.loads(line)["dialogue_id"] for line in facts_lines}
    assert facts_ids == dialogue_ids

    run_meta = json.loads((tmp_path / "run.json").read_text())
    assert run_meta["n"] == 12
    assert run_meta["n_succeeded"] == 12
    assert run_meta["seed"] == 7
    assert run_meta["prompt_version"]


def test_run_resume_skips_done_and_appends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """First run writes n; resume re-runs same args but only fills the missing tail."""
    monkeypatch.setattr(
        dialogue_gen,
        "make_client",
        lambda **_: _ScriptedClient([_valid_payload(8)] * 1000),
    )
    # initial run produces 6 dialogues
    run(n=6, out_dir=tmp_path, seed=11, model="fake", workers=2, max_retries=3)
    dialogues_path = tmp_path / "dialogues.jsonl"
    facts_path = tmp_path / "seed_facts.jsonl"
    assert len(dialogues_path.read_text().splitlines()) == 6

    # truncate to simulate 2 dialogues missing
    keep = dialogues_path.read_text().splitlines()[:4]
    dialogues_path.write_text("\n".join(keep) + "\n")
    facts_keep = facts_path.read_text().splitlines()[:4]
    facts_path.write_text("\n".join(facts_keep) + "\n")

    # resume should append exactly the 2 missing personas
    run(
        n=6,
        out_dir=tmp_path,
        seed=11,
        model="fake",
        workers=2,
        max_retries=3,
        resume=True,
    )

    dialogue_ids = {
        Dialogue.model_validate_json(line).id
        for line in dialogues_path.read_text().splitlines()
    }
    assert len(dialogue_ids) == 6  # no dupes
    fact_ids = {
        json.loads(line)["dialogue_id"]
        for line in facts_path.read_text().splitlines()
    }
    assert fact_ids == dialogue_ids

    meta = json.loads((tmp_path / "run.json").read_text())
    assert meta["resumed"] is True
    assert meta["n_succeeded"] == 6


def test_run_records_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 11 always-fail clients are produced, but the SAME client object is shared
    # across all workers, so we need it to fail every call.
    monkeypatch.setattr(
        dialogue_gen,
        "make_client",
        lambda **_: _ScriptedClient(["bad"] * 10_000),
    )

    n_failed = run(
        n=4, out_dir=tmp_path, seed=1, model="fake", workers=1, max_retries=2
    )
    assert n_failed == 4
    assert (tmp_path / "dialogues.jsonl").read_text() == ""
    assert json.loads((tmp_path / "run.json").read_text())["n_failed_last_run"] == 4
