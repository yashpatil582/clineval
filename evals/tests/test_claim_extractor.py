"""Tests for claim extraction: id scheme, resume, --limit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clineval.judges import claim_extractor
from clineval.judges.claim_extractor import ClaimExtractError, extract_claims, run
from clineval.synth.schemas import Claim, GeneratedNote


def _note(dialogue_id: str) -> GeneratedNote:
    return GeneratedNote(
        dialogue_id=dialogue_id,
        model="fake",
        soap={
            "subjective": "Tired.",
            "objective": "BP 120/80.",
            "assessment": "T2DM.",
            "plan": "Continue metformin.",
        },
        icd_codes=["E11.9"],
    )


def _claims_payload(n: int = 2) -> str:
    return json.dumps(
        {"claims": [{"section": "S", "text": f"claim {i}"} for i in range(n)]}
    )


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.model = "fake-model"

    def complete(self, messages, **_kw) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        return self._replies.pop(0)


def _write_notes(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for did in ids:
            fh.write(_note(did).model_dump_json() + "\n")


def test_extract_claims_id_scheme() -> None:
    client = _ScriptedClient([_claims_payload(3)])
    claims = extract_claims(_note("d-001"), client)
    assert [c.id for c in claims] == ["d-001-c00", "d-001-c01", "d-001-c02"]
    assert all(c.note_id == "d-001" for c in claims)
    assert all(isinstance(c, Claim) for c in claims)


def test_extract_claims_retries_then_valid() -> None:
    client = _ScriptedClient(["junk", json.dumps({"claims": []}), _claims_payload(2)])
    claims = extract_claims(_note("d-001"), client, max_retries=3)
    assert client.calls == 3
    assert len(claims) == 2


def test_extract_claims_exhausts_retries() -> None:
    client = _ScriptedClient(["junk", "junk"])
    with pytest.raises(ClaimExtractError):
        extract_claims(_note("d-001"), client, max_retries=2)


def test_run_writes_claims(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        claim_extractor, "make_client",
        lambda **_: _ScriptedClient([_claims_payload(2)] * 1000),
    )
    in_path = tmp_path / "notes.jsonl"
    _write_notes(in_path, [f"d-{i:03d}" for i in range(5)])

    n_failed = run(in_path, tmp_path, model="fake", workers=2, max_retries=3)
    assert n_failed == 0
    claims = [
        Claim.model_validate_json(line)
        for line in (tmp_path / "claims.jsonl").read_text().splitlines()
    ]
    assert len(claims) == 10  # 5 notes x 2 claims
    meta = json.loads((tmp_path / "claims.run.json").read_text())
    assert meta["n_succeeded"] == 5
    assert meta["n_claims"] == 10


def test_run_limit_caps_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        claim_extractor, "make_client",
        lambda **_: _ScriptedClient([_claims_payload(2)] * 1000),
    )
    in_path = tmp_path / "notes.jsonl"
    _write_notes(in_path, [f"d-{i:03d}" for i in range(5)])

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3, limit=2)
    note_ids = {
        Claim.model_validate_json(line).note_id
        for line in (tmp_path / "claims.jsonl").read_text().splitlines()
    }
    assert note_ids == {"d-000", "d-001"}


def test_run_resume_skips_done(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        claim_extractor, "make_client",
        lambda **_: _ScriptedClient([_claims_payload(2)] * 1000),
    )
    in_path = tmp_path / "notes.jsonl"
    _write_notes(in_path, [f"d-{i:03d}" for i in range(5)])

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3)
    claims_path = tmp_path / "claims.jsonl"
    # drop claims for the last 2 notes (d-003, d-004)
    keep = [
        line
        for line in claims_path.read_text().splitlines()
        if json.loads(line)["note_id"] in {"d-000", "d-001", "d-002"}
    ]
    claims_path.write_text("\n".join(keep) + "\n")

    run(in_path, tmp_path, model="fake", workers=2, max_retries=3, resume=True)
    note_ids = {
        json.loads(line)["note_id"] for line in claims_path.read_text().splitlines()
    }
    assert note_ids == {f"d-{i:03d}" for i in range(5)}
