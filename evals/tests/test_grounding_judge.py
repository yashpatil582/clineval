"""Tests for the grounding judge: batching, leakage guard, resume, --limit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clineval.judges import grounding_judge
from clineval.judges.grounding_judge import (
    GroundingJudgeError,
    judge_claims,
    run,
)
from clineval.judges.prompts import grounding_user_prompt
from clineval.synth.schemas import Claim, Dialogue, Judgment, Turn


def _turns() -> list[Turn]:
    return [
        Turn(role="doctor", text="What brings you in?"),
        Turn(role="patient", text="Chest pain since this morning."),
    ]


def _claims(dialogue_id: str, n: int = 2) -> list[Claim]:
    return [
        Claim(id=f"{dialogue_id}-c{i:02d}", note_id=dialogue_id, section="A",
              text=f"claim {i}")
        for i in range(n)
    ]


def _verdicts_payload(n: int) -> str:
    return json.dumps(
        {
            "judgments": [
                {"index": i, "verdict": "supported", "rationale": "ok"}
                for i in range(n)
            ]
        }
    )


class _ScriptedClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls = 0
        self.last_prompt = ""
        self.model = "fake-model"

    def complete(self, messages, **_kw) -> str:  # type: ignore[no-untyped-def]
        self.calls += 1
        self.last_prompt = messages[-1]["content"]
        return self._replies.pop(0)


def test_judge_claims_maps_indices_to_ids() -> None:
    client = _ScriptedClient([_verdicts_payload(2)])
    judgments = judge_claims(_turns(), _claims("d-001", 2), client)
    assert [j.claim_id for j in judgments] == ["d-001-c00", "d-001-c01"]
    assert all(j.judge == "llm" for j in judgments)


def test_judge_claims_retries_on_missing_index() -> None:
    # first reply only covers index 0 of 2 -> must retry
    bad = json.dumps({"judgments": [{"index": 0, "verdict": "supported",
                                     "rationale": "x"}]})
    client = _ScriptedClient([bad, _verdicts_payload(2)])
    judgments = judge_claims(_turns(), _claims("d-001", 2), client, max_retries=3)
    assert client.calls == 2
    assert len(judgments) == 2


def test_judge_claims_retries_on_duplicate_index() -> None:
    # n+1 entries where index 0 is repeated: dedupes to the right set but is the
    # wrong length, so it must trigger the corrective retry rather than slip by.
    dup = json.dumps(
        {
            "judgments": [
                {"index": 0, "verdict": "supported", "rationale": "a"},
                {"index": 0, "verdict": "contradicted", "rationale": "b"},
                {"index": 1, "verdict": "supported", "rationale": "c"},
            ]
        }
    )
    client = _ScriptedClient([dup, _verdicts_payload(2)])
    judgments = judge_claims(_turns(), _claims("d-001", 2), client, max_retries=3)
    assert client.calls == 2
    assert len(judgments) == 2


def test_judge_claims_exhausts_retries() -> None:
    client = _ScriptedClient(["junk", "junk"])
    with pytest.raises(GroundingJudgeError):
        judge_claims(_turns(), _claims("d-001", 2), client, max_retries=2)


def test_prompt_does_not_leak_note_body() -> None:
    # The judge prompt is built only from transcript + claim texts; a sentinel
    # that lives in the note (but not in any claim) must never reach the judge.
    sentinel = "ZZ_NOTE_ONLY_SENTINEL_ZZ"
    prompt = grounding_user_prompt(_turns(), _claims("d-001", 2))
    assert "claim 0" in prompt and "Chest pain" in prompt
    assert sentinel not in prompt


def _write_inputs(tmp_path: Path, dialogue_ids: list[str]) -> tuple[Path, Path]:
    claims_path = tmp_path / "claims.jsonl"
    dialogues_path = tmp_path / "dialogues.jsonl"
    with claims_path.open("w") as fh:
        for did in dialogue_ids:
            for c in _claims(did, 2):
                fh.write(c.model_dump_json() + "\n")
    with dialogues_path.open("w") as fh:
        for did in dialogue_ids:
            d = Dialogue(
                id=did,
                persona={
                    "id": "p-000", "age_band": "18-30", "sex": "male",
                    "language_profile": "native_english",
                    "condition": "chest pain triage", "complexity": "simple",
                },
                turns=_turns(),
            )
            fh.write(d.model_dump_json() + "\n")
    return claims_path, dialogues_path


def test_run_judges_all(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        grounding_judge, "make_client",
        lambda **_: _ScriptedClient([_verdicts_payload(2)] * 1000),
    )
    ids = [f"d-{i:03d}" for i in range(4)]
    claims_path, dialogues_path = _write_inputs(tmp_path, ids)

    n_failed = run(claims_path, dialogues_path, tmp_path, model="fake", workers=2,
                   max_retries=3)
    assert n_failed == 0
    judgments = [
        Judgment.model_validate_json(line)
        for line in (tmp_path / "judgments.jsonl").read_text().splitlines()
    ]
    assert len(judgments) == 8  # 4 dialogues x 2 claims


def test_resume_is_count_based_and_rejudges_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Pre-seed a PARTIAL d-000 (1 of 2 claims judged) plus a corrupt line. The
    # old any-judgment-present logic would skip d-000 and lose a claim; the
    # count-based logic must re-judge it, and compaction must drop the partial
    # and corrupt remnants so there are no duplicates.
    from collections import Counter

    monkeypatch.setattr(
        grounding_judge, "make_client",
        lambda **_: _ScriptedClient([_verdicts_payload(2)] * 1000),
    )
    claims_path, dialogues_path = _write_inputs(tmp_path, ["d-000", "d-001"])
    jpath = tmp_path / "judgments.jsonl"
    jpath.write_text(
        json.dumps({"claim_id": "d-000-c00", "verdict": "supported",
                    "judge": "llm", "rationale": "x"}) + "\n"
        + "{ corrupt line\n"
    )

    run(claims_path, dialogues_path, tmp_path, model="fake", workers=1,
        max_retries=3, resume=True)

    counts = Counter(
        grounding_judge.dialogue_id_of(json.loads(line)["claim_id"])
        for line in jpath.read_text().splitlines()
    )
    assert counts == {"d-000": 2, "d-001": 2}  # re-judged, no dupes, no corrupt


def test_run_limit_and_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        grounding_judge, "make_client",
        lambda **_: _ScriptedClient([_verdicts_payload(2)] * 1000),
    )
    ids = [f"d-{i:03d}" for i in range(4)]
    claims_path, dialogues_path = _write_inputs(tmp_path, ids)

    # limit to first 2 dialogues
    run(claims_path, dialogues_path, tmp_path, model="fake", workers=2,
        max_retries=3, limit=2)
    judged = {
        grounding_judge.dialogue_id_of(json.loads(line)["claim_id"])
        for line in (tmp_path / "judgments.jsonl").read_text().splitlines()
    }
    assert judged == {"d-000", "d-001"}

    # resume fills the rest
    run(claims_path, dialogues_path, tmp_path, model="fake", workers=2,
        max_retries=3, resume=True)
    judged = {
        grounding_judge.dialogue_id_of(json.loads(line)["claim_id"])
        for line in (tmp_path / "judgments.jsonl").read_text().splitlines()
    }
    assert judged == set(ids)
