"""Tests for the failure taxonomy classifier (offline + one integration)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from clineval.metrics import taxonomy
from clineval.synth.schemas import Claim, Judgment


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


def _claims(did: str, n: int) -> list[Claim]:
    return [
        Claim(id=f"{did}-c{i:02d}", note_id=did, section="A", text=f"claim {i}")
        for i in range(n)
    ]


def _judgments(did: str, verdicts: list[str]) -> list[Judgment]:
    return [
        Judgment(claim_id=f"{did}-c{i:02d}", verdict=v, judge="llm", rationale="r")  # type: ignore[arg-type]
        for i, v in enumerate(verdicts)
    ]


def _payload(pairs: list[tuple[int, str]]) -> str:
    return json.dumps(
        {"classifications": [{"index": i, "category": c} for i, c in pairs]}
    )


def test_flagged_items_keeps_only_unsupported_and_contradicted() -> None:
    claims = _claims("d-000", 3)
    judgments = _judgments("d-000", ["supported", "unsupported", "contradicted"])
    items = taxonomy.flagged_items(judgments, claims)
    assert [it["claim_id"] for it in items] == ["d-000-c01", "d-000-c02"]
    assert [it["verdict"] for it in items] == ["unsupported", "contradicted"]


def test_classify_maps_indices_to_ids() -> None:
    items = taxonomy.flagged_items(
        _judgments("d-000", ["unsupported", "contradicted"]), _claims("d-000", 2)
    )
    client = _ScriptedClient([_payload([(0, "fabrication"), (1, "dosage_error")])])
    cases = taxonomy.classify_claims(items, client)
    assert [(c.claim_id, c.category) for c in cases] == [
        ("d-000-c00", "fabrication"),
        ("d-000-c01", "dosage_error"),
    ]


def test_classify_retries_on_unknown_category() -> None:
    items = taxonomy.flagged_items(
        _judgments("d-000", ["unsupported"]), _claims("d-000", 1)
    )
    bad = _payload([(0, "not_a_category")])
    good = _payload([(0, "wrong_code")])
    client = _ScriptedClient([bad, good])
    cases = taxonomy.classify_claims(items, client, max_retries=3)
    assert client.calls == 2
    assert cases[0].category == "wrong_code"


def test_classify_retries_on_missing_index() -> None:
    items = taxonomy.flagged_items(
        _judgments("d-000", ["unsupported", "contradicted"]), _claims("d-000", 2)
    )
    short = _payload([(0, "fabrication")])  # only 1 of 2
    full = _payload([(0, "fabrication"), (1, "temporal_confusion")])
    client = _ScriptedClient([short, full])
    cases = taxonomy.classify_claims(items, client, max_retries=3)
    assert client.calls == 2 and len(cases) == 2


def test_classify_exhausts_retries() -> None:
    items = taxonomy.flagged_items(
        _judgments("d-000", ["unsupported"]), _claims("d-000", 1)
    )
    client = _ScriptedClient(["junk", "junk"])
    with pytest.raises(taxonomy.TaxonomyError):
        taxonomy.classify_claims(items, client, max_retries=2)


def test_aggregate_shares_sum_to_one() -> None:
    cases = [
        {"claim_id": "a", "category": "fabrication"},
        {"claim_id": "b", "category": "fabrication"},
        {"claim_id": "c", "category": "dosage_error"},
    ]
    agg = taxonomy.aggregate(cases)
    assert agg[0] == {"category": "fabrication", "count": 2, "share": pytest.approx(2 / 3)}
    assert abs(sum(e["share"] for e in agg) - 1.0) < 1e-9


def _write(tmp_path: Path, judgments, claims) -> tuple[Path, Path]:
    jpath = tmp_path / "judgments.jsonl"
    cpath = tmp_path / "claims.jsonl"
    jpath.write_text("".join(j.model_dump_json() + "\n" for j in judgments))
    cpath.write_text("".join(c.model_dump_json() + "\n" for c in claims))
    return jpath, cpath


def test_run_writes_and_resumes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    claims = _claims("d-000", 2) + _claims("d-001", 2)
    judgments = _judgments("d-000", ["unsupported", "supported"]) + _judgments(
        "d-001", ["contradicted", "unsupported"]
    )
    jpath, cpath = _write(tmp_path, judgments, claims)
    monkeypatch.setattr(
        taxonomy, "make_client",
        lambda **_: _ScriptedClient([_payload([(0, "fabrication")])] * 100),
    )
    # limit to first dialogue only
    taxonomy.run(jpath, cpath, tmp_path, model="fake", workers=1, limit=1)
    cases = runio_read(tmp_path / "taxonomy.jsonl")
    assert {c["claim_id"] for c in cases} == {"d-000-c00"}

    # resume picks up d-001's flagged claims (c00 contradicted, c01 unsupported)
    monkeypatch.setattr(
        taxonomy, "make_client",
        lambda **_: _ScriptedClient(
            [_payload([(0, "wrong_code"), (1, "temporal_confusion")])] * 100
        ),
    )
    taxonomy.run(jpath, cpath, tmp_path, model="fake", workers=1, resume=True)
    cases = runio_read(tmp_path / "taxonomy.jsonl")
    assert {c["claim_id"] for c in cases} == {"d-000-c00", "d-001-c00", "d-001-c01"}
    summary = json.loads((tmp_path / "taxonomy.json").read_text())
    assert summary["n_classified"] == 3


def runio_read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.integration
def test_live_taxonomy_classifies_a_dosage_error() -> None:
    if not os.environ.get("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set")
    from clineval.llm import make_client

    claims = [
        Claim(id="d-900-c00", note_id="d-900", section="P",
              text="Increase metformin to 2000mg twice daily."),
    ]
    judgments = [
        Judgment(claim_id="d-900-c00", verdict="contradicted", judge="llm",
                 rationale="Transcript prescribed 1000mg twice daily, not 2000mg."),
    ]
    items = taxonomy.flagged_items(judgments, claims)
    cases = taxonomy.classify_claims(items, make_client())
    assert cases[0].category in {"dosage_error", "wrong_code"}
