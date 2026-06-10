"""Tests for equity slicing + cluster bootstrap CIs (offline, no LLM)."""

from __future__ import annotations

from clineval.metrics import equity
from clineval.synth.schemas import Dialogue, Judgment, Persona, Turn


def _dialogue(did: str, *, lang: str, age: str, sex: str, cx: str) -> Dialogue:
    return Dialogue(
        id=did,
        persona=Persona(
            id=f"p-{did}",
            age_band=age,  # type: ignore[arg-type]
            sex=sex,  # type: ignore[arg-type]
            language_profile=lang,  # type: ignore[arg-type]
            condition="chest pain triage",
            complexity=cx,  # type: ignore[arg-type]
        ),
        turns=[Turn(role="doctor", text="hi"), Turn(role="patient", text="hello")],
    )


def _judgments(did: str, verdicts: list[str]) -> list[Judgment]:
    return [
        Judgment(claim_id=f"{did}-c{i:02d}", verdict=v, judge="llm", rationale="r")  # type: ignore[arg-type]
        for i, v in enumerate(verdicts)
    ]


def _fixture() -> tuple[list[Judgment], list[Dialogue], list[dict]]:
    # Two native dialogues (clean + dirty) and one non-native (dirty).
    dialogues = [
        _dialogue("d-000", lang="native_english", age="18-30", sex="male", cx="simple"),
        _dialogue("d-001", lang="native_english", age="31-50", sex="female", cx="moderate"),
        _dialogue("d-002", lang="non_native_english", age="31-50", sex="male", cx="complex"),
    ]
    judgments = (
        _judgments("d-000", ["supported", "supported", "supported", "supported"])
        + _judgments("d-001", ["supported", "unsupported"])
        + _judgments("d-002", ["contradicted", "unsupported", "supported"])
    )
    recall = [
        {"dialogue_id": "d-000", "n_facts": 2, "recalled": 2},
        {"dialogue_id": "d-001", "n_facts": 2, "recalled": 1},
        {"dialogue_id": "d-002", "n_facts": 4, "recalled": 1},
    ]
    return judgments, dialogues, recall


def test_overall_and_slice_rates() -> None:
    judgments, dialogues, recall = _fixture()
    out = equity.compute_equity(judgments, dialogues, recall, n_boot=200)

    # overall: 4 bad (1 unsup d-001, 1 contra + 1 unsup d-002) of 9 claims
    assert out["overall"]["n_dialogues"] == 3
    assert out["overall"]["n_claims"] == 9
    assert abs(out["overall"]["unsupported_claim_rate"] - 3 / 9) < 1e-9
    # recall overall = (2+1+1)/(2+2+4) = 4/8
    assert abs(out["overall"]["planted_fact_recall"] - 0.5) < 1e-9

    slices = {(s["dimension"], s["value"]): s for s in out["by_slice"]}
    native = slices[("language_profile", "native_english")]
    assert native["n"] == 2 and native["n_claims"] == 6
    assert abs(native["unsupported_claim_rate"] - 1 / 6) < 1e-9  # only d-001 unsup
    non_native = slices[("language_profile", "non_native_english")]
    assert non_native["n"] == 1 and non_native["n_claims"] == 3
    assert abs(non_native["unsupported_claim_rate"] - 2 / 3) < 1e-9


def test_ci_brackets_point_estimate() -> None:
    judgments, dialogues, recall = _fixture()
    out = equity.compute_equity(judgments, dialogues, recall, n_boot=500)
    for s in out["by_slice"]:
        assert s["ci_low"] <= s["unsupported_claim_rate"] <= s["ci_high"] + 1e-9


def test_single_dialogue_slice_degenerates() -> None:
    judgments, dialogues, recall = _fixture()
    out = equity.compute_equity(judgments, dialogues, recall, n_boot=500)
    slices = {(s["dimension"], s["value"]): s for s in out["by_slice"]}
    non_native = slices[("language_profile", "non_native_english")]
    # one dialogue -> every cluster resample is that same dialogue -> CI collapses
    assert non_native["ci_low"] == non_native["ci_high"] == non_native["unsupported_claim_rate"]


def test_bootstrap_is_deterministic() -> None:
    judgments, dialogues, recall = _fixture()
    a = equity.compute_equity(judgments, dialogues, recall, n_boot=300, seed=7)
    b = equity.compute_equity(judgments, dialogues, recall, n_boot=300, seed=7)
    assert a["by_slice"] == b["by_slice"]


def test_empty_slices_skipped() -> None:
    judgments, dialogues, recall = _fixture()
    out = equity.compute_equity(judgments, dialogues, recall, n_boot=50)
    # interpreter_assisted never appears -> no such slice emitted
    values = {(s["dimension"], s["value"]) for s in out["by_slice"]}
    assert ("language_profile", "interpreter_assisted") not in values
