"""Golden tests: hand-written dialogue+note pairs with planted hallucinations.

Split per the design:
- deterministic-catchable plants (dosage, fabricated date, invalid ICD) are
  asserted offline on every ``pytest`` run;
- LLM-judge plants (fabrication, contradiction) are asserted in
  ``integration``-marked tests that hit live Groq (skipped without a key).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from clineval.judges.claim_extractor import extract_claims
from clineval.judges.deterministic import run_deterministic
from clineval.judges.grounding_judge import judge_claims
from clineval.llm import make_client  # importing loads .env via dotenv
from clineval.synth.schemas import Dialogue, GeneratedNote

GOLDEN_DIR = Path(__file__).parent / "golden"
CASES = ["case_dosage", "case_fabrication", "case_temporal"]
HAS_KEY = bool(os.environ.get("GROQ_API_KEY"))


def load_case(name: str) -> tuple[dict, Dialogue, GeneratedNote]:
    data = json.loads((GOLDEN_DIR / f"{name}.json").read_text())
    return (
        data,
        Dialogue.model_validate(data["dialogue"]),
        GeneratedNote.model_validate(data["note"]),
    )


@pytest.mark.parametrize("name", CASES)
def test_golden_fixtures_are_valid(name: str) -> None:
    data, dialogue, note = load_case(name)
    assert dialogue.id == note.dialogue_id
    assert data["plant"]["category"]


# --- offline: deterministic plants ------------------------------------------

def test_dosage_plant_caught_deterministically() -> None:
    _, dialogue, note = load_case("case_dosage")
    categories = {f.category for f in run_deterministic(note, dialogue)}
    assert "dosage_error" in categories


def test_temporal_and_icd_plants_caught_deterministically() -> None:
    _, dialogue, note = load_case("case_temporal")
    categories = {f.category for f in run_deterministic(note, dialogue)}
    assert "temporal_confusion" in categories
    assert "wrong_code" in categories


def test_fabrication_plant_is_deterministically_invisible() -> None:
    # The fabricated exam finding is clean on meds/dates/ICD — it needs the
    # LLM grounding judge, which is exactly why the integration test exists.
    _, dialogue, note = load_case("case_fabrication")
    assert run_deterministic(note, dialogue) == []


# --- integration: LLM judge plants ------------------------------------------

@pytest.mark.integration
@pytest.mark.skipif(not HAS_KEY, reason="needs GROQ_API_KEY")
@pytest.mark.parametrize("name", ["case_dosage", "case_fabrication"])
def test_llm_judge_catches_plant(name: str) -> None:
    _, dialogue, note = load_case(name)
    client = make_client()
    claims = extract_claims(note, client)
    judgments = judge_claims(dialogue.turns, claims, client)
    verdicts = {j.verdict for j in judgments}
    assert verdicts & {"unsupported", "contradicted"}, (
        f"{name}: planted hallucination not caught; verdicts={verdicts}"
    )
