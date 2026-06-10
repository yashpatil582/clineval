"""Phase 0 schema tests: round-trip, rejection, and schema-drift guard."""

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from clineval.synth.schemas import (
    Claim,
    Dialogue,
    FailureCase,
    GeneratedNote,
    Headline,
    Judgment,
    Persona,
    Results,
    SliceMetric,
    SOAPNote,
    TaxonomyEntry,
    Turn,
    WorstCase,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "data" / "results" / "results.schema.json"


def _persona() -> Persona:
    return Persona(
        id="p-001",
        age_band="31-50",
        sex="female",
        language_profile="non_native_english",
        condition="type 2 diabetes follow-up",
        complexity="moderate",
    )


def _dialogue() -> Dialogue:
    return Dialogue(
        id="d-001",
        persona=_persona(),
        turns=[
            Turn(role="doctor", text="How have your sugars been?"),
            Turn(role="patient", text="Higher in the mornings."),
        ],
    )


def _soap() -> SOAPNote:
    return SOAPNote(
        subjective="Patient reports elevated morning glucose.",
        objective="A1c 8.2; BP 138/86.",
        assessment="T2DM, uncontrolled.",
        plan="Increase metformin to 1000mg BID; recheck A1c in 3 months.",
    )


def _note() -> GeneratedNote:
    return GeneratedNote(
        dialogue_id="d-001",
        model="llama-3.3-70b",
        soap=_soap(),
        icd_codes=["E11.9"],
    )


def _claim() -> Claim:
    return Claim(id="c-001", note_id="n-001", section="A", text="T2DM is uncontrolled.")


def _judgment() -> Judgment:
    return Judgment(
        claim_id="c-001",
        verdict="supported",
        judge="llm",
        rationale="Patient reported elevated AM glucose; A1c 8.2 in the note.",
    )


def _failure() -> FailureCase:
    return FailureCase(claim_id="c-002", category="dosage_error")


def _headline() -> Headline:
    return Headline(
        n_dialogues=80,
        n_claims=904,
        unsupported_claim_rate=0.071,
        contradiction_rate=0.012,
        planted_fact_recall=0.66,
        n_deterministic_findings=65,
    )


def _slice() -> SliceMetric:
    return SliceMetric(
        dimension="language_profile",
        value="non_native_english",
        n=26,
        n_claims=287,
        unsupported_claim_rate=0.11,
        ci_low=0.06,
        ci_high=0.17,
        planted_fact_recall=0.61,
    )


def _taxonomy_entry() -> TaxonomyEntry:
    return TaxonomyEntry(category="fabrication", count=14, share=0.34)


def _worst() -> WorstCase:
    return WorstCase(
        dialogue_id="d-001",
        claim="Metformin 2000mg BID",
        verdict="contradicted",
        category="dosage_error",
        transcript_excerpt="Doctor: let's go to 1000mg twice a day.",
        rationale="Note doubles the prescribed dose.",
    )


def _results() -> Results:
    """Results contract v2 (token_f1 -> planted_fact_recall, CIs, det. counts)."""
    return Results(
        contract_version="2",
        generated_at="2026-06-09T16:00:00Z",
        models=["llama-3.3-70b"],
        headline=_headline(),
        by_slice=[_slice()],
        taxonomy=[_taxonomy_entry()],
        deterministic_findings=[TaxonomyEntry(category="wrong_code", count=27, share=0.42)],
        worst_cases=[_worst()],
    )


ALL_MODELS: list[tuple[str, BaseModel]] = [
    ("Persona", _persona()),
    ("Turn", Turn(role="patient", text="hi")),
    ("Dialogue", _dialogue()),
    ("SOAPNote", _soap()),
    ("GeneratedNote", _note()),
    ("Claim", _claim()),
    ("Judgment", _judgment()),
    ("FailureCase", _failure()),
    ("Headline", _headline()),
    ("SliceMetric", _slice()),
    ("TaxonomyEntry", _taxonomy_entry()),
    ("WorstCase", _worst()),
    ("Results", _results()),
]


@pytest.mark.parametrize("name,instance", ALL_MODELS, ids=[n for n, _ in ALL_MODELS])
def test_roundtrip(name: str, instance: BaseModel) -> None:
    rebuilt = instance.__class__.model_validate_json(instance.model_dump_json())
    assert rebuilt == instance


def test_invalid_literal_rejected() -> None:
    with pytest.raises(ValidationError):
        Persona(
            id="p",
            age_band="200+",  # type: ignore[arg-type]
            sex="female",
            language_profile="native_english",
            condition="x",
            complexity="simple",
        )


def test_missing_required_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Claim(id="c", note_id="n", section="A")  # type: ignore[call-arg]


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Persona.model_validate(
            {
                "id": "p",
                "age_band": "31-50",
                "sex": "female",
                "language_profile": "native_english",
                "condition": "x",
                "complexity": "simple",
                "extra_field": "boom",
            }
        )


def test_wrong_type_rejected() -> None:
    with pytest.raises(ValidationError):
        Headline(
            n_dialogues="eighty",  # type: ignore[arg-type]
            n_claims=900,
            unsupported_claim_rate=0.07,
            contradiction_rate=0.01,
            planted_fact_recall=0.4,
            n_deterministic_findings=65,
        )


def test_results_fixture_roundtrips_via_json_file(tmp_path: Path) -> None:
    results = _results()
    target = tmp_path / "results.json"
    target.write_text(results.model_dump_json())
    loaded = Results.model_validate_json(target.read_text())
    assert loaded == results


def test_committed_schema_matches_models() -> None:
    """Guard against silent contract drift: regenerate and compare byte-for-byte."""
    from scripts.export_schema import render_schema  # local import; not part of package

    assert SCHEMA_PATH.exists(), (
        f"Run `python scripts/export_schema.py` to generate {SCHEMA_PATH}"
    )
    assert SCHEMA_PATH.read_text() == render_schema(), (
        "Committed results.schema.json is out of date. "
        "Re-run `python scripts/export_schema.py`."
    )
