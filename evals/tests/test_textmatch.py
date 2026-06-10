"""Tests for the shared text-matching core."""

from __future__ import annotations

from clineval.textmatch import (
    extract_meds_with_dose,
    fact_recalled,
    match_known_drug,
    med_dose_supported,
)


def test_two_drugs_dose_attaches_to_nearest() -> None:
    # Only metformin carries a dose; the dose must attach to metformin, not to
    # the lisinopril mentioned earlier in the same sentence.
    meds = extract_meds_with_dose("stop lisinopril; start metformin 500 mg")
    assert meds == [("metformin", 500.0)]


def test_dose_attaches_across_connector() -> None:
    assert extract_meds_with_dose("increase metformin to 1000 mg") == [
        ("metformin", 1000.0)
    ]


def test_two_dosed_drugs_each_resolved() -> None:
    meds = extract_meds_with_dose("metformin 500 mg and lisinopril 10 mg")
    assert ("metformin", 500.0) in meds
    assert ("lisinopril", 10.0) in meds


def test_titration_sentence_attaches_all_doses_to_drug() -> None:
    # Regression for the d-142 false positive: one drug mention followed by
    # several titrated doses in the same sentence. The final 500 mg must be
    # recognized, so a note repeating 500 mg is supported (not a dosage_error).
    transcript = (
        "I see you've been on lisinopril, 10mg wasn't sufficient so we "
        "increased it to 20mg but then we had to go up to 500mg daily."
    )
    meds = extract_meds_with_dose(transcript)
    assert ("lisinopril", 500.0) in meds
    assert ("lisinopril", 10.0) in meds
    assert med_dose_supported("lisinopril", 500.0, transcript)


def test_carry_forward_resets_across_sentences() -> None:
    # A dose in a new sentence with no drug must not bind to the prior drug.
    meds = extract_meds_with_dose("Patient takes metformin. Gave 500 mg of saline.")
    assert ("metformin", 500.0) not in meds


def test_match_known_drug_synonym_and_fuzzy() -> None:
    assert match_known_drug("ASA") == "aspirin"
    assert match_known_drug("Metformin") == "metformin"
    assert match_known_drug("water") is None


def test_fact_recalled_requires_numbers_and_salient_token() -> None:
    assert fact_recalled("metformin 500mg twice daily", "On metformin 500 mg.")
    assert not fact_recalled("metformin 500mg twice daily", "On metformin 250 mg.")
    assert not fact_recalled("BP 124/75", "BP was not recorded.")
