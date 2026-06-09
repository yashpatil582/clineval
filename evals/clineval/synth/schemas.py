"""Pydantic v2 models for ClinEval.

Phase 0 freezes two contracts:

1. The synth/pipeline records (Persona, Dialogue, GeneratedNote, Claim,
   Judgment, FailureCase) consumed by later phases.
2. The dashboard's ``results.json`` shape (Results + its parts), which the
   Next.js app loads as a static file.

All models reject unknown fields (``extra="forbid"``) so silent contract
drift surfaces as a validation error during tests rather than a runtime bug.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


AgeBand = Literal["18-30", "31-50", "51-70", "70+"]
Sex = Literal["male", "female"]
LanguageProfile = Literal["native_english", "non_native_english", "interpreter_assisted"]
Complexity = Literal["simple", "moderate", "complex"]
Section = Literal["S", "O", "A", "P"]
Verdict = Literal["supported", "unsupported", "contradicted"]
JudgeKind = Literal["llm", "deterministic"]
FailureCategory = Literal[
    "fabrication",
    "omission_context",
    "wrong_code",
    "dosage_error",
    "temporal_confusion",
    "attribution_error",
]


class Persona(_StrictModel):
    id: str
    age_band: AgeBand
    sex: Sex
    language_profile: LanguageProfile
    condition: str
    complexity: Complexity


class Turn(_StrictModel):
    role: Literal["doctor", "patient"]
    text: str


class Dialogue(_StrictModel):
    id: str
    persona: Persona
    turns: list[Turn]


class SOAPNote(_StrictModel):
    subjective: str
    objective: str
    assessment: str
    plan: str


class GeneratedNote(_StrictModel):
    dialogue_id: str
    model: str
    soap: SOAPNote
    icd_codes: list[str]


class Claim(_StrictModel):
    id: str
    note_id: str
    section: Section
    text: str


class Judgment(_StrictModel):
    claim_id: str
    verdict: Verdict
    judge: JudgeKind
    rationale: str


class FailureCase(_StrictModel):
    claim_id: str
    category: FailureCategory


class Headline(_StrictModel):
    n_dialogues: int
    unsupported_claim_rate: float
    contradiction_rate: float
    mean_token_f1: float


class SliceMetric(_StrictModel):
    dimension: str
    value: str
    unsupported_claim_rate: float
    token_f1: float
    n: int


class TaxonomyEntry(_StrictModel):
    category: str
    count: int
    share: float


class WorstCase(_StrictModel):
    dialogue_id: str
    claim: str
    verdict: str
    category: str
    transcript_excerpt: str
    rationale: str


class Results(_StrictModel):
    generated_at: str
    models: list[str]
    headline: Headline
    by_slice: list[SliceMetric]
    taxonomy: list[TaxonomyEntry]
    worst_cases: list[WorstCase]
