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


# --- results.json contract v2 ----------------------------------------------
#
# v2 reconciles the frozen Phase 0 shape with the metrics the pipeline actually
# produces. ``token_f1``/``mean_token_f1`` were carried over from Open-Scribe but
# are never computed here, so they are dropped in favour of ``planted_fact_recall``
# (the recall metric this pipeline does compute). Per-slice unsupported-claim
# rates gain a bootstrap CI (``ci_low``/``ci_high``), and deterministic finding
# counts are surfaced both in the headline and as a by-category breakdown.

CONTRACT_VERSION = "2"


class Headline(_StrictModel):
    n_dialogues: int
    n_claims: int
    unsupported_claim_rate: float
    contradiction_rate: float
    planted_fact_recall: float
    n_deterministic_findings: int


class SliceMetric(_StrictModel):
    dimension: str
    value: str
    n: int                       # grounded dialogues in this slice
    n_claims: int                # judged claims in this slice (rate denominator)
    unsupported_claim_rate: float
    ci_low: float                # 2.5th percentile, cluster bootstrap on the rate
    ci_high: float               # 97.5th percentile
    planted_fact_recall: float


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
    contract_version: str
    generated_at: str
    models: list[str]
    headline: Headline
    by_slice: list[SliceMetric]
    taxonomy: list[TaxonomyEntry]            # LLM-classified flagged claims
    deterministic_findings: list[TaxonomyEntry]  # by-category, over all notes
    worst_cases: list[WorstCase]
