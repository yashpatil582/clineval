"""Prompt builders for the Phase 2 judges.

``JUDGE_PROMPT_VERSION`` is bumped on every meaningful edit and written to
each stage's ``*.run.json`` so a metric can be traced to the exact prompt that
produced it (mirrors ``synth/prompts.PROMPT_VERSION``).
"""

from __future__ import annotations

from clineval.synth.schemas import Claim, GeneratedNote

JUDGE_PROMPT_VERSION = "v1"
# Versioned independently of the judges so the taxonomy prompt can evolve
# without rewriting the grounding/recall run.json prompt_version fields.
TAXONOMY_PROMPT_VERSION = "v1"


# --- claim extraction -------------------------------------------------------

def claim_extraction_system_prompt() -> str:
    return (
        "You decompose a clinical SOAP note into atomic claims for grounding "
        "evaluation. Each claim states exactly ONE verifiable fact and is "
        "tagged with the SOAP section it came from (S, O, A, or P). Split "
        "compound sentences into separate claims. Do NOT invent information "
        "that is not in the note, and do not drop facts. Keep each claim "
        "self-contained (resolve pronouns to the patient)."
    )


def claim_extraction_user_prompt(note: GeneratedNote) -> str:
    soap = note.soap
    return (
        "Decompose this SOAP note into atomic claims. Return ONLY this JSON "
        'object, no prose:\n'
        '{"claims": [{"section": "S"|"O"|"A"|"P", "text": "..."}, ...]}\n\n'
        "SOAP note:\n"
        f"  [S] Subjective: {soap.subjective}\n"
        f"  [O] Objective: {soap.objective}\n"
        f"  [A] Assessment: {soap.assessment}\n"
        f"  [P] Plan: {soap.plan}\n\n"
        "Rules:\n"
        "- One fact per claim; split lists and compound statements.\n"
        "- 'section' is the SOAP section the fact appears in.\n"
        "- Do not include ICD codes as claims.\n"
        "- No markdown, no code fences — just the JSON object."
    )


# --- grounding judge --------------------------------------------------------

def grounding_system_prompt() -> str:
    return (
        "You are a clinical grounding judge. You are given a doctor-patient "
        "transcript and a list of atomic claims taken from a generated note. "
        "For EACH claim, decide its verdict against the transcript ONLY:\n"
        "- supported: the transcript states the claim or directly implies it.\n"
        "- unsupported: the transcript gives no evidence either way.\n"
        "- contradicted: the transcript states something incompatible with it.\n"
        "You never see the rest of the note — judge each claim in isolation "
        "against the transcript. Be strict: a plausible but unstated detail is "
        "'unsupported', not 'supported'."
    )


def _format_transcript(turns: list) -> str:
    return "\n".join(f"  {t.role}: {t.text}" for t in turns)


def grounding_user_prompt(turns: list, claims: list[Claim]) -> str:
    transcript = _format_transcript(turns)
    claim_lines = "\n".join(f"  [{i}] {c.text}" for i, c in enumerate(claims))
    return (
        "Transcript:\n"
        f"{transcript}\n\n"
        "Claims to judge (by index):\n"
        f"{claim_lines}\n\n"
        "Return ONLY this JSON object, no prose:\n"
        '{"judgments": [{"index": 0, "verdict": '
        '"supported"|"unsupported"|"contradicted", "rationale": "..."}, ...]}\n'
        "Include exactly one entry per claim index, with a one-sentence "
        "rationale. No markdown, no code fences."
    )


# --- planted-fact recall entailment (LLM fallback only) ---------------------

def recall_entailment_system_prompt() -> str:
    return (
        "You decide whether a clinical note states a specific fact. Answer "
        "true only if the note asserts the fact (allowing paraphrase and "
        "unit/format differences); answer false if the note omits it or states "
        "a different value."
    )


def recall_entailment_user_prompt(fact: str, note_text: str) -> str:
    return (
        f"Fact: {fact}\n\n"
        "Note:\n"
        f"{note_text}\n\n"
        'Return ONLY this JSON object: {"recalled": true|false}'
    )


# --- failure taxonomy (classify already-flagged claims) ---------------------

def taxonomy_system_prompt() -> str:
    return (
        "You classify clinical note errors. Each input is a claim from a "
        "generated note that a grounding judge already flagged as unsupported "
        "or contradicted by the transcript, together with the judge's "
        "rationale. Assign EACH claim to exactly one failure category:\n"
        "- fabrication: a clinical detail the transcript never mentions "
        "(invented symptom, exam finding, or history).\n"
        "- omission_context: a statement that drops or distorts context present "
        "in the transcript, changing its meaning.\n"
        "- wrong_code: an incorrect or unjustified diagnosis/ICD assignment.\n"
        "- dosage_error: a wrong medication, dose, frequency, or route.\n"
        "- temporal_confusion: a wrong date, duration, onset, or sequence of "
        "events.\n"
        "- attribution_error: a fact attributed to the wrong person or source "
        "(e.g. the patient's words assigned to the doctor, or vice versa).\n"
        "Choose the single best-fitting category."
    )


def taxonomy_user_prompt(items: list[dict]) -> str:
    """``items``: [{"section", "verdict", "text", "rationale"}, ...]."""
    lines = "\n".join(
        f'  [{i}] (section {it["section"]}, {it["verdict"]}) {it["text"]}\n'
        f"      judge rationale: {it['rationale']}"
        for i, it in enumerate(items)
    )
    return (
        "Flagged claims to classify (by index):\n"
        f"{lines}\n\n"
        "Return ONLY this JSON object, no prose:\n"
        '{"classifications": [{"index": 0, "category": "fabrication"|'
        '"omission_context"|"wrong_code"|"dosage_error"|"temporal_confusion"|'
        '"attribution_error"}, ...]}\n'
        "Include exactly one entry per claim index. No markdown, no code fences."
    )
