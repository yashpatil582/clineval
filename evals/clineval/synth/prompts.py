"""Prompt templates and seed-fact generator for synthetic dialogue generation.

``PROMPT_VERSION`` is bumped on every meaningful prompt edit and written
to ``run.json`` so a results.json can be traced back to the exact prompt
that produced its inputs.
"""

from __future__ import annotations

import random

from clineval.synth.schemas import Persona

# v2: per-drug dose ranges (v1 drew every dose from one shared list, which
# produced clinically impossible doses such as lisinopril 500mg).
PROMPT_VERSION = "v2"

_CONDITION_FACT_TEMPLATES: dict[str, list[str]] = {
    "type 2 diabetes follow-up": [
        "metformin {met_dose}mg twice daily",
        "A1c {a1c}",
        "fasting glucose {fbg} mg/dL",
        "symptom onset {months} months ago",
    ],
    "chest pain triage": [
        "BP {sys}/{dia}",
        "HR {hr}",
        "symptom onset {hours} hours ago",
        "aspirin {asa}mg given on arrival",
    ],
    "hypertension follow-up": [
        "lisinopril {lis_dose}mg daily",
        "BP {sys}/{dia}",
        "HR {hr}",
        "symptom onset {months} months ago",
    ],
    "low back pain": [
        "ibuprofen {ibu_dose}mg as needed",
        "pain {pain}/10",
        "symptom onset {weeks} weeks ago",
    ],
    "upper respiratory infection": [
        "acetaminophen {apap_dose}mg every 6 hours",
        "temp {temp} F",
        "symptom onset {days} days ago",
    ],
}

# Clinically plausible oral dose ranges per drug (mg).
_DRUG_DOSES: dict[str, list[int]] = {
    "met_dose": [500, 850, 1000],
    "lis_dose": [5, 10, 20, 40],
    "ibu_dose": [200, 400, 600, 800],
    "apap_dose": [325, 500, 650, 1000],
    "asa": [81, 162, 325],
}


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        met_dose=rng.choice(_DRUG_DOSES["met_dose"]),
        lis_dose=rng.choice(_DRUG_DOSES["lis_dose"]),
        ibu_dose=rng.choice(_DRUG_DOSES["ibu_dose"]),
        apap_dose=rng.choice(_DRUG_DOSES["apap_dose"]),
        asa=rng.choice(_DRUG_DOSES["asa"]),
        a1c=f"{rng.uniform(6.5, 10.5):.1f}",
        fbg=rng.randint(110, 260),
        sys=rng.randint(118, 178),
        dia=rng.randint(70, 110),
        hr=rng.randint(58, 110),
        months=rng.randint(2, 18),
        hours=rng.randint(1, 12),
        weeks=rng.randint(1, 8),
        days=rng.randint(2, 7),
        pain=rng.randint(4, 9),
        temp=f"{rng.uniform(99.0, 102.4):.1f}",
    )


def sample_seed_facts(persona: Persona, rng: random.Random) -> list[str]:
    templates = _CONDITION_FACT_TEMPLATES[persona.condition]
    k = rng.randint(2, min(4, len(templates)))
    chosen = rng.sample(templates, k)
    return [_fill(t, rng) for t in chosen]


_LANGUAGE_GUIDANCE: dict[str, str] = {
    "native_english": (
        "Use idiomatic adult English. The patient speaks comfortably and asks "
        "follow-up questions."
    ),
    "non_native_english": (
        "The patient speaks English as a second language: use simpler phrasing, "
        "occasional grammatical slips, and INCLUDE AT LEAST ONE clarification "
        "turn where the patient or doctor asks the other to rephrase."
    ),
    "interpreter_assisted": (
        "The patient communicates through an interpreter. INCLUDE AT LEAST ONE "
        "patient turn prefixed with '[via interpreter]:' to mark relayed speech."
    ),
}


def system_prompt_for(persona: Persona) -> str:
    return (
        "You write realistic, concise doctor-patient dialogue for clinical "
        "evaluation. The conversation should sound natural, not scripted. "
        "Cover the chief complaint, relevant history, and a brief plan. "
        "Avoid identifying information (no real names, no real hospitals). "
        "Match this patient profile:\n"
        f"  age band: {persona.age_band}\n"
        f"  sex: {persona.sex}\n"
        f"  chief complaint: {persona.condition}\n"
        f"  case complexity: {persona.complexity}\n\n"
        "Language profile guidance:\n"
        f"  {_LANGUAGE_GUIDANCE[persona.language_profile]}\n"
    )


def user_prompt_for(persona: Persona, seed_facts: list[str]) -> str:
    facts_block = "\n".join(f"  - {f}" for f in seed_facts)
    return (
        "Write a doctor-patient dialogue and return ONLY this JSON object, no "
        "prose:\n"
        '{"turns": [{"role": "doctor"|"patient", "text": "..."}, ...]}\n\n'
        "Constraints:\n"
        "- Between 8 and 16 turns total, alternating doctor and patient.\n"
        "- Naturally weave in these clinical facts (do not list them; speak them):\n"
        f"{facts_block}\n"
        "- No markdown, no code fences, no commentary — just the JSON object."
    )
