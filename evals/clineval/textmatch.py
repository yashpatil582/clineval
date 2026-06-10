"""Shared text-normalization and fuzzy-matching helpers.

Used by the deterministic judge (``judges/deterministic.py``) and the
planted-fact recall metric (``metrics/recall.py``). Pure stdlib (``re`` +
``difflib``) — no extra dependency, which keeps the spec's "regex + fuzzy
match on drug names" requirement framework-free.

The synthetic data uses a closed set of five conditions, so the drug
vocabulary is small and known; we still fuzzy-match so the system-under-test
can spell/capitalize freely (and use common brand names) without breaking the
deterministic check.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

KNOWN_DRUGS: frozenset[str] = frozenset(
    {"metformin", "lisinopril", "aspirin", "ibuprofen", "acetaminophen"}
)

# Common brand/synonyms mapped to the generic names above.
_DRUG_SYNONYMS: dict[str, str] = {
    "asa": "aspirin",
    "tylenol": "acetaminophen",
    "paracetamol": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "glucophage": "metformin",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
}

# Tokens that carry no identifying signal for planted-fact recall matching.
_FACT_STOPWORDS: frozenset[str] = frozenset(
    {
        "twice", "daily", "every", "ago", "given", "on", "arrival", "as",
        "needed", "the", "of", "and", "or", "mg", "hours", "hour", "per",
        "day", "days", "times", "with", "for",
    }
)

_WORD_RE = re.compile(r"[a-z]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
# Sentence-level scan: each token is either a dose ("500 mg") or a word. We
# walk a sentence left-to-right carrying the most-recent known drug forward, so
# a titration sentence ("lisinopril ... 10mg ... 20mg ... 500mg") attaches every
# dose to its drug, while a later drug name still takes over for its own doses.
_SCAN_RE = re.compile(r"(?P<dose>\d+(?:\.\d+)?)\s*mg|(?P<word>[A-Za-z]+)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"[.?!\n]")
_DURATION_RE = re.compile(
    r"\b\d+\s*(?:day|days|week|weeks|month|months|year|years|hour|hours)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}"
    r"|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def fuzzy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def normalize_drug(name: str) -> str:
    n = name.strip().lower()
    return _DRUG_SYNONYMS.get(n, n)


def match_known_drug(word: str, threshold: float = 0.85) -> str | None:
    """Return the canonical drug name for ``word`` (after synonym + fuzzy
    matching), or ``None`` if it is not one of the known drugs."""
    norm = normalize_drug(word)
    if norm in KNOWN_DRUGS:
        return norm
    best = max(KNOWN_DRUGS, key=lambda d: fuzzy_ratio(norm, d))
    return best if fuzzy_ratio(norm, best) >= threshold else None


def numbers_in(text: str) -> list[str]:
    return _NUMBER_RE.findall(text)


def extract_meds_with_dose(text: str) -> list[tuple[str, float]]:
    """Extract ``(canonical_drug, dose_mg)`` pairs for known drugs in ``text``.

    Within each sentence the most-recent known drug is carried forward, so a
    dose-titration sentence ("lisinopril ... increased to 20mg ... up to 500mg")
    attaches all three doses to lisinopril, while a connector between drug and
    dose ("metformin to 1000 mg") still matches. Carry-forward is reset at
    sentence boundaries so an unrelated later dose does not bind to an earlier
    drug.
    """
    out: list[tuple[str, float]] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        current: str | None = None
        for m in _SCAN_RE.finditer(sentence):
            dose = m.group("dose")
            if dose is not None:
                if current is not None:
                    out.append((current, float(dose)))
            else:
                matched = match_known_drug(m.group("word"))
                if matched is not None:
                    current = matched
    return out


def med_dose_supported(drug: str, dose: float, transcript: str) -> bool:
    """True if the transcript mentions ``drug`` at (approximately) ``dose`` mg."""
    return any(
        t_drug == drug and abs(t_dose - dose) < 0.5
        for t_drug, t_dose in extract_meds_with_dose(transcript)
    )


def extract_dates_durations(text: str) -> list[str]:
    """Absolute dates and explicit durations (e.g. ``3 weeks``, ``Jan 5``)."""
    found = [m.group(0).strip() for m in _DURATION_RE.finditer(text)]
    found += [m.group(0).strip() for m in _DATE_RE.finditer(text)]
    return found


def fuzzy_contains(needle: str, haystack: str, threshold: float = 0.85) -> bool:
    """True if ``needle`` (a short word/phrase) appears in ``haystack``,
    exactly as a substring or fuzzily against a single token."""
    nlc = needle.lower()
    if nlc in haystack.lower():
        return True
    return any(
        fuzzy_ratio(nlc, tok) >= threshold for tok in _WORD_RE.findall(haystack.lower())
    )


def fact_recalled(fact: str, text: str) -> bool:
    """Deterministic check that a seed fact is captured in ``text``.

    A fact is recalled when every numeric token in it appears in ``text`` and
    at least one of its salient (non-stopword) alpha tokens fuzzily appears.
    Used as the cheap first pass of the hybrid recall metric.
    """
    text_nums = set(numbers_in(text))
    if not all(n in text_nums for n in numbers_in(fact)):
        return False
    salient = [
        w
        for w in _WORD_RE.findall(fact.lower())
        if len(w) >= 2 and w not in _FACT_STOPWORDS
    ]
    if not salient:
        return True
    return any(fuzzy_contains(w, text) for w in salient)
