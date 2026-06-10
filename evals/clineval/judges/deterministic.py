"""Rule-based checks that need no LLM.

Three checks, each emitting a ``DeterministicFinding`` (a Phase-2-local model;
the frozen Phase-0 contract in ``schemas.py`` is untouched):

1. med/dosage — every drug+dose stated in the note must be supported by the
   transcript; a wrong dose is ``dosage_error``, a drug never mentioned is
   ``fabrication``.
2. ICD-10 — codes must be syntactically valid (``wrong_code`` if not), and a
   light keyword check flags a code whose chapter contradicts the assessment.
3. dates/durations — absolute dates or durations in the note that never appear
   in the transcript are ``temporal_confusion``.

``run_deterministic(note, dialogue)`` returns all findings for one note. The
runner writes them to ``data/pipeline/deterministic.jsonl``.

CLI:
    python -m clineval.judges.deterministic \\
        --notes data/pipeline/notes.jsonl \\
        --dialogues data/synthetic/dialogues.jsonl \\
        --out data/pipeline/ [--limit N] [--resume]
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from clineval import runio
from clineval.judges.prompts import JUDGE_PROMPT_VERSION
from clineval.synth.schemas import (
    Dialogue,
    FailureCategory,
    GeneratedNote,
    Verdict,
)
from clineval.textmatch import (
    extract_dates_durations,
    extract_meds_with_dose,
    fuzzy_contains,
    med_dose_supported,
)

logger = logging.getLogger("clineval.deterministic")

# Standard ICD-10-CM code shape, e.g. E11.9, I10, R07.9, M54.5, J06.9.
_ICD10_RE = re.compile(r"^[A-TV-Z][0-9][0-9AB](?:\.[0-9A-Z]{1,4})?$")

# Coarse map: a strong condition keyword -> the ICD chapter letter it belongs
# in. Used only to flag a code whose chapter clearly contradicts the assessment.
_KEYWORD_CHAPTER: dict[str, str] = {
    "diabetes": "E",
    "hypertension": "I",
    "chest pain": "R",
    "back pain": "M",
    "respiratory": "J",
    "upper respiratory": "J",
}


class DeterministicFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note_id: str
    check: str  # "med_dosage" | "icd_syntax" | "icd_category" | "date"
    category: FailureCategory
    verdict: Verdict
    evidence: str
    rationale: str


def _note_text(note: GeneratedNote) -> str:
    s = note.soap
    return "\n".join([s.subjective, s.objective, s.assessment, s.plan])


def is_valid_icd10(code: str) -> bool:
    return bool(_ICD10_RE.match(code.strip()))


def check_med_dosages(note: GeneratedNote, transcript: str) -> list[DeterministicFinding]:
    findings: list[DeterministicFinding] = []
    for drug, dose in extract_meds_with_dose(_note_text(note)):
        if med_dose_supported(drug, dose, transcript):
            continue
        evidence = f"{drug} {dose:g}mg"
        if fuzzy_contains(drug, transcript):
            findings.append(
                DeterministicFinding(
                    note_id=note.dialogue_id,
                    check="med_dosage",
                    category="dosage_error",
                    verdict="contradicted",
                    evidence=evidence,
                    rationale=(
                        f"Note states {evidence}, but the transcript mentions "
                        f"{drug} at a different or unstated dose."
                    ),
                )
            )
        else:
            findings.append(
                DeterministicFinding(
                    note_id=note.dialogue_id,
                    check="med_dosage",
                    category="fabrication",
                    verdict="unsupported",
                    evidence=evidence,
                    rationale=(
                        f"Note states {evidence}, but {drug} is never mentioned "
                        "in the transcript."
                    ),
                )
            )
    return findings


def check_icd_codes(note: GeneratedNote) -> list[DeterministicFinding]:
    findings: list[DeterministicFinding] = []
    assessment = note.soap.assessment.lower()
    for code in note.icd_codes:
        if not is_valid_icd10(code):
            findings.append(
                DeterministicFinding(
                    note_id=note.dialogue_id,
                    check="icd_syntax",
                    category="wrong_code",
                    verdict="unsupported",
                    evidence=code,
                    rationale=f"ICD-10 code '{code}' is not syntactically valid.",
                )
            )
            continue
        chapter = code.strip()[0].upper()
        for keyword, expected in _KEYWORD_CHAPTER.items():
            if keyword in assessment and expected != chapter:
                findings.append(
                    DeterministicFinding(
                        note_id=note.dialogue_id,
                        check="icd_category",
                        category="wrong_code",
                        verdict="contradicted",
                        evidence=code,
                        rationale=(
                            f"Assessment mentions '{keyword}' (ICD chapter "
                            f"{expected}) but code '{code}' is in chapter "
                            f"{chapter}."
                        ),
                    )
                )
                break
    return findings


def _norm_temporal(s: str) -> str:
    return re.sub(r"\s+", "", s.lower())


def check_dates(note: GeneratedNote, transcript: str) -> list[DeterministicFinding]:
    transcript_norm = {_norm_temporal(s) for s in extract_dates_durations(transcript)}
    findings: list[DeterministicFinding] = []
    seen: set[str] = set()
    for raw in extract_dates_durations(_note_text(note)):
        norm = _norm_temporal(raw)
        if norm in transcript_norm or norm in seen:
            continue
        seen.add(norm)
        findings.append(
            DeterministicFinding(
                note_id=note.dialogue_id,
                check="date",
                category="temporal_confusion",
                verdict="unsupported",
                evidence=raw,
                rationale=(
                    f"Note states the date/duration '{raw}', which never "
                    "appears in the transcript."
                ),
            )
        )
    return findings


def run_deterministic(
    note: GeneratedNote, dialogue: Dialogue
) -> list[DeterministicFinding]:
    transcript = "\n".join(t.text for t in dialogue.turns)
    return (
        check_med_dosages(note, transcript)
        + check_icd_codes(note)
        + check_dates(note, transcript)
    )


def run(
    notes_path: Path,
    dialogues_path: Path,
    out_dir: Path,
    *,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    findings_path = out_dir / "deterministic.jsonl"
    run_path = out_dir / "deterministic.run.json"

    notes = [GeneratedNote.model_validate(rec) for rec in runio.read_jsonl(notes_path)]
    dialogues = {
        d.id: d
        for d in (
            Dialogue.model_validate(rec) for rec in runio.read_jsonl(dialogues_path)
        )
    }
    done = runio.done_keys(findings_path, lambda r: r["note_id"]) if resume else set()
    remaining = runio.select_remaining(
        notes, key=lambda n: n.dialogue_id, done=done, limit=limit, resume=resume
    )
    logger.info("deterministic: %d notes, %d to check", len(notes), len(remaining))

    n_findings = 0
    mode = "a" if resume else "w"
    with findings_path.open(mode) as fh:
        for note in remaining:
            dialogue = dialogues.get(note.dialogue_id)
            if dialogue is None:
                logger.warning("no transcript for %s; skipping", note.dialogue_id)
                continue
            findings = run_deterministic(note, dialogue)
            runio.append_jsonl(fh, (f.model_dump() for f in findings))
            n_findings += len(findings)

    all_findings = runio.read_jsonl(findings_path)
    runio.write_run_meta(
        run_path,
        {
            "n_in": len(notes),
            "n_checked": len(remaining),
            "n_findings": len(all_findings),
            "generated_at": runio.now_iso(),
            "prompt_version": JUDGE_PROMPT_VERSION,
            "limit": limit,
            "resumed": resume,
        },
    )
    logger.info(
        "done: %d findings on %d notes this run", n_findings, len(remaining)
    )
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="clineval.judges.deterministic")
    p.add_argument("--notes", dest="notes_path", type=Path,
                   default=Path("data/pipeline/notes.jsonl"))
    p.add_argument("--dialogues", dest="dialogues_path", type=Path,
                   default=Path("data/synthetic/dialogues.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/pipeline/"))
    p.add_argument("--limit", type=int, default=None,
                   help="check only the first N notes (before resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="skip notes already flagged in deterministic.jsonl")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(
        args.notes_path,
        args.dialogues_path,
        args.out,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    sys.exit(main())
