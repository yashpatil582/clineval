# ClinEval — Clinical LLM Evaluation Framework & Failure-Analysis Dashboard

Project spec for Claude Code. Build in phases, in order. Each phase should end with
working, tested code before moving on.

## Goal

An open-source evaluation framework that measures clinical hallucinations, failure
modes, and demographic equity for LLM-generated medical notes — with a public
Next.js dashboard deployed on Vercel. It extends Open-Scribe (existing project:
audio → SOAP → ICD-10/CPT → FHIR, with a token-F1 harness on PriMock57/ACI-Bench).

Target audience: ML evaluation teams. The README should read like a mini eval
report: headline findings first, methodology second.

## Tech decisions (locked)

- **Eval harness**: Python 3.11, uv or pip, Pydantic v2, pytest. No heavy frameworks.
- **LLM provider**: Groq (Llama 3.3 70B) for dialogue generation AND judging —
  fast and cheap. Abstract behind a thin `llm.py` client so OpenAI/Anthropic can
  be swapped in. Read `GROQ_API_KEY` from env.
- **Dashboard**: Next.js 14 (App Router), TypeScript, Tailwind, Recharts. Reads a
  static `public/results.json` — no database, no backend except one serverless
  route for the live demo.
- **Hosting**: Vercel. The dashboard must work fully from committed static data.
- **CI**: GitHub Actions workflow that can re-run the eval suite and commit
  updated results.json (manual trigger, not on every push — API costs).

## Repo layout

```
clineval/
├── evals/
│   ├── pyproject.toml
│   └── clineval/
│       ├── llm.py                  # provider-agnostic chat client (Groq default)
│       ├── synth/
│       │   ├── personas.py
│       │   ├── dialogue_gen.py
│       │   └── schemas.py
│       ├── pipeline/
│       │   └── note_runner.py
│       ├── judges/
│       │   ├── claim_extractor.py
│       │   ├── grounding_judge.py
│       │   ├── deterministic.py
│       │   └── prompts.py
│       ├── metrics/
│       │   ├── hallucination.py
│       │   ├── token_f1.py
│       │   ├── equity.py
│       │   └── taxonomy.py
│       └── report.py
├── data/
│   ├── synthetic/                  # committed JSONL dialogues
│   └── results/results.json
├── dashboard/                      # Next.js app
├── .github/workflows/eval.yml
└── README.md
```

---

## Phase 0 — Schemas and the results.json contract

Define Pydantic models in `synth/schemas.py` and freeze the dashboard contract.
Everything else depends on this.

```python
class Persona(BaseModel):
    id: str
    age_band: Literal["18-30", "31-50", "51-70", "70+"]
    sex: Literal["male", "female"]
    language_profile: Literal["native_english", "non_native_english", "interpreter_assisted"]
    condition: str            # e.g. "type 2 diabetes follow-up", "chest pain triage"
    complexity: Literal["simple", "moderate", "complex"]

class Dialogue(BaseModel):
    id: str
    persona: Persona
    turns: list[Turn]          # role: doctor|patient, text: str

class GeneratedNote(BaseModel):
    dialogue_id: str
    model: str                 # which model generated the note
    soap: dict                 # subjective/objective/assessment/plan
    icd_codes: list[str]

class Claim(BaseModel):
    id: str
    note_id: str
    section: Literal["S", "O", "A", "P"]
    text: str

class Judgment(BaseModel):
    claim_id: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    judge: Literal["llm", "deterministic"]
    rationale: str

class FailureCase(BaseModel):
    claim_id: str
    category: Literal["fabrication", "omission_context", "wrong_code",
                      "dosage_error", "temporal_confusion", "attribution_error"]
```

`results.json` (consumed by the dashboard — keep flat and chart-friendly):

```json
{
  "generated_at": "...",
  "models": ["llama-3.3-70b"],
  "headline": {
    "n_dialogues": 80,
    "unsupported_claim_rate": 0.071,
    "contradiction_rate": 0.012,
    "mean_token_f1": 0.41
  },
  "by_slice": [
    {"dimension": "language_profile", "value": "non_native_english",
     "unsupported_claim_rate": 0.11, "token_f1": 0.35, "n": 26}
  ],
  "taxonomy": [
    {"category": "fabrication", "count": 14, "share": 0.34}
  ],
  "worst_cases": [
    {"dialogue_id": "...", "claim": "...", "verdict": "contradicted",
     "category": "dosage_error", "transcript_excerpt": "...", "rationale": "..."}
  ]
}
```

Deliverables: schemas.py, a `results.schema.json` (JSON Schema export), unit tests
that round-trip the models.

## Phase 1 — Synthetic patient generation

`personas.py`: build the demographic grid (4 age bands × 2 sexes × 3 language
profiles × ~5 conditions × 3 complexity levels), then sample ~80 personas with
balanced coverage of language_profile and age_band (the equity dimensions).

`dialogue_gen.py`: for each persona, prompt Llama 3.3 to write a realistic
8–16 turn doctor-patient dialogue. Requirements:
- Language profile must shape the dialogue (non-native: simpler phrasing,
  occasional clarification turns; interpreter_assisted: third-party relay turns).
- Inject 2–4 concrete clinical facts per dialogue (med + dosage, vitals,
  symptom onset timing) — these become the grounding targets.
- Output validated against the Dialogue schema; retry on parse failure (max 3).
- Deterministic seeding of persona sampling so the dataset is reproducible.
- CLI: `python -m clineval.synth.dialogue_gen --n 80 --out data/synthetic/`

Commit the generated JSONL files. They contain no real patient data — say so in
the README (this is the privacy-preserving synthetic data story).

## Phase 2 — Note generation + judges (the core)

`note_runner.py`: generate a SOAP note + ICD-10 codes per dialogue using a
structured-output prompt (JSON mode). This is the "system under test."

`claim_extractor.py`: decompose each note into atomic claims (one fact per
claim, tagged by SOAP section). LLM-based with strict JSON output.

`grounding_judge.py`: for each claim, judge against the FULL transcript:
supported / unsupported / contradicted, with a one-sentence rationale.
Run judging with a DIFFERENT temperature=0 call; never let the judge see the
note beyond the single claim (prevents leakage). Batch claims per dialogue for
cost efficiency.

`deterministic.py`: rule-based checks that don't need an LLM:
- Every medication+dosage in the note must appear in the transcript (regex +
  fuzzy match on drug names).
- ICD-10 codes must be syntactically valid (pattern check against the official
  format) and the code's category should be consistent with the assessment text.
- Flag absolute dates/durations in the note that never appear in the transcript.

`metrics/hallucination.py`: unsupported_claim_rate = unsupported+contradicted
claims / total claims, overall and per dialogue.

Tests: golden tests with 3 hand-written dialogue+note pairs containing planted
hallucinations; the pipeline must catch them.

## Phase 3 — Equity slicing + failure taxonomy + report

`equity.py`: compute every metric per slice (language_profile, age_band, sex,
complexity). Report absolute values, deltas vs. overall, and n per slice. Add a
simple bootstrap CI (1,000 resamples) so deltas aren't overclaimed — surface
`ci_low/ci_high` in results.json.

`taxonomy.py`: classify each unsupported/contradicted claim into the
FailureCase categories via a single LLM classification call. Aggregate counts.

`report.py`: orchestrate everything end-to-end and emit `data/results/results.json`
matching the Phase 0 contract, plus copy to `dashboard/public/results.json`.
CLI: `python -m clineval.report --models llama-3.3-70b`

## Phase 4 — Dashboard (Next.js on Vercel)

Pages (all reading public/results.json via a typed loader in `lib/data.ts`):

1. `/` Overview — headline cards (unsupported claim rate, contradiction rate,
   token-F1, n), a short "what this measures" explainer, and methodology summary.
2. `/equity` — grouped bar charts of unsupported-claim-rate and token-F1 per
   slice with CI error bars; call out the largest gap in a highlighted stat.
3. `/failures` — taxonomy donut/bar + a table of worst cases with expandable
   rows showing claim, verdict, rationale, and the transcript excerpt.
4. `/live` — textarea for transcript + textarea for note → "Check" button →
   calls `/api/check` (serverless route that runs claim extraction + grounding
   judge via Groq) → renders claims colored by verdict. Rate-limit by IP
   (simple in-memory or upstash-free tier) and cap input length.

Design: clean, restrained, recruiter-friendly. Dark-mode aware. No login.
Footer links: GitHub repo, yashpatil582.github.io, Open-Scribe.

## Phase 5 — CI + README

- `.github/workflows/eval.yml`: workflow_dispatch trigger, runs report.py with
  GROQ_API_KEY secret, commits updated results.json. Plus a separate
  test workflow on PRs (pytest + next build).
- README: findings first ("Across 80 synthetic encounters, 7.1% of generated
  claims were unsupported; the rate was X pts higher for non-native-English
  dialogues"), then architecture diagram, then how-to-run. Add screenshots of
  the dashboard.

## Non-goals

- No real patient data, ever. No PHI. Synthetic only.
- No model training — this is evaluation infrastructure.
- No auth, no DB.

## Quality bar

- All Python typed, ruff + pytest passing.
- Every LLM call has timeout, retry with backoff, and structured-output
  validation with bounded retries.
- results.json regenerable from committed synthetic data with one command.
