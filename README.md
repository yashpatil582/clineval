# ClinEval — clinical LLM evaluation

Measuring **hallucination, failure modes, and demographic equity** in LLM-generated
medical notes. ClinEval turns synthetic doctor–patient dialogues into SOAP notes, breaks
each note into atomic claims, grounds every claim against the transcript, and slices the
results by patient demographics — with a public dashboard for the findings.

**[▶ Live dashboard](https://dashboard-three-kappa-58.vercel.app)** ·
MIT licensed · synthetic data only, no PHI

[![dashboard overview](docs/screenshots/overview.png)](https://dashboard-three-kappa-58.vercel.app)

---

## Findings

Across **80 synthetic encounters / 904 atomic claims** judged against their transcripts
(system under test: Llama 3.3 70B):

| metric | value | |
|---|---|---|
| Unsupported-claim rate | **5.75%** | unsupported + contradicted ÷ claims |
| Contradiction rate | **0.11%** | directly contradicted ÷ claims |
| Planted-fact recall | **0.986** | seeded facts recovered (hybrid; see below) |
| Deterministic findings | **65** | rule-based violations, no LLM |

### 1. The equity gap is in *language profile*, and it survives the CIs

Unsupported-claim rate by patient language profile:

| slice | rate | 95% CI | claims |
|---|---|---|---|
| **non-native English** | **9.7%** | 5.9 – 13.9% | 237 |
| native English | 5.8% | 3.6 – 8.3% | 347 |
| **interpreter-assisted** | **2.8%** | 1.2 – 5.0% | 320 |

The non-native vs interpreter-assisted gap is **6.9 points**, and the two **95% cluster
bootstrap CIs do not overlap** (non-native low 5.9% > interpreter-assisted high 5.0%) —
so it is unlikely to be noise. By contrast, **age band, sex, and complexity are flat**:
every slice sits ~5.2–6.5% with overlapping CIs. The signal is specifically about how the
*conversation* is mediated, not who the patient is.

> Why plausible: interpreter-assisted dialogues relay facts in clean, explicit
> third-party restatements that are easy to ground; non-native dialogues carry more
> implicit/under-specified phrasing the note-writer "fills in," producing unsupported
> claims. The harness surfaces the gap; it does not explain it — that is a hypothesis.

[![equity breakdown](docs/screenshots/equity.png)](https://dashboard-three-kappa-58.vercel.app/equity)

### 2. Recall is a hybrid measurement, reported honestly

Each dialogue has 2–4 deliberately seeded clinical facts (med + dose, vitals, onset
timing). Recall of those facts:

- **Deterministic-only matcher: 143 / 218 = 0.656.** This is a *lower bound* — it scores
  paraphrased facts (different wording or units) as misses.
- **Hybrid: 215 / 218 = 0.986.** An LLM entailment check runs only on the 75 deterministic
  misses; **72 turned out to be genuine paraphrases**, 3 were true misses.

The `0.656 → 0.986` jump is the LLM *validating* facts the string matcher couldn't see —
not a moved goalpost. Both numbers are reported so the deterministic floor stays visible.

### 3. Where notes go wrong

Of the 52 flagged claims, **fabrication dominates (39, 75%)** — the note asserts a
diagnosis, finding, or plan the transcript never establishes — followed by
omission-of-context (10). The separate rule-based pass flags 65 violations the LLM judge
isn't asked to look for: wrong/invalid ICD codes (27), dangling dates (19), and
dose mismatches (19).

[![failure taxonomy](docs/screenshots/failures.png)](https://dashboard-three-kappa-58.vercel.app/failures)

---

## Can you trust the judge?

The headline numbers are only as good as the grounding judge, so it is validated three
ways:

- **Golden plants caught live (2/2).** Hand-written note pairs with planted
  hallucinations: a doubled metformin dose (caught by *both* the deterministic med-check
  and the LLM judge) and a fabricated exam finding ("bilateral lower-extremity edema")
  that is deterministically invisible and **only** the LLM judge catches. Both are
  asserted in [`evals/tests/test_golden.py`](evals/tests/test_golden.py); a third
  temporal/ICD plant is asserted offline.
- **Stratified hand-audit (20/26).** A hand audit of a verdict-stratified 26-claim sample
  (13 supported + 13 flagged) found **20/26 agreement, with every disagreement an
  over-strict judge call — the judge never accepted a fabricated claim**
  ([full audit](data/audit/hand_audit.md)). Because the errors are one-directional
  (conservative), the headline unsupported-claim rate is an **upper bound**. Balancing the
  sample by verdict matters: a uniform 26/904 draw would contain only ~1 flagged claim, so
  it would re-validate the supported side only — the exact blind spot the prior v1
  smoke-pass (26/26 supported-side) hit before its flagged claims surfaced the bugs that
  drove the v2 dataset regeneration.
- **No leakage by construction.** The judge sees the transcript and a single claim's
  text — never the rest of the note — so a verdict can't leak from note structure. It
  runs at temperature 0.

---

## Architecture

```mermaid
flowchart LR
  P[personas.py<br/>demographic grid] --> D[dialogue_gen.py<br/>synthetic dialogues]
  D --> N[note_runner.py<br/>SOAP + ICD  ·  system under test]
  N --> C[claim_extractor.py<br/>atomic claims]
  C --> G[grounding_judge.py<br/>supported / unsupported / contradicted]
  C --> R[deterministic.py<br/>med · ICD · date rules]
  G --> M[metrics:<br/>hallucination · equity · recall · taxonomy]
  R --> M
  M --> J[report.py → results.json]
  J --> W[Next.js dashboard]
```

- **Eval harness** (`evals/`) — Python 3.11, Pydantic v2, pytest. LLM access sits behind a
  thin provider-agnostic client ([`evals/clineval/llm.py`](evals/clineval/llm.py),
  Groq/Llama by default, swappable). Every LLM call has a timeout, bounded retries, and
  structured-output validation.
- **`results.json` contract** — a flat, chart-friendly document validated by a committed
  JSON Schema. `report.py` is a **pure offline aggregator**: it recomputes the whole file
  from committed pipeline artifacts with **no LLM calls**, so the results are reproducible
  on a clean checkout.
- **Dashboard** (`dashboard/`) — Next.js 14 + Tailwind + Recharts, deployed on Vercel. It
  reads the static `results.json`; the only server code is one hardened `/api/check`
  serverless route for the live demo. See [`dashboard/README.md`](dashboard/README.md).

---

## Limitations

- **Synthetic data only.** Every dialogue is generated — no PHI, no real patients, ever.
  This is the privacy-preserving design, but findings transfer to real transcripts only
  as far as the synthetic distribution matches them.
- **Single system under test.** One note-writer model (Llama 3.3 70B). The rates are a
  property of *this* model on *this* data, not LLM medical scribing in general.
- **Single judge family.** Generator and judge share a model family; a fully independent
  judge (different vendor) would harden the numbers further.
- **Claims are judged independently.** Each claim is grounded in isolation, which misses
  cross-claim presupposition. Example from the run: the note's claim *"Order EKG to rule
  out myocardial infarction"* is flagged **unsupported** because the transcript only says
  *"we'll do an EKG and some blood work"* — the "rule out MI" purpose is established in
  *other* turns/claims about cardiac concern, but the judge never sees them together. The
  verdict is locally correct and globally too strict; independent judging trades some
  precision for zero cross-claim leakage.
- **CIs are cluster-level.** Bootstrap resamples whole dialogues (1,000 resamples), so
  intra-dialogue claim correlation is respected; overlapping intervals are treated as "no
  robust gap."

---

## Run it

### Reproduce the results (no API key)

`report.py` rebuilds `results.json` from the committed pipeline artifacts — no LLM, fully
offline:

```bash
cd evals && pip install -e ".[dev]" && cd ..
python -m clineval.report --models llama-3.3-70b-versatile
# writes data/results/results.json and dashboard/public/results.json
```

### Regenerate from scratch (needs `GROQ_API_KEY`)

Copy `.env.example` → `.env`, add your key, then run the pipeline over the committed
synthetic dialogues (note generation → claims → grounding → deterministic → taxonomy →
recall). Every stage is resumable via `--resume`; see
[`data/pipeline/STATUS.md`](data/pipeline/STATUS.md) for the exact chain and the
per-organization Groq token-cap note. This is also wired up as a manual
`workflow_dispatch` job in [`.github/workflows/eval.yml`](.github/workflows/eval.yml).

### Run the dashboard

```bash
cd dashboard
npm install
npm run dev      # http://localhost:3000
```

The static pages render from `public/results.json` (the offline command above produces
it). The `/live` demo route additionally needs `GROQ_API_KEY` in `.env.local` — see
[`dashboard/README.md`](dashboard/README.md) (incl. an env-precedence gotcha).

---

## Repo layout

```
evals/        Python eval harness — synth, pipeline, judges, metrics, report.py
data/
  synthetic/  committed synthetic dialogues + seeded facts (no PHI)
  pipeline/   intermediate artifacts (notes, claims, judgments, …) + STATUS.md
  results/    results.json + results.schema.json (the dashboard contract)
  audit/      stratified hand-audit of the grounding judge
dashboard/    Next.js 14 dashboard (Vercel)
docs/         screenshots
.github/      CI (PR: ruff + pytest + next build) and manual eval workflow
```

## CI

- **`ci.yml`** runs on every PR: `ruff check` + `pytest` for the harness (live-API
  integration tests auto-skip) and `next build` for the dashboard.
- **`eval.yml`** is `workflow_dispatch`-only (it can spend Groq quota): it recomputes
  `results.json` and, optionally, re-runs the full LLM pipeline first.

## Built on

Extends **[Open-Scribe](https://github.com/yashpatil582)** (audio → SOAP →
ICD-10/CPT → FHIR). Portfolio: **[yashpatil582.github.io](https://yashpatil582.github.io)**.

## License

[MIT](LICENSE) © 2026 Yash Patil
