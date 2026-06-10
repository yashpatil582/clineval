# Phase 2/3 pipeline — complete run status

Generated from the v2 synthetic dialogues (seed=42). This is the **complete
N=80 run**. Grounding originally stalled at 26/80 when the first Groq org hit
its 100k tokens/day (TPD) cap; it was finished to full coverage on a fresh-org
key. All metric stages are now computed over the full 80 dialogues.

| stage          | coverage       | notes                                        |
|----------------|----------------|----------------------------------------------|
| notes          | 80 / 80        | SOAP + ICD-10 per dialogue                    |
| claims         | 80 / 80 (904)  | atomic SOAP-tagged claims                     |
| grounding      | **80 / 80**    | 904 / 904 claims judged                       |
| deterministic  | 80 / 80        | rule-based, no LLM                            |
| recall         | 80 / 80        | **hybrid** (deterministic + LLM fallback)     |
| taxonomy       | 52 / 52        | every flagged claim classified                |
| hallucination  | over 80        | computed on all grounded dialogues            |

## Headline (full N=80)

- unsupported_claim_rate = **0.0575** (51 unsupported + 1 contradicted / 904 claims)
- contradiction_rate = **0.0011** (1 / 904)
- planted_fact_recall = **0.986** (215 / 218 facts) — hybrid; see note below
- deterministic findings = **65** on 80 notes
  (wrong_code 27, temporal_confusion 19, dosage_error 19)
- failure taxonomy (52 flagged claims): fabrication 39, omission_context 10,
  wrong_code 2, temporal_confusion 1

## Recall: deterministic lower bound vs hybrid validation

The deterministic-only pass recalled **143 / 218 = 0.656** — a *lower bound*,
because it scores paraphrased facts (different wording / units) as misses. The
hybrid pass adds an LLM entailment check on each of the 75 deterministic misses:
**72 were genuine paraphrases**, lifting recall to **215 / 218 = 0.986**
(by method: 143 deterministic + 72 LLM). The 0.656 → 0.986 move is the LLM
fallback *validating* facts the deterministic matcher couldn't see — not a change
of metric or target.

## Regenerating

`results.json` is a pure offline recompute from the committed pipeline artifacts
(no LLM):

```
python -m clineval.report --models llama-3.3-70b-versatile   # -> data/results/ + dashboard/public/
```

Re-running the LLM stages (grounding / recall fallback / taxonomy) needs Groq
quota; all are resumable (count-based) — see each module's `--resume`. TPD is a
per-organization daily cap, so a new key on the *same* org does not reset it.
