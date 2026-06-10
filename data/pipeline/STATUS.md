# Phase 2 pipeline — partial run status

Generated from the v2 synthetic dialogues (seed=42). This is a **partial** run:
the Groq on-demand tier caps at 100k tokens/day, which was exhausted partway
through grounding.

| stage          | coverage      | notes                                        |
|----------------|---------------|----------------------------------------------|
| notes          | 80 / 80       | SOAP + ICD-10 per dialogue                   |
| claims         | 80 / 80 (904) | atomic SOAP-tagged claims                    |
| grounding      | **26 / 80**   | stopped at the daily token cap               |
| deterministic  | 80 / 80       | rule-based, no LLM                           |
| recall         | 80 / 80       | **deterministic-only** (LLM fallback off)    |
| hallucination  | over 26       | computed on the grounded dialogues           |

## Headline (partial)

- unsupported_claim_rate = **0.059** (16 unsupported + 1 contradicted / 287 claims, 26 dialogues)
- contradiction_rate = **0.003**
- planted_fact_recall = **0.656** (143 / 218 facts) — a *lower bound*; this is
  deterministic-only, so paraphrased facts the LLM fallback would catch are
  counted as misses.
- deterministic findings = **65** on 80 notes
  (wrong_code 27, dosage_error 19, temporal_confusion 19)

## Finishing the full N=80 run

Grounding resume is count-based and self-correcting:

```
python -m clineval.judges.grounding_judge --out data/pipeline/ --resume   # ~54 left
python -m clineval.metrics.recall          --out data/pipeline/ --resume   # add LLM fallback
python -m clineval.metrics.hallucination   --out data/pipeline/
```

Needs Groq quota beyond the 100k/day on-demand cap (Dev tier or multi-day resume).
