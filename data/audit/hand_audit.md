# Hand-audit of the grounding judge

The grounding judge (Llama 3.3 70B, temperature 0) decides whether each atomic claim
in a generated note is `supported` / `unsupported` / `contradicted` against the full
transcript. Automated metrics are only trustworthy if the judge agrees with a human,
so we periodically hand-audit a sample of its verdicts.

## Sampling — stratified by verdict, not uniform

`hand_audit.csv` is produced by
[`evals/scripts/make_audit_sample.py`](../../evals/scripts/make_audit_sample.py)
(fixed seed → reproducible). It draws **26 claims, balanced by verdict**:

- **13 supported** claims sampled at random from the supported pool, and
- **13 flagged** claims sampled at random from the 52 unsupported/contradicted claims.

A *uniform* sample of 26 of the 904 claims would contain only ~1 flagged claim
(52/904 ≈ 5.7% are flagged), so it would effectively re-validate the supported side
only. That is exactly the blind spot the v1 smoke-pass audit hit (see below). The
balanced draw forces the audit to exercise the failure side, where the judge's
decisions actually matter.

Each row carries the claim, the most-overlapping transcript turn, and the judge's
verdict + rationale. The auditor fills the `human_verdict` and `agree` columns; the
agreement rate is `mean(agree)`.

## v2 audit

Run over the full N=80 v2 dataset (`hand_audit.csv`, one human auditor).

- **Verdict agreement: 20 / 26** — **13/13 on the supported stratum**, **7/13 on the
  flagged stratum**.
- **All 6 disagreements are judge-too-strict calls.** Every one is a claim the judge
  marked `unsupported` that the auditor read as supported — typically a definitional
  implication or a meta-claim, e.g.:
  - definitional: "daily lisinopril → patient has hypertension"; "2-day symptom onset →
    acute illness";
  - meta-claim: "no objective findings reported" when the encounter contained no exam.

  Critically, **no disagreement involved the judge accepting a fabrication** — the judge
  never called an unsupported claim supported. The errors are one-directional
  (conservative), so the headline unsupported-claim rate is best read as an **upper-bound
  estimate**: the true rate is, if anything, lower.
- **Documented judge inconsistency.** The same claim type — "patient has hypertension" —
  was ruled `supported` in `d-038` but `unsupported` in `d-216` on comparable evidence.
  Verdict stability across equivalent claims is a known weak spot.
- **Second unfaithful-rationale instance.** `d-329-c05`: the verdict is correct, but the
  rationale misattributes the upper-respiratory-infection suggestion to the doctor when it
  was the *patient* who raised it. (The v1 audit found the first such case; the verdict is
  right, the explanation isn't.)
- **Recommendation.** The claim extractor should skip **meta-claims about the note itself**
  (e.g. "no objective findings reported"): they are not transcript assertions, so grounding
  them produces spurious unsupported verdicts that inflate the failure side.

## Prior audit (v1, historical context)

The v1 smoke-pass audit reached **26/26 verdict agreement on the supported side** but,
being effectively supported-only, it under-tested the failure side. Following up on the
flagged claims and rationales is what surfaced three dataset/judge problems:

- an **unfaithful-rationale** case (correct verdict, rationale that didn't follow from
  the transcript),
- a **titration false-positive** (a dose change the judge read as an error), and
- a **dose-realism bug** in the synthetic dialogues.

Those findings drove the **v2 dataset regeneration** and motivated the verdict-stratified
sampling used here, so the failure side is no longer under-represented.
