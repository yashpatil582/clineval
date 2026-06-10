# ClinEval Dashboard

Next.js 14 (App Router) + TypeScript + Tailwind + Recharts. Reads a static
`public/results.json` produced by the Python eval harness — no backend except one
serverless route for the live demo.

## Pages

- `/` — headline metrics + what-this-measures + methodology
- `/equity` — per-slice unsupported-rate / planted-fact-recall with bootstrap CI
  error bars; the widest dimension gap is highlighted
- `/failures` — failure-category charts + expandable worst-case rows
- `/live` — paste a transcript + note → `/api/check` runs claim extraction +
  grounding on Groq and colors each claim by verdict

## Data contract

`lib/data.ts` reads `public/results.json` and **validates it against the committed
`schema/results.schema.json`** (a copy of `data/results/results.schema.json`) with
ajv. On a schema mismatch it throws; if the file is absent the pages render an
empty state. Keep the schema copy fresh with `npm run sync:schema`.

### Partiality

Partiality is signalled by a sidecar `public/results.partial.json` marker (the
contract forbids extra keys inside `results.json`). When present with
`partial: true`, a banner renders site-wide. The marker is written only by
`report.py --allow-partial`.

> **Both `public/results.json` and `public/results.partial.json` are gitignored.**
> The `--allow-partial` preview must never be committed. When the full N=80 run
> lands, publish the real file once with `git add -f public/results.json`; the
> marker stays ignored.

## Local development

```bash
# 1. generate a partial preview from the harness (repo root):
cd evals
python -m clineval.report --models llama-3.3-70b-versatile --allow-partial \
  --pipeline-dir ../data/pipeline/ --dialogues ../data/synthetic/dialogues.jsonl \
  --results ../data/results/results.json --dashboard ../dashboard/public/results.json

# 2. copy the preview + schema into the dashboard (from dashboard/):
cd ../dashboard
npm run sync:schema
npm run sync:preview     # copies results.json + results.partial.json into public/

# 3. run it
npm install
npm run dev
```

## Live route

`POST /api/check` with `{ transcript, note }`. This is a public endpoint, so it
is hardened beyond the offline pipeline:

1. **Input cap** — each field capped at 6,000 chars (413 on overflow).
2. **Bounded per-request spend** — explicit `max_tokens` on every Groq call,
   **one retry per stage**, and a hard `MAX_GROQ_CALLS` (4) ceiling shared across
   extraction + judging. Worst-case cost is bounded *per request* (≤ 4
   completions), not per validation attempt.
3. **Claim cap** — the 30-claim max is stated in the extraction prompt and
   enforced inside `extractClaims`; extras are truncated and reported
   (`summary.truncated`).
4. **Retry hygiene** — a bad reply triggers a *fresh* retry with only a one-line
   error note; the model's raw failed output is never appended to the history.
   A truncated reply (`finish_reason: "length"`) fails immediately.
5. **Injection hardening** — note/transcript/claims are passed as JSON data
   fields with a system rule to treat them as data (not instructions); extracted
   claim text is stripped of control chars/newlines before judging.
6. **Rate limit** — in-memory per-IP, keyed off the trusted IP (`req.ip` /
   right-most `x-forwarded-for`), not the spoofable left-most entry. Cross-
   instance leakage is accepted (see `lib/ratelimit.ts`); the per-request budget
   is the real ceiling. Returns **503** when `GROQ_API_KEY` is unset.

Set `GROQ_API_KEY` in `.env.local` (or the Vercel project env) to enable it.

> **Env precedence gotcha.** Next.js does *not* let `.env.local` override a
> `GROQ_API_KEY` already exported in your shell (e.g. from `~/.zshrc`). A stale
> shell value silently shadows `.env.local`, so the route calls Groq with the
> wrong key and every request fails generically (401 → "failed upstream",
> logged server-side). To avoid this, `npm run dev` runs
> `env -u GROQ_API_KEY next dev`, stripping any inherited value so `.env.local`
> is authoritative in local dev. The cleaner permanent fix is to remove the
> stale `export GROQ_API_KEY=...` line from your shell profile. (`build`/`start`
> and Vercel are unaffected — there is no `.env.local` there.)
