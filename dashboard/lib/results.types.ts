// Mirrors the frozen ClinEval results contract (v2). The shapes here are
// validated at load time against the committed JSON Schema in
// `schema/results.schema.json` (see `lib/data.ts`), so they must stay in sync
// with `evals/clineval/synth/schemas.py`.

export interface Headline {
  n_dialogues: number;
  n_claims: number;
  unsupported_claim_rate: number;
  contradiction_rate: number;
  planted_fact_recall: number;
  n_deterministic_findings: number;
}

export interface SliceMetric {
  dimension: string;
  value: string;
  n: number;
  n_claims: number;
  unsupported_claim_rate: number;
  ci_low: number;
  ci_high: number;
  planted_fact_recall: number;
}

export interface TaxonomyEntry {
  category: string;
  count: number;
  share: number;
}

export interface WorstCase {
  dialogue_id: string;
  claim: string;
  verdict: string;
  category: string;
  transcript_excerpt: string;
  rationale: string;
}

export interface Results {
  contract_version: string;
  generated_at: string;
  models: string[];
  headline: Headline;
  by_slice: SliceMetric[];
  taxonomy: TaxonomyEntry[];
  deterministic_findings: TaxonomyEntry[];
  worst_cases: WorstCase[];
}

// Sidecar partiality marker written by `report.py --allow-partial`. It lives
// next to results.json (never inside it — the contract forbids extra keys) and
// drives the dashboard's partial banner.
export interface PartialMeta {
  partial: boolean;
  n_grounded: number;
  n_total: number;
  coverage_pct: number;
  n_missing: number;
  generated_at: string;
}

export type Verdict = "supported" | "unsupported" | "contradicted";
