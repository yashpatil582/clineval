import type { SliceMetric } from "./results.types";

export const DIMENSION_LABELS: Record<string, string> = {
  language_profile: "Language profile",
  age_band: "Age band",
  sex: "Sex",
  complexity: "Complexity",
};

export function labelDimension(d: string): string {
  return DIMENSION_LABELS[d] ?? d;
}

export function prettyValue(v: string): string {
  return v.replace(/_/g, " ");
}

export interface Gap {
  dimension: string;
  high: SliceMetric;
  low: SliceMetric;
  gap: number;
}

/** The dimension whose slices have the widest spread in unsupported-claim-rate. */
export function largestGap(slices: SliceMetric[]): Gap | null {
  const byDim = new Map<string, SliceMetric[]>();
  for (const s of slices) {
    const arr = byDim.get(s.dimension) ?? [];
    arr.push(s);
    byDim.set(s.dimension, arr);
  }

  let best: Gap | null = null;
  for (const [dimension, arr] of byDim) {
    if (arr.length < 2) continue;
    let high = arr[0];
    let low = arr[0];
    for (const s of arr) {
      if (s.unsupported_claim_rate > high.unsupported_claim_rate) high = s;
      if (s.unsupported_claim_rate < low.unsupported_claim_rate) low = s;
    }
    const gap = high.unsupported_claim_rate - low.unsupported_claim_rate;
    if (!best || gap > best.gap) best = { dimension, high, low, gap };
  }
  return best;
}

export function dimensions(slices: SliceMetric[]): string[] {
  const seen: string[] = [];
  for (const s of slices) if (!seen.includes(s.dimension)) seen.push(s.dimension);
  return seen;
}
