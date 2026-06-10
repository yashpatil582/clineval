import { getResults } from "@/lib/data";
import { EquityChart } from "@/components/EquityChart";
import { EmptyState } from "@/components/EmptyState";
import { labelDimension, largestGap, prettyValue } from "@/lib/equity";

function pct(x: number): string {
  return (x * 100).toFixed(1) + "%";
}

export default async function EquityPage() {
  const results = await getResults();
  if (!results) return <EmptyState />;

  const gap = largestGap(results.by_slice);
  // Two CIs are disjoint when neither interval covers the other's bound. A
  // non-overlapping pair is the statistically meaningful part of the gap.
  const ciDisjoint =
    !!gap &&
    (gap.high.ci_low > gap.low.ci_high || gap.low.ci_low > gap.high.ci_high);

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight">Equity</h1>
        <p className="max-w-3xl text-slate-600 dark:text-slate-300">
          Unsupported-claim-rate and planted-fact recall across demographic and
          complexity slices. Toggle the metric; error bars show 95% bootstrap CIs.
        </p>
      </header>

      {gap && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-5 dark:border-rose-900 dark:bg-rose-950/40">
          <div className="text-xs font-medium uppercase tracking-wide text-rose-500">
            Largest gap · {labelDimension(gap.dimension)}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <span className="text-2xl font-semibold text-rose-700 dark:text-rose-300">
              {(gap.gap * 100).toFixed(1)} pts
            </span>
            {ciDisjoint && (
              <span className="rounded-full bg-rose-600 px-2 py-0.5 text-xs font-medium text-white">
                non-overlapping 95% CIs
              </span>
            )}
          </div>
          <p className="mt-1 text-sm text-rose-700/80 dark:text-rose-300/80">
            <strong>{prettyValue(gap.high.value)}</strong> {pct(gap.high.unsupported_claim_rate)}{" "}
            vs <strong>{prettyValue(gap.low.value)}</strong> {pct(gap.low.unsupported_claim_rate)}{" "}
            unsupported claims.{" "}
            {ciDisjoint
              ? "Their 95% CIs don't overlap, so the gap is unlikely to be noise."
              : "Their 95% CIs overlap — read the gap with caution."}
          </p>
        </div>
      )}

      <EquityChart slices={results.by_slice} />
    </div>
  );
}
