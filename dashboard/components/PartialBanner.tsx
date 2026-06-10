import type { PartialMeta } from "@/lib/results.types";

export function PartialBanner({ meta }: { meta: PartialMeta }) {
  return (
    <div className="border-b border-amber-300 bg-amber-100 px-4 py-2 text-center text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200">
      <strong>Preview build</strong> — partial grounding run:{" "}
      <strong>
        {meta.n_grounded}/{meta.n_total}
      </strong>{" "}
      dialogues grounded ({meta.coverage_pct.toFixed(1)}%). Rates and equity
      slices are computed over partial data and are <strong>not a published
      result</strong>.
    </div>
  );
}
