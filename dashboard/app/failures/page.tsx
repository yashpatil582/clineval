import { getResults } from "@/lib/data";
import { TaxonomyChart } from "@/components/TaxonomyChart";
import { WorstCaseTable } from "@/components/WorstCaseTable";
import { EmptyState } from "@/components/EmptyState";

export default async function FailuresPage() {
  const results = await getResults();
  if (!results) return <EmptyState />;

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight">Failures</h1>
        <p className="max-w-3xl text-slate-600 dark:text-slate-300">
          How generated notes go wrong — aggregated failure categories, then the
          worst individual cases. Expand a row to see the judge&apos;s rationale and
          the closest transcript turn.
        </p>
      </header>

      <TaxonomyChart
        taxonomy={results.taxonomy}
        deterministic={results.deterministic_findings}
      />

      <section className="space-y-3">
        <h2 className="text-lg font-semibold">
          Worst cases{" "}
          <span className="text-sm font-normal text-slate-400">
            ({results.worst_cases.length}, contradictions first)
          </span>
        </h2>
        <WorstCaseTable cases={results.worst_cases} />
      </section>
    </div>
  );
}
