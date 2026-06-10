import Link from "next/link";
import { getResults } from "@/lib/data";
import { HeadlineCards } from "@/components/HeadlineCards";
import { EmptyState } from "@/components/EmptyState";

export default async function OverviewPage() {
  const results = await getResults();
  if (!results) return <EmptyState />;

  const { headline, generated_at, models, contract_version } = results;

  return (
    <div className="space-y-12">
      <section className="space-y-4">
        <h1 className="text-3xl font-bold tracking-tight">
          Clinical LLM evaluation
        </h1>
        <p className="max-w-3xl text-slate-600 dark:text-slate-300">
          ClinEval measures hallucinations, failure modes, and demographic equity
          for LLM-generated medical notes. Synthetic doctor–patient dialogues are
          turned into SOAP notes, decomposed into atomic claims, and each claim is
          grounded against the transcript — supported, unsupported, or
          contradicted.
        </p>
        <HeadlineCards h={headline} />
      </section>

      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-lg font-semibold">What this measures</h2>
          <ul className="mt-3 space-y-2 text-sm text-slate-600 dark:text-slate-300">
            <li>
              <strong>Unsupported claim rate</strong> — share of generated claims
              the transcript does not support (unsupported + contradicted).
            </li>
            <li>
              <strong>Contradiction rate</strong> — claims the transcript directly
              contradicts: the most dangerous failure mode.
            </li>
            <li>
              <strong>Planted-fact recall</strong> — of the facts deliberately
              seeded into each dialogue, how many the note recovered.
            </li>
            <li>
              <strong>Equity</strong> — every metric sliced by language profile,
              age band, sex, and complexity, with bootstrap CIs.
            </li>
          </ul>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h2 className="text-lg font-semibold">Methodology</h2>
          <ul className="mt-3 space-y-2 text-sm text-slate-600 dark:text-slate-300">
            <li>
              Dialogues and notes are <strong>fully synthetic</strong> — no PHI,
              no real patients.
            </li>
            <li>
              The grounding judge scores all of a dialogue&apos;s claims together,
              batched by index against the transcript, but{" "}
              <strong>never sees the SOAP note body</strong> — so a verdict can&apos;t
              leak from the note. Runs at temperature 0.
            </li>
            <li>
              Deterministic rule checks (drug/dose match, ICD-10 validity, dangling
              dates) run without an LLM.
            </li>
            <li>
              Per-slice deltas carry a 1,000-resample{" "}
              <strong>cluster bootstrap CI</strong> so gaps aren&apos;t overclaimed.
            </li>
          </ul>
          <p className="mt-4 text-sm">
            <Link href="/equity" className="text-indigo-600 hover:underline dark:text-indigo-400">
              See the equity breakdown →
            </Link>
          </p>
        </div>
      </section>

      <p className="text-xs text-slate-400">
        Generated {generated_at} · model {models.join(", ")} · contract v
        {contract_version}
      </p>
    </div>
  );
}
