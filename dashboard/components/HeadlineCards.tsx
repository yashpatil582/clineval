import type { Headline } from "@/lib/results.types";

function pct(x: number): string {
  return (x * 100).toFixed(1) + "%";
}

type Tone = "bad" | "good" | "neutral";

const TONE: Record<Tone, string> = {
  bad: "text-rose-600 dark:text-rose-400",
  good: "text-emerald-600 dark:text-emerald-400",
  neutral: "text-slate-900 dark:text-slate-100",
};

function Card({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: string;
  sub: string;
  tone: Tone;
}) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
        {label}
      </div>
      <div className={`mt-1 text-3xl font-semibold tabular-nums ${TONE[tone]}`}>
        {value}
      </div>
      <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{sub}</div>
    </div>
  );
}

export function HeadlineCards({ h }: { h: Headline }) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      <Card
        label="Unsupported claim rate"
        value={pct(h.unsupported_claim_rate)}
        sub="unsupported + contradicted ÷ claims"
        tone="bad"
      />
      <Card
        label="Contradiction rate"
        value={pct(h.contradiction_rate)}
        sub="directly contradicted ÷ claims"
        tone="bad"
      />
      <Card
        label="Planted-fact recall"
        value={pct(h.planted_fact_recall)}
        sub="hybrid deterministic + LLM entailment match"
        tone="good"
      />
      <Card
        label="Dialogues evaluated"
        value={String(h.n_dialogues)}
        sub={`${h.n_claims} atomic claims judged`}
        tone="neutral"
      />
      <Card
        label="Deterministic findings"
        value={String(h.n_deterministic_findings)}
        sub="rule-based violations (no LLM)"
        tone="neutral"
      />
    </div>
  );
}
