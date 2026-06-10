"use client";

import {
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import type { TaxonomyEntry } from "@/lib/results.types";

const COLORS = [
  "#e11d48",
  "#f59e0b",
  "#6366f1",
  "#0ea5e9",
  "#10b981",
  "#a855f7",
];

function labelCategory(c: string): string {
  return c.replace(/_/g, " ");
}

function Donut({ data }: { data: TaxonomyEntry[] }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <PieChart>
        <Pie
          data={data}
          dataKey="count"
          nameKey="category"
          innerRadius={55}
          outerRadius={90}
          paddingAngle={2}
          isAnimationActive={false}
        >
          {data.map((_, i) => (
            <Cell key={i} fill={COLORS[i % COLORS.length]} />
          ))}
        </Pie>
        <Tooltip
          formatter={(value: number, _name, item) => {
            const e = item?.payload as TaxonomyEntry;
            return [`${value} (${(e.share * 100).toFixed(0)}%)`, labelCategory(e.category)];
          }}
          contentStyle={{ fontSize: 12 }}
        />
        <Legend
          formatter={(value: string) => labelCategory(value)}
          wrapperStyle={{ fontSize: 12 }}
        />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function TaxonomyChart({
  taxonomy,
  deterministic,
}: {
  taxonomy: TaxonomyEntry[];
  deterministic: TaxonomyEntry[];
}) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <h3 className="mb-1 text-sm font-semibold">Deterministic findings</h3>
        <p className="mb-2 text-xs text-slate-500 dark:text-slate-400">
          Rule-based checks (drug/dose match, ICD validity, dangling dates).
        </p>
        {deterministic.length > 0 ? (
          <Donut data={deterministic} />
        ) : (
          <p className="py-10 text-center text-sm text-slate-400">No findings.</p>
        )}
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <h3 className="mb-1 text-sm font-semibold">LLM failure taxonomy</h3>
        <p className="mb-2 text-xs text-slate-500 dark:text-slate-400">
          Flagged claims classified into failure modes.
        </p>
        {taxonomy.length > 0 ? (
          <Donut data={taxonomy} />
        ) : (
          <div className="flex h-[260px] items-center justify-center px-6 text-center text-sm text-slate-400">
            Taxonomy classification is pending — it requires the full grounding run
            plus an LLM classification pass (needs Groq quota).
          </div>
        )}
      </div>
    </div>
  );
}
