"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { SliceMetric } from "@/lib/results.types";
import { dimensions, labelDimension, prettyValue } from "@/lib/equity";

type Metric = "unsupported_claim_rate" | "planted_fact_recall";

const METRICS: { key: Metric; label: string; color: string }[] = [
  { key: "unsupported_claim_rate", label: "Unsupported claim rate", color: "#e11d48" },
  { key: "planted_fact_recall", label: "Planted-fact recall", color: "#059669" },
];

interface Row {
  name: string;
  value: number;
  error?: [number, number];
  n: number;
  n_claims: number;
  ci_low: number;
  ci_high: number;
}

function CustomTooltip({
  active,
  payload,
  metric,
}: {
  active?: boolean;
  payload?: { payload: Row }[];
  metric: Metric;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const r = payload[0].payload;
  return (
    <div className="rounded border border-slate-200 bg-white p-2 text-xs shadow dark:border-slate-700 dark:bg-slate-900">
      <div className="font-medium">{r.name}</div>
      <div className="tabular-nums">{(r.value * 100).toFixed(1)}%</div>
      {metric === "unsupported_claim_rate" && (
        <div className="text-slate-500 dark:text-slate-400">
          95% CI [{(r.ci_low * 100).toFixed(1)}, {(r.ci_high * 100).toFixed(1)}]
        </div>
      )}
      <div className="text-slate-500 dark:text-slate-400">
        n={r.n} · {r.n_claims} claims
      </div>
    </div>
  );
}

function DimensionChart({
  dimension,
  slices,
  metric,
  color,
}: {
  dimension: string;
  slices: SliceMetric[];
  metric: Metric;
  color: string;
}) {
  const data: Row[] = slices.map((s) => ({
    name: prettyValue(s.value),
    value: s[metric],
    error:
      metric === "unsupported_claim_rate"
        ? [
            Math.max(0, s.unsupported_claim_rate - s.ci_low),
            Math.max(0, s.ci_high - s.unsupported_claim_rate),
          ]
        : undefined,
    n: s.n,
    n_claims: s.n_claims,
    ci_low: s.ci_low,
    ci_high: s.ci_high,
  }));

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <h3 className="mb-2 text-sm font-semibold">{labelDimension(dimension)}</h3>
      <ResponsiveContainer width="100%" height={230}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b833" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 11 }}
            interval={0}
            angle={-12}
            textAnchor="end"
            height={46}
            stroke="#94a3b8"
          />
          <YAxis
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            tick={{ fontSize: 11 }}
            stroke="#94a3b8"
            width={42}
          />
          <Tooltip
            cursor={{ fill: "#94a3b81a" }}
            content={<CustomTooltip metric={metric} />}
          />
          <Bar dataKey="value" radius={[3, 3, 0, 0]} isAnimationActive={false}>
            {data.map((_, i) => (
              <Cell key={i} fill={color} />
            ))}
            {metric === "unsupported_claim_rate" && (
              <ErrorBar
                dataKey="error"
                width={4}
                strokeWidth={1.4}
                stroke="#475569"
                direction="y"
              />
            )}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function EquityChart({ slices }: { slices: SliceMetric[] }) {
  const [metric, setMetric] = useState<Metric>("unsupported_claim_rate");
  const active = METRICS.find((m) => m.key === metric)!;
  const dims = dimensions(slices);

  return (
    <div className="space-y-4">
      <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 text-sm dark:border-slate-800 dark:bg-slate-900">
        {METRICS.map((m) => (
          <button
            key={m.key}
            onClick={() => setMetric(m.key)}
            className={`rounded-md px-3 py-1.5 transition ${
              metric === m.key
                ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900"
                : "text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white"
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {dims.map((dim) => (
          <DimensionChart
            key={dim}
            dimension={dim}
            slices={slices.filter((s) => s.dimension === dim)}
            metric={metric}
            color={active.color}
          />
        ))}
      </div>
      {metric === "unsupported_claim_rate" && (
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Error bars show the 95% bootstrap confidence interval (1,000 resamples
          over whole dialogues). Overlapping intervals mean a gap is not robust.
        </p>
      )}
    </div>
  );
}
