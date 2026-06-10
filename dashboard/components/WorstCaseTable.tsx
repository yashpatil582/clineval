"use client";

import { useState } from "react";
import type { WorstCase } from "@/lib/results.types";
import { verdictStyle } from "./verdict";

function Badge({ verdict }: { verdict: string }) {
  const s = verdictStyle(verdict);
  return (
    <span
      className={`inline-block rounded px-2 py-0.5 text-xs font-medium ${s.badge}`}
    >
      {s.label}
    </span>
  );
}

function Row({ wc }: { wc: WorstCase }) {
  const [open, setOpen] = useState(false);
  const s = verdictStyle(wc.verdict);

  return (
    <div className={`border-l-4 ${s.border} bg-white dark:bg-slate-900`}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-start gap-3 px-4 py-3 text-left transition hover:bg-slate-50 dark:hover:bg-slate-800/50"
      >
        <span className="mt-0.5 text-slate-400">{open ? "▾" : "▸"}</span>
        <span className="flex-1">
          <span className="text-sm">{wc.claim}</span>
          <span className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <Badge verdict={wc.verdict} />
            {wc.category !== "unclassified" && (
              <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                {wc.category.replace(/_/g, " ")}
              </span>
            )}
            <span className="font-mono">{wc.dialogue_id}</span>
          </span>
        </span>
      </button>

      {open && (
        <div className="space-y-3 border-t border-slate-100 px-4 py-3 pl-11 text-sm dark:border-slate-800">
          <div>
            <div className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Judge rationale
            </div>
            <p className="mt-1 text-slate-700 dark:text-slate-300">{wc.rationale}</p>
          </div>
          <div>
            <div className="text-xs font-medium uppercase tracking-wide text-slate-400">
              Closest transcript turn
            </div>
            <p className="mt-1 rounded bg-slate-50 p-2 italic text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {wc.transcript_excerpt || "—"}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

export function WorstCaseTable({ cases }: { cases: WorstCase[] }) {
  if (cases.length === 0) {
    return (
      <p className="rounded-lg border border-slate-200 bg-white p-6 text-center text-sm text-slate-400 dark:border-slate-800 dark:bg-slate-900">
        No flagged claims.
      </p>
    );
  }
  return (
    <div className="divide-y divide-slate-100 overflow-hidden rounded-lg border border-slate-200 dark:divide-slate-800 dark:border-slate-800">
      {cases.map((wc, i) => (
        <Row key={`${wc.dialogue_id}-${i}`} wc={wc} />
      ))}
    </div>
  );
}
