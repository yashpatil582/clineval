"use client";

import { useState } from "react";
import { verdictStyle } from "@/components/verdict";

const MAX_CHARS = 6000;

interface CheckedClaim {
  section: string;
  text: string;
  verdict: string;
  rationale: string;
}

interface CheckResult {
  claims: CheckedClaim[];
  summary: {
    total_extracted: number;
    judged: number;
    truncated: boolean;
    max_claims: number;
    supported: number;
    flagged: number;
  };
}

const EXAMPLE_TRANSCRIPT = `doctor: Good morning. What brings you in today?
patient: I've had a burning feeling in my chest after meals for about two weeks.
doctor: Any trouble swallowing or weight loss?
patient: No, none of that. It's worse when I lie down at night.
doctor: Are you taking anything for it?
patient: Just some over-the-counter antacids, maybe twice a day.
doctor: Let's start you on omeprazole 20 mg once daily before breakfast and see how you do in four weeks.`;

const EXAMPLE_NOTE = `S: Patient reports two weeks of post-prandial burning chest discomfort, worse when supine. No dysphagia or weight loss. Using OTC antacids twice daily.
O: Vitals stable. Abdomen soft, non-tender.
A: Gastroesophageal reflux disease.
P: Start omeprazole 40 mg once daily. Follow up in 4 weeks. Advised to avoid late meals.`;

function CharCount({ value }: { value: string }) {
  const over = value.length > MAX_CHARS;
  return (
    <span className={`text-xs ${over ? "text-rose-500" : "text-slate-400"}`}>
      {value.length}/{MAX_CHARS}
    </span>
  );
}

export default function LivePage() {
  const [transcript, setTranscript] = useState("");
  const [note, setNote] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CheckResult | null>(null);

  const tooLong = transcript.length > MAX_CHARS || note.length > MAX_CHARS;
  const canSubmit = transcript.trim() && note.trim() && !tooLong && !loading;

  async function runCheck() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch("/api/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transcript, note }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data?.error ?? `Request failed (${res.status}).`);
        return;
      }
      setResult(data as CheckResult);
    } catch {
      setError("Network error — could not reach the check endpoint.");
    } finally {
      setLoading(false);
    }
  }

  function loadExample() {
    setTranscript(EXAMPLE_TRANSCRIPT);
    setNote(EXAMPLE_NOTE);
    setResult(null);
    setError(null);
  }

  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight">Live check</h1>
        <p className="max-w-3xl text-slate-600 dark:text-slate-300">
          Paste a transcript and a generated note. The note is decomposed into
          atomic claims, and each claim is grounded against the transcript only —
          the same pipeline used for the offline eval, running live on Groq.
        </p>
      </header>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <label className="text-sm font-medium">Transcript</label>
            <CharCount value={transcript} />
          </div>
          <textarea
            value={transcript}
            onChange={(e) => setTranscript(e.target.value)}
            rows={12}
            placeholder="doctor: ...&#10;patient: ..."
            className="w-full rounded-lg border border-slate-300 bg-white p-3 font-mono text-sm shadow-sm focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-900"
          />
        </div>
        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <label className="text-sm font-medium">Generated note</label>
            <CharCount value={note} />
          </div>
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            rows={12}
            placeholder="S: ...&#10;O: ...&#10;A: ...&#10;P: ..."
            className="w-full rounded-lg border border-slate-300 bg-white p-3 font-mono text-sm shadow-sm focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-900"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          onClick={runCheck}
          disabled={!canSubmit}
          className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {loading ? "Checking…" : "Check grounding"}
        </button>
        <button
          onClick={loadExample}
          className="rounded-lg border border-slate-300 px-4 py-2 text-sm transition hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
        >
          Load example
        </button>
        {tooLong && (
          <span className="text-sm text-rose-500">
            Trim inputs to {MAX_CHARS} characters each.
          </span>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-300">
          {error}
        </div>
      )}

      {result && (
        <section className="space-y-4">
          <div className="flex flex-wrap gap-4 text-sm">
            <span className="rounded bg-slate-100 px-3 py-1 dark:bg-slate-800">
              {result.summary.judged} claims judged
            </span>
            <span className="rounded bg-emerald-100 px-3 py-1 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">
              {result.summary.supported} supported
            </span>
            <span className="rounded bg-rose-100 px-3 py-1 text-rose-800 dark:bg-rose-950 dark:text-rose-300">
              {result.summary.flagged} flagged
            </span>
          </div>

          {result.summary.truncated && (
            <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
              Showing the first {result.summary.max_claims} of{" "}
              {result.summary.total_extracted} extracted claims (spend cap).
            </div>
          )}

          <div className="space-y-2">
            {result.claims.map((c, i) => {
              const s = verdictStyle(c.verdict);
              return (
                <div
                  key={i}
                  className={`rounded-lg border border-slate-200 border-l-4 bg-white p-3 dark:border-slate-800 dark:bg-slate-900 ${s.border}`}
                >
                  <div className="flex items-start justify-between gap-3">
                    <p className="text-sm">{c.text}</p>
                    <span
                      className={`shrink-0 rounded px-2 py-0.5 text-xs font-medium ${s.badge}`}
                    >
                      {s.label}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono dark:bg-slate-800">
                      {c.section}
                    </span>
                    <span>{c.rationale}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
