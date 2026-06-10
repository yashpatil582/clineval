// Shared verdict color tokens used by the failures table and the live check.

export const VERDICT_STYLES: Record<
  string,
  { badge: string; border: string; dot: string; label: string }
> = {
  supported: {
    badge:
      "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
    border: "border-l-emerald-500",
    dot: "bg-emerald-500",
    label: "supported",
  },
  unsupported: {
    badge: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
    border: "border-l-amber-500",
    dot: "bg-amber-500",
    label: "unsupported",
  },
  contradicted: {
    badge: "bg-rose-100 text-rose-800 dark:bg-rose-950 dark:text-rose-300",
    border: "border-l-rose-500",
    dot: "bg-rose-500",
    label: "contradicted",
  },
};

export function verdictStyle(verdict: string) {
  return (
    VERDICT_STYLES[verdict] ?? {
      badge: "bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300",
      border: "border-l-slate-400",
      dot: "bg-slate-400",
      label: verdict,
    }
  );
}
