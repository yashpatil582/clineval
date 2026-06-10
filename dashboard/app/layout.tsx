import "./globals.css";
import type { Metadata } from "next";
import Link from "next/link";
import { getPartialMeta } from "@/lib/data";
import { PartialBanner } from "@/components/PartialBanner";

export const metadata: Metadata = {
  title: "ClinEval — Clinical LLM Evaluation",
  description:
    "Measuring clinical hallucinations, failure modes, and demographic equity " +
    "for LLM-generated medical notes.",
};

const NAV = [
  { href: "/", label: "Overview" },
  { href: "/equity", label: "Equity" },
  { href: "/failures", label: "Failures" },
  { href: "/live", label: "Live check" },
];

export default async function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const partial = await getPartialMeta();

  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased dark:bg-slate-950 dark:text-slate-100">
        {partial && <PartialBanner meta={partial} />}

        <header className="border-b border-slate-200 bg-white/80 backdrop-blur dark:border-slate-800 dark:bg-slate-900/80">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
            <Link href="/" className="font-semibold tracking-tight">
              ClinEval
              <span className="ml-2 text-xs font-normal text-slate-500 dark:text-slate-400">
                clinical LLM evaluation
              </span>
            </Link>
            <nav className="flex gap-1 text-sm">
              {NAV.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  className="rounded px-3 py-1.5 text-slate-600 transition hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-white"
                >
                  {item.label}
                </Link>
              ))}
            </nav>
          </div>
        </header>

        <main className="mx-auto max-w-6xl px-4 py-10">{children}</main>

        <footer className="border-t border-slate-200 dark:border-slate-800">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-6 text-sm text-slate-500 dark:text-slate-400">
            <span>Synthetic data only — no PHI, no real patients.</span>
            <div className="flex gap-4">
              <a
                className="hover:text-slate-900 dark:hover:text-white"
                href="https://github.com/yashpatil582/clineval"
                target="_blank"
                rel="noreferrer"
              >
                GitHub
              </a>
              <a
                className="hover:text-slate-900 dark:hover:text-white"
                href="https://yashpatil582.github.io"
                target="_blank"
                rel="noreferrer"
              >
                Portfolio
              </a>
              <a
                className="hover:text-slate-900 dark:hover:text-white"
                href="https://github.com/yashpatil582/open-scribe"
                target="_blank"
                rel="noreferrer"
              >
                Open-Scribe
              </a>
            </div>
          </div>
        </footer>
      </body>
    </html>
  );
}
