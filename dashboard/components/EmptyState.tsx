export function EmptyState() {
  return (
    <div className="rounded-lg border border-dashed border-slate-300 bg-white p-10 text-center dark:border-slate-700 dark:bg-slate-900">
      <h2 className="text-lg font-semibold">No results yet</h2>
      <p className="mx-auto mt-2 max-w-md text-sm text-slate-500 dark:text-slate-400">
        <code className="rounded bg-slate-100 px-1 py-0.5 dark:bg-slate-800">
          public/results.json
        </code>{" "}
        was not found. Generate it from the eval harness and copy it in:
      </p>
      <pre className="mx-auto mt-4 max-w-md overflow-x-auto rounded bg-slate-900 p-4 text-left text-xs text-slate-100">
        {`python -m clineval.report --models llama-3.3-70b-versatile
# then, from dashboard/:
npm run sync:preview   # dev preview (partial)`}
      </pre>
    </div>
  );
}
