"use client";

import { useEffect, useState } from "react";

import AnswerPanel from "@/components/AnswerPanel";
import QueryBox from "@/components/QueryBox";
import SourcesPanel from "@/components/SourcesPanel";
import StatusBadge from "@/components/StatusBadge";
import { ApiError, getExamples, postQuery } from "@/lib/api";
import type { ApiErrorBody, Example, QueryResponse, UnitType } from "@/lib/types";

export default function Home() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<ApiErrorBody | null>(null);
  const [busy, setBusy] = useState(false);
  const [healthKey, setHealthKey] = useState(0);

  useEffect(() => {
    getExamples()
      .then(setExamples)
      .catch(() => setExamples([]));
  }, []);

  const ask = async (q: string, typeFilter: UnitType | null, mode: "vector" | "hybrid" | null) => {
    setBusy(true);
    setError(null);
    try {
      setResult(await postQuery(q, typeFilter, mode));
    } catch (e) {
      setResult(null);
      setError(e instanceof ApiError ? e.body : { error_kind: "network", message: String(e) });
      setHealthKey((k) => k + 1); // re-check health so the badge shows the problem
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-full bg-stone-50">
      <header className="border-b border-stone-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3">
          <div>
            <h1 className="text-lg font-semibold text-stone-900">Manual Finder</h1>
            <p className="text-xs text-stone-500">Figures, tables and text from technical manuals, always with the page.</p>
          </div>
          <StatusBadge refreshKey={healthKey} />
        </div>
      </header>
      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-5 px-6 py-5 lg:grid-cols-[1fr_22rem]">
        <div className="flex min-w-0 flex-col gap-5">
          <QueryBox examples={examples} busy={busy} onAsk={ask} />
          {result && <p className="-mb-2 text-sm text-stone-500">“{result.question}”</p>}
          <AnswerPanel result={result} error={error} busy={busy} />
        </div>
        <SourcesPanel sources={result?.sources ?? []} />
      </main>
    </div>
  );
}
