"use client";

import { useState } from "react";

import type { Example, UnitType } from "@/lib/types";
import TypeBadge from "./TypeBadge";

interface Props {
  examples: Example[];
  busy: boolean;
  onAsk: (q: string, typeFilter: UnitType | null, mode: "vector" | "hybrid" | null) => void;
}

export default function QueryBox({ examples, busy, onAsk }: Props) {
  const [q, setQ] = useState("");
  const [typeFilter, setTypeFilter] = useState<UnitType | "">("");
  const [mode, setMode] = useState<"" | "vector" | "hybrid">("");

  const submit = (question: string) => {
    if (question.trim().length < 3 || busy) return;
    onAsk(question.trim(), typeFilter || null, mode || null);
  };

  return (
    <section className="rounded-xl border border-stone-200 bg-white p-4 shadow-sm">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit(q);
        }}
      >
        <label htmlFor="q" className="mb-1 block text-sm font-medium text-stone-700">
          Ask the manuals
        </label>
        <div className="flex gap-2">
          <textarea
            id="q"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit(q);
              }
            }}
            rows={2}
            placeholder="e.g. Show the fuel control main flow body, or: what is the part number of the shoulder pin?"
            className="flex-1 resize-none rounded-lg border border-stone-300 px-3 py-2 text-[15px] focus:border-stone-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={busy || q.trim().length < 3}
            className="self-stretch rounded-lg bg-stone-900 px-5 text-sm font-semibold text-white disabled:opacity-40"
          >
            {busy ? "Searching…" : "Ask"}
          </button>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-3 text-sm text-stone-600">
          <label className="flex items-center gap-1">
            Only
            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value as UnitType | "")}
              className="rounded border border-stone-300 bg-white px-1 py-0.5"
            >
              <option value="">any type</option>
              <option value="figure">figures</option>
              <option value="table">tables</option>
              <option value="text">text</option>
            </select>
          </label>
          <label className="flex items-center gap-1">
            Retrieval
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "" | "vector" | "hybrid")}
              className="rounded border border-stone-300 bg-white px-1 py-0.5"
            >
              <option value="">server default</option>
              <option value="vector">vector</option>
              <option value="hybrid">hybrid (vector + BM25)</option>
            </select>
          </label>
        </div>
      </form>
      {examples.length > 0 && (
        <div className="mt-3 border-t border-stone-100 pt-3">
          <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-stone-500">Try an example</p>
          <ul className="flex flex-col gap-1.5">
            {examples.map((ex) => (
              <li key={ex.question}>
                <button
                  onClick={() => {
                    setQ(ex.question);
                    submit(ex.question);
                  }}
                  disabled={busy}
                  className="flex w-full items-start gap-2 rounded-md px-2 py-1 text-left text-sm text-stone-700 hover:bg-stone-50 disabled:opacity-50"
                >
                  <TypeBadge type={ex.type} />
                  <span className="line-clamp-2">{ex.question}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
