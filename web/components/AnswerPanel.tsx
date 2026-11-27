"use client";

import { useState } from "react";

import { artefactUrl } from "@/lib/api";
import type { Artefact, ApiErrorBody, QueryResponse } from "@/lib/types";
import TypeBadge from "./TypeBadge";

function CitationLine({ label }: { label: string }) {
  return (
    <p className="mt-3 flex items-center gap-2 text-sm text-stone-700">
      <span className="rounded bg-stone-900 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-white">
        Source
      </span>
      <span className="font-mono">{label}</span>
    </p>
  );
}

function AnswerText({ text }: { text: string }) {
  // render [unit:id] citations as small chips
  const parts = text.split(/(\[[^\]]+\])/g);
  return (
    <p className="text-[15px] leading-relaxed text-stone-900">
      {parts.map((p, i) =>
        p.startsWith("[") && p.endsWith("]") ? (
          <span key={i} className="mx-0.5 rounded bg-stone-100 px-1 font-mono text-[11px] text-stone-600">
            {p.slice(1, -1)}
          </span>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </p>
  );
}

function TableArtefact({ a }: { a: Extract<Artefact, { type: "table" }> }) {
  const [onlyCited, setOnlyCited] = useState(a.highlight_rows.length > 0);
  const [header, ...body] = a.rows;
  const hl = new Set(a.highlight_rows);
  const shown = body.map((r, i) => ({ r, n: i + 1 })).filter(({ n }) => !onlyCited || hl.has(n));
  return (
    <div>
      <div className="mb-2 flex items-center justify-between text-sm">
        <span className="text-stone-600">
          {a.caption && <span className="font-medium text-stone-800">{a.caption} · </span>}
          {body.length} rows{hl.size > 0 && `, ${hl.size} used in the answer`}
        </span>
        {hl.size > 0 && (
          <button onClick={() => setOnlyCited((v) => !v)} className="text-stone-600 underline underline-offset-2">
            {onlyCited ? "Show full table" : "Show only cited rows"}
          </button>
        )}
      </div>
      <div className="max-h-[28rem] overflow-auto rounded-lg border border-stone-200">
        <table className="w-full border-collapse text-left text-[13px]">
          <thead className="sticky top-0 bg-stone-100">
            <tr>
              <th className="w-10 border-b border-stone-200 px-2 py-1.5 text-stone-400">#</th>
              {header.map((h, i) => (
                <th key={i} className="border-b border-stone-200 px-2 py-1.5 font-semibold text-stone-700">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map(({ r, n }) => (
              <tr key={n} className={hl.has(n) ? "bg-amber-50" : "even:bg-stone-50/50"}>
                <td className="border-b border-stone-100 px-2 py-1 text-stone-400">{n}</td>
                {r.map((c, j) => (
                  <td key={j} className="border-b border-stone-100 px-2 py-1 align-top text-stone-800">
                    {c}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {a.image_url && (
        <a href={artefactUrl(a.image_url)} target="_blank" className="mt-2 inline-block text-sm text-stone-600 underline">
          Open the original table image
        </a>
      )}
    </div>
  );
}

export default function AnswerPanel({
  result,
  error,
  busy,
}: {
  result: QueryResponse | null;
  error: ApiErrorBody | null;
  busy: boolean;
}) {
  if (busy)
    return (
      <section className="flex h-64 items-center justify-center rounded-xl border border-stone-200 bg-white text-stone-500">
        <span className="mr-3 h-4 w-4 animate-spin rounded-full border-2 border-stone-300 border-t-stone-700" />
        Retrieving and grounding the answer…
      </section>
    );
  if (error)
    return (
      <section className="rounded-xl border border-red-200 bg-red-50 p-5">
        <p className="font-semibold text-red-900">
          {error.error_kind === "config"
            ? "Configuration problem"
            : error.error_kind === "upstream"
              ? `Model problem${error.model ? `: ${error.model}` : ""}`
              : error.error_kind === "network"
                ? "The API is not reachable"
                : "Request failed"}
        </p>
        <p className="mt-1 text-red-900">{error.message}</p>
        {error.fix && (
          <p className="mt-2 text-sm text-stone-700">
            <span className="font-medium">Fix:</span> {error.fix}
          </p>
        )}
      </section>
    );
  if (!result)
    return (
      <section className="flex h-64 items-center justify-center rounded-xl border border-dashed border-stone-300 text-center text-stone-500">
        Ask a question. When a figure or table is the answer, you get the real artefact and the page it is on.
      </section>
    );

  const t = result.timings_ms;
  return (
    <section className="rounded-xl border border-stone-200 bg-white p-5 shadow-sm">
      {result.status === "abstained" ? (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
          <p className="font-semibold text-amber-900">No sourced answer</p>
          <p className="mt-1 text-amber-900">{result.abstain_reason}</p>
          <p className="mt-2 text-sm text-stone-600">The sources below are what was retrieved. Check them before acting.</p>
        </div>
      ) : (
        <>
          <div className="mb-3 flex items-center gap-2">
            {result.answer_type && <TypeBadge type={result.answer_type} />}
            <h2 className="text-sm font-semibold text-stone-500">Answer</h2>
          </div>
          {result.artefact?.type === "figure" && (
            <figure className="mb-4">
              <a href={artefactUrl(result.artefact.image_url)} target="_blank" title="Open full size">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={artefactUrl(result.artefact.image_url)}
                  alt={result.artefact.caption || "Retrieved figure"}
                  className="max-h-[32rem] w-auto rounded-lg border border-stone-200 bg-white object-contain"
                />
              </a>
              {result.artefact.caption && (
                <figcaption className="mt-1 text-sm text-stone-600">
                  {result.artefact.caption_source === "generated" && (
                    <span className="mr-1.5 rounded bg-stone-100 px-1 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-stone-500" title="Written by a vision model to make the figure searchable. Not text from the manual.">
                      Generated description
                    </span>
                  )}
                  {result.artefact.caption}
                </figcaption>
              )}
            </figure>
          )}
          {result.artefact?.type === "table" && (
            <div className="mb-4">
              <TableArtefact a={result.artefact} />
            </div>
          )}
          {result.artefact?.type === "text" && (
            <blockquote className="mb-4 max-h-64 overflow-auto whitespace-pre-line border-l-4 border-stone-300 bg-stone-50 px-4 py-2 text-[14px] text-stone-800">
              {result.artefact.text}
            </blockquote>
          )}
          {result.answer && <AnswerText text={result.answer} />}
          {result.citation && <CitationLine label={result.citation.label} />}
          {result.unknown_citations && result.unknown_citations.length > 0 && (
            <p className="mt-2 text-xs text-amber-800">
              The model cited ids that were not retrieved ({result.unknown_citations.join(", ")}); they were removed.
            </p>
          )}
        </>
      )}
      <p className="mt-4 text-xs text-stone-500">
        {t.total != null && `${(t.total / 1000).toFixed(1)} s total`}
        {t.retrieval != null && ` · retrieval ${Math.round(t.retrieval)} ms`}
        {t.generation != null && ` · generation ${(t.generation / 1000).toFixed(1)} s`}
        {result.calls != null && ` · ${result.calls} model calls`}
      </p>
    </section>
  );
}
