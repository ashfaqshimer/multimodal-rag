"use client";

import { useEffect, useRef, useState } from "react";

import { ApiError, getHealth } from "@/lib/api";
import type { Health } from "@/lib/types";

export default function StatusBadge({ refreshKey }: { refreshKey: number }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !box.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  useEffect(() => {
    let alive = true;
    const load = () =>
      getHealth()
        .then((h) => alive && (setHealth(h), setError(null)))
        .catch((e) => alive && (setHealth(null), setError(e instanceof ApiError ? e.body.message : String(e))));
    load();
    const t = setInterval(load, 30000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [refreshKey]);

  const state = error ? "down" : health?.status ?? "checking";
  const color =
    state === "ok"
      ? "bg-emerald-500"
      : state === "degraded"
        ? "bg-amber-500"
        : state === "down"
          ? "bg-red-500"
          : "bg-stone-400";
  const label = { ok: "Healthy", degraded: "Degraded", down: "API unreachable", checking: "Checking…" }[state];

  return (
    <div className="relative" ref={box}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2 rounded-full border border-stone-300 bg-white px-3 py-1 text-sm hover:bg-stone-50"
        aria-expanded={open}
      >
        <span className={`h-2.5 w-2.5 rounded-full ${color}`} />
        {label}
        {health?.index && <span className="text-stone-500">· {health.index.units.toLocaleString()} units</span>}
      </button>
      {open && (
        <div className="absolute right-0 z-20 mt-2 w-[28rem] rounded-lg border border-stone-200 bg-white p-4 text-sm shadow-lg">
          {error && (
            <p className="text-red-700">
              {error}
              <br />
              <span className="text-stone-600">Fix: start the API from rag/ with uvicorn app.server:app --port 8000</span>
            </p>
          )}
          {health?.problems.map((p, i) => (
            <div key={i} className="mb-3 rounded border border-amber-200 bg-amber-50 p-2">
              <p className="font-medium text-amber-900">{p.kind.replace("_", " ")}</p>
              <p className="text-amber-900">{p.message}</p>
              <p className="mt-1 text-stone-700">
                <span className="font-medium">Fix:</span> {p.fix}
              </p>
            </div>
          ))}
          {health && (
            <dl className="grid grid-cols-[8rem_1fr] gap-x-2 gap-y-1 text-stone-700">
              {health.index && (
                <>
                  <dt className="text-stone-500">Index</dt>
                  <dd>
                    {Object.entries(health.index.units_per_type ?? {})
                      .map(([k, v]) => `${v} ${k}`)
                      .join(" · ")}
                  </dd>
                </>
              )}
              <dt className="text-stone-500">Retrieval</dt>
              <dd>{health.retrieval_mode}</dd>
              {Object.entries(health.models).map(([role, m]) => (
                <div key={role} className="contents">
                  <dt className="text-stone-500">{role}</dt>
                  <dd className="truncate font-mono text-xs leading-5">{m}</dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      )}
    </div>
  );
}
