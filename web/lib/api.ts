import type { ApiErrorBody, Example, Health, QueryResponse, UnitType } from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public body: ApiErrorBody) {
    super(body.message);
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers: { "Content-Type": "application/json" } });
  } catch {
    throw new ApiError({
      error_kind: "network",
      message: `Cannot reach the API at ${API_BASE}.`,
      fix: "Start it from rag/: uvicorn app.server:app --port 8000",
    });
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    if (body && typeof body === "object" && "error_kind" in body) throw new ApiError(body as ApiErrorBody);
    const detail = body?.detail ? JSON.stringify(body.detail) : res.statusText;
    throw new ApiError({ error_kind: "validation", message: `HTTP ${res.status}: ${detail}` });
  }
  return body as T;
}

export const artefactUrl = (path: string) => `${API_BASE}${path}`;

export const getHealth = () => call<Health>("/health");
export const getExamples = () => call<Example[]>("/examples");
export const postQuery = (question: string, typeFilter: UnitType | null, mode: "vector" | "hybrid" | null) =>
  call<QueryResponse>("/query", {
    method: "POST",
    body: JSON.stringify({ question, k: 5, type_filter: typeFilter, mode }),
  });
