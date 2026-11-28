export type UnitType = "text" | "figure" | "table";

export interface Citation {
  document_id: string;
  page: number;
  unit_id: string;
  label: string;
  source_path?: string | null;
}

export interface Source {
  rank: number;
  unit_id: string;
  type: UnitType;
  score: number;
  citation: Citation;
  cited: boolean;
  preview: string;
}

export type Artefact =
  | { type: "figure"; image_url: string; caption?: string; caption_source?: "printed" | "generated" }
  | { type: "table"; rows: string[][]; highlight_rows: number[]; image_url?: string | null; caption?: string }
  | { type: "text"; text: string };

export interface QueryResponse {
  status: "answered" | "abstained";
  question: string;
  answer_type: UnitType | null;
  answer: string | null;
  abstain_reason: string | null;
  artefact: Artefact | null;
  citation: Citation | null;
  cited_units?: string[];
  unknown_citations?: string[];
  sources: Source[];
  timings_ms: Record<string, number>;
  calls?: number;
}

export interface HealthProblem {
  kind: string;
  message: string;
  fix: string;
}

export interface Health {
  status: "ok" | "degraded";
  problems: HealthProblem[];
  index: { embed_model: string; units: number; units_per_type?: Record<string, number>; built_at?: string } | null;
  models: Record<string, string>;
  retrieval_mode: string;
}

export interface Example {
  type: UnitType | "refusal"; // "refusal": a question the system should decline
  question: string;
}

export interface ApiErrorBody {
  error_kind: "config" | "upstream" | "network" | "validation";
  message: string;
  fix?: string;
  model?: string;
  role?: string;
  kind?: string;
}
