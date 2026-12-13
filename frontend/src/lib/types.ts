// Mirrors backend/app/schemas/*.py. Kept hand-written rather than generated:
// the surface is small, and an explicit file is easier to read than a 2000-line
// OpenAPI dump. If they drift, `GET /openapi.json` is the source of truth.

export interface User {
  id: string;
  email: string;
  display_name: string;
  is_active: boolean;
  created_at: string;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_at: string;
}

export interface AuthResponse {
  user: User;
  tokens: TokenPair;
}

export interface Notebook {
  id: string;
  title: string;
  description: string | null;
  created_at: string;
  updated_at: string;
  document_count?: number;
  chunk_count?: number;
  ready_count?: number;
}

export type DocStatus = "pending" | "parsing" | "embedding" | "ready" | "failed";

export interface Document {
  id: string;
  notebook_id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  status: DocStatus;
  error: string | null;
  page_count: number;
  chunk_count: number;
  created_at: string;
}

export interface Citation {
  marker: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_from: number;
  page_to: number;
  snippet: string;
  score: number;
  retrievers: Record<string, number>;
}

export interface Trace {
  query: string;
  dense_ms: number;
  lexical_ms: number;
  fusion_ms: number;
  rerank_ms: number;
  hydrate_ms: number;
  total_ms: number;
  counts: Record<string, number>;
  reranker: string;
  weights: Record<string, number>;
}

export interface Telemetry {
  sources: number;
  cited?: number;
  invented_markers?: number;
  grounded: boolean;
  prompt_leaked?: boolean;
  model?: string;
  context_chars?: number;
}

export interface AskResponse {
  session_id: string;
  message_id: string;
  question: string;
  answer: string;
  citations: Citation[];
  trace: Trace;
  telemetry: Telemetry;
}

export interface Message {
  id: string;
  ordinal: number;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  meta: { trace?: Trace; telemetry?: Telemetry };
  created_at: string;
}

export interface Session {
  id: string;
  notebook_id: string;
  title: string;
  created_at: string;
  messages?: Message[];
}

export interface SearchResult {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_from: number;
  page_to: number;
  text: string;
  score: number;
  retrievers: Record<string, number>;
}

export interface Readiness {
  ready: boolean;
  checks: Record<string, string>;
}
