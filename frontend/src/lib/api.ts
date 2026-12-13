// API client.
//
// Token handling is the only subtle part. The access token is a short-lived
// PASETO kept in memory; the refresh token is the long-lived one. On a 401 the
// client refreshes once and replays the original request, so an expired token
// is invisible to the UI rather than bouncing the user to the login screen
// mid-sentence.
//
// Concurrent 401s share a single refresh promise: without that, three parallel
// requests would each rotate the token, and because rotation is single-use with
// reuse detection, two of them would trip the server's theft heuristic and log
// the user out.

import type {
  AskResponse,
  AuthResponse,
  Document,
  Notebook,
  Readiness,
  SearchResult,
  Session,
  TokenPair,
  User,
} from "./types";

const BASE = "/api/v1";
const REFRESH_KEY = "archivist.refresh";

let accessToken: string | null = null;
let refreshInFlight: Promise<boolean> | null = null;
let onLogout: (() => void) | null = null;

export function setLogoutHandler(fn: () => void) {
  onLogout = fn;
}

export function getRefreshToken(): string | null {
  return localStorage.getItem(REFRESH_KEY);
}

export function storeTokens(tokens: TokenPair) {
  accessToken = tokens.access_token;
  localStorage.setItem(REFRESH_KEY, tokens.refresh_token);
}

export function clearTokens() {
  accessToken = null;
  localStorage.removeItem(REFRESH_KEY);
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    const d = body?.detail;
    if (typeof d === "string") return d;
    // FastAPI validation errors arrive as a list of {loc, msg}.
    if (Array.isArray(d) && d.length) return d.map((e) => e.msg).join("; ");
    return res.statusText || `Request failed (${res.status})`;
  } catch {
    return res.statusText || `Request failed (${res.status})`;
  }
}

async function refreshTokens(): Promise<boolean> {
  const refresh = getRefreshToken();
  if (!refresh) return false;
  const res = await fetch(`${BASE}/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: refresh }),
  });
  if (!res.ok) {
    clearTokens();
    return false;
  }
  storeTokens((await res.json()) as TokenPair);
  return true;
}

function sharedRefresh(): Promise<boolean> {
  refreshInFlight ??= refreshTokens().finally(() => {
    refreshInFlight = null;
  });
  return refreshInFlight;
}

interface RequestOptions {
  method?: string;
  body?: unknown;
  form?: FormData;
  signal?: AbortSignal;
  retryOn401?: boolean;
}

async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, form, signal, retryOn401 = true } = opts;

  const headers: Record<string, string> = {};
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";

  const res = await fetch(`${BASE}${path}`, {
    method,
    headers,
    body: form ?? (body !== undefined ? JSON.stringify(body) : undefined),
    signal,
  });

  if (res.status === 401 && retryOn401) {
    if (await sharedRefresh()) {
      return request<T>(path, { ...opts, retryOn401: false });
    }
    clearTokens();
    onLogout?.();
    throw new ApiError(401, "Your session expired. Please sign in again.");
  }

  if (!res.ok) throw new ApiError(res.status, await readError(res));
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  // --- auth ---
  signup: (email: string, password: string, display_name: string) =>
    request<AuthResponse>("/auth/signup", {
      method: "POST",
      body: { email, password, display_name },
    }),

  login: (email: string, password: string) =>
    request<AuthResponse>("/auth/login", {
      method: "POST",
      body: { email, password },
    }),

  me: () => request<User>("/auth/me"),

  logout: async () => {
    const refresh = getRefreshToken();
    if (refresh) {
      await request<void>("/auth/logout", {
        method: "POST",
        body: { refresh_token: refresh },
      }).catch(() => undefined);
    }
    clearTokens();
  },

  // Restore a session on page load from the stored refresh token.
  restore: async (): Promise<User | null> => {
    if (!getRefreshToken()) return null;
    if (!(await sharedRefresh())) return null;
    try {
      return await request<User>("/auth/me", { retryOn401: false });
    } catch {
      return null;
    }
  },

  // --- notebooks ---
  listNotebooks: () => request<Notebook[]>("/notebooks"),
  getNotebook: (id: string) => request<Notebook>(`/notebooks/${id}`),
  createNotebook: (title: string, description?: string) =>
    request<Notebook>("/notebooks", {
      method: "POST",
      body: { title, description: description || null },
    }),
  deleteNotebook: (id: string) =>
    request<void>(`/notebooks/${id}`, { method: "DELETE" }),

  // --- documents ---
  listDocuments: (nb: string) =>
    request<Document[]>(`/notebooks/${nb}/documents`),
  getDocument: (nb: string, id: string) =>
    request<Document>(`/notebooks/${nb}/documents/${id}`),
  uploadDocument: (nb: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Document>(`/notebooks/${nb}/documents`, {
      method: "POST",
      form,
    });
  },
  deleteDocument: (nb: string, id: string) =>
    request<void>(`/notebooks/${nb}/documents/${id}`, { method: "DELETE" }),

  // --- retrieval & chat ---
  search: (nb: string, query: string, top_k?: number) =>
    request<{ query: string; results: SearchResult[]; trace: unknown }>(
      `/notebooks/${nb}/search`,
      { method: "POST", body: { query, top_k: top_k ?? null } },
    ),

  ask: (nb: string, question: string, session_id?: string, signal?: AbortSignal) =>
    request<AskResponse>(`/notebooks/${nb}/ask`, {
      method: "POST",
      body: { question, session_id: session_id ?? null },
      signal,
    }),

  listSessions: (nb: string) => request<Session[]>(`/notebooks/${nb}/sessions`),
  getSession: (nb: string, id: string) =>
    request<Session>(`/notebooks/${nb}/sessions/${id}`),
  deleteSession: (nb: string, id: string) =>
    request<void>(`/notebooks/${nb}/sessions/${id}`, { method: "DELETE" }),

  // --- health ---
  ready: () => request<Readiness>("/ready"),
};
