import type {
  AnalyticsResponse,
  AuthResponse,
  ClassificationResponse,
  ComparisonResponse,
  DocumentRecord,
  QuestionResponse,
  SearchMode,
  SearchResponse,
  SummaryResponse,
  User,
} from "./types";

const API_PREFIX = "/api/v1";
const TOKEN_KEY = "eara_access_token";
let accessToken = window.localStorage.getItem(TOKEN_KEY);

export function hasStoredSession(): boolean {
  return Boolean(accessToken);
}

export function setAccessToken(token: string | null): void {
  accessToken = token;
  if (token) {
    window.localStorage.setItem(TOKEN_KEY, token);
  } else {
    window.localStorage.removeItem(TOKEN_KEY);
  }
}

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function extractError(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object") {
    const record = detail as Record<string, unknown>;
    if (typeof record.message === "string") return record.message;
    if (Array.isArray(detail)) {
      return detail
        .map((item) =>
          item && typeof item === "object" && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : String(item),
        )
        .join(", ");
    }
  }
  return "The request could not be completed.";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) {
    if (response.status === 401 && accessToken) {
      setAccessToken(null);
      window.dispatchEvent(new CustomEvent("eara:unauthorized"));
    }
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      message = extractError(payload.detail) || message;
    } catch {
      // Preserve the HTTP status when the response is not JSON.
    }
    throw new ApiError(message, response.status);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function jsonRequest<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const api = {
  health: () => request<{ status: string; version: string }>("/health"),

  signup: (name: string, email: string, password: string) =>
    jsonRequest<AuthResponse>(`${API_PREFIX}/auth/signup`, {
      name,
      email,
      password,
    }),

  login: (email: string, password: string) =>
    jsonRequest<AuthResponse>(`${API_PREFIX}/auth/login`, { email, password }),

  guest: () =>
    request<AuthResponse>(`${API_PREFIX}/auth/guest`, {
      method: "POST",
    }),

  convertGuest: (name: string, email: string, password: string) =>
    jsonRequest<AuthResponse>(`${API_PREFIX}/auth/convert-guest`, {
      name,
      email,
      password,
    }),

  me: () => request<User>(`${API_PREFIX}/auth/me`),

  updateProfile: (name: string, email: string) =>
    request<User>(`${API_PREFIX}/auth/profile`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, email }),
    }),

  changePassword: (currentPassword: string, newPassword: string) =>
    jsonRequest<AuthResponse>(`${API_PREFIX}/auth/change-password`, {
      current_password: currentPassword,
      new_password: newPassword,
    }),

  logout: () =>
    request<void>(`${API_PREFIX}/auth/logout`, {
      method: "POST",
    }),

  documents: () => request<DocumentRecord[]>(`${API_PREFIX}/documents`),

  upload: async (files: File[]) => {
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    return request<{ message: string; documents: DocumentRecord[] }>(
      `${API_PREFIX}/documents/upload`,
      { method: "POST", body },
    );
  },

  deleteDocument: (documentId: string) =>
    request<void>(`${API_PREFIX}/documents/${documentId}`, { method: "DELETE" }),

  reprocessDocument: (documentId: string) =>
    request<DocumentRecord>(`${API_PREFIX}/documents/${documentId}/reprocess`, {
      method: "POST",
    }),

  search: (
    query: string,
    mode: SearchMode,
    topK: number,
    documentIds?: string[],
  ) =>
    jsonRequest<SearchResponse>(`${API_PREFIX}/search`, {
      query,
      mode,
      top_k: topK,
      document_ids: documentIds?.length ? documentIds : null,
    }),

  ask: (
    query: string,
    sessionId: string | null,
    documentIds: string[],
    mode: SearchMode,
  ) =>
    jsonRequest<QuestionResponse>(`${API_PREFIX}/assistant/questions`, {
      query,
      session_id: sessionId,
      document_ids: documentIds.length ? documentIds : null,
      top_k: 4,
      search_mode: mode,
    }),

  summarize: (documentId: string) =>
    jsonRequest<SummaryResponse>(`${API_PREFIX}/analysis/summaries`, {
      document_id: documentId,
    }),

  compare: (documentIds: string[], focus: string) =>
    jsonRequest<ComparisonResponse>(`${API_PREFIX}/analysis/comparisons`, {
      document_ids: documentIds,
      focus: focus.trim() || null,
    }),

  classify: (text: string) =>
    jsonRequest<ClassificationResponse>(`${API_PREFIX}/classifications/predict`, {
      text,
    }),

  analytics: () => request<AnalyticsResponse>(`${API_PREFIX}/analytics`),
};
