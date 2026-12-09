// Typed client for the Sentinel Canada API. One place for every backend call.
export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export type Band = "high" | "uncertain" | "low";

export interface FeedItem {
  id: string;
  hazard: "fire" | "flood" | "weather";
  lat: number;
  lon: number;
  label: string;
  observed_at: string | null;
  probability: number | null;
  band: Band | null;
  details: Record<string, any>;
}

export interface FeedOut {
  hazard: string;
  as_of: string;
  mode: "live" | "replay";
  count: number;
  items: FeedItem[];
}

export interface ToolCall {
  tool: string;
  why: string;
  args: Record<string, any>;
  result_summary: string;
}

export interface Source {
  document: string;
  page?: number | null;
  url?: string | null;
  snippet?: string | null;
}

export interface AskOut {
  answer: string;
  tools_used: ToolCall[];
  sources: Source[];
  confidence: "high" | "medium" | "low";
  plan_id: number | null;
  prompt_version: string;
  latency_ms: number;
}

export interface Plan {
  id: number;
  hazard: string;
  summary: string;
  alert_text: string;
  communities: string[];
  sources: string[];
  status: "pending" | "approved" | "rejected";
  created_at: string;
}

export interface EventInfo {
  id: number;
  name: string;
  hazard: "fire" | "flood" | "weather";
  start: string;
  end: string;
  region: string;
  center_lat: number;
  center_lon: number;
  outcome: string | null;
}

export interface ReplayOut {
  event: EventInfo;
  hour: number;
  as_of: string;
  total_hours: number;
  items: FeedItem[];
  timeline: Record<string, any>[];
  summary: Record<string, any>;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.errors) msg = body.errors.map((e: any) => `${e.field}: ${e.message}`).join("; ");
      else if (body.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; database: string; models: Record<string, boolean> }>("/health"),
  feed: (hazard: string) => request<FeedOut>(`/feeds/live?hazard=${hazard}`),
  ask: (question: string, replay_event_id?: number, replay_hour?: number) =>
    request<AskOut>("/agent/ask", {
      method: "POST",
      body: JSON.stringify({ question, replay_event_id: replay_event_id ?? null, replay_hour: replay_hour ?? null }),
    }),
  plans: (status?: string) => request<Plan[]>(`/plans${status ? `?status=${status}` : ""}`),
  decide: (id: number, decision: "approved" | "rejected", approved_by: string, edited_alert_text?: string, note?: string) =>
    request<{ plan_id: number; status: string; delivery: Record<string, string> }>(`/plans/${id}/approve`, {
      method: "POST",
      body: JSON.stringify({ decision, approved_by, edited_alert_text: edited_alert_text ?? null, note: note ?? null }),
    }),
  events: () => request<EventInfo[]>("/events"),
  replay: (id: number, hour: number) => request<ReplayOut>(`/replay/${id}?hour=${hour}`),
  insights: () => request<Record<string, any>>("/insights"),
};
