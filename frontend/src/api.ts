import type { Case, Kind, Summary } from "./types";

// Change this if your FastAPI server runs somewhere other than the
// uvicorn default.
const API_BASE = "http://127.0.0.1:8000";

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) {
    throw new Error(`${path} failed: ${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

type Raw = Record<string, any>;

function toSummary(raw: Raw): Summary {
  return {
    ...raw,
    amount_at_risk: raw.amount_at_risk ?? raw.cart_value_at_risk,
    amount_recovered: raw.amount_recovered ?? raw.cart_value_recovered,
  } as Summary;
}

function toCase(kind: Kind, raw: Raw): Case {
  if (kind === "payment") {
    return { ...raw, id: raw.transaction_id, cause: raw.gateway_response } as Case;
  }
  const signal = raw.session_signal && raw.session_signal !== raw.drop_off_stage ? ` · ${raw.session_signal}` : "";
  return { ...raw, id: raw.session_id, amount: raw.cart_value, cause: `${raw.drop_off_stage}${signal}` } as Case;
}

export interface ViewData {
  summary: Summary;
  cases: Case[];
}

export async function fetchView(kind: Kind): Promise<ViewData> {
  const base = kind === "payment" ? "" : "/checkout";
  const [summary, cases] = await Promise.all([getJSON<Raw>(`${base}/summary`), getJSON<Raw[]>(`${base}/cases`)]);
  return { summary: toSummary(summary), cases: cases.map((c) => toCase(kind, c)) };
}
