export type CaseStatus = "resolved" | "escalated" | "unresolved" | "pending_approval" | "error";

export interface HistoryEntry {
  action: string;
  result: Record<string, unknown>;
  blocked?: boolean;
  requires_approval?: boolean;
}

export type TrailOutcome =
  | "executed"
  | "blocked"
  | "pending_approval"
  | "invalid"
  | "skipped"
  | "message_not_sent";

// One line of the full case trail. Absent in results saved before the trail existed.
export interface TrailReasoning {
  kind: "reasoning";
  turn: number;
  time: string; // ISO 8601, UTC
  text: string; // the model's own words: untrusted, always shown as plain text
  truncated: boolean;
}

export interface TrailAction {
  kind: "action";
  turn: number;
  time?: string; // ISO 8601, UTC. Absent when the run did not save it.
  action: string;
  input: Record<string, unknown> | null; // validated input; null when invalid or skipped
  outcome: TrailOutcome;
  reason: string;
  result: string | null;
}

// The run stopped with an error. Only a short, safe type is saved, never the raw error text.
export interface TrailError {
  kind: "error";
  turn: number;
  time: string; // ISO 8601, UTC
  error_type: string;
}

export type TrailEntry = TrailReasoning | TrailAction | TrailError;

export interface GuardrailBlock {
  action: string;
  input: Record<string, unknown>;
  reason: string;
}

export interface ApprovalFlag {
  action: string;
  input: Record<string, unknown>;
  amount?: number; // payments: the payment amount
  discount_value?: number; // checkouts: rupees of discount
}

// Payments and checkouts are separate views and are never added together.
export type Kind = "payment" | "checkout";

// One case in either view. api.ts fills `id`, `amount` and `cause` from the two saved formats.
export interface Case {
  id: string;
  cause: string; // payments: the gateway response. checkouts: the drop-off stage and the session signal
  customer_id: string;
  // Not in the saved evaluation run, so hidden there.
  customer_name?: string;
  payment_method?: string;
  created_at?: string;
  amount: number;
  status: CaseStatus;
  // Why the case closed without a closing action, for example when the model chose no action.
  close_reason?: string;
  attempts_made?: number; // payments only
  // How many retries this case's cause allows, sent by the backend from limits.py.
  // Absent in older saved results: then only the number of attempts is shown.
  retry_limit?: number;
  // NOTE: these are lists (one entry per blocked/flagged action), not
  // counts -- matches what main.py actually writes to results.json.
  guardrail_blocks: GuardrailBlock[];
  approval_flags: ApprovalFlag[];
  // Set only when the case is waiting for a human. Absent in older saved results.
  pending_action?: { action: string; input: Record<string, unknown> } | null;
  history?: HistoryEntry[];
  // The full ordered trail. Absent in older saved results; the dashboard then shows `history`.
  trail?: TrailEntry[];
}

export interface LeakageCategory {
  category: string;
  total: number;
  resolved: number;
  recovery_rate: number;
  amount_at_risk: number;
  amount_recovered: number;
}

// How the data was made. Absent in results written by main.py or checkout_trigger.py.
export interface RunInfo {
  stage: string;
  date: string; // YYYY-MM-DD
  model: string;
  seed: number;
  simulated_outcomes: boolean;
  synthetic_cases: boolean;
}

export interface Strategy {
  name: string; // "agent" or a baseline
  cases: number;
  recovered: number;
  contacts: number;
  waiting: number;
  escalated: number;
  // Baselines only: the agent's recovery rate minus this one's, with its 95% interval (0.1 = 10 points).
  agent_minus_this?: { points: number; low: number; high: number };
}

export interface Summary {
  run?: RunInfo;
  strategies?: Strategy[];
  total: number;
  resolved: number;
  escalated: number;
  unresolved: number;
  errored: number;
  // Absent in results saved before approval-first behaviour (the API fills in 0).
  pending_approval?: number;
  amount_at_risk: number;
  amount_recovered: number;
  // Only in results written by main.py or checkout_trigger.py, which have no `strategies`.
  baseline_avg_resolved?: number;
  guardrail_activations: number;
  approval_activations: number;
  approval_threshold_amount: number;
  leakage_breakdown: LeakageCategory[];
}