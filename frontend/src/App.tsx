import { useEffect, useRef, useState } from "react";
import { fetchView, type ViewData } from "./api";
import type { Case, CaseStatus, HistoryEntry, Kind, RunInfo, Strategy, Summary, TrailEntry } from "./types";
// @ts-ignore - CSS is handled by the bundler; no TypeScript declaration is configured.
import "./index.css";

type FilterValue = "all" | CaseStatus;

// One readable name per status, used everywhere. Display text only: the API values are unchanged.
const STATUS_LABEL: Record<CaseStatus, string> = {
  resolved: "Resolved",
  escalated: "Escalated",
  unresolved: "Unresolved",
  pending_approval: "Held for review",
  error: "Error",
};

function statusLabel(status: string): string {
  return STATUS_LABEL[status as CaseStatus] ?? status;
}

const VIEWS: { kind: Kind; label: string; noun: string }[] = [
  { kind: "payment", label: "Failed payments", noun: "payments" },
  { kind: "checkout", label: "Abandoned checkouts", noun: "checkouts" },
];

export default function App() {
  const [data, setData] = useState<Record<Kind, ViewData> | null>(null);
  const [kind, setKind] = useState<Kind>("payment");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function loadAll() {
    setLoading(true);
    setError(null);
    try {
      const [payment, checkout] = await Promise.all([fetchView("payment"), fetchView("checkout")]);
      setData({ payment, checkout });
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Could not reach the API. Is `uvicorn api:app --reload` running?"
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll();
  }, []);

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>BharpAI</h1>
          <div className="subtitle">Payment and checkout recovery, saved results</div>
        </div>
        <button className="refresh-btn" onClick={loadAll} disabled={loading}>
          {loading ? "Loading…" : "Refresh"}
        </button>
      </header>

      {error && (
        <div className="error-state">
          <div className="title">Couldn't load data</div>
          <div>{error}</div>
        </div>
      )}

      {!error && loading && <div className="loading">Loading results…</div>}

      {!error && !loading && data && (
        <>
          <nav className="view-tabs" aria-label="Results">
            {VIEWS.map((v) => (
              <button
                key={v.kind}
                className={`view-tab ${kind === v.kind ? "active" : ""}`}
                aria-pressed={kind === v.kind}
                onClick={() => setKind(v.kind)}
              >
                {v.label} ({data[v.kind].summary.total})
              </button>
            ))}
          </nav>
          {/* The key starts each view fresh: a filter or a selected case never carries over. */}
          <View key={kind} kind={kind} data={data[kind]} />
        </>
      )}
    </div>
  );
}

function View({ kind, data }: { kind: Kind; data: ViewData }) {
  const { summary, cases } = data;
  const [filter, setFilter] = useState<FilterValue>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const stepsRef = useRef<HTMLDivElement>(null);
  const noun = VIEWS.find((v) => v.kind === kind)!.noun;

  const visibleCases = filter === "all" ? cases : cases.filter((c) => c.status === filter);
  const selectedCase = cases.find((c) => c.id === selectedId) ?? null;

  useEffect(() => {
    // On narrow screens the steps sit under the list, so bring them into view.
    if (selectedId && window.matchMedia("(max-width: 860px)").matches) {
      stepsRef.current?.scrollIntoView({ block: "start" });
    }
  }, [selectedId]);

  return (
    <>
      <RunBanner run={summary.run} />
      <StatsRow summary={summary} noun={noun} />
      <StrategyTable strategies={summary.strategies ?? []} noun={noun} />
      <DistributionBar summary={summary} />
      <ApprovalPanel kind={kind} cases={cases} threshold={summary.approval_threshold_amount} />
      <GuardrailPanel cases={cases} totalBlocks={summary.guardrail_activations} />
      <LeakagePanel kind={kind} summary={summary} />
      <div className="main">
        <div className="panel">
          <div className="panel-header">
            <h2>Cases ({visibleCases.length})</h2>
            <StatusFilters value={filter} onChange={setFilter} />
          </div>
          <div className="case-list">
            {visibleCases.map((c) => (
              <CaseRow key={c.id} caseData={c} selected={c.id === selectedId} onClick={() => setSelectedId(c.id)} />
            ))}
            {visibleCases.length === 0 && <div className="detail-empty">No cases with this status.</div>}
          </div>
        </div>
        <div className="panel" ref={stepsRef}>
          <div className="panel-header">
            <h2>What the agent did, step by step</h2>
          </div>
          {selectedCase ? (
            <CaseDetail caseData={selectedCase} />
          ) : (
            <div className="detail-empty">Select a case to see each step the agent took.</div>
          )}
        </div>
      </div>
    </>
  );
}

function RunBanner({ run }: { run?: RunInfo }) {
  if (!run) {
    return <div className="run-banner">No run details are saved with this data.</div>;
  }
  return (
    <div className="run-banner">
      <strong>Simulated outcomes.</strong> The agent's decisions are real replies from {run.model}, run on{" "}
      {formatDate(run.date)}. The cases are synthetic, and whether an action worked was simulated with invented odds. No
      payment was charged and no message was sent. Use these numbers to compare strategies, not to predict revenue.
    </div>
  );
}

const STRATEGY_LABEL: Record<string, string> = {
  agent: "BharpAI agent",
  retry_once: "Retry once",
  retry_to_limit: "Retry to the limit",
  rule_per_cause: "Rule per failure cause",
  try_every_action: "Try every allowed action",
  reminder_once: "One reminder",
  rule_per_stage: "Rule per drop-off stage",
  ladder: "Reminder, then discount, then ad",
};

// "0.0" and never "+0.0", as in the README.
function points(value: number): string {
  const text = (value * 100).toFixed(1);
  if (Number(text) === 0) return "0.0";
  return value > 0 ? `+${text}` : text;
}

function verdict(d: { low: number; high: number }): string {
  if (d.low > 0) return "agent ahead";
  if (d.high < 0) return "agent behind";
  return "no clear difference";
}

function StrategyTable({ strategies, noun }: { strategies: Strategy[]; noun: string }) {
  if (strategies.length === 0) return null;
  // Fewest recovered first, as in the README. The agent keeps its real place.
  const rows = [...strategies].sort((a, b) => a.recovered - b.recovered);
  return (
    <div className="distribution">
      <div className="row">
        <div className="title">The agent against every rule-based strategy, on the same {rows[0].cases} {noun}</div>
      </div>
      <table className="strategies">
        <thead>
          <tr>
            <th>Strategy</th>
            <th>Recovered</th>
            <th>Contacts per recovery</th>
            <th>Held, did not run</th>
            <th>Agent compared with it, in points</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((s) => {
            const per = s.recovered ? s.contacts / s.recovered : null;
            const d = s.agent_minus_this;
            return (
              <tr key={s.name} className={s.name === "agent" ? "agent" : ""}>
                <th scope="row">{STRATEGY_LABEL[s.name] ?? s.name}</th>
                <td data-label="Recovered">
                  {((100 * s.recovered) / s.cases).toFixed(1)}% ({s.recovered} of {s.cases})
                </td>
                <td data-label="Contacts per recovery">{per === null ? "n/a" : per === 0 ? "0" : per.toFixed(2)}</td>
                <td data-label="Held, did not run">{s.waiting}</td>
                <td data-label="Agent compared with it">
                  {d ? (
                    <>
                      {points(d.points)} ({points(d.low)} to {points(d.high)}){" "}
                      <span className="verdict">{verdict(d)}</span>
                    </>
                  ) : (
                    "–"
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="table-note">
        Brackets show 95% intervals. Contacts are messages, offers, ads and discounts, not retries. A held case counts as
        not recovered.
      </div>
    </div>
  );
}

function StatsRow({ summary, noun }: { summary: Summary; noun: string }) {
  const total = summary.total || 1;
  const rate = summary.resolved / total;
  const baseline = summary.baseline_avg_resolved;

  return (
    <div className="stats">
      <div className="stat">
        <div className="label">Recovered by the agent</div>
        <div className="value recovered">{(rate * 100).toFixed(1)}%</div>
        <div className="sub">
          {summary.resolved} of {summary.total} {noun}
          {baseline !== undefined && ` · single-action baseline ${pct(baseline / total)}`}
        </div>
      </div>
      <div className="stat">
        <div className="label">Held for review</div>
        <div className="value pending">{summary.pending_approval ?? 0}</div>
        <div className="sub">did not run, counted as not recovered</div>
      </div>
      <div className="stat">
        <div className="label">Value of all {noun}</div>
        <div className="value">₹{formatMoney(summary.amount_at_risk)}</div>
        <div className="sub">synthetic amounts</div>
      </div>
      <div className="stat">
        <div className="label">Value recovered</div>
        <div className="value">₹{formatMoney(summary.amount_recovered)}</div>
        <div className="sub">simulated</div>
      </div>
    </div>
  );
}

function DistributionBar({ summary }: { summary: Summary }) {
  const total = summary.total || 1;
  const resolvedW = (summary.resolved / total) * 100;
  const escalatedW = (summary.escalated / total) * 100;
  const unresolvedW = (summary.unresolved / total) * 100;
  const pendingCount = summary.pending_approval ?? 0;
  const pendingW = (pendingCount / total) * 100;
  const errorCount = summary.errored ?? 0;
  const errorW = (errorCount / total) * 100;

  return (
    <div className="distribution">
      <div className="row">
        <div className="title">How the agent's {summary.total} cases ended</div>
      </div>
      <div className="bar-track">
        <div className="bar-segment resolved" style={{ width: `${resolvedW}%` }} />
        <div className="bar-segment escalated" style={{ width: `${escalatedW}%` }} />
        <div className="bar-segment unresolved" style={{ width: `${unresolvedW}%` }} />
        <div className="bar-segment pending" style={{ width: `${pendingW}%` }} />
        <div className="bar-segment error" style={{ width: `${errorW}%` }} />
      </div>
      <div className="legend">
        <span><span className="dot" style={{ background: "var(--accent-recovered)" }} />{STATUS_LABEL.resolved} ({summary.resolved})</span>
        <span><span className="dot" style={{ background: "var(--accent-escalated)" }} />{STATUS_LABEL.escalated} ({summary.escalated})</span>
        <span><span className="dot" style={{ background: "var(--accent-unresolved)" }} />{STATUS_LABEL.unresolved} ({summary.unresolved})</span>
        {pendingCount > 0 && (
          <span><span className="dot" style={{ background: "var(--accent-approval)" }} />{STATUS_LABEL.pending_approval} ({pendingCount})</span>
        )}
        {errorCount > 0 && (
          <span><span className="dot" style={{ background: "var(--text-faint)" }} />{STATUS_LABEL.error} ({errorCount})</span>
        )}
      </div>
    </div>
  );
}

function StatusFilters({
  value,
  onChange,
}: {
  value: FilterValue;
  onChange: (v: FilterValue) => void;
}) {
  const options: FilterValue[] = ["all", "resolved", "escalated", "unresolved", "pending_approval", "error"];
  return (
    <div className="filters">
      {options.map((opt) => (
        <button
          key={opt}
          className={`filter-btn ${value === opt ? "active" : ""}`}
          onClick={() => onChange(opt)}
        >
          {opt === "all" ? "All" : statusLabel(opt)}
        </button>
      ))}
    </div>
  );
}

// Only the colour class differs here; the text always comes from STATUS_LABEL.
const STATUS_CLASS: Record<string, string> = {
  resolved: "recovered",
  escalated: "escalated",
  unresolved: "unresolved",
  pending_approval: "pending",
  error: "error",
};

function formatTimestamp(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return "";
  return d.toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function CaseRow({
  caseData,
  selected,
  onClick,
}: {
  caseData: Case;
  selected: boolean;
  onClick: () => void;
}) {
  const label = statusLabel(caseData.status);
  const className = STATUS_CLASS[caseData.status] ?? "";
  return (
    <div className={`case-row ${selected ? "selected" : ""}`} onClick={onClick}>
      <div className="left">
        <span className={`status-dot ${caseData.status}`} />
        <div className="case-row-main">
          {caseData.customer_name && (
            <span className="customer-name">{caseData.customer_name}</span>
          )}
          <span className="id">{caseData.id}</span>
          <span className="cause">
            {caseData.payment_method ? `${caseData.payment_method} · ` : ""}
            {caseData.cause}
          </span>
        </div>
      </div>
      <div className="right">
        <span className="amount">₹{formatMoney(caseData.amount)}</span>
        {caseData.attempts_made !== undefined && (
          <span className="attempts" title="Retries made, and the most allowed for this failure cause">
            {caseData.attempts_made}
            {caseData.retry_limit === undefined ? "" : `/${caseData.retry_limit}`} retries
          </span>
        )}
        <span className={`status-pill ${className}`}>{label}</span>
        {caseData.created_at && (
          <span className="timestamp">{formatTimestamp(caseData.created_at)}</span>
        )}
      </div>
    </div>
  );
}

function GuardrailPanel({
  cases,
  totalBlocks,
}: {
  cases: Case[];
  totalBlocks: number;
}) {
  // Sourced from each case's guardrail_blocks list (the actual data
  // the PolicyEngine records) rather than the history array, since
  // blocked actions are never executed and so never appended to
  // history -- only to guardrail_blocks.
  const blockedEntries = cases.flatMap((c) =>
    (c.guardrail_blocks ?? []).map((block) => ({ caseId: c.id, block }))
  );

  return (
    <div className="distribution">
      <div className="row">
        <div className="title">
          Blocked by policy: {totalBlocks} action{totalBlocks === 1 ? "" : "s"}
        </div>
      </div>
      {blockedEntries.length === 0 ? (
        <div className="table-note">The policy did not have to block any action in this run.</div>
      ) : (
        blockedEntries.map(({ caseId, block }, i) => (
          <div className="guardrail-row" key={i}>
            <span className="id">{caseId}</span>
            <span className="cause">{block.action}</span>
            <span className="reason">{block.reason}</span>
          </div>
        ))
      )}
    </div>
  );
}

function ApprovalPanel({ kind, cases, threshold }: { kind: Kind; cases: Case[]; threshold: number }) {
  // Only cases that are still waiting: their action was stopped before it ran.
  const held = cases
    .filter((c) => c.status === "pending_approval")
    .flatMap((c) => (c.approval_flags ?? []).map((flag) => ({ caseId: c.id, flag })));
  const rule =
    kind === "payment"
      ? `Retries and payment-method offers above ₹${formatMoney(threshold)} need a person's approval.`
      : `Discounts worth more than ₹${formatMoney(threshold)} need a person's approval.`;

  return (
    <div className="distribution">
      <div className="row">
        <div className="title">
          Held for review: {held.length} action{held.length === 1 ? "" : "s"}
          {held.length > 0 && (held.length === 1 ? ". It did not run." : ". None of them ran.")}
        </div>
      </div>
      <div className="table-note">{rule}</div>
      {held.map(({ caseId, flag }, i) => (
        <div className="approval-row" key={i}>
          <span className="id">{caseId}</span>
          <span className="cause">{flag.action}</span>
          <span className="reason">
            {flag.discount_value !== undefined
              ? `₹${formatMoney(flag.discount_value)} discount`
              : `₹${formatMoney(flag.amount ?? 0)} payment`}
            , held for review, did not run
          </span>
        </div>
      ))}
    </div>
  );
}

function LeakagePanel({ kind, summary }: { kind: Kind; summary: Summary }) {
  // Same category-normalization the backend does: gateway_response
  // values map to their known root cause, or "ambiguous_error" for
  // the deliberately messy raw strings. For the checkout trigger,
  // "category" is the drop-off stage instead -- either way, this
  // panel just renders whatever list of categories the batch's
  // results.json shipped.
  const rows = summary.leakage_breakdown ?? [];
  if (rows.length === 0) return null;

  const maxAtRisk = Math.max(...rows.map((r) => r.amount_at_risk), 1);

  return (
    <div className="distribution">
      <div className="row">
        <div className="title">Agent results by {kind === "payment" ? "failure cause" : "drop-off stage"} (small groups)</div>
      </div>
      {rows.map((row) => (
        <div className="guardrail-row" key={row.category}>
          <span className="id" style={{ minWidth: 150 }}>{row.category}</span>
          <span className="reason" style={{ flex: 1 }}>
            <div style={{ background: "var(--border)", height: 6, borderRadius: 3, marginBottom: 4 }}>
              <div
                style={{
                  width: `${(row.amount_at_risk / maxAtRisk) * 100}%`,
                  background: "var(--accent-unresolved)",
                  height: 6,
                  borderRadius: 3,
                }}
              />
            </div>
            {row.total} cases · {row.resolved} resolved ({pct(row.recovery_rate)}) · ₹
            {formatMoney(row.amount_at_risk)} at risk · ₹{formatMoney(row.amount_recovered)} recovered
          </span>
        </div>
      ))}
    </div>
  );
}

function CaseDetail({ caseData }: { caseData: Case }) {
  return (
    <div>
      <div className="detail-header">
        <div className="id">{caseData.id}</div>
        <div className="meta">
          {caseData.cause} · ₹{formatMoney(caseData.amount)} · customer{" "}
          {caseData.customer_id}
        </div>
        <span className={`status-badge`}>{statusLabel(caseData.status)}</span>
        {caseData.pending_action && (
          <span className="status-badge approval-badge">
            {caseData.pending_action.action} did not run
          </span>
        )}
        {(caseData.guardrail_blocks ?? []).length > 0 && (
          <span className="status-badge blocked-badge">
            {caseData.guardrail_blocks.length} action
            {caseData.guardrail_blocks.length === 1 ? "" : "s"} blocked
          </span>
        )}
      </div>
      {(caseData.trail ?? []).length > 0 ? (
        <Trail entries={caseData.trail ?? []} />
      ) : (
        <LegacyHistory history={caseData.history ?? []} />
      )}
      {caseData.close_reason && <div className="close-note">{closeReasonText(caseData.close_reason)}</div>}
    </div>
  );
}

function closeReasonText(reason: string): string {
  return reason === "model_ended_turn_without_further_action"
    ? "The model ended its turn without choosing an action, so the case was closed as unresolved."
    : `The case was closed: ${reason.replace(/_/g, " ")}.`;
}

// The full trail, in order. Everything from the model is rendered as plain text by React
// (never as HTML), and `white-space: pre-wrap` in the CSS keeps its line breaks.
function Trail({ entries }: { entries: TrailEntry[] }) {
  return (
    <div className="trail">
      {entries.map((entry, i) =>
        entry.kind === "error" ? (
          <div className="trail-entry trail-error" key={i}>
            <div className="trail-head">
              <span className="trail-turn">Turn {entry.turn}</span>
              <span className="trail-time">{formatTime(entry.time)}</span>
              <span className="trail-action">Run stopped with an error</span>
              <span className="outcome-tag outcome-invalid">{errorTypeLabel(entry.error_type)}</span>
            </div>
            <div className="trail-reason">
              No details are saved here, because error text can contain private data.
            </div>
          </div>
        ) : (
        <div className={`trail-entry trail-${entry.kind}`} key={i}>
          <div className="trail-head">
            <span className="trail-turn">Turn {entry.turn}</span>
            {entry.time && <span className="trail-time">{formatTime(entry.time)}</span>}
            {entry.kind === "reasoning" ? (
              <span className="trail-kind">model reasoning</span>
            ) : (
              <>
                <span className="trail-action">{entry.action || "(no action name)"}</span>
                <span className={`outcome-tag outcome-${entry.outcome}`}>
                  {entry.outcome === "pending_approval" ? "held for review, did not run" : entry.outcome.replace(/_/g, " ")}
                </span>
              </>
            )}
          </div>
          {entry.kind === "reasoning" ? (
            <div className="trail-text">
              {entry.text}
              {entry.truncated && <span className="truncated-tag">shortened</span>}
            </div>
          ) : (
            <>
              {entry.reason && <div className="trail-reason">{entry.reason}</div>}
              {entry.input && (
                <div className="trail-input">{JSON.stringify(entry.input)}</div>
              )}
              {entry.result && <div className="trail-result">simulated result: {entry.result.replace(/_/g, " ")}</div>}
            </>
          )}
        </div>
        )
      )}
    </div>
  );
}

function errorTypeLabel(type: string): string {
  const api = /^model_api_error_(\d{3})$/.exec(type);
  if (api) return `model API error (${api[1]})`;
  const names: Record<string, string> = {
    model_api_error: "model API error",
    timeout: "timed out",
    network_error: "network error",
    unexpected_error: "unexpected error",
  };
  return names[type] ?? "error";
}

// Results saved before the trail existed only have `history`.
function LegacyHistory({ history }: { history: HistoryEntry[] }) {
  return (
    <>
      {history.length === 0 && (
        <div className="detail-empty">No actions were recorded for this case.</div>
      )}
      {history.map((step, i) => (
        <div
          className={`history-step ${step.blocked ? "blocked" : ""} ${
            step.requires_approval ? "needs-approval" : ""
          }`}
          key={i}
        >
          <div className="action">
            {step.action}
            {step.blocked && <span className="blocked-tag">blocked</span>}
            {step.requires_approval && (
              <span className="approval-tag">needs approval</span>
            )}
          </div>
          <div className="result">{JSON.stringify(step.result, null, 2)}</div>
        </div>
      ))}
    </>
  );
}

function formatTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return `${d.toISOString().slice(11, 19)} UTC`;
}

function formatDate(day: string): string {
  return new Date(`${day}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

function formatMoney(n: number): string {
  return n.toLocaleString("en-IN", { maximumFractionDigits: 0 });
}

function pct(n: number): string {
  return `${Math.round(n * 100)}%`;
}