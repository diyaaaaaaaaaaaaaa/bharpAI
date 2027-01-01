import { createContext, useContext, useMemo, useReducer } from "react";
import type { ReactNode } from "react";
import { EXAMPLE_CASES } from "../data/examples";
import type { Case, Step } from "../data/examples";

/** What the landing page and the dashboard share: the example cases, and the amount above which BharpAI asks. */
interface State {
  cases: Case[];
  limit: number;
}

export type Decision = "approve" | "reject" | "undo";
type Change = { kind: "limit"; limit: number } | { kind: Decision; id: number };

/** In rupees. 0 means: every retry and every offer of another way to pay waits. Messages never wait. */
export const FIRST_LIMIT = 5000;
export const HIGHEST_LIMIT = 100_000;

const APPROVED: Step = { time: "Now", title: "You approved it", detail: "It checks once more, then acts." };
const REJECTED: Step = { time: "Now", title: "You rejected it", detail: "Nothing ran." };

function decide(one: Case, kind: Decision): Case {
  const waits = one.status === "needs-you";
  if (kind === "undo") {
    return waits ? one : { ...one, status: "needs-you", steps: one.steps.filter((s) => s !== APPROVED && s !== REJECTED) };
  }
  if (!waits) return one;
  return kind === "approve"
    ? { ...one, status: "working", steps: [...one.steps, APPROVED] }
    : { ...one, status: "not-saved", steps: [...one.steps, REJECTED] };
}

function reduce(state: State, change: Change): State {
  if (change.kind === "limit") return { ...state, limit: change.limit };
  const { kind, id } = change;
  return { ...state, cases: state.cases.map((one) => (one.id === id && one.held ? decide(one, kind) : one)) };
}

interface Store extends State {
  setLimit: (limit: number) => void;
  decide: (id: number, decision: Decision) => void;
}

const StoreContext = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [state, change] = useReducer(reduce, { cases: EXAMPLE_CASES, limit: FIRST_LIMIT });
  const store = useMemo<Store>(
    () => ({
      ...state,
      setLimit: (limit) => change({ kind: "limit", limit }),
      decide: (id, decision) => change({ kind: decision, id }),
    }),
    [state],
  );
  return <StoreContext.Provider value={store}>{children}</StoreContext.Provider>;
}

export function useStore(): Store {
  const store = useContext(StoreContext);
  if (!store) throw new Error("useStore needs a StoreProvider");
  return store;
}
