import type { Case, Status } from "./examples";

export const CODE_ADDRESS = "https://github.com/diyaaaaaaaaaaaaaa/bharpAI";

export const number = (n: number) => n.toLocaleString("en-IN");
export const rupees = (n: number) => `₹${number(n)}`;

export const STATUS: Record<Status, { text: string; tone?: "you" | "ok" }> = {
  "needs-you": { text: "Needs you", tone: "you" },
  working: { text: "Working" },
  recovered: { text: "Recovered", tone: "ok" },
  "not-saved": { text: "Not saved" },
  "already-paid": { text: "Already paid" },
};

/** How often each reason occurs, the most common first. */
export function reasons(cases: Case[]): [string, number][] {
  const count = new Map<string, number>();
  for (const one of cases) count.set(one.reason, (count.get(one.reason) ?? 0) + 1);
  return [...count].sort((a, b) => b[1] - a[1]);
}
