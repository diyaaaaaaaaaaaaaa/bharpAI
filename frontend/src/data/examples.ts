/**
 * Made-up cases. Real cases can replace EXAMPLE_CASES later, as long as they have the shape of `Case`.
 * Every page that shows them has the label "Example data".
 */

export type Status = "needs-you" | "working" | "recovered" | "not-saved" | "already-paid";

export interface Step {
  time: string;
  title: string;
  detail: string;
}

export interface Case {
  id: number;
  /** Whole rupees, for showing only. */
  rupees: number;
  reason: string;
  namedBy: "AI" | "rule";
  status: Status;
  /** Whether its action had to wait for a person at some time. */
  held: boolean;
  steps: Step[];
  /** Only for a case that waits for a person. */
  ask?: { action: string; note: string; hoursLeft: number };
}

export interface SystemState {
  worker: string;
  database: string;
  news: string;
  jobsWaiting: number;
  jobsFailed: number;
}

const step = (time: string, title: string, detail = ""): Step => ({ time, title, detail });
const byRule = (time: string) => step(time, "A rule named the reason", "No AI was used.");
const stopped = (time: string) => step(time, "Stopped for you", "The amount is above your limit.");

/** Newest first. */
export const EXAMPLE_CASES: Case[] = [
  {
    id: 108, rupees: 6000, reason: "Unclear", namedBy: "AI", status: "needs-you", held: true,
    ask: { action: "Make a payment link", note: "No clear reason. Wants to make a payment link.", hoursLeft: 71 },
    steps: [
      step("11:02", "Payment failed", "The bank’s message did not explain why."),
      step("11:02", "AI read the message", "It answered “unclear”."),
      stopped("11:07"),
    ],
  },
  {
    id: 107, rupees: 7570, reason: "The bank was down", namedBy: "rule", status: "needs-you", held: true,
    ask: { action: "Try the payment again", note: "The bank was down. Wants to try again.", hoursLeft: 66 },
    steps: [step("10:41", "Payment failed", "The bank did not answer."), byRule("10:41"), stopped("10:46")],
  },
  {
    id: 106, rupees: 5820, reason: "Card declined", namedBy: "rule", status: "needs-you", held: true,
    ask: { action: "Offer UPI instead", note: "The card was declined. Wants to offer UPI.", hoursLeft: 58 },
    steps: [step("09:55", "Payment failed", "The card was declined."), byRule("09:55"), stopped("09:56")],
  },
  {
    id: 105, rupees: 1499, reason: "The bank was down", namedBy: "rule", status: "recovered", held: false,
    steps: [
      step("09:20", "Payment failed", "The bank was down."), byRule("09:20"),
      step("09:25", "Checked again", "Still unpaid."), step("09:25", "Made one payment link"),
      step("09:31", "Recovered", "The customer paid."),
    ],
  },
  {
    id: 104, rupees: 2150, reason: "The bank was down", namedBy: "rule", status: "working", held: false,
    steps: [
      step("08:48", "Payment failed", "The bank was down."), byRule("08:48"),
      step("08:49", "Waiting", "It will check again later today."),
    ],
  },
  {
    id: 103, rupees: 899, reason: "Unclear", namedBy: "AI", status: "already-paid", held: false,
    steps: [
      step("08:12", "Payment failed", "The message made no sense."),
      step("08:12", "AI read the message", "It answered “unclear”."),
      step("08:17", "Checked first", "The customer had already paid."),
      step("08:17", "Closed", "No link and no message."),
    ],
  },
  {
    id: 102, rupees: 3200, reason: "Card declined", namedBy: "AI", status: "recovered", held: false,
    steps: [
      step("Tue", "Payment failed", "A long, messy bank message."),
      step("Tue", "AI read the message", "It answered “card declined”."),
      step("Tue", "Offered UPI"), step("Tue", "Recovered", "The customer paid by UPI."),
    ],
  },
  {
    id: 101, rupees: 640, reason: "Not enough money", namedBy: "rule", status: "not-saved", held: false,
    steps: [
      step("Mon", "Payment failed", "Not enough money in the account."),
      step("Mon", "Tried up to the limit", "The limit was reached."),
      step("Tue", "Closed", "It stopped instead of asking again."),
    ],
  },
];

/** The three cases to try on the landing page. */
export const CASES_TO_TRY = [108, 107, 106];
/** The case that the landing page opens, and the one that "Case story" starts with. */
export const FIRST_STORY = 105;

export const EXAMPLE_SYSTEM: SystemState = {
  worker: "Running", database: "Connected", news: "Arriving", jobsWaiting: 2, jobsFailed: 0,
};
