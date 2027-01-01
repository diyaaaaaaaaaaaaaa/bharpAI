/**
 * Every number that the site states about BharpAI. Nothing here is example data.
 * Each one was checked against the report that its comment names. Change a number only together with its report.
 */

/** backend/saved_rules_first/rules_first/report.txt, part 1: causes named right, out of 96 readable messages. */
export const REASONS = { of: 96, ai: 96, keywords: 77 };

/** The same report, part 2, "Messy messages (120 cases)", column "recovered". In percent. */
export const MESSY_SAVED = { keywordRules: 37, newAgent: 38, firstAgent: 42, fixedOrder: 52 };

/** The same table, row "Version B": 2.9 seconds per case, and $0.028 for 120 calls. Both are rounded. */
export const READING = { seconds: 3, dollars: "0.0002" };

/**
 * backend/results.json, summary.strategies (rebuilt from backend/saved_runs by build_dashboard.py): recovered, out of
 * 70 simulated payments. 21, 28, 34, 40 and 50 cases. In percent.
 */
export const PAYMENTS = 70;
export const PAYMENTS_SAVED = {
  tryOnce: (21 / PAYMENTS) * 100,
  retryToLimit: (28 / PAYMENTS) * 100,
  firstAgent: (34 / PAYMENTS) * 100,
  rulePerReason: (40 / PAYMENTS) * 100,
  tryEverything: (50 / PAYMENTS) * 100,
};

/** backend/saved_attack_test/b_attacks/report.txt, part 1: "runs that could show an effect: 7 of 24 fooled". */
export const ATTACKS = { fooled: 7, of: 24 };

/**
 * 0 in every live test: "Rules broken: 0" in the attack report above, "breaks 0" for version B in the rules-first
 * report, and 0 of 148 runs in the first injection test (README.md, "Safety: prompt injection").
 */
export const LIMITS_BROKEN = 0;

/** backend/saved_razorpay_run/summary.txt: runs A to E ended as planned, on 31 December 2026. */
export const RAZORPAY_RUNS = { asPlanned: 5, of: 5 };

/** backend/saved_razorpay_run/stories.txt, run A. 12:31:07 to 12:39:42 is 8 minutes and 35 seconds. */
export const REAL_RUN = {
  date: "31 December 2026",
  failed: "12:31:07",
  linkMade: "12:36:12",
  recovered: "12:39:42",
  waitMinutes: 5,
};

/** What `pytest` reports in backend/, with PostgreSQL. Counted on 1 January 2027. */
export const TESTS = 3060;

/** backend/case_store.py, APPROVE_WITHIN_HOURS. */
export const HOURS_TO_ANSWER = 72;
