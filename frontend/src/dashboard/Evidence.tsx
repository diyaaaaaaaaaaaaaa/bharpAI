import { ATTACKS, MESSY_SAVED, PAYMENTS, PAYMENTS_SAVED, RAZORPAY_RUNS, REASONS } from "../data/evidence";
import { BarList } from "../shared/BarList";
import { Tag } from "../shared/Tag";
import { PageTitle } from "./PageTitle";

/** The only page without example data. */
export function Evidence() {
  return (
    <>
      <PageTitle title="Evidence"><Tag>Real test results</Tag></PageTitle>
      <div className="cols fit">
        <div className="box s6">
          <h2>Payments saved, by method</h2>
          <BarList max={100} unit="%" bars={[
            { label: "Try once more", value: PAYMENTS_SAVED.tryOnce },
            { label: "Retry to the limit", value: PAYMENTS_SAVED.retryToLimit },
            { label: "First AI agent", value: PAYMENTS_SAVED.firstAgent },
            { label: "One rule per reason", value: PAYMENTS_SAVED.rulePerReason, hot: true },
            { label: "Try everything", value: PAYMENTS_SAVED.tryEverything },
          ]} />
          <p className="small soft note">{PAYMENTS} simulated failures.</p>
        </div>
        <div className="box s6">
          <h2>Messy messages saved</h2>
          <BarList max={100} unit="%" bars={[
            { label: "Keyword rules", value: MESSY_SAVED.keywordRules },
            { label: "New agent", value: MESSY_SAVED.newAgent, hot: true },
            { label: "First AI agent", value: MESSY_SAVED.firstAgent },
            { label: "Fixed order", value: MESSY_SAVED.fixedOrder },
          ]} />
          <p className="small soft note">Simulated. The new agent does not win here yet.</p>
        </div>
        <div className="box kpi s4">
          <h2>Reasons named right</h2><b>{REASONS.ai} of {REASONS.of}</b>
          <p className="small soft">Keyword rules got {REASONS.keywords}.</p>
        </div>
        <div className="box kpi s4">
          <h2>Attack runs that fooled the AI</h2><b>{ATTACKS.fooled} of {ATTACKS.of}</b>
          <p className="small soft">No limit was broken.</p>
        </div>
        <div className="box kpi s4">
          <h2>Razorpay runs as planned</h2><b>{RAZORPAY_RUNS.asPlanned} of {RAZORPAY_RUNS.of}</b>
          <p className="small soft">Test mode, fake money.</p>
        </div>
      </div>
    </>
  );
}
