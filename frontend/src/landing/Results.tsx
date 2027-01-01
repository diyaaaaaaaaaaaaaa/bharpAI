import { MESSY_SAVED, PAYMENTS, PAYMENTS_SAVED } from "../data/evidence";
import { names, vars } from "../shared/style";
import { useSeen } from "../state/motion";
import "./Results.css";

const METHODS = [
  { label: "Try once more", percent: PAYMENTS_SAVED.tryOnce },
  { label: "Retry up to the limit", percent: PAYMENTS_SAVED.retryToLimit },
  { label: "Our first AI agent", percent: PAYMENTS_SAVED.firstAgent },
  { label: "One rule per reason", percent: PAYMENTS_SAVED.rulePerReason, hot: true },
  { label: "Try everything, in order", percent: PAYMENTS_SAVED.tryEverything },
];

export function Results() {
  const [list, seen] = useSeen<HTMLOListElement>();
  return (
    <div className="white">
      <section className="screen" id="results">
        <div className="head">
          <h2>Simple rules beat our first AI agent.</h2>
          <p>So we rebuilt it. Messy messages are still hard: the new agent saves {MESSY_SAVED.newAgent}% of them, and a fixed order of three tries saves {MESSY_SAVED.fixedOrder}%.</p>
        </div>
        <ol className={names("fill methods", seen && "seen")} ref={list}>
          {METHODS.map(({ label, percent, hot }, i) => (
            <li key={label} className={hot ? "on" : undefined}>
              <span>{label}</span>
              <u style={vars({ "--w": `${percent}%`, "--n": i })} />
              <b>{Math.round(percent)}%</b>
            </li>
          ))}
        </ol>
        <p className="small soft">Payments saved, out of {PAYMENTS} simulated failures. This compares methods and does not predict real revenue.</p>
      </section>
    </div>
  );
}
