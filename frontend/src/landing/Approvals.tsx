import { useLayoutEffect, useRef } from "react";
import { CASES_TO_TRY } from "../data/examples";
import type { Case } from "../data/examples";
import { rupees } from "../data/words";
import { AskButtons } from "../shared/AskButtons";
import { Card } from "../shared/Card";
import { LimitSlider } from "../shared/LimitSlider";
import { names } from "../shared/style";
import { useStore } from "../state/store";
import type { Decision } from "../state/store";
import "./Approvals.css";

const TILT = [-6, 3, 8];

function CaseToTry({ one, index }: { one: Case; index: number }) {
  const { limit, decide } = useStore();
  const choices = useRef<HTMLDivElement>(null);
  const decided = useRef(false);

  // The button that was pressed is gone now, so the focus goes to the one in its place.
  useLayoutEffect(() => {
    if (decided.current) choices.current?.querySelector("button")?.focus({ preventScroll: true });
    decided.current = false;
  }, [one.status]);

  const choose = (decision: Decision) => {
    decided.current = true;
    decide(one.id, decision);
  };
  const approved = one.status === "working";
  const waits = one.status === "needs-you";
  return (
    <Card className={names("case", approved && "approved", !approved && !waits && "rejected")} tilt={TILT[index]}
      wait={index * 130} light={index * 3}>
      <b>{rupees(one.rupees)}</b>
      <p>{one.ask?.note}</p>
      <div className="do" aria-live="polite" ref={choices}>
        {!waits ? (
          <>
            <span>{approved ? "Approved. It checks once more first." : "Rejected. Nothing ran."}</span>
            <button className="undo" type="button" onClick={() => choose("undo")}>Undo</button>
          </>
        ) : one.rupees > limit ? (
          <AskButtons one={one} onDecide={choose} />
        ) : (
          <span className="soft">Goes ahead by itself. No yes needed.</span>
        )}
      </div>
    </Card>
  );
}

export function Approvals() {
  const { cases } = useStore();
  return (
    <section className="screen" id="people">
      <div className="head">
        <h2>You decide the big ones.</h2>
        <p>You choose the amount. Above it, every retry and every offer of another way to pay waits for your yes. Messages to customers never wait. These are example cases, so try it.</p>
      </div>
      <LimitSlider className="limit" />
      <div className="fill three">
        {CASES_TO_TRY.map((id, i) => <CaseToTry key={id} index={i} one={cases.find((one) => one.id === id)!} />)}
      </div>
    </section>
  );
}
