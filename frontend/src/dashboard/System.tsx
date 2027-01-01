import { useState } from "react";
import type { FormEvent } from "react";
import { HOURS_TO_ANSWER } from "../data/evidence";
import { EXAMPLE_SYSTEM } from "../data/examples";
import { rupees } from "../data/words";
import { ExampleTag, Tag } from "../shared/Tag";
import { HIGHEST_LIMIT, useStore } from "../state/store";
import { Facts } from "./Facts";
import { PageTitle } from "./PageTitle";
import "./System.css";

export function System() {
  const { limit, setLimit } = useStore();
  const [typed, setTyped] = useState(String(limit));
  const [said, setSaid] = useState(
    "This covers retries and offers of another way to pay. With 0, every one of them waits for you. Messages to customers never wait. Cases already waiting keep waiting.",
  );

  const save = (event: FormEvent) => {
    event.preventDefault();
    const text = typed.trim();
    const amount = Number(text);
    if (!/^[0-9]+$/.test(text) || amount > HIGHEST_LIMIT) {
      setSaid("Type a whole amount from 0 to 1,00,000.");
      return;
    }
    setLimit(amount);
    setTyped(String(amount));
    const above = amount ? ` above ${rupees(amount)}` : "";
    setSaid(`Saved. Every new retry and every offer of another way to pay${above} will wait for you. Messages to customers never wait.`);
  };

  return (
    <>
      <PageTitle title="System"><ExampleTag /></PageTitle>
      <div className="cols">
        <div className="box s6">
          <h2>Is it running?</h2>
          <Facts facts={[
            ["Background worker", <Tag tone="ok">{EXAMPLE_SYSTEM.worker}</Tag>],
            ["Database", <Tag tone="ok">{EXAMPLE_SYSTEM.database}</Tag>],
            ["News from Razorpay", <Tag tone="ok">{EXAMPLE_SYSTEM.news}</Tag>],
            ["Jobs waiting", EXAMPLE_SYSTEM.jobsWaiting],
            ["Jobs that failed", EXAMPLE_SYSTEM.jobsFailed],
          ]} />
        </div>
        <div className="box s6">
          <h2><label htmlFor="amount">Ask me above this amount</label></h2>
          <form className="set" onSubmit={save} noValidate>
            <span>₹</span>
            <input id="amount" inputMode="numeric" autoComplete="off" value={typed} aria-describedby="amount-said"
              onChange={(event) => setTyped(event.target.value)} />
            <button className="btn main" type="submit">Save</button>
            <p className="small soft" id="amount-said" role="status">{said}</p>
          </form>
          <h2 className="second">Limits it cannot break</h2>
          <Facts facts={[
            ["Payment links", "One per order"],
            ["Before acting", "Checks if it is paid"],
            ["Time to answer", `${HOURS_TO_ANSWER} hours`],
          ]} />
        </div>
      </div>
    </>
  );
}
