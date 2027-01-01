import { rupees } from "../data/words";
import { AskButtons } from "../shared/AskButtons";
import { ExampleTag } from "../shared/Tag";
import { storyAddress } from "../state/route";
import { useStore } from "../state/store";
import { PageTitle } from "./PageTitle";
import "./Waiting.css";

export function Waiting({ onDecided }: { onDecided: () => void }) {
  const { cases, decide } = useStore();
  const waiting = cases.filter((one) => one.status === "needs-you");
  return (
    <>
      <PageTitle title="Waiting for you"><ExampleTag /></PageTitle>
      {waiting.length ? (
        <div className="cols">
          {waiting.map((one) => (
            <div className="box approve s4" key={one.id}>
              <b>{rupees(one.rupees)}</b>
              <p>{one.ask?.action}</p>
              <p className="soft">Why it failed: {one.reason.toLowerCase()}. Named by {one.namedBy === "AI" ? "the AI" : "a rule"}.</p>
              <p className="soft">{one.ask?.hoursLeft} hours left to answer</p>
              <div className="go">
                <AskButtons one={one} onDecide={(decision) => {
                  decide(one.id, decision);
                  onDecided();
                }} />
              </div>
              <a className="read" href={storyAddress(one.id)}>Read the story</a>
            </div>
          ))}
        </div>
      ) : (
        <div className="box"><p className="empty">Nothing needs you right now.</p></div>
      )}
    </>
  );
}
