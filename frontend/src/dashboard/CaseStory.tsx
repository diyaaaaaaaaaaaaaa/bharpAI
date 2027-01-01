import { rupees } from "../data/words";
import { AskButtons } from "../shared/AskButtons";
import { Button } from "../shared/Button";
import { ExampleTag, StatusTag } from "../shared/Tag";
import { pageAddress, storyAddress } from "../state/route";
import { useStore } from "../state/store";
import "./CaseStory.css";
import { Facts } from "./Facts";
import { PageTitle } from "./PageTitle";

export function CaseStory({ id, onDecided }: { id: number; onDecided: () => void }) {
  const { cases, decide } = useStore();
  const at = cases.findIndex((one) => one.id === id);
  if (at < 0) {
    return (
      <>
        <PageTitle title="No such case"><ExampleTag /></PageTitle>
        <div className="box"><p className="empty">There is no case with this number. <a href={pageAddress("cases")}>See all cases</a></p></div>
      </>
    );
  }
  const [one, newer, older] = [cases[at], cases[at - 1], cases[at + 1]];
  return (
    <>
      <PageTitle title={`${rupees(one.rupees)}, case ${one.id}`}>
        <ExampleTag />
        <div className="go">
          {newer && <Button tone="grey" href={storyAddress(newer.id)}>Newer</Button>}
          {older && <Button tone="grey" href={storyAddress(older.id)}>Older</Button>}
        </div>
      </PageTitle>
      <div className="cols">
        <div className="box s7">
          <h2>What happened</h2>
          <ol className="story">
            {one.steps.map(({ time, title, detail }, i) => (
              <li key={i}><time>{time}</time><div><b>{title}</b><span className="soft">{detail}</span></div></li>
            ))}
          </ol>
        </div>
        <div className="box s5">
          <h2>Facts</h2>
          <Facts facts={[
            ["Status", <StatusTag status={one.status} />],
            ["Why it failed", one.reason],
            ["Who named the reason", one.namedBy === "AI" ? "The AI" : "A fixed rule"],
            ["Needs a yes?", one.held ? "Yes, above your limit" : "No"],
          ]} />
          {one.status === "needs-you" && (
            <div className="go note">
              <AskButtons one={one} onDecide={(decision) => {
                decide(one.id, decision);
                onDecided();
              }} />
            </div>
          )}
        </div>
      </div>
    </>
  );
}
