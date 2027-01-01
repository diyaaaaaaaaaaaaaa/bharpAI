import type { Case } from "../data/examples";
import { rupees } from "../data/words";
import { StatusTag } from "../shared/Tag";
import { storyAddress } from "../state/route";
import "./CaseList.css";

export function CaseList({ cases }: { cases: Case[] }) {
  if (!cases.length) return <p className="empty soft">No cases here.</p>;
  return (
    <ul className="list">
      {cases.map((one) => (
        <li key={one.id}>
          <a href={storyAddress(one.id)}>
            <span>{rupees(one.rupees)}</span>
            <span>{one.reason}</span>
            <span className="soft">Case {one.id}</span>
            <StatusTag status={one.status} />
          </a>
        </li>
      ))}
    </ul>
  );
}
