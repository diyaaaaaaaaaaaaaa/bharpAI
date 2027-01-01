import { useState } from "react";
import type { Status } from "../data/examples";
import { STATUS } from "../data/words";
import { ExampleTag } from "../shared/Tag";
import { useStore } from "../state/store";
import { CaseList } from "./CaseList";
import "./Cases.css";
import { PageTitle } from "./PageTitle";

const FILTERS: ("all" | Status)[] = ["all", "needs-you", "working", "recovered", "not-saved", "already-paid"];

export function Cases() {
  const { cases } = useStore();
  const [filter, setFilter] = useState<"all" | Status>("all");
  return (
    <>
      <PageTitle title="Cases">
        <div className="filters">
          {FILTERS.map((one) => (
            <button key={one} type="button" aria-pressed={filter === one} onClick={() => setFilter(one)}>
              {one === "all" ? "All" : STATUS[one].text}
            </button>
          ))}
        </div>
        <ExampleTag />
      </PageTitle>
      <div className="box"><CaseList cases={cases.filter((one) => filter === "all" || one.status === filter)} /></div>
    </>
  );
}
