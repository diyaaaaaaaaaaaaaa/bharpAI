import type { Status } from "../data/examples";
import { reasons, rupees } from "../data/words";
import { BarList } from "../shared/BarList";
import { names } from "../shared/style";
import { ExampleTag } from "../shared/Tag";
import { pageAddress } from "../state/route";
import { useStore } from "../state/store";
import { CaseList } from "./CaseList";
import { PageTitle } from "./PageTitle";

export function Overview() {
  const { cases } = useStore();
  const all = (status: Status) => cases.filter((one) => one.status === status);
  const waiting = all("needs-you").length;
  const why = reasons(cases);
  return (
    <>
      <PageTitle title="Overview"><ExampleTag /></PageTitle>
      <div className="cols fit">
        <a className={names("box kpi s3", waiting > 0 && "hot-box")} href={pageAddress("waiting")}>
          <h2>Waiting for you</h2><b>{waiting}</b>
        </a>
        <div className="box kpi s3">
          <h2>Money saved</h2><b>{rupees(all("recovered").reduce((sum, one) => sum + one.rupees, 0))}</b>
        </div>
        <div className="box kpi s3"><h2>Payments saved</h2><b>{all("recovered").length}</b></div>
        <div className="box kpi s3"><h2>Still working on</h2><b>{all("working").length}</b></div>
        <div className="box s5">
          <h2>Why payments failed</h2>
          <BarList max={Math.max(4, why[0]?.[1] ?? 0)} bars={why.map(([label, value], i) => ({ label, value, hot: !i }))} />
        </div>
        <div className="box s7"><h2>Latest cases</h2><CaseList cases={cases.slice(0, 5)} /></div>
      </div>
    </>
  );
}
