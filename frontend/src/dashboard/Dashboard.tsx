import { useLayoutEffect, useRef } from "react";
import { forgetPlace } from "../landing/Landing";
import { Button } from "../shared/Button";
import { Header } from "../shared/Header";
import { PAGES, pageAddress } from "../state/route";
import type { DashboardRoute } from "../state/route";
import { CaseStory } from "./CaseStory";
import { Cases } from "./Cases";
import "./Dashboard.css";
import { Evidence } from "./Evidence";
import { Overview } from "./Overview";
import { System } from "./System";
import { Waiting } from "./Waiting";

export function Dashboard({ route }: { route: DashboardRoute }) {
  const { page, caseId } = route;
  const main = useRef<HTMLElement>(null);
  const tabs = useRef<HTMLElement>(null);
  const shown = useRef(`${page} ${caseId}`);

  const toTop = () => {
    window.scrollTo({ top: 0, behavior: "instant" });
    main.current?.querySelector("h1")?.focus({ preventScroll: true });
  };

  useLayoutEffect(() => {
    document.title = `${PAGES.find(([key]) => key === page)![1]} | BharpAI`;
    const tab = tabs.current?.querySelector<HTMLElement>("[aria-current]");
    if (tab && tabs.current) tabs.current.scrollLeft = tab.offsetLeft - tabs.current.offsetLeft - 60;
  }, [page]);

  // After a change of page, start at its top, and let a screen reader read its heading.
  useLayoutEffect(() => {
    const now = `${page} ${caseId}`;
    if (shown.current !== now) toTop();
    shown.current = now;
  }, [page, caseId]);
  useLayoutEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, []);

  return (
    <>
      <a className="skip" href={pageAddress(page)} onClick={(event) => {
        event.preventDefault();
        toTop();
      }}>Skip to content</a>
      <Header className="appnav" logoLabel="BharpAI, back to the site" onLogo={forgetPlace}>
        <nav className="tabs" aria-label="Dashboard" ref={tabs}>
          {PAGES.map(([key, text]) => (
            <a key={key} href={pageAddress(key)} aria-current={key === page ? "page" : undefined}>{text}</a>
          ))}
        </nav>
        <Button tone="grey" href="#top" onClick={forgetPlace}>Exit</Button>
      </Header>
      <main className="screen app" ref={main}>
        {page === "overview" && <Overview />}
        {page === "waiting" && <Waiting onDecided={toTop} />}
        {page === "cases" && <Cases />}
        {page === "story" && <CaseStory id={caseId} onDecided={toTop} />}
        {page === "evidence" && <Evidence />}
        {page === "system" && <System />}
      </main>
    </>
  );
}
