import { useRef } from "react";
import type { PointerEvent } from "react";
import { FIRST_STORY } from "../data/examples";
import { reasons, rupees } from "../data/words";
import { BarList } from "../shared/BarList";
import { Button } from "../shared/Button";
import { LimitSlider } from "../shared/LimitSlider";
import { ShapePicture } from "../shared/ShapePicture";
import { names, vars } from "../shared/style";
import { StatusTag } from "../shared/Tag";
import { useMotion } from "../state/motion";
import { pageAddress, storyAddress } from "../state/route";
import { useStore } from "../state/store";
import { useScrollFrame } from "./useScrollFrame";
import "./Opening.css";

const NEW_PAYMENT = 6000;
const IN_THE_PICTURE = [108, 105, 104, 103];

export function Opening() {
  const { calm, paused, setPaused } = useMotion();
  const { cases, limit } = useStore();
  const board = useRef<HTMLAnchorElement>(null);
  const peek = useRef<HTMLDivElement>(null);
  const story = cases.find((one) => one.id === FIRST_STORY)!;
  const asks = NEW_PAYMENT > limit;

  // The picture of the dashboard moves a little slower than the page.
  useScrollFrame(!calm, () => {
    const element = peek.current;
    if (element) element.style.transform = window.scrollY < window.innerHeight ? `translateY(${window.scrollY * -0.12}px)` : "";
  }, () => peek.current?.style.removeProperty("transform"));

  // It also leans towards the pointer.
  const lean = (event: PointerEvent) => {
    if (calm || paused) return;
    board.current?.style.setProperty("--mx", ((event.clientX / window.innerWidth) * 2 - 1).toFixed(2));
    board.current?.style.setProperty("--my", (1 - (event.clientY / window.innerHeight) * 2).toFixed(2));
  };

  return (
    <section className="hero" id="top" onPointerMove={lean}>
      <div className="beam" aria-hidden="true" />
      <span className="pill">Failed payment recovery</span>
      <h1>
        <span><span style={vars({ "--n": 0 })}>A payment just failed.</span></span>{" "}
        <span><span style={vars({ "--n": 1 })}>Now what?</span></span>
      </h1>
      <div className="go">
        <Button tone="main" href={pageAddress("overview")}>Open the dashboard</Button>
        <Button tone="grey" href="#run">Follow a real run</Button>
      </div>

      <a className="w w1" href={storyAddress(story.id)}>
        <span className="soft">Payment failed</span><b>{rupees(story.rupees)}</b><span className="act">See what happened</span>
      </a>
      <LimitSlider className="w w2" />
      <a className="w w3" href={pageAddress("waiting")}>
        <span className="soft">New payment</span><b>{rupees(NEW_PAYMENT)}</b>
        <span className={names("yes", !asks && "go-on")}>{asks ? "Needs your yes" : "Goes ahead"}</span>
      </a>
      <a className="w w4" href="#run"><ShapePicture picture="paid" on="white" /><span className="act">See a real run</span></a>

      <div className="peek" ref={peek}>
        <a className="board" href={pageAddress("overview")} aria-label="Open the dashboard" ref={board}>
          <span className="board-top"><b>Overview</b><span>Waiting for you</span><span>Cases</span><span>Evidence</span></span>
          <span className="in">
            <span>Waiting for you<span className="big">{cases.filter((one) => one.status === "needs-you").length}</span></span>
            <span>
              Why payments failed
              <BarList small max={4} bars={reasons(cases).slice(0, 3).map(([label, value], i) => ({ label, value, hot: !i }))} />
            </span>
            <span className="wide">
              Latest cases
              {cases.filter((one) => IN_THE_PICTURE.includes(one.id)).map((one) => (
                <span className="mini" key={one.id}>
                  <span>{rupees(one.rupees)}</span><span className="soft">{one.reason}</span><StatusTag status={one.status} />
                </span>
              ))}
            </span>
          </span>
        </a>
      </div>
      <div className="corner">
        <span>Example data</span>
        {!calm && <button type="button" onClick={() => setPaused(!paused)}>{paused ? "Play motion" : "Pause motion"}</button>}
      </div>
    </section>
  );
}
