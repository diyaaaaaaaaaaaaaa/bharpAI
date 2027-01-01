import { useLayoutEffect, useRef } from "react";
import { Approvals } from "./Approvals";
import { Ending } from "./Ending";
import { FlyingResults } from "./FlyingResults";
import { HowItWorks } from "./HowItWorks";
import { LandingHeader } from "./LandingHeader";
import { Opening } from "./Opening";
import { RealRun } from "./RealRun";
import { Results } from "./Results";

/** Where the person was on this page when a dashboard page was opened, so that Back returns there. */
let leftAt: { hash: string; y: number } | null = null;
export const forgetPlace = () => {
  leftAt = null;
};

export function Landing() {
  const main = useRef<HTMLElement>(null);

  useLayoutEffect(() => {
    document.title = "BharpAI";
    const hash = window.location.hash;
    const section = hash.length > 1 ? document.getElementById(hash.slice(1)) : null;
    if (leftAt?.hash === hash) window.scrollTo({ top: leftAt.y, behavior: "instant" });
    else section?.scrollIntoView({ behavior: "instant" });

    let y = window.scrollY;
    const remember = () => {
      y = window.scrollY;
    };
    window.addEventListener("scroll", remember, { passive: true });
    return () => {
      window.removeEventListener("scroll", remember);
      leftAt = { hash, y };
    };
  }, []);

  return (
    <>
      <a className="skip" href="#main" onClick={(event) => {
        event.preventDefault();
        main.current?.focus();
      }}>Skip to content</a>
      <LandingHeader />
      <main id="main" ref={main} tabIndex={-1}>
        <Opening />
        <FlyingResults />
        <HowItWorks />
        <RealRun />
        <Results />
        <Approvals />
        <Ending />
      </main>
    </>
  );
}
