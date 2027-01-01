import { useEffect, useState } from "react";
import { CODE_ADDRESS } from "../data/words";
import { Button } from "../shared/Button";
import { Header } from "../shared/Header";
import { pageAddress } from "../state/route";
import "./LandingHeader.css";

/** True while the person scrolls down. Near the top, or on the way up, it is false. */
function useScrollingDown(): boolean {
  const [down, setDown] = useState(false);
  useEffect(() => {
    let last = window.scrollY;
    const look = () => {
      const y = window.scrollY;
      const moved = Math.abs(y - last) > 6;
      if (y < window.innerHeight * 0.35) setDown(false);
      else if (moved) setDown(y > last);
      if (moved) last = y;
    };
    window.addEventListener("scroll", look, { passive: true });
    return () => window.removeEventListener("scroll", look);
  }, []);
  return down;
}

/** Links at the top, two buttons once you scroll. */
export function LandingHeader() {
  const slim = useScrollingDown();
  return (
    <Header className={slim ? "slim" : undefined}>
      <nav className="links" aria-label="Sections">
        <a href="#how">How it works</a>
        <a href="#run">A real run</a>
        <a href="#results">Results</a>
        <a href="#people">Approvals</a>
      </nav>
      <div className="extra"><Button tone="grey" href={CODE_ADDRESS}>Read the code</Button></div>
      <Button tone="main" href={pageAddress("overview")}>Dashboard</Button>
    </Header>
  );
}
