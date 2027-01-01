import { useEffect, useRef } from "react";

/**
 * While `on`: run `draw` once now, and then at most once per frame while the page scrolls or changes its size.
 * `reset` takes back what `draw` changed, when this ends.
 */
export function useScrollFrame(on: boolean, draw: () => void, reset: () => void) {
  const latest = useRef({ draw, reset });
  useEffect(() => {
    latest.current = { draw, reset };
  });
  useEffect(() => {
    if (!on) return;
    let frame = 0;
    const run = () => {
      frame = 0;
      latest.current.draw();
    };
    const ask = () => {
      if (!frame) frame = requestAnimationFrame(run);
    };
    run();
    window.addEventListener("scroll", ask, { passive: true });
    window.addEventListener("resize", ask);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", ask);
      window.removeEventListener("resize", ask);
      latest.current.reset();
    };
  }, [on]);
}
