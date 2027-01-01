import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { number } from "../data/words";
import { useMotion } from "../state/motion";

export interface Counter {
  /** Count from 0 to the number, once. */
  start: () => void;
}

const MILLISECONDS = 1100;

export const CountUp = forwardRef<Counter, { to: number }>(function CountUp({ to }, ref) {
  const { calm, paused } = useMotion();
  const [started, setStarted] = useState(false);
  const [shown, setShown] = useState(to);
  const still = useRef(false);
  still.current = calm || paused;
  useImperativeHandle(ref, () => ({ start: () => setStarted(true) }), []);

  useEffect(() => {
    if (!started || still.current) return;
    const from = performance.now();
    const step = (now: number) => {
      const part = Math.min(1, Math.max(0, (now - from) / MILLISECONDS));
      setShown(Math.round(to * (1 - (1 - part) ** 4)));
      if (part < 1) frame = requestAnimationFrame(step);
    };
    let frame = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(frame);
      setShown(to);
    };
  }, [started, to]);

  return <span>{number(shown)}</span>;
});
