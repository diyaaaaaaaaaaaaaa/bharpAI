import { createContext, useContext, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type { ReactNode, RefObject } from "react";

const CALM = "(prefers-reduced-motion: reduce)";

function listen(changed: () => void) {
  const query = window.matchMedia(CALM);
  query.addEventListener("change", changed);
  return () => query.removeEventListener("change", changed);
}

interface Motion {
  /** The person turned animations off on their computer. */
  calm: boolean;
  /** The person pressed "Pause motion" here. */
  paused: boolean;
  setPaused: (paused: boolean) => void;
}

const MotionContext = createContext<Motion | null>(null);

export function MotionProvider({ children }: { children: ReactNode }) {
  const calm = useSyncExternalStore(listen, () => window.matchMedia(CALM).matches);
  const [paused, setPaused] = useState(false);
  // The class stops the looping movement in the CSS files of each component.
  useEffect(() => {
    document.documentElement.classList.toggle("still", paused);
    return () => document.documentElement.classList.remove("still");
  }, [paused]);
  const motion = useMemo(() => ({ calm, paused, setPaused }), [calm, paused]);
  return <MotionContext.Provider value={motion}>{children}</MotionContext.Provider>;
}

export function useMotion(): Motion {
  const motion = useContext(MotionContext);
  if (!motion) throw new Error("useMotion needs a MotionProvider");
  return motion;
}

/** Whether the element has been on the screen. It stays true. */
export function useSeen<T extends Element>(): [RefObject<T>, boolean] {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (seen || !ref.current) return;
    const observer = new IntersectionObserver(
      (entries) => entries.some((entry) => entry.isIntersecting) && setSeen(true),
      { threshold: 0.2 },
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [seen]);
  return [ref, seen];
}
