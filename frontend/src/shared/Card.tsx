import type { PointerEvent, ReactNode, RefObject } from "react";
import { useSeen } from "../state/motion";
import "./Card.css";
import { names, vars } from "./style";

interface Props {
  as?: "div" | "li";
  className?: string;
  /** Seconds. Moves the start of the edge light, so that the cards are not in step. */
  light?: number;
  /** Turn in from this angle when the card comes on the screen, after `wait` milliseconds. Without it: no entrance. */
  tilt?: number;
  wait?: number;
  children: ReactNode;
}

/** The glow under the pointer follows it. */
function follow(event: PointerEvent<HTMLElement>) {
  const card = event.currentTarget;
  const box = card.getBoundingClientRect();
  card.style.setProperty("--x", `${event.clientX - box.left}px`);
  card.style.setProperty("--y", `${event.clientY - box.top}px`);
}

/** A card with a light that travels round its edge. */
export function Card({ as = "div", className, light = 0, tilt, wait = 0, children }: Props) {
  const [ref, seen] = useSeen<HTMLElement>();
  const props = {
    className: names("card", className, tilt !== undefined && "reveal", seen && "seen"),
    style: vars({ "--d": `${-light}s`, "--a": `${tilt ?? 0}deg`, "--w8": `${wait}ms` }),
    onPointerMove: follow,
    children,
  };
  return as === "li" ? <li ref={ref as RefObject<HTMLLIElement>} {...props} />
    : <div ref={ref as RefObject<HTMLDivElement>} {...props} />;
}
