import { useId } from "react";
import { rupees } from "../data/words";
import { useStore } from "../state/store";
import "./LimitSlider.css";

/**
 * The amount above which BharpAI asks. Every slider and the box on the System page share one value. The box takes any
 * amount, so the slider can only show the nearest place for it. The number next to it is always exact.
 */
export function LimitSlider({ className }: { className: string }) {
  const { limit, setLimit } = useStore();
  const id = useId();
  return (
    <div className={className}>
      <label htmlFor={id}>Ask me above</label>
      <b>{rupees(limit)}</b>
      <input id={id} type="range" min="0" max="10000" step="500" value={limit}
        aria-valuetext={limit ? rupees(limit) : `${rupees(0)}: every retry and every offer of another way to pay`}
        onChange={(event) => setLimit(Number(event.target.value))} />
    </div>
  );
}
