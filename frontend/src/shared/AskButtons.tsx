import type { Case } from "../data/examples";
import { rupees } from "../data/words";
import type { Decision } from "../state/store";
import { Button } from "./Button";

/** Approve or reject the action that waits. */
export function AskButtons({ one, onDecide }: { one: Case; onDecide: (decision: Decision) => void }) {
  return (
    <>
      <Button tone="main" label={`Approve ${rupees(one.rupees)}`} onClick={() => onDecide("approve")}>Approve</Button>
      <Button tone="grey" label={`Reject ${rupees(one.rupees)}`} onClick={() => onDecide("reject")}>Reject</Button>
    </>
  );
}
