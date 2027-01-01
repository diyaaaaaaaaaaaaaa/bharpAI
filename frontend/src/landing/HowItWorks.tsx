import { Card } from "../shared/Card";
import { ShapePicture } from "../shared/ShapePicture";
import "./HowItWorks.css";

export function HowItWorks() {
  return (
    <section className="screen" id="how">
      <div className="head">
        <h2>Rules first. AI only when it must.</h2>
        <p>Three steps, in the same order, for every failed payment.</p>
      </div>
      <ol className="fill three">
        <Card as="li" className="step" tilt={-5}>
          <ShapePicture picture="read" moves="drop" />
          <h3>Find the reason</h3>
          <p>A known failure code goes straight to a rule. Only messages that no rule can read go to the AI, and it may answer just one thing: the reason.</p>
        </Card>
        <Card as="li" className="step" tilt={4} wait={130} light={3}>
          <ShapePicture picture="check" moves="lock" />
          <h3>Check the limits</h3>
          <p>Plain code decides what is allowed: how many retries, how many messages, how large a payment. The AI cannot change these numbers.</p>
        </Card>
        <Card as="li" className="step" tilt={8} wait={260} light={6}>
          <ShapePicture picture="act" moves="climb" />
          <h3>Act once</h3>
          <p>BharpAI asks if the customer has already paid. If not, it makes one payment link. If anything is unclear, a person gets the case.</p>
        </Card>
      </ol>
    </section>
  );
}
