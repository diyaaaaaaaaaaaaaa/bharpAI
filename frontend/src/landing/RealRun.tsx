import { REAL_RUN } from "../data/evidence";
import { Card } from "../shared/Card";
import { ShapePicture } from "../shared/ShapePicture";
import { names } from "../shared/style";
import { useSeen } from "../state/motion";
import "./RealRun.css";

export function RealRun() {
  const [track, seen] = useSeen<HTMLOListElement>();
  return (
    <section className="screen" id="run">
      <div className="head">
        <h2>Eight and a half minutes, from failed to paid.</h2>
        <p>One real run in Razorpay’s test mode on {REAL_RUN.date}, drawn to scale. The money was fake, and one person played the customer.</p>
      </div>
      <Card className="fill runcard" tilt={0}>
        <ol className={names("track", seen && "seen")} ref={track}>
          <li>
            <div>
              <time>{REAL_RUN.failed}</time><h3>The payment fails</h3>
              <p>The bank gives no useful reason. Four seconds later, the AI says “unclear” instead of guessing.</p>
            </div>
            <div className="stretch">BharpAI waits {REAL_RUN.waitMinutes} minutes</div>
          </li>
          <li>
            <div><time>{REAL_RUN.linkMade}</time><h3>One link is made</h3><p>Only after checking that it is still unpaid.</p></div>
            <div className="stretch">The customer pays</div>
          </li>
          <li>
            <div><time>{REAL_RUN.recovered}</time><h3>Recovered</h3><p>Razorpay confirms it, and the case closes.</p></div>
            <div className="stretch"><ShapePicture picture="paid" /></div>
          </li>
        </ol>
      </Card>
    </section>
  );
}
