import { CODE_ADDRESS } from "../data/words";
import { Button } from "../shared/Button";
import { ShapePicture } from "../shared/ShapePicture";
import { pageAddress } from "../state/route";
import "./Ending.css";

export function Ending() {
  return (
    <div className="last">
      <section className="orange">
        <div className="screen">
          <div>
            <h2>Read every decision it made.</h2>
            <div className="go">
              <Button tone="black" href={pageAddress("overview")}>Open the dashboard</Button>
              <Button tone="black" href={CODE_ADDRESS}>Read the code</Button>
            </div>
          </div>
          <ShapePicture picture="end" on="orange" />
        </div>
      </section>
      <footer className="small">
        <b>BharpAI</b>
        <p className="soft">A portfolio project. It runs on simulated data and in Razorpay’s test mode. It does not process real payments or send real messages, and it is not affiliated with Razorpay.</p>
        <p className="soft">MIT License</p>
      </footer>
    </div>
  );
}
