import "./ShapePicture.css";
import { names, vars } from "./style";

/**
 * Pictures made only of squares, circles and quarter circles, on a grid of 4 by 4.
 *   . empty    # square    B square in the accent colour    o circle    O circle in the accent colour
 *   a b c d    quarter circles in the accent colour, with the corner at the bottom right, bottom left, top left, top right
 */
const PICTURES = {
  read: ["o.o.", ".o.O", "####", "####"],
  check: ["####", "#ab#", "#dc#", "####"],
  act: ["#...", "##..", "###.", "###O"],
  paid: ["...B", "B.B#", "#B#.", ".#.."],
  end: ["o.oo", ".oo.", "####", ".##."],
};

const U = 100;
const QUARTER: Record<string, (x: number, y: number) => string> = {
  a: (x, y) => `M${x + U} ${y + U}H${x}A${U} ${U} 0 0 1 ${x + U} ${y}Z`,
  b: (x, y) => `M${x} ${y + U}V${y}A${U} ${U} 0 0 1 ${x + U} ${y + U}Z`,
  c: (x, y) => `M${x} ${y}H${x + U}A${U} ${U} 0 0 1 ${x} ${y + U}Z`,
  d: (x, y) => `M${x + U} ${y}V${y + U}A${U} ${U} 0 0 1 ${x} ${y}Z`,
};

interface Props {
  picture: keyof typeof PICTURES;
  /** The colours on a white or an orange background. */
  on?: "white" | "orange";
  /** How its parts move, for the three steps of "How it works". */
  moves?: "drop" | "lock" | "climb";
}

export function ShapePicture({ picture, on, moves }: Props) {
  const shapes = PICTURES[picture].flatMap((row, r) => [...row].map((sign, c) => ({ sign, x: c * U, y: r * U })));
  return (
    <svg className={names("art", on && `on-${on}`, moves && `moves-${moves}`)} viewBox="0 0 400 400" aria-hidden="true">
      {shapes.filter(({ sign }) => sign !== ".").map(({ sign, x, y }, k) => {
        const style = vars({ "--k": k });
        const key = `${x} ${y}`;
        if (sign === "#" || sign === "B") {
          return <rect key={key} style={style} x={x} y={y} width="100.8" height="100.8" className={sign === "B" ? "c" : "k"} />;
        }
        if (sign === "o" || sign === "O") {
          return <circle key={key} style={style} cx={x + 50} cy={y + 50} r="50" className={sign === "O" ? "c" : "k"} />;
        }
        return <path key={key} style={style} d={QUARTER[sign](x, y)} className="c" />;
      })}
    </svg>
  );
}
