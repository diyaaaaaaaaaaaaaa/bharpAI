import "./BarList.css";
import { names, vars } from "./style";

export interface Bar {
  label: string;
  value: number;
  /** The one in the accent colour. */
  hot?: boolean;
}

interface Props {
  bars: Bar[];
  max: number;
  unit?: string;
  /** Without numbers, for the small picture of the dashboard. That one is inside a link, so it uses only spans. */
  small?: boolean;
}

export function BarList({ bars, max, unit = "", small = false }: Props) {
  const width = (value: number) => vars({ "--w": `${(value / max) * 100}%` });
  if (small) {
    return (
      <span className="bars small-bars">
        {bars.map(({ label, value, hot }) => (
          <span key={label} className={names("bar-row", hot && "on")}>
            <span>{label}</span>
            <u style={width(value)} />
          </span>
        ))}
      </span>
    );
  }
  return (
    <ul className="bars">
      {bars.map(({ label, value, hot }) => (
        <li key={label} className={names("bar-row", hot && "on")}>
          <span>{label}</span>
          <u style={width(value)} />
          <span>{Math.round(value)}{unit}</span>
        </li>
      ))}
    </ul>
  );
}
