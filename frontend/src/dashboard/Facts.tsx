import type { ReactNode } from "react";
import "./Facts.css";

/** Names on the left, values on the right. */
export function Facts({ facts }: { facts: [string, ReactNode][] }) {
  return (
    <dl className="facts">
      {facts.map(([name, value]) => <div key={name}><dt className="soft">{name}</dt><dd>{value}</dd></div>)}
    </dl>
  );
}
