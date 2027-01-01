import type { ReactNode } from "react";
import "./PageTitle.css";

/** The heading of a page, and on the right its label and its own buttons. */
export function PageTitle({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="apptop">
      <h1 tabIndex={-1}>{title}</h1>
      <div className="apptop-side">{children}</div>
    </div>
  );
}
