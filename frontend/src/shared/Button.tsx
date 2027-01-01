import type { ReactNode } from "react";
import "./Button.css";

interface Props {
  tone: "main" | "grey" | "black";
  /** With an address it is a link, without one a button. */
  href?: string;
  label?: string;
  onClick?: () => void;
  children: ReactNode;
}

export function Button({ tone, href, label, onClick, children }: Props) {
  const className = `btn ${tone}`;
  return href ? (
    <a className={className} href={href} aria-label={label} onClick={onClick}>{children}</a>
  ) : (
    <button className={className} type="button" aria-label={label} onClick={onClick}>{children}</button>
  );
}
