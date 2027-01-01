import type { ReactNode } from "react";
import { Logo } from "./Logo";
import "./Header.css";
import { names } from "./style";

interface Props {
  className?: string;
  /** What the logo link says to a screen reader, if that is more than the name. */
  logoLabel?: string;
  onLogo?: () => void;
  children: ReactNode;
}

/** The floating bar. The landing page and the dashboard fill it. */
export function Header({ className, logoLabel, onLogo, children }: Props) {
  return (
    <header className={names("bar", className)}>
      <a className="name" href="#top" aria-label={logoLabel} onClick={onLogo}>
        <Logo />
        <span>BharpAI</span>
      </a>
      {children}
    </header>
  );
}
