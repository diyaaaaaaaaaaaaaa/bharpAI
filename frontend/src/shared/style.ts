import type { CSSProperties } from "react";

/** CSS variables for one element: vars({ "--w": "30%" }). React's own type does not know them. */
export const vars = (values: Record<`--${string}`, string | number | undefined>) => values as CSSProperties;

/** The class names that are set, with spaces between them. */
export const names = (...all: (string | false | undefined)[]) => all.filter(Boolean).join(" ");
