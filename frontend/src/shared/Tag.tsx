import type { ReactNode } from "react";
import type { Status } from "../data/examples";
import { STATUS } from "../data/words";
import { names } from "./style";
import "./Tag.css";

export function Tag({ tone, children }: { tone?: "you" | "ok"; children: ReactNode }) {
  return <span className={names("tag", tone)}>{children}</span>;
}

export const StatusTag = ({ status }: { status: Status }) => (
  <Tag tone={STATUS[status].tone}>{STATUS[status].text}</Tag>
);

export const ExampleTag = () => <Tag>Example data</Tag>;
