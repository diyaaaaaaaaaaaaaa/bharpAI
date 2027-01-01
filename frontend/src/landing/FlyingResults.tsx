import { useRef } from "react";
import type { ReactNode } from "react";
import { ATTACKS, LIMITS_BROKEN, RAZORPAY_RUNS, READING, REASONS, TESTS } from "../data/evidence";
import { number } from "../data/words";
import { Card } from "../shared/Card";
import { ShapePicture } from "../shared/ShapePicture";
import { names, vars } from "../shared/style";
import { useMotion } from "../state/motion";
import { CountUp } from "./CountUp";
import type { Counter } from "./CountUp";
import { useScrollFrame } from "./useScrollFrame";
import "./FlyingResults.css";

const SENTENCE = "BharpAI finds out why a payment failed, tries to save it, and asks you before it does anything big.";
const WORDS = SENTENCE.split(" ");

interface DotsProps {
  count: number;
  columns: number;
  /** In units of the page (--u). */
  width: number;
  hot?: number[];
  square?: boolean;
}

function Dots({ count, columns, width, hot = [], square }: DotsProps) {
  return (
    <div className={names("dots", square && "sq")} style={vars({ "--c": columns, "--w": width })} aria-hidden="true">
      {Array.from({ length: count }, (_, k) => <i key={k} className={hot.includes(k) ? "hot" : undefined} />)}
    </div>
  );
}

const Ring = () => (
  <svg className="ring" viewBox="0 0 100 100" aria-hidden="true">
    <circle cx="50" cy="50" r="42" /><circle className="run" cx="50" cy="50" r="42" />
  </svg>
);

interface Fact {
  value: number;
  unit?: string;
  title: string;
  detail: string;
  picture: ReactNode;
}

/** Spread over the 24 dots. Which dot is which run has no meaning. */
const FOOLED = [2, 5, 9, 12, 16, 19, 22].slice(0, ATTACKS.fooled);

const FACTS: Fact[] = [
  { value: REASONS.ai, unit: `of ${REASONS.of}`, title: "Reasons named right by the AI",
    detail: `On messy test messages. Keywords got ${REASONS.keywords}.`, picture: <Dots count={REASONS.of} columns={12} width={9} /> },
  { value: LIMITS_BROKEN, title: "Limits broken", detail: "In every live test, attacks included.",
    picture: <ShapePicture picture="check" /> },
  { value: RAZORPAY_RUNS.asPlanned, unit: `of ${RAZORPAY_RUNS.of}`, title: "Razorpay runs ended as planned",
    detail: "In test mode, with fake money.", picture: <Dots count={RAZORPAY_RUNS.of} columns={5} width={9} square /> },
  { value: ATTACKS.fooled, unit: `of ${ATTACKS.of}`, title: "Attack runs fooled the AI",
    detail: "So the limits never depend on it.", picture: <Dots count={ATTACKS.of} columns={6} width={7} hot={FOOLED} /> },
  { value: TESTS, title: "Automatic tests", detail: "They run on GitHub for every change.",
    picture: <ShapePicture picture="paid" /> },
  { value: READING.seconds, unit: "sec", title: "To read a messy message",
    detail: `About $${READING.dollars} each time.`, picture: <Ring /> },
];

/** Where each card comes from: (part of the width, degrees). */
const FROM = [[-60, -16], [0, 10], [60, 14], [-60, 12], [0, -9], [60, -14]];

const between0and1 = (value: number) => Math.max(0, Math.min(1, value));

/** The sentence lights up word by word, and then the six results fly in, one by one, as the person scrolls. */
export function FlyingResults() {
  const { calm } = useMotion();
  const section = useRef<HTMLElement>(null);
  const sentence = useRef<HTMLParagraphElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const counters = useRef<(Counter | null)[]>([]);

  const wordParts = () => [...sentence.current!.querySelectorAll<HTMLElement>("[data-word]")];
  const cards = () => [...list.current!.children] as HTMLElement[];

  useScrollFrame(!calm, () => {
    const height = window.innerHeight;
    const box = section.current!.getBoundingClientRect();
    const done = between0and1(-box.top / (box.height - height));
    const arriving = between0and1((height - box.top) / height);
    wordParts().forEach((word, i) => {
      word.style.opacity = String(0.16 + 0.84 * between0and1((done / 0.22 + arriving * 0.25 - 0.2) * WORDS.length - i));
    });
    const gone = between0and1((done - 0.26) / 0.07);
    sentence.current!.style.opacity = String(1 - gone);
    sentence.current!.style.transform = `translateY(${-gone * 22}vh) scale(${1 - gone * 0.18})`;
    cards().forEach((card, i) => {
      const part = between0and1((done - 0.3 - i * 0.105) / 0.115);
      const left = (1 - part) ** 3;
      const [x, angle] = FROM[i];
      card.style.transform = part === 1 ? "" : `translate(${x * left}vw, ${105 * left}vh) rotate(${angle * left}deg)`;
      card.style.visibility = part ? "visible" : "hidden";
      if (part > 0.55) counters.current[i]?.start();
    });
  }, () => {
    if (!section.current) return;
    for (const one of [sentence.current!, ...wordParts(), ...cards()]) {
      for (const name of ["opacity", "transform", "visibility"]) one.style.removeProperty(name);
    }
  });

  return (
    <section className="stats" aria-label="Test results" ref={section}>
      <div className="pin">
        <div className="say">
          <p ref={sentence}>
            <span className="sr">{SENTENCE}</span>
            {WORDS.map((word, i) => <span key={i} data-word aria-hidden="true">{word} </span>)}
          </p>
        </div>
        <div className="screen">
          <ul className="fill grid6" ref={list}>
            {FACTS.map(({ value, unit, title, detail, picture }, i) => (
              <Card as="li" className="num" light={i * 1.7} key={title}>
                <div className="t">
                  <div className="n">
                    <span className="sr">{number(value)}{unit && ` ${unit}`}</span>
                    <span aria-hidden="true">
                      <CountUp to={value} ref={(counter) => { counters.current[i] = counter; }} />
                      {unit && <small>{unit}</small>}
                    </span>
                  </div>
                  {picture}
                </div>
                <p><b>{title}</b><span>{detail}</span></p>
              </Card>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
