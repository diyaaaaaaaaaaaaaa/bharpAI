import { useSyncExternalStore } from "react";
import { FIRST_STORY } from "../data/examples";

/**
 * Every dashboard page has its own address after the #. Everything else after the # is a section of the landing page,
 * which the browser scrolls to by itself.
 */
export const PAGES = [
  ["overview", "Overview"],
  ["waiting", "Waiting for you"],
  ["cases", "Cases"],
  ["story", "Case story"],
  ["evidence", "Evidence"],
  ["system", "System"],
] as const;
export type Page = (typeof PAGES)[number][0];

export type Route = { place: "site" } | DashboardRoute;
export interface DashboardRoute {
  place: "dashboard";
  page: Page;
  caseId: number;
}

export const pageAddress = (page: Page) => `#/dashboard/${page}`;
export const storyAddress = (id: number) => `#/dashboard/story/${id}`;

export function readRoute(hash: string): Route {
  const [, start, name, id] = hash.split("/");
  if (!hash.startsWith("#/") || start !== "dashboard") return { place: "site" };
  const page = PAGES.find(([key]) => key === name)?.[0] ?? "overview";
  return { place: "dashboard", page, caseId: id ? Number(id) : FIRST_STORY };
}

function listen(changed: () => void) {
  window.addEventListener("hashchange", changed);
  return () => window.removeEventListener("hashchange", changed);
}

export function useRoute(): Route {
  return readRoute(useSyncExternalStore(listen, () => window.location.hash));
}
