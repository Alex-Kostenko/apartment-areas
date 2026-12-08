/** Which analyzer runs the plan: the built-in TypeScript one or the Python LSD/Hough service (LSD/). */
export const ENGINES = ["ts", "python"] as const;
export type Engine = (typeof ENGINES)[number];
export const DEFAULT_ENGINE: Engine = "ts";

/** Form value → engine; anything but an exact "python" keeps the built-in analyzer. */
export function parseEngine(raw: unknown): Engine {
  return raw === "python" ? "python" : "ts";
}
