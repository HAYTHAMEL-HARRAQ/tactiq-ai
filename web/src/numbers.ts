/** Display numbers for tracked players, 1 to 99 (see src/tactiq/analysis/numbers.py on the
 * server). Tracker ids stay the keys everywhere; only what is shown changes. The match page
 * sets the numbering when it loads a match. */

export type Numbering = { numbers: Record<string, number>; spans?: Record<string, [number, number]>; reused?: number[] };

let current: Numbering | null = null;

export const setNumbering = (n: Numbering | null | undefined) => { current = n ?? null; };

/** The number to show for a tracker id. */
export const num = (id: number | null | undefined): number | string => {
  if (id == null) return "";
  const n = current?.numbers[String(id)];
  return n ?? id % 100;
};

/** When the number was given to this track ("0:12 to 3:40"), for tables where a number is used
 * by more than one track at different moments. */
export const spanOf = (id: number): string | null => {
  const n = current?.numbers[String(id)];
  if (n == null || !current?.reused?.includes(n)) return null;
  const s = current.spans?.[String(id)];
  if (!s) return null;
  const c = (v: number) => `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, "0")}`;
  return `${c(s[0])} to ${c(s[1])}`;
};
