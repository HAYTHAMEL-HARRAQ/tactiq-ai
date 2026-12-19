/** Tactical layers for one moment of the synced match view, worked out in the page from the
 *  positions in metres: who has the ball, the defending team's back and midfield lines, the
 *  cover shadows of the nearest pressers, the passing lanes still open, and the ball carrier's
 *  speed and nearest defender. Pitch: 105 x 68 m, y from the far touchline. */

export type P = { k: number; x: number; y: number; team: number; keeper?: boolean };
export type Line = { x: number; y0: number; y1: number; ids: number[] };
export type Moment = {
  carrier: P | null;
  attacking: number | null;
  back: Line | null;
  mid: Line | null;
  blockWidth: number | null;
  lineGap: number | null;
  shadows: { by: number; poly: [number, number][] }[];
  lanes: { to: P; open: boolean }[];
  nearestDefender: number | null;
};

const L = 105;
export const OWN_RADIUS = 2.5; // metres: a player this close to the ball has it
const SHADOW_LEN = 12;
const BODY = 1.0;
const LANE_MARGIN = 1.3;
const LINE_GAP = 6; // players within this many metres of depth stand in one line

const inside = (pt: [number, number], poly: [number, number][]) => {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i]!;
    const [xj, yj] = poly[j]!;
    if (yi > pt[1] !== yj > pt[1] && pt[0] < ((xj - xi) * (pt[1] - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
};

const segDist = (a: [number, number], b: [number, number], p: [number, number]) => {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy || 1e-9;
  const t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2;
  if (t <= 0.05 || t >= 0.95) return Infinity; // at the passer's or the receiver's feet: not in the lane
  return Math.hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
};

/** The cone behind a presser, as seen from the ball, where a pass can't get through. */
export const shadow = (ball: [number, number], p: P): [number, number][] | null => {
  const ux = p.x - ball[0];
  const uy = p.y - ball[1];
  const d = Math.hypot(ux, uy);
  if (d < 0.8) return null;
  const [ex, ey] = [ux / d, uy / d];
  const [nx, ny] = [-ey, ex];
  const half = Math.asin(Math.min(0.95, BODY / d));
  const spread = BODY + SHADOW_LEN * Math.tan(half);
  return [
    [p.x + nx * BODY, p.y + ny * BODY],
    [p.x + ex * SHADOW_LEN + nx * spread, p.y + ey * SHADOW_LEN + ny * spread],
    [p.x + ex * SHADOW_LEN - nx * spread, p.y + ey * SHADOW_LEN - ny * spread],
    [p.x - nx * BODY, p.y - ny * BODY],
  ];
};

/** Players standing within LINE_GAP metres of the deepest one, three to five of them. */
const lineFrom = (sorted: { p: P; depth: number }[]): [Line | null, { p: P; depth: number }[]] => {
  if (sorted.length < 2) return [null, sorted];
  const first = sorted[0]!.depth;
  let n = sorted.findIndex((s) => s.depth - first > LINE_GAP);
  if (n < 0) n = sorted.length;
  n = Math.max(Math.min(n, 5), Math.min(3, sorted.length));
  const g = sorted.slice(0, n).map((s) => s.p);
  const ys = g.map((q) => q.y);
  return [{ x: g.reduce((a, q) => a + q.x, 0) / g.length, y0: Math.min(...ys), y1: Math.max(...ys), ids: g.map((q) => q.k) }, sorted.slice(n)];
};

export const moment = (players: P[], ball: [number, number] | null, owner: P | null, attackRight: Record<string, boolean>): Moment => {
  const empty: Moment = { carrier: null, attacking: null, back: null, mid: null, blockWidth: null, lineGap: null, shadows: [], lanes: [], nearestDefender: null };
  const attacking = owner ? owner.team : null;
  if (attacking == null || (attacking !== 0 && attacking !== 1)) return empty;
  const defending = 1 - attacking;
  const carrier = players.find((p) => p.k === owner!.k) ?? owner;
  const defs = players.filter((p) => p.team === defending);
  const mates = players.filter((p) => p.team === attacking && p.k !== carrier!.k);
  const goalX = attackRight[String(defending)] ? 0 : L; // the goal the defending team guards
  const outfield = defs.filter((p) => !p.keeper);
  const sorted = outfield.map((p) => ({ p, depth: Math.abs(p.x - goalX) })).sort((a, b) => a.depth - b.depth);
  // a lone player far behind the rest without a goalkeeper label is the keeper: not in the line
  if (sorted.length > 4 && sorted[1]!.depth - sorted[0]!.depth > 12 && sorted[0]!.depth < 16) sorted.shift();
  const [back, rest] = lineFrom(sorted);
  const [mid] = lineFrom(rest);
  const ys = sorted.map((s) => s.p.y);
  const from: [number, number] = ball ?? [carrier!.x, carrier!.y];
  const pressers = [...defs].map((p) => ({ p, d: Math.hypot(p.x - from[0], p.y - from[1]) }))
    .filter((q) => q.d < 15).sort((a, b) => a.d - b.d).slice(0, 3);
  const shadows = pressers.map(({ p }) => ({ by: p.k, poly: shadow(from, p) })).filter((s): s is { by: number; poly: [number, number][] } => s.poly != null);
  const lanes = mates.filter((m) => Math.hypot(m.x - from[0], m.y - from[1]) < 45).map((m) => {
    const to: [number, number] = [m.x, m.y];
    const cut = defs.some((d) => segDist(from, to, [d.x, d.y]) < LANE_MARGIN) || shadows.some((s) => inside(to, s.poly));
    return { to: m, open: !cut };
  });
  const near = defs.length ? Math.min(...defs.map((d) => Math.hypot(d.x - carrier!.x, d.y - carrier!.y))) : null;
  return {
    carrier, attacking, back, mid,
    blockWidth: ys.length >= 3 ? Math.max(...ys) - Math.min(...ys) : null,
    lineGap: back && mid ? Math.abs(back.x - mid.x) : null,
    shadows, lanes, nearestDefender: near,
  };
};
