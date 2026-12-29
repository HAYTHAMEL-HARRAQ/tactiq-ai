import type { VideoTracks } from "./types";

/** Players in the video picture at a moment, from the saved tracking (`/video-tracks`). Kept
 * free of React so it can be tested on its own (`npm test`). */

export type Seen = { k: number; id: number; team: number; role: string; x: number; y: number; h: number; v: number | null };

const decode = (row: (number | null)[] | undefined) => {
  const out = new Map<number, { x: number; y: number; h: number; v: number | null }>();
  if (!row) return out;
  for (let i = 1; i + 4 < row.length; i += 5) {
    const k = row[i];
    if (k == null) continue;
    out.set(k, { x: row[i + 1] as number, y: row[i + 2] as number, h: row[i + 3] as number, v: row[i + 4] ?? null });
  }
  return out;
};

/** Everyone in the picture at `t` seconds into the video, moved smoothly between saved moments.
 *
 * Nobody is returned when no saved moment is close to `t`: close-ups, replays, other cameras and
 * wide shots where the pitch was not found have no tracking, so a label from before the cut must
 * not stay on screen. Analyses saved since Dec 29 also carry an empty moment for every step of
 * those stretches; for older saved files the gap itself is the sign. */
export const playersAt = (vt: VideoTracks | null, t: number): Seen[] => {
  if (!vt || !vt.frames.length) return [];
  const fr = vt.frames;
  const step = 1 / Math.max(vt.fps || 10, 0.5);
  const near = 1.5 * step; // more than this from the last saved moment: a gap, show no one
  let lo = 0;
  let hi = fr.length - 1;
  if (t < (fr[0]![0] as number) - near || t > (fr[hi]![0] as number) + near) return [];
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if ((fr[mid]![0] as number) <= t) lo = mid;
    else hi = mid - 1;
  }
  const a = fr[lo]!;
  const ta = a[0] as number;
  if (t - ta > near || t < ta - near) return [];
  const b = fr[Math.min(lo + 1, fr.length - 1)]!;
  const tb = b[0] as number;
  const glide = tb > ta && tb - ta <= near; // the next moment is the next step, not after a gap
  const w = glide ? Math.min(1, Math.max(0, (t - ta) / (tb - ta))) : 0;
  const A = decode(a);
  const B = glide ? decode(b) : new Map();
  const out: Seen[] = [];
  A.forEach((p, k) => {
    const q = B.get(k);
    const tr = vt.tracks[k];
    if (!tr) return;
    const x = q ? p.x + (q.x - p.x) * w : p.x;
    const y = q ? p.y + (q.y - p.y) * w : p.y;
    const v = w < 0.5 ? p.v : (q?.v ?? null);
    out.push({ k, id: tr.id, team: tr.team, role: tr.role, x, y, h: p.h, v });
  });
  return out;
};

/** The player nearest a point in the picture (0-1 coordinates), within `within`. */
export const nearestPlayer = (seen: Seen[], p: [number, number], aspect: number, within = 0.04) => {
  let best: Seen | null = null;
  let bd = within;
  for (const s of seen) {
    const d = Math.hypot(s.x - p[0], (s.y - p[1]) * aspect);
    if (d < bd) { bd = d; best = s; }
  }
  return best;
};
