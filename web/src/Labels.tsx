import { useEffect, useState, type RefObject } from "react";
import { api } from "./api";
import { useContentRect } from "./Draw";
import type { VideoTracks } from "./types";

/** Players where the video shows them, from the saved tracking: labels with each player's track
 * number and a speed estimate, and the positions that drawings tied to a player follow. */

export type Seen = { k: number; id: number; team: number; role: string; x: number; y: number; h: number; v: number | null };

export const useVideoTracks = (matchId: number | undefined, enabled = true) => {
  const [vt, setVt] = useState<VideoTracks | null>(null);
  useEffect(() => {
    if (matchId == null || !enabled) return;
    let alive = true;
    api.videoTracks(matchId).then((d) => { if (alive) setVt(d); }).catch(() => undefined);
    return () => { alive = false; };
  }, [matchId, enabled]);
  return vt;
};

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

/** Everyone in the picture at `t` seconds into the video, moved smoothly between saved moments. */
export const playersAt = (vt: VideoTracks | null, t: number): Seen[] => {
  if (!vt || !vt.frames.length) return [];
  const fr = vt.frames;
  let lo = 0;
  let hi = fr.length - 1;
  if (t < (fr[0]![0] as number) - 0.2 || t > (fr[hi]![0] as number) + 0.2) return [];
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if ((fr[mid]![0] as number) <= t) lo = mid;
    else hi = mid - 1;
  }
  const a = fr[lo]!;
  const b = fr[Math.min(lo + 1, fr.length - 1)]!;
  const ta = a[0] as number;
  const tb = b[0] as number;
  const w = tb > ta ? Math.min(1, Math.max(0, (t - ta) / (tb - ta))) : 0;
  const A = decode(a);
  const B = decode(b);
  const out: Seen[] = [];
  A.forEach((p, k) => {
    const q = B.get(k);
    const tr = vt.tracks[k];
    if (!tr) return;
    const x = q && tb - ta < 0.5 ? p.x + (q.x - p.x) * w : p.x;
    const y = q && tb - ta < 0.5 ? p.y + (q.y - p.y) * w : p.y;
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

const teamColour = (t: number) => (t === 0 || t === 1 ? `var(--team-${t})` : "#cfd6e4");

/** Labels over the video: track number, and a speed estimate where the mapping allows one. */
export const PlayerLabels = ({ video, seen, speed, only }: { video: RefObject<HTMLVideoElement | null>; seen: Seen[]; speed: boolean; only?: Set<number> | null }) => {
  const rect = useContentRect(video);
  const v = video.current;
  if (!rect || !v) return null;
  const aspect = v.videoWidth ? v.videoHeight / v.videoWidth : 9 / 16;
  const W = 1000;
  const H = W * aspect;
  return (
    <div className="draw-surface" style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height, pointerEvents: "none" }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} aria-hidden>
        {seen.filter((s) => s.role !== "referee" && (!only || only.has(s.id))).map((s) => {
          const x = s.x * W;
          const y = (s.y - s.h) * H - 8;
          const txt = `${s.id % 100000}${speed && s.v != null ? `  ≈${Math.round(s.v)} km/h` : ""}`;
          const w = txt.length * 8.6 + 12;
          return (
            <g key={s.k}>
              <rect x={x - w / 2} y={y - 18} width={w} height={20} rx={2} fill="rgba(24,36,45,0.88)" stroke={teamColour(s.team)} strokeWidth={1.5} />
              <text x={x} y={y - 4} textAnchor="middle" fontSize={14} fill="#fff" style={{ fontWeight: 650, fontFamily: "Archivo, sans-serif" }}>{txt}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
