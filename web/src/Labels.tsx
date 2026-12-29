import { useEffect, useState, type RefObject } from "react";
import { num } from "./numbers";
import { api } from "./api";
import { useContentRect } from "./Draw";
import type { VideoTracks } from "./types";
import type { Seen } from "./videoTracks";

export { nearestPlayer, playersAt, type Seen } from "./videoTracks";

/** Players where the video shows them, from the saved tracking: labels with each player's track
 * number and a speed estimate, and the positions that drawings tied to a player follow. */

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
          const txt = `${num(s.id)}${speed && s.v != null ? ` · ≈${Math.round(s.v)} km/h` : ""}`;
          const w = txt.length * 8.6 + 12;
          return (
            <g key={s.k}>
              <rect x={x - w / 2} y={y - 18} width={w} height={20} rx={4} fill="rgba(10,15,26,0.82)" stroke={teamColour(s.team)} strokeWidth={1.5} />
              <text x={x} y={y - 4} textAnchor="middle" fontSize={14} fill="#fff" style={{ fontWeight: 650, fontFamily: "Inter, sans-serif" }}>{txt}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
