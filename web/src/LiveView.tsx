import { useEffect, useMemo, useRef, useState } from "react";
import { Pitch } from "./charts";
import type { Live, LiveEntry } from "./types";

type Dot = { k: number; x: number; y: number };

const clock = (s: number) => `${Math.floor(Math.max(0, s) / 60)}:${String(Math.floor(Math.max(0, s) % 60)).padStart(2, "0")}`;
const colour = (team: number) => (team === 0 || team === 1 ? `var(--team-${team})` : "var(--text-secondary)");

const GROUPS: Record<string, string[]> = {
  "All events": [],
  Passes: ["Pass", "Pass lost", "Interception"],
  Possessions: ["Possession", "Recovery", "After the loss", "Long spell", "Counter"],
  "Runs and drives": ["High-intensity run", "Drive past the line", "High-impact action"],
  "Shots and the box": ["Shot", "Goal", "Box entry", "High-impact action"],
};

const mean = (v: number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : null);
const fmt = (v: number | null | undefined, digits = 0, unit = "") => (v == null ? "–" : `${v.toFixed(digits)}${unit}`);

/** The nine measures for one team, counting only what happened up to now. */
const soFar = (past: LiveEntry[], team: number, hullNow: number | null) => {
  const mine = past.filter((e) => e.team === team);
  const of = (kind: string) => mine.filter((e) => e.kind === kind);
  const poss = of("Possession");
  const runs = of("High-intensity run");
  const runM = runs.reduce((a, e) => a + (e.distance_m ?? 0), 0);
  const losses = of("After the loss");
  const rec = of("Recovery");
  return [
    { name: "Players per possession", value: fmt(mean(poss.map((e) => e.players ?? 0)), 1), note: `${poss.length} possessions` },
    { name: "Dangerous possessions", value: String(poss.filter((e) => e.dangerous).length), note: "end in an unblocked shot on goal" },
    { name: "Convex hull area now", value: fmt(hullNow, 0, " m²"), note: "outfield players" },
    { name: "High-intensity actions", value: String(runs.length), note: `${runM.toFixed(0)} m, ${fmt(runs.length ? runM / runs.length : null, 0, " m")} each` },
    { name: "Rivals overtaken by pass", value: String(of("Pass").reduce((a, e) => a + (e.overtaken ?? 0), 0)), note: "forward, completed passes" },
    { name: "Drives past the line", value: String(of("Drive past the line").length), note: "2+ opponents, 1+ defender" },
    { name: "High-impact actions", value: String(of("High-impact action").length), note: "drive then a shot within 10 s" },
    { name: "Distance after losing it", value: fmt(mean(losses.map((e) => e.team_m ?? 0)), 0, " m"), note: `team, 5 s, ${losses.length} losses` },
    { name: "Recoveries, advantageous", value: `${rec.filter((e) => e.advantageous).length} / ${rec.length}`, note: "no more opponents ahead than team-mates" },
  ];
};

/** Players and ball at frame index `i` of the live data. */
const decode = (row: (number | null)[] | undefined) => {
  const dots = new Map<number, Dot>();
  if (!row) return { ball: null as [number, number] | null, dots };
  for (let j = 2; j + 2 < row.length; j += 3) {
    const k = row[j];
    const x = row[j + 1];
    const y = row[j + 2];
    if (k == null || x == null || y == null) continue;
    dots.set(k, { k, x, y });
  }
  const ball = row[0] != null && row[1] != null ? ([row[0], row[1]] as [number, number]) : null;
  return { ball, dots };
};

/** Positions at a moment between two saved frames, so the dots glide instead of jumping. */
const at = (live: Live, pos: number) => {
  const i = Math.max(0, Math.min(live.frames.length - 1, Math.floor(pos)));
  const f = pos - i;
  const a = decode(live.frames[i]);
  const b = decode(live.frames[Math.min(live.frames.length - 1, i + 1)]);
  const dots: Dot[] = [];
  a.dots.forEach((d, k) => {
    const e = b.dots.get(k);
    dots.push(e ? { k, x: d.x + (e.x - d.x) * f, y: d.y + (e.y - d.y) * f } : d);
  });
  let ball = a.ball;
  if (a.ball && b.ball) ball = [a.ball[0] + (b.ball[0] - a.ball[0]) * f, a.ball[1] + (b.ball[1] - a.ball[1]) * f];
  return { dots, ball };
};

/** Video on top, the same moment on a 2D pitch below, a timeline with the events and a log. */
export const LiveView = ({ live, video, names }: { live: Live; video?: string; names: [string, string] }) => {
  const ref = useRef<HTMLVideoElement>(null);
  const [t, setT] = useState(0); // seconds into the analysed clip
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [tilt, setTilt] = useState(true);
  const [picked, setPicked] = useState<number | null>(null);
  const [group, setGroup] = useState("All events");
  const offset = (live.first_frame - 1) / live.video_fps; // where the analysed clip starts in the video
  const total = live.seconds;

  // follow the video while it plays; without a video, run our own clock
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const v = ref.current;
      if (v) setT(v.currentTime - offset);
      else setT((x) => (x + ((now - last) / 1000) * speed) % Math.max(total, 0.1));
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, offset, total]);

  useEffect(() => {
    if (ref.current) ref.current.playbackRate = speed;
  }, [speed]);

  const seek = (s: number) => {
    const c = Math.max(0, Math.min(total, s));
    setT(c);
    if (ref.current) ref.current.currentTime = c + offset;
  };
  const toggle = () => {
    const v = ref.current;
    if (v) {
      if (v.paused) void v.play();
      else v.pause();
    } else setPlaying((p) => !p);
  };

  const pos = t * live.fps;
  const { dots, ball } = at(live, pos);
  const trail = useMemo(() => {
    const out: [number, number][] = [];
    const i = Math.floor(pos);
    for (let j = Math.max(0, i - Math.round(live.fps)); j <= i; j++) {
      const r = live.frames[j];
      if (r && r[0] != null && r[1] != null) out.push([r[0], r[1]]);
    }
    return out;
  }, [pos, live]);

  // distance and speed of the picked player, from the saved frames
  const run = useMemo(() => {
    if (picked == null) return null;
    let dist = 0;
    let prev: Dot | undefined;
    const upto = Math.floor(pos);
    const recent: { i: number; d: Dot }[] = [];
    for (let i = 0; i <= upto && i < live.frames.length; i++) {
      const d = decode(live.frames[i]).dots.get(picked);
      if (!d) { prev = undefined; continue; }
      if (prev) {
        const step = Math.hypot(d.x - prev.x, d.y - prev.y);
        if (step < 12 / live.fps) dist += step; // ignore jumps from a track switch (over 12 m/s)
      }
      prev = d;
      recent.push({ i, d });
    }
    const back = recent.filter((r) => r.i >= upto - live.fps);
    let kmh: number | null = null;
    const a = back[0];
    const b = back[back.length - 1];
    if (a && b && b.i > a.i) {
      kmh = (Math.hypot(b.d.x - a.d.x, b.d.y - a.d.y) / ((b.i - a.i) / live.fps)) * 3.6;
    }
    return { dist, kmh };
  }, [picked, pos, live]);

  const past = live.log.filter((e) => e.t <= t);
  const kinds = GROUPS[group] ?? [];
  const inGroup = kinds.length ? past.filter((e) => kinds.includes(e.kind)) : past;
  const current: LiveEntry | undefined = inGroup[inGroup.length - 1];
  const fresh = current && t - current.t < 3 ? current : undefined;
  const shown = inGroup.slice(-8).reverse();
  const frameNow = live.first_frame + t * live.video_fps;
  const hullNow = (tm: number) => {
    let v: number | null = null;
    for (const [f, k, a] of live.hull ?? []) {
      if (f > frameNow) break;
      if (k === tm) v = a;
    }
    return v;
  };
  const table0 = soFar(past, 0, hullNow(0));
  const table1 = soFar(past, 1, hullNow(1));
  const team = picked != null ? live.tracks[picked]?.team : undefined;

  const big = run
    ? { value: `${Math.round(run.dist)} m`, label: `Distance by #${live.tracks[picked ?? 0]?.id ?? ""} so far` }
    : fresh?.length_m != null
      ? { value: `${fresh.length_m.toFixed(1)} m`, label: `${fresh.kind} length` }
      : { value: String(dots.length), label: "Players on the pitch now" };

  return (
    <div className="stack">
      {video && (
        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <div className="live-head"><span>Tracking · match video</span><span>{clock(t)} / {clock(total)}</span></div>
          <video ref={ref} src={video} playsInline muted onClick={toggle}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onSeeked={(e) => setT(e.currentTarget.currentTime - offset)}
            onTimeUpdate={(e) => { if (!playing) setT(e.currentTarget.currentTime - offset); }} />
        </div>
      )}

      <div className="card live-pitch" style={{ padding: 0, overflow: "hidden" }}>
        <div className="live-head">
          <span>2D pitch · same moment</span>
          <span>
            <button className="btn small" onClick={() => setTilt((v) => !v)}>{tilt ? "Flat" : "Tilted"}</button>
          </span>
        </div>
        <div className="live-stage">
          <div className={tilt ? "tilted" : ""}>
            <Pitch label="Players and ball at this moment">
              {trail.length > 1 && (
                <polyline points={trail.map((p) => p.join(",")).join(" ")} fill="none" stroke="var(--goal)" strokeWidth={0.45} strokeLinecap="round" opacity={0.85} />
              )}
              {dots.map((d) => {
                const tr = live.tracks[d.k] ?? { id: d.k, team: -1 };
                const sel = picked === d.k;
                return (
                  <g key={d.k} onClick={() => setPicked(sel ? null : d.k)} style={{ cursor: "pointer" }}>
                    <circle cx={d.x} cy={d.y} r={4} fill="transparent" />
                    <circle cx={d.x} cy={d.y} r={sel ? 1.8 : 1.35} fill={colour(tr.team)} stroke={sel ? "var(--goal)" : "var(--pitch)"} strokeWidth={sel ? 0.5 : 0.35} />
                    <text x={d.x + 1.7} y={d.y - 1.3} fontSize={2.1} fill="var(--text-primary)" style={{ fontFamily: "var(--f-mono)" }}>{tr.id}</text>
                    {sel && (
                      <g>
                        <rect x={d.x - 6} y={d.y - 8.2} width={12} height={4} rx={0.6} fill="var(--bg)" stroke="var(--goal)" strokeWidth={0.3} />
                        <text x={d.x} y={d.y - 5.4} fontSize={2.3} textAnchor="middle" fill="var(--text-primary)">Track #{tr.id}</text>
                      </g>
                    )}
                  </g>
                );
              })}
              {ball && <circle cx={ball[0]} cy={ball[1]} r={0.85} fill="var(--text-primary)" stroke="var(--bg)" strokeWidth={0.3} />}
            </Pitch>
          </div>
          <div className="live-stat">
            <b>{big.value}</b>
            <span>{big.label}</span>
            {run?.kmh != null && <span>{run.kmh.toFixed(1)} km/h now</span>}
          </div>
        </div>

        <div className="live-timeline">
          <div className="row" style={{ gap: 10, flexWrap: "nowrap" }}>
            <button className="btn small" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? "Pause" : "Play"}</button>
            <b className="live-clock">{clock(t)}</b>
            <div className="live-track" onClick={(e) => {
              const box = e.currentTarget.getBoundingClientRect();
              seek(((e.clientX - box.left) / box.width) * total);
            }}>
              <div className="live-progress" style={{ width: `${(t / Math.max(total, 0.1)) * 100}%` }} />
              {live.log.map((e, j) => (
                <i key={j} title={`${e.clock} ${e.kind}: ${e.text}`} style={{ left: `${(e.t / Math.max(total, 0.1)) * 100}%`, background: colour(e.team ?? -1) }} />
              ))}
            </div>
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Speed">
              {[0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}x</option>)}
            </select>
          </div>
          <p className="muted" style={{ margin: "8px 0 0" }}>
            {live.tracks.length} tracks · {live.log.length} events · {live.frames.length} moments, {live.fps} a second.
            {" "}Click a player to follow their distance and speed.
          </p>
        </div>
      </div>

      <div className="grid2">
        <div className="card">
          <div className="card-head">
            <h2>Event log</h2>
            <select value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Which events">
              {Object.keys(GROUPS).map((g) => <option key={g}>{g}</option>)}
            </select>
          </div>
          <p className="muted" style={{ margin: "8px 0 0" }}>{inGroup.length} so far, of {kinds.length ? live.log.filter((e) => kinds.includes(e.kind)).length : live.log.length}.</p>
          {shown.length === 0 ? <p className="muted" style={{ marginTop: 12 }}>Nothing yet. Press Play.</p> : shown.map((e, j) => (
            <div key={`${e.frame}-${j}`} className={`event ${e === current ? "active" : ""}`} onClick={() => seek(e.t - 1)} style={{ cursor: "pointer" }}>
              <span>{e.clock}</span>
              <span><span className="swatch" style={{ background: colour(e.team ?? -1) }} /><b>{e.kind}</b> · {e.team === 0 || e.team === 1 ? names[e.team] : ""} {e.text}</span>
            </div>
          ))}
        </div>
        <div className="card">
          <div className="card-head"><h2>The nine measures so far</h2><span>{clock(t)}</span></div>
          <table style={{ marginTop: 8 }}>
            <thead><tr><th>Measure</th><th className="num"><span className="swatch" style={{ background: colour(0) }} />{names[0]}</th><th className="num"><span className="swatch" style={{ background: colour(1) }} />{names[1]}</th></tr></thead>
            <tbody>
              {table0.map((row, j) => (
                <tr key={row.name}>
                  <td>{row.name}<div className="muted" style={{ fontSize: 12 }}>{row.note === table1[j]?.note ? row.note : `${row.note} · ${table1[j]?.note ?? ""}`}</div></td>
                  <td className="num">{row.value}</td>
                  <td className="num">{table1[j]?.value}</td>
                </tr>
              ))}
              {picked != null && run && <tr><td>Track #{live.tracks[picked]?.id} ({team === 0 || team === 1 ? names[team] : "no team"})</td><td className="num" colSpan={2}>{Math.round(run.dist)} m{run.kmh != null ? `, ${run.kmh.toFixed(1)} km/h` : ""}</td></tr>}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
