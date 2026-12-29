import { useEffect, useMemo, useRef, useState } from "react";
import { num } from "./numbers";
import { api } from "./api";
import { Pitch } from "./charts";
import { DrawingOverlay, DrawLayer } from "./Draw";
import { PlayerLabels, playersAt, useVideoTracks } from "./Labels";
import { Icon } from "./Icons";
import { moment, OWN_RADIUS, type P } from "./tactics";
import type { Drawing, Live, LiveEntry, Segment } from "./types";

type Dot = { k: number; x: number; y: number };

const clock = (s: number) => `${Math.floor(Math.max(0, s) / 60)}:${String(Math.floor(Math.max(0, s) % 60)).padStart(2, "0")}`;
const colour = (team: number) => (team === 0 || team === 1 ? `var(--team-${team})` : "var(--text-secondary)");

const GROUPS: Record<string, string[]> = {
  "All events": [],
  Passes: ["Pass", "Pass lost", "Interception"],
  Possessions: ["Possession", "Recovery", "After the loss", "Long spell", "Counter"],
  "Runs and drives": ["High-intensity run", "Drive past the line", "High-impact action"],
  "Shots and the box": ["Shot", "Goal", "Box entry", "High-impact action"],
  "Ball actions": ["Spotted pass", "Carry", "Throw-in", "Cross", "Shot", "Header", "High pass", "Block", "Tackle", "Out", "Free kick"],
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
    { name: "Packing: opponents taken out by pass", value: String(of("Pass").reduce((a, e) => a + (e.overtaken ?? 0), 0)), note: "rivals overtaken by completed passes" },
    { name: "Drives past the line", value: String(of("Drive past the line").length), note: "2+ opponents, 1+ defender" },
    { name: "High-impact actions", value: String(of("High-impact action").length), note: "drive then a shot within 10 s" },
    { name: "Distance after losing it", value: fmt(mean(losses.map((e) => e.team_m ?? 0)), 0, " m"), note: `team, 5 s, ${losses.length} losses` },
    { name: "Recoveries, advantageous", value: `${rec.filter((e) => e.advantageous).length} / ${rec.length}`, note: "no more opponents ahead than team-mates" },
  ];
};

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

const Versus = ({ label, a, b, sa, sb }: { label: string; a: string; b: string; sa?: number | null; sb?: number | null }) => {
  const total = (sa ?? 0) + (sb ?? 0);
  return (
    <div className="versus">
      <b>{a}</b>
      <div>
        {label}
        {total > 0 && (
          <div className="split">
            <i style={{ width: `${((sa ?? 0) / total) * 100}%`, background: "var(--team-0)" }} />
            <i style={{ width: `${((sb ?? 0) / total) * 100}%`, background: "var(--team-1)" }} />
          </div>
        )}
      </div>
      <b>{b}</b>
    </div>
  );
};

type Side = "Match" | "Player" | "Measures" | "Events";

/** Match Analysis: the video, the same moment on a 2D pitch, a timeline, and the analysis panel. */
const SHOT_NOTE: Record<string, [string, string]> = {
  close: ["No tactical view", "Close-up: the camera can't be placed on the pitch, so nobody is mapped."],
  other: ["No tactical view", "Another camera (crowd, bench or graphics). Play resumes on the pitch at the next wide shot."],
  replay: ["Replay", "This wide shot repeats play already shown, so it is left out of the map and the stats."],
  wide: ["", ""],
};

export const LiveView = ({ live, video, names, match, hasSound, matchId }: { live: Live; video?: string; names: [string, string]; match: Segment; hasSound?: boolean | null; matchId?: number }) => {
  const ref = useRef<HTMLVideoElement>(null);
  const [drawing, setDrawing] = useState(false);
  const [drawings, setDrawings] = useState<Drawing[]>([]);
  const [stopAt, setStopAt] = useState(true);
  const [labels, setLabels] = useState(false);
  const [speedOn, setSpeedOn] = useState(true);
  const vt = useVideoTracks(matchId, Boolean(video));
  useEffect(() => {
    if (matchId != null && video) api.drawings(matchId).then(setDrawings).catch(() => undefined);
  }, [matchId, video]);
  const [t, setT] = useState(0); // seconds into the analysed clip
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [tilt, setTilt] = useState(false);
  const [trails, setTrails] = useState(true);
  const [muted, setMuted] = useState(false);
  // set on the element itself, from the click: React does not keep the muted property in step,
  // and a browser unmutes only from a click
  const soundToggle = () => {
    const v = ref.current;
    const next = !muted;
    if (v) {
      v.muted = next;
      if (!next && v.volume === 0) v.volume = 1;
    }
    setMuted(next);
  };
  const [picked, setPicked] = useState<number | null>(null);
  const [layers, setLayers] = useState({ lines: true, shadows: true, lanes: true, carrier: true });
  const flip = (k: keyof typeof layers) => setLayers((v) => ({ ...v, [k]: !v[k] }));
  const [group, setGroup] = useState("All events");
  const [side, setSide] = useState<Side>("Match");
  const offset = (live.first_frame - 1) / live.video_fps; // where the analysed clip starts in the video
  const total = live.seconds;
  const shots = live.shots ?? [];
  const videoFrame = Math.round((t + offset) * live.video_fps) + 1;
  const shotNow = shots.find((s) => videoFrame >= s.start && videoFrame <= s.end);
  const noView = shotNow && shotNow.kind !== "wide" ? SHOT_NOTE[shotNow.kind] ?? null : null;
  const shotT = (frame: number) => (frame - 1) / live.video_fps - offset;

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const v = ref.current;
      if (v) {
        const prev = lastVideoT.current;
        const cur = v.currentTime;
        lastVideoT.current = cur;
        if (stopAt && cur > prev && cur - prev < 1) {
          const hit = drawings.find((d) => !d.hold_s && d.t > prev && d.t <= cur);
          if (hit) { v.pause(); v.currentTime = hit.t; }
        }
        setT(v.currentTime - offset);
      } else setT((x) => (x + ((now - last) / 1000) * speed) % Math.max(total, 0.1));
      last = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, offset, total, stopAt, drawings]);
  const lastVideoT = useRef(0);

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
  // one video frame back or forward (one saved moment when there is no video)
  const step = (dir: number) => {
    ref.current?.pause();
    setPlaying(false);
    seek(t + dir / (video ? live.video_fps : live.fps));
  };

  const pos = t * live.fps;
  const { dots, ball } = at(live, pos);
  const nowSeen = new Set(dots.map((d) => d.k)); // trails only for players on the pitch now: none across a cut
  const i0 = Math.floor(pos);

  const trail = useMemo(() => {
    const out: [number, number][] = [];
    for (let j = Math.max(0, i0 - Math.round(live.fps)); j <= i0; j++) {
      const r = live.frames[j];
      if (r && r[0] != null && r[1] != null) out.push([r[0], r[1]]);
    }
    return out;
  }, [i0, live]);

  // each player's path over the last three seconds
  const paths = useMemo(() => {
    const out = new Map<number, [number, number][]>();
    if (!trails) return out;
    for (let j = Math.max(0, i0 - Math.round(3 * live.fps)); j <= i0; j++) {
      decode(live.frames[j]).dots.forEach((d, k) => {
        const p = out.get(k) ?? [];
        p.push([d.x, d.y]);
        out.set(k, p);
      });
    }
    return out;
  }, [i0, live, trails]);

  const run = useMemo(() => {
    if (picked == null) return null;
    let dist = 0;
    let prev: Dot | undefined;
    const recent: { i: number; d: Dot }[] = [];
    for (let i = 0; i <= i0 && i < live.frames.length; i++) {
      const d = decode(live.frames[i]).dots.get(picked);
      if (!d) { prev = undefined; continue; }
      if (prev) {
        const s = Math.hypot(d.x - prev.x, d.y - prev.y);
        if (s < 12 / live.fps) dist += s; // a jump over 12 m/s is a track switch, not running
      }
      prev = d;
      recent.push({ i, d });
    }
    const back = recent.filter((r) => r.i >= i0 - live.fps);
    const a = back[0];
    const b = back[back.length - 1];
    const kmh = a && b && b.i > a.i ? (Math.hypot(b.d.x - a.d.x, b.d.y - a.d.y) / ((b.i - a.i) / live.fps)) * 3.6 : null;
    return { dist, kmh };
  }, [picked, i0, live]);

  // who has the ball: the player within OWN_RADIUS of it, or the last one who was, up to 3 s back
  const owner = useMemo(() => {
    for (let j = i0; j >= 0 && j >= i0 - Math.round(3 * live.fps); j--) {
      const { ball: b, dots: ds } = decode(live.frames[j]);
      if (!b) continue;
      let best: Dot | null = null;
      let bd = OWN_RADIUS;
      ds.forEach((d) => {
        const dd = Math.hypot(d.x - b[0], d.y - b[1]);
        const tm = live.tracks[d.k]?.team;
        if (dd < bd && (tm === 0 || tm === 1)) { bd = dd; best = d; }
      });
      if (best) return best as Dot;
    }
    return null;
  }, [i0, live]);
  const people: P[] = dots.map((d) => ({ ...d, team: live.tracks[d.k]?.team ?? -1, keeper: live.tracks[d.k]?.keeper }));
  const ownerP: P | null = owner ? { ...owner, team: live.tracks[owner.k]?.team ?? -1 } : null;
  const tac = moment(people, ball, ownerP, live.attack_right ?? { "0": true, "1": false });
  // the carrier's speed over the last half second
  const carrierKmh = useMemo(() => {
    if (!owner) return null;
    const back = Math.max(0, i0 - Math.round(live.fps / 2));
    const a = decode(live.frames[back]).dots.get(owner.k);
    const b = decode(live.frames[i0]).dots.get(owner.k);
    if (!a || !b || i0 === back) return null;
    const v = (Math.hypot(b.x - a.x, b.y - a.y) / ((i0 - back) / live.fps)) * 3.6;
    return v < 40 ? v : null;
  }, [owner, i0, live]);

  const past = live.log.filter((e) => e.t <= t);
  const kinds = GROUPS[group] ?? [];
  const inGroup = kinds.length ? past.filter((e) => kinds.includes(e.kind)) : past;
  const current: LiveEntry | undefined = inGroup[inGroup.length - 1];
  const lastAny = past[past.length - 1];
  const fresh = lastAny && t - lastAny.t < 3 ? lastAny : undefined;
  const frameNow = live.first_frame + t * live.video_fps;
  const hullNow = (tm: number) => {
    let v: number | null = null;
    for (const [f, k, a] of live.hull ?? []) {
      if (f > frameNow) break;
      if (k === tm) v = a;
    }
    return v;
  };
  const formationNow = (tm: number) => {
    let f: string | null = null;
    for (const w of match.formations ?? []) if (w.team === tm && w.start_s <= t) f = w.formation;
    return f ?? match.teams[tm === 0 ? "0" : "1"].formation;
  };

  const pickedTrack = picked != null ? live.tracks[picked] : undefined;
  const pickedRun = pickedTrack ? match.physical?.find((p) => p.track_id === pickedTrack.id) : undefined;
  const pickedPasses = pickedTrack ? match.passes.filter((p) => p.from_id === pickedTrack.id) : [];
  const pickedGot = pickedTrack ? match.passes.filter((p) => p.to_id === pickedTrack.id && p.complete).length : 0;

  const big = run && pickedTrack
    ? { value: `${Math.round(run.dist)} m`, label: `#${num(pickedTrack.id)} so far${run.kmh != null ? `, ${run.kmh.toFixed(1)} km/h now` : ""}` }
    : fresh?.length_m != null
      ? { value: `${fresh.length_m.toFixed(1)} m`, label: `${fresh.kind} length` }
      : null;

  const videoT = t + offset;
  // a drawing that stops the video shows while paused on it; one with a time shows while playing
  const drawNow = drawings.find((d) => d.hold_s ? videoT >= d.t - 0.05 && videoT <= d.t + d.hold_s : Math.abs(d.t - videoT) < 0.3) ?? null;
  // no tactical view (close-up, replay, other camera): no labels and nothing following a player
  const seenNow = vt && !noView && (labels || drawNow?.shapes.some((x) => x.track != null) || drawing) ? playersAt(vt, videoT) : [];
  // a drawing shown while playing follows its players, and hides a player's shapes while they're not in view
  const follow = drawNow?.hold_s && vt ? new Map(seenNow.map((p) => [p.id, p])) : null;

  const T0 = match.teams["0"];
  const T1 = match.teams["1"];
  const inView = (tm: number) => dots.filter((d) => live.tracks[d.k]?.team === tm).length;

  return (
    <div className="analysis live-view">
      <div className="stack live-pair">
        {video && (
          <div className="card" style={{ padding: 0, overflow: "hidden" }}>
            <div className="live-head"><span><span className="dot" />Match video · tracking</span><span className="row" style={{ gap: 8 }}>{hasSound === false
                ? <span className="muted" title="This match was analysed before videos kept their sound">No sound in this video: run it again to add it</span>
                : <button className="btn small" onClick={soundToggle} aria-pressed={!muted}>{muted ? "Sound off" : "Sound on"}</button>}{matchId != null && <button className="btn small" onClick={() => { ref.current?.pause(); setDrawing(true); }} title="Pause and draw arrows, zones and player highlights on this frame">Draw</button>}
                {vt && vt.frames.length > 0 && <button className={`btn small${labels ? " on" : ""}`} aria-pressed={labels} onClick={() => setLabels((x) => !x)} title="Player numbers over the video">Labels</button>}
                {labels && vt?.speed.shown && <button className={`btn small${speedOn ? " on" : ""}`} aria-pressed={speedOn} onClick={() => setSpeedOn((x) => !x)} title={`Speed estimates: ${vt.speed.rule}`}>Speed ≈</button>}
                {labels && vt && !vt.speed.shown && <span className="muted" title={vt.speed.why ?? ""}>No speeds: {vt.speed.why}</span>}
                {drawings.length > 0 && <button className={`btn small${stopAt ? " on" : ""}`} aria-pressed={stopAt} onClick={() => setStopAt((x) => !x)} title="Pause the video at each saved drawing">Stop at drawings ({drawings.length})</button>}
                <span className="mono">{clock(t)} / {clock(total)}</span></span></div>
            <div className="vwrap">
              <video ref={ref} src={video} playsInline onClick={drawing ? undefined : toggle}
                onPlay={() => { setPlaying(true); lastVideoT.current = ref.current?.currentTime ?? 0; }} onPause={() => setPlaying(false)}
                onSeeked={(e) => { setT(e.currentTarget.currentTime - offset); lastVideoT.current = e.currentTarget.currentTime; }}
                onTimeUpdate={(e) => { if (!playing) setT(e.currentTarget.currentTime - offset); }} />
              {drawing && matchId != null && (
                <DrawLayer video={ref} matchId={matchId} t={ref.current?.currentTime ?? 0} onClose={() => setDrawing(false)} seen={seenNow}
                  onSaved={(d) => setDrawings((x) => [...x, d].sort((a, b) => a.t - b.t))} />
              )}
              {!drawing && labels && <PlayerLabels video={ref} seen={seenNow} speed={speedOn && Boolean(vt?.speed.shown)} />}
              {!drawing && drawNow && (!playing || drawNow.hold_s) && <DrawingOverlay video={ref} drawing={drawNow} follow={follow} />}
            </div>
          </div>
        )}

        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <div className="live-head">
            <span><span className="dot" />Tactical pitch · 2D tracking, in sync</span>
            <span className="row" style={{ gap: 6 }}>
              {([["lines", "Lines"], ["shadows", "Shadows"], ["lanes", "Lanes"], ["carrier", "Carrier"]] as const).map(([k, lab]) => (
                <button key={k} className={`btn small${layers[k] ? " on" : ""}`} onClick={() => flip(k)} aria-pressed={layers[k]}>{lab}</button>
              ))}
              <button className="btn small" onClick={() => setTrails((v) => !v)} aria-pressed={trails}>{trails ? "Hide trails" : "Show trails"}</button>
              <button className="btn small" onClick={() => setTilt((v) => !v)} aria-pressed={tilt}>{tilt ? "Top-down" : "Tilted"}</button>
            </span>
          </div>
          <div className="live-stage">
            <div className={tilt ? "tilted" : ""}>
              <Pitch label="Players and ball at this moment">
                {!noView && layers.shadows && tac.shadows.map((s) => (
                  <polygon key={`s${s.by}`} points={s.poly.map((q) => q.join(",")).join(" ")} fill="rgba(0,0,0,0.28)" stroke="rgba(0,0,0,0.35)" strokeWidth={0.15} />
                ))}
                {!noView && layers.lines && [tac.back, tac.mid].map((ln, j) => ln && (
                  <g key={`l${j}`}>
                    <line x1={ln.x} x2={ln.x} y1={Math.max(0, ln.y0 - 3)} y2={Math.min(68, ln.y1 + 3)} stroke={colour(tac.attacking == null ? -1 : 1 - tac.attacking)} strokeWidth={0.45} strokeDasharray={j ? "1.2 0.8" : undefined} opacity={0.9} />
                    <text x={ln.x + 0.8} y={Math.max(2, ln.y0 - 3.4)} fontSize={1.7} fill="#fff" style={{ fontWeight: 700 }}>{j ? "Midfield line" : "Back line"}</text>
                  </g>
                ))}
                {!noView && layers.lanes && tac.carrier && tac.lanes.map((ln) => (
                  <line key={`p${ln.to.k}`} x1={ball?.[0] ?? tac.carrier!.x} y1={ball?.[1] ?? tac.carrier!.y} x2={ln.to.x} y2={ln.to.y}
                    stroke={ln.open ? "#4ade80" : "#f87171"} strokeWidth={ln.open ? 0.4 : 0.25} strokeDasharray={ln.open ? undefined : "0.8 0.8"} opacity={ln.open ? 0.9 : 0.5} />
                ))}
                {!noView && layers.carrier && tac.carrier && (
                  <circle cx={tac.carrier.x} cy={tac.carrier.y} r={2.6} fill="none" stroke="var(--gold)" strokeWidth={0.4} />
                )}
                {!noView && [...paths.entries()].map(([k, p]) => p.length > 1 && nowSeen.has(k) && (
                  <polyline key={`p${k}`} points={p.map((q) => q.join(",")).join(" ")} fill="none" stroke={colour(live.tracks[k]?.team ?? -1)} strokeWidth={0.35} strokeOpacity={0.45} strokeLinecap="round" />
                ))}
                {!noView && ball && trail.length > 1 && (
                  <polyline points={trail.map((p) => p.join(",")).join(" ")} fill="none" stroke="var(--gold)" strokeWidth={0.45} strokeLinecap="round" opacity={0.9} />
                )}
                {dots.map((d) => {
                  const tr = live.tracks[d.k] ?? { id: d.k, team: -1 };
                  const sel = picked === d.k;
                  return (
                    <g key={d.k} onClick={() => { setPicked(sel ? null : d.k); setSide("Player"); }} style={{ cursor: "pointer" }}>
                      <circle cx={d.x} cy={d.y} r={4} fill="transparent" />
                      <circle cx={d.x} cy={d.y} r={sel ? 1.9 : 1.45} fill={colour(tr.team)} stroke={sel ? "#fff" : "rgba(0,0,0,0.55)"} strokeWidth={sel ? 0.5 : 0.3} />
                      <text x={d.x} y={d.y + 0.75} fontSize={1.6} textAnchor="middle" fill="#fff" style={{ fontWeight: 700, pointerEvents: "none" }}>{num(tr.id)}</text>
                    </g>
                  );
                })}
                {ball && <circle cx={ball[0]} cy={ball[1]} r={0.85} fill="#fff" stroke="#000" strokeWidth={0.25} />}
              </Pitch>
            </div>
            {noView && (
              <div className="no-view" role="status">
                <b>{noView[0]}</b>
                <span>{noView[1]}</span>
              </div>
            )}
            <div className="formation-tags">
              <span style={{ color: "var(--home)" }}>{names[0]} · {formationNow(0) ?? "shape unclear"}</span>
              <span style={{ color: "var(--away)" }}>{formationNow(1) ?? "shape unclear"} · {names[1]}</span>
            </div>
            {!noView && (layers.lines || layers.carrier || layers.lanes) && tac.carrier && (
              <div className="tac-readout">
                {layers.carrier && <span><b>#{num(live.tracks[tac.carrier.k]?.id)}</b> on the ball{carrierKmh != null ? ` · ${carrierKmh.toFixed(0)} km/h` : ""}{tac.nearestDefender != null ? ` · nearest defender ${tac.nearestDefender.toFixed(1)} m` : ""}</span>}
                {layers.lines && (tac.blockWidth != null || tac.lineGap != null) && <span>Block width {tac.blockWidth != null ? `${tac.blockWidth.toFixed(0)} m` : "–"} · gap between lines {tac.lineGap != null ? `${tac.lineGap.toFixed(0)} m` : "–"}</span>}
                {layers.lanes && tac.lanes.length > 0 && <span>{tac.lanes.filter((l) => l.open).length} of {tac.lanes.length} passes open</span>}
              </div>
            )}
            {big && (
              <div className="live-stat">
                <b>{big.value}</b>
                <span>{big.label}</span>
              </div>
            )}
          </div>
          <div className="live-timeline">
            <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
              <button className="btn icon" onClick={() => step(-1)} aria-label="One frame back" title="One frame back"><Icon.back /></button>
              <button className="btn icon" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? <Icon.pause /> : <Icon.play />}</button>
              <button className="btn icon" onClick={() => step(1)} aria-label="One frame forward" title="One frame forward"><Icon.next /></button>
              <b className="live-clock">{clock(t)}</b>
              <div className="live-track" onClick={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                seek(((e.clientX - box.left) / box.width) * total);
              }}>
                {shots.filter((s) => s.kind !== "wide").map((s) => {
                  const a = Math.max(0, shotT(s.start)), b = Math.min(total, shotT(s.end + 1));
                  return b > a && <span key={s.start} className={`shot-band ${s.kind}`} title={(SHOT_NOTE[s.kind] ?? ["Other camera"])[0]}
                    style={{ left: `${(a / Math.max(total, 0.1)) * 100}%`, width: `${((b - a) / Math.max(total, 0.1)) * 100}%` }} />;
                })}
                <div className="live-progress" style={{ width: `${(t / Math.max(total, 0.1)) * 100}%` }} />
                {live.log.filter((e) => !["High-intensity run", "Possession", "After the loss"].includes(e.kind)).map((e, j) => (
                  <i key={j} title={`${e.clock} ${e.kind}: ${e.text}`} style={{ left: `${(e.t / Math.max(total, 0.1)) * 100}%`, background: colour(e.team ?? -1) }} />
                ))}
              </div>
              <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Speed">
                {[0.25, 0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}x</option>)}
              </select>
            </div>
            <p className="muted" style={{ margin: "8px 0 0" }}>
              {live.tracks.length} tracks · {live.log.length} events · {live.fps} positions a second.
              {shots.length > 1 && ` ${shots.length} camera shots: grey stretches are close-ups and other cameras, striped ones are replays.`} Click a player for their numbers.
            </p>
          </div>
        </div>
      </div>

      <aside className="card panel-sticky">
        <div className="seg" role="tablist" aria-label="Analysis panel">
          {(["Match", "Player", "Measures", "Events"] as Side[]).map((s) => (
            <button key={s} role="tab" aria-selected={side === s} onClick={() => setSide(s)}>{s}</button>
          ))}
        </div>

        {side === "Match" && (
          <>
            <div className="kpis">
              <div className="kpi"><span>Possession</span><b>{fmt(T0.possession_pct)}% <span style={{ color: "var(--faint)", fontWeight: 500 }}>/</span> {fmt(T1.possession_pct)}%</b><small>whole clip</small></div>
              <div className="kpi"><span>Players on the pitch</span><b>{dots.length}</b><small>{inView(0)} v {inView(1)} in view now</small></div>
              <div className="kpi"><span>Distance covered</span><b>{fmt((T0.distance_m + T1.distance_m) / 1000, 1, " km")}</b><small>both teams</small></div>
              <div className="kpi"><span>Players tracked</span><b>{live.tracks.length}</b><small>over the clip</small></div>
            </div>
            <Versus label="Possession" a={`${fmt(T0.possession_pct)}%`} b={`${fmt(T1.possession_pct)}%`} sa={T0.possession_pct} sb={T1.possession_pct} />
            <Versus label="Pass accuracy" a={`${fmt(T0.passing?.completion_pct)}%`} b={`${fmt(T1.passing?.completion_pct)}%`} sa={T0.passing?.completion_pct} sb={T1.passing?.completion_pct} />
            <Versus label="Passes completed" a={String(T0.passing?.completed ?? "–")} b={String(T1.passing?.completed ?? "–")} sa={T0.passing?.completed} sb={T1.passing?.completed} />
            <Versus label="Distance (km)" a={fmt(T0.distance_m / 1000, 1)} b={fmt(T1.distance_m / 1000, 1)} sa={T0.distance_m} sb={T1.distance_m} />
            <Versus label="Sprints" a={String(T0.sprints)} b={String(T1.sprints)} sa={T0.sprints} sb={T1.sprints} />
            <Versus label="Top speed (km/h)" a={fmt(T0.top_speed_kmh, 1)} b={fmt(T1.top_speed_kmh, 1)} />
            <Versus label="Formation now" a={formationNow(0) ?? "–"} b={formationNow(1) ?? "–"} />
            <Versus label="Space now (m²)" a={fmt(hullNow(0))} b={fmt(hullNow(1))} sa={hullNow(0)} sb={hullNow(1)} />
          </>
        )}

        {side === "Player" && (
          pickedTrack ? (
            <>
              <div className="card-head">
                <h2><span className="swatch" style={{ background: colour(pickedTrack.team) }} />Player #{num(pickedTrack.id)}</h2>
                <button className="btn small" onClick={() => setPicked(null)}>Clear</button>
              </div>
              <p className="muted">{pickedTrack.team === 0 || pickedTrack.team === 1 ? names[pickedTrack.team] : "No team (referee or unsure)"}{pickedRun ? ` · ${(pickedRun.seconds / 60).toFixed(1)} min tracked` : ""}</p>
              <div className="kpis">
                <div className="kpi"><span>Distance so far</span><b>{fmt(run?.dist, 0, " m")}</b><small>up to {clock(t)}</small></div>
                <div className="kpi"><span>Speed now</span><b>{fmt(run?.kmh, 1)}</b><small>km/h</small></div>
                <div className="kpi"><span>Distance, whole clip</span><b>{fmt(pickedRun?.distance_m, 0, " m")}</b><small>{fmt(pickedRun?.m_per_min, 0)} m a minute</small></div>
                <div className="kpi"><span>Top speed</span><b>{fmt(pickedRun?.top_speed_kmh, 1)}</b><small>km/h</small></div>
              </div>
              <Versus label="Sprints · high-speed m" a={String(pickedRun?.sprints ?? "–")} b={fmt(pickedRun?.hsr_m, 0)} />
              <Versus label="Passes made · completed" a={String(pickedPasses.length)} b={String(pickedPasses.filter((p) => p.complete).length)} />
              <Versus label="Passes received" a={String(pickedGot)} b="" />
              <p className="muted" style={{ marginTop: 10 }}>A track is one player as the tracker followed them; a player who leaves the picture may come back as a new track.</p>
            </>
          ) : (
            <div className="empty-note">Click a player on the pitch to see their distance, speed, sprints and passes.</div>
          )
        )}

        {side === "Measures" && (
          <table>
            <thead><tr><th>Up to {clock(t)}</th><th className="num"><span className="swatch" style={{ background: colour(0) }} />{names[0]}</th><th className="num"><span className="swatch" style={{ background: colour(1) }} />{names[1]}</th></tr></thead>
            <tbody>
              {(() => {
                const a = soFar(past, 0, hullNow(0));
                const b = soFar(past, 1, hullNow(1));
                return a.map((r, j) => (
                  <tr key={r.name}>
                    <td>{r.name}<div className="muted" style={{ fontSize: 12 }}>{r.note === b[j]?.note ? r.note : `${r.note} · ${b[j]?.note ?? ""}`}</div></td>
                    <td className="num">{r.value}</td>
                    <td className="num">{b[j]?.value}</td>
                  </tr>
                ));
              })()}
            </tbody>
          </table>
        )}

        {side === "Events" && (
          <>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
              <select value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Which events">
                {Object.keys(GROUPS).map((g) => <option key={g}>{g}</option>)}
              </select>
              <span className="muted">{inGroup.length} so far</span>
            </div>
            {inGroup.length === 0 ? <div className="empty-note">Nothing yet. Press play.</div> : inGroup.slice(-14).reverse().map((e, j) => (
              <div key={`${e.frame}-${j}`} className={`event ${e === current ? "active" : ""}`} onClick={() => seek(e.t - 1)} style={{ cursor: "pointer" }}>
                <span>{e.clock}</span>
                <span><span className="swatch" style={{ background: colour(e.team ?? -1) }} /><b>{e.kind}</b> · {e.text}</span>
              </div>
            ))}
          </>
        )}
      </aside>
    </div>
  );
};
