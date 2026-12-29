import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { num } from "./numbers";
import type { Actions, MatchEvent, NetNode, Network, TeamKey } from "./types";

const L = 105;
const W = 68;
const teamVar = (t: number | string) => `var(--team-${t})`;

type Tip = { x: number; y: number; content: ReactNode } | null;

const useTip = () => {
  const ref = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<Tip>(null);
  const show = (e: React.MouseEvent, content: ReactNode) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    setTip({ x: e.clientX - box.left + 12, y: e.clientY - box.top + 12, content });
  };
  const hide = () => setTip(null);
  const view = tip ? <div className="tooltip" style={{ left: tip.x, top: tip.y }}>{tip.content}</div> : null;
  return { ref, show, hide, view };
};

/** A 105 x 68 m pitch in metres; children draw in the same coordinates. */
export const Pitch = ({ children, label }: { children?: ReactNode; label: string }) => {
  const r = 9.15;
  const box = (x0: number, depth: number, width: number, dir: 1 | -1) => (
    <rect x={dir === 1 ? x0 : x0 - depth} y={W / 2 - width / 2} width={depth} height={width} />
  );
  return (
    <svg viewBox={`-2 -2 ${L + 4} ${W + 4}`} role="img" aria-label={label} style={{ width: "100%", display: "block" }}>
      <rect x={-2} y={-2} width={L + 4} height={W + 4} fill="var(--pitch)" rx={1.5} />
      {Array.from({ length: 6 }, (_, i) => (
        <rect key={i} x={(i * 2 + 1) * (L / 12)} y={0} width={L / 12} height={W} fill="var(--pitch-stripe)" />
      ))}
      <g fill="none" stroke="var(--pitch-line)" strokeWidth={0.35}>
        <rect x={0} y={0} width={L} height={W} />
        <line x1={L / 2} y1={0} x2={L / 2} y2={W} />
        <circle cx={L / 2} cy={W / 2} r={r} />
        {box(0, 16.5, 40.32, 1)}
        {box(0, 5.5, 18.32, 1)}
        {box(L, 16.5, 40.32, -1)}
        {box(L, 5.5, 18.32, -1)}
      </g>
      {children}
    </svg>
  );
};

const SEQ = ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4", "--seq-5", "--seq-6", "--seq-7"];

/** Share of time spent in each cell (rows = width, columns = length). One blue ramp. */
export const Heatmap = ({ grid, name }: { grid: number[][]; name: string }) => {
  const t = useTip();
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  const vals = grid.flat().filter((v) => v > 0).sort((a, b) => a - b);
  const top = vals[Math.floor(vals.length * 0.95)] ?? 1; // keep the keeper's cell from flattening the rest
  const cw = L / cols;
  const ch = W / rows;
  const step = (v: number) => (v <= 0 ? 0 : Math.min(SEQ.length - 1, 1 + Math.floor((v / top) * (SEQ.length - 2))));
  return (
    <div className="chart" ref={t.ref}>
      <Pitch label={`Where ${name} spent their time`}>
        {grid.map((row, yi) =>
          row.map((v, xi) => (
            <rect
              key={`${xi}-${yi}`}
              x={xi * cw}
              y={yi * ch}
              width={cw}
              height={ch}
              fill={`var(${SEQ[step(v)]})`}
              opacity={v > 0 ? 0.92 : 0}
              onMouseMove={(e) => t.show(e, <>{(v * 100).toFixed(1)}% of {name}' time</>)}
              onMouseLeave={t.hide}
            />
          )),
        )}
        <g fill="none" stroke="var(--pitch-line)" strokeWidth={0.35} pointerEvents="none">
          <line x1={L / 2} y1={0} x2={L / 2} y2={W} />
          <rect x={0} y={0} width={L} height={W} />
        </g>
      </Pitch>
      <div className="row muted" style={{ marginTop: 6 }}>
        <span>less time</span>
        {SEQ.slice(1).map((s) => <span key={s} style={{ width: 18, height: 8, background: `var(${s})`, display: "inline-block" }} />)}
        <span>more</span>
      </div>
      {t.view}
    </div>
  );
};

/** Who passes to whom: players at their average spot on the ball, lines thicker with more passes. */
export const PassNetwork = ({ net, team, name }: { net: Network; team: TeamKey; name: string }) => {
  const t = useTip();
  const byId = useMemo(() => new Map(net.nodes.map((n) => [n.id, n])), [net]);
  const maxP = Math.max(1, ...net.edges.map((e) => e.passes));
  const maxT = Math.max(1, ...net.nodes.map((n) => n.touches));
  const nodeTip = (n: NetNode) => (
    <>
      <b>Player #{num(n.id)}</b><br />
      {n.passes_made} passes made, {n.passes_received} received<br />
      {Math.round(n.share_of_passes * 100)}% of the team's passes
    </>
  );
  return (
    <div className="chart" ref={t.ref}>
      <Pitch label={`${name} passing network`}>
        {net.edges.map((e) => {
          const a = byId.get(e.a);
          const b = byId.get(e.b);
          if (!a || !b) return null;
          return (
            <g key={`${e.a}-${e.b}`}>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={teamVar(team)} strokeOpacity={0.55}
                strokeWidth={0.3 + (1.6 * e.passes) / maxP} strokeLinecap="round" />
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="transparent" strokeWidth={3}
                onMouseMove={(ev) => t.show(ev, <>#{num(e.a)} and #{num(e.b)}: {e.passes} passes</>)} onMouseLeave={t.hide} />
            </g>
          );
        })}
        {net.nodes.map((n) => (
          <g key={n.id} onMouseMove={(e) => t.show(e, nodeTip(n))} onMouseLeave={t.hide}>
            <circle cx={n.x} cy={n.y} r={1.4 + (1.8 * n.touches) / maxT} fill={teamVar(team)} stroke="var(--pitch)" strokeWidth={0.4} />
            <circle cx={n.x} cy={n.y} r={4} fill="transparent" />
          </g>
        ))}
      </Pitch>
      <p className="muted">{net.passes} completed passes. Dot size: touches. Line width: passes between the two.</p>
      {t.view}
    </div>
  );
};

type Avg = { id: number; x: number; y: number; frames: number };

export const AveragePositions = ({ pos, names }: { pos: Record<TeamKey, Avg[]>; names: [string, string] }) => {
  const t = useTip();
  return (
    <div className="chart" ref={t.ref}>
      <Pitch label="Average positions of both teams">
        {(["0", "1"] as TeamKey[]).map((k) =>
          pos[k].map((p) => (
            <g key={`${k}-${p.id}`} onMouseMove={(e) => t.show(e, <>{names[Number(k) as 0 | 1]}, #{num(p.id)}<br />seen in {p.frames} frames</>)} onMouseLeave={t.hide}>
              <circle cx={p.x} cy={p.y} r={1.6} fill={teamVar(k)} stroke="var(--pitch)" strokeWidth={0.4} />
              <circle cx={p.x} cy={p.y} r={3.5} fill="transparent" />
            </g>
          )),
        )}
      </Pitch>
      <Legend names={names} />
      {t.view}
    </div>
  );
};

export const Legend = ({ names }: { names: [string, string] }) => (
  <div className="legend" style={{ marginTop: 6 }}>
    {names.map((n, i) => <span key={n + i}><span className="swatch" style={{ background: teamVar(i) }} />{n}</span>)}
  </div>
);

/** Two-part bar with the share written on each part. */
export const PossessionBar = ({ a, b, names }: { a: number; b: number; names: [string, string] }) => {
  const total = a + b || 1;
  const pa = (a / total) * 100;
  return (
    <div>
      <div style={{ display: "flex", gap: 2, height: 22 }} role="img" aria-label={`Possession ${names[0]} ${a}%, ${names[1]} ${b}%`}>
        <div style={{ width: `${pa}%`, background: "var(--team-0)", borderRadius: "4px 0 0 4px" }} />
        <div style={{ flex: 1, background: "var(--team-1)", borderRadius: "0 4px 4px 0" }} />
      </div>
      <div className="row" style={{ justifyContent: "space-between", marginTop: 4, fontSize: 14 }}>
        <span><span className="swatch" style={{ background: "var(--team-0)" }} />{names[0]} {a.toFixed(0)}%</span>
        <span>{names[1]} {b.toFixed(0)}%<span className="swatch" style={{ background: "var(--team-1)", marginLeft: 6, marginRight: 0 }} /></span>
      </div>
    </div>
  );
};

/** Where one event happened. */
export const EventPitch = ({ ev, names }: { ev: MatchEvent | null; names: [string, string] }) => (
  <Pitch label={ev ? `${ev.text} at ${ev.clock}` : "Hover an event to see where it happened"}>
    {ev && (
      <g>
        <circle cx={ev.x} cy={ev.y} r={4} fill={teamVar(ev.team)} opacity={0.2} />
        <circle cx={ev.x} cy={ev.y} r={1.6} fill={teamVar(ev.team)} stroke="var(--pitch)" strokeWidth={0.4} />
        <text x={L / 2} y={W + 1.6} textAnchor="middle" fontSize={2.6} fill="var(--text-secondary)">
          {ev.clock} {names[ev.team]}
        </text>
      </g>
    )}
  </Pitch>
);

/** The match replayed on a 2D pitch from the tracked positions (5 frames a second). */
export const Replay = ({ frames, fps, nHome }: { frames: (number | null)[][]; fps: number; nHome: number }) => {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setI((v) => (v + 1 >= frames.length ? 0 : v + 1)), 1000 / (fps * speed));
    return () => window.clearInterval(id);
  }, [playing, fps, speed, frames.length]);
  const f = frames[i] ?? [];
  const dots: { x: number; y: number; k: number }[] = [];
  for (let j = 2; j + 1 < f.length; j += 2) {
    const x = f[j];
    const y = f[j + 1];
    if (x == null || y == null) continue;
    dots.push({ x, y, k: (j - 2) / 2 < nHome ? 0 : 1 });
  }
  const bx = f[0];
  const by = f[1];
  const secs = i / fps;
  return (
    <div>
      <Pitch label="Replay of tracked positions">
        {dots.map((d, j) => <circle key={j} cx={d.x} cy={d.y} r={1.3} fill={teamVar(d.k)} stroke="var(--pitch)" strokeWidth={0.3} />)}
        {bx != null && by != null && <circle cx={bx} cy={by} r={0.8} fill="var(--text-primary)" />}
      </Pitch>
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn" onClick={() => setPlaying((p) => !p)}>{playing ? "Pause" : "Play"}</button>
        <input type="range" min={0} max={Math.max(0, frames.length - 1)} value={i} onChange={(e) => setI(Number(e.target.value))} style={{ flex: 1 }} aria-label="Time" />
        <span className="muted" style={{ fontVariantNumeric: "tabular-nums" }}>{Math.floor(secs / 60)}:{String(Math.floor(secs % 60)).padStart(2, "0")}</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Speed">
          {[1, 2, 4, 8].map((s) => <option key={s} value={s}>{s}x</option>)}
        </select>
      </div>
    </div>
  );
};

const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

/** One team's drives past the line (arrows), shots (diamonds, by outcome) and recoveries
 * (dots, filled when won in an advantageous position). */
export const ActionsPitch = ({ acts, team, name }: { acts: Actions; team: TeamKey; name: string }) => {
  const t = useTip();
  const tm = Number(team);
  const c = teamVar(team);
  const arrow = (x0: number, y0: number, x1: number, y1: number) => {
    const a = Math.atan2(y1 - y0, x1 - x0);
    const h = 2.2;
    const p = (da: number) => `${x1 - h * Math.cos(a + da)},${y1 - h * Math.sin(a + da)}`;
    return `${x1},${y1} ${p(0.45)} ${p(-0.45)}`;
  };
  const diamond = (x: number, y: number, r: number) => `${x},${y - r} ${x + r},${y} ${x},${y + r} ${x - r},${y}`;
  return (
    <div className="chart" ref={t.ref}>
      <Pitch label={`${name}: drives, shots and recoveries`}>
        {acts.recoveries.filter((r) => r.team === tm).map((r, i) => (
          <g key={`r${i}`} onMouseMove={(e) => t.show(e, <><b>Recovery {clock(r.t)}</b>, #{num(r.track_id)}<br />{r.opponents_ahead} opponents and {r.team_mates_ahead} team-mates ahead of the ball<br />{r.advantageous ? "Advantageous" : "Not advantageous"}</>)} onMouseLeave={t.hide}>
            <circle cx={r.x} cy={r.y} r={1.1} fill={r.advantageous ? c : "var(--pitch)"} stroke={c} strokeWidth={0.45} />
            <circle cx={r.x} cy={r.y} r={3} fill="transparent" />
          </g>
        ))}
        {acts.drives.filter((d) => d.team === tm).map((d, i) => (
          <g key={`d${i}`} onMouseMove={(e) => t.show(e, <><b>Drive {clock(d.t)}</b>, #{num(d.track_id)}<br />past {d.opponents_passed} opponents ({d.defenders_passed} defenders)<br />{d.avg_speed_kmh} km/h average, {d.peak_speed_kmh} peak</>)} onMouseLeave={t.hide}>
            <line x1={d.x0} y1={d.y0} x2={d.x1} y2={d.y1} stroke={c} strokeWidth={0.7} strokeLinecap="round" />
            <polygon points={arrow(d.x0, d.y0, d.x1, d.y1)} fill={c} />
            <line x1={d.x0} y1={d.y0} x2={d.x1} y2={d.y1} stroke="transparent" strokeWidth={4} />
          </g>
        ))}
        {acts.shots.filter((s) => s.team === tm).map((s, i) => (
          <g key={`s${i}`} onMouseMove={(e) => t.show(e, <><b>Shot {clock(s.t)}</b>{s.track_id != null && <>, #{num(s.track_id)}</>}<br />{s.outcome}</>)} onMouseLeave={t.hide}>
            <polygon points={diamond(s.x, s.y, 1.8)} stroke="var(--text-primary)" strokeWidth={0.4}
              fill={s.outcome === "goal" ? "var(--text-primary)" : s.outcome === "saved" ? c : "var(--pitch)"} />
            <circle cx={s.x} cy={s.y} r={3.5} fill="transparent" />
          </g>
        ))}
      </Pitch>
      <div className="legend" style={{ marginTop: 6 }}>
        <span><svg width="22" height="10" aria-hidden><line x1="1" y1="5" x2="16" y2="5" stroke={c} strokeWidth="2" /><polygon points="21,5 15,1.5 15,8.5" fill={c} /></svg> drive past the line</span>
        <span><svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="4.5" fill={c} /></svg> recovery, advantageous</span>
        <span><svg width="12" height="12" aria-hidden><circle cx="6" cy="6" r="4" fill="none" stroke={c} strokeWidth="1.5" /></svg> recovery, not</span>
        <span><svg width="12" height="12" aria-hidden><polygon points="6,1 11,6 6,11 1,6" fill="var(--text-primary)" /></svg> goal</span>
        <span><svg width="12" height="12" aria-hidden><polygon points="6,1 11,6 6,11 1,6" fill={c} stroke="var(--text-primary)" /></svg> saved</span>
        <span><svg width="12" height="12" aria-hidden><polygon points="6,1 11,6 6,11 1,6" fill="none" stroke="var(--text-primary)" /></svg> blocked or wide</span>
      </div>
      {t.view}
    </div>
  );
};
