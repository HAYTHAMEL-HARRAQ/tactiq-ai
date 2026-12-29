import { useState } from "react";
import { num, spanOf } from "./numbers";
import { PassNetwork, Pitch } from "./charts";
import type { Analysis, BuildTeam, PhaseKey, PlayerPerf, PressTeam, TeamKey } from "./types";

const KEYS: TeamKey[] = ["0", "1"];
const tv = (t: number | string) => `var(--team-${t})`;
const fmt = (v: number | string | null | undefined, unit = "", digits = 0) => {
  if (v == null || (typeof v === "number" && !Number.isFinite(v))) return "–";
  return typeof v === "number" ? `${v.toFixed(digits)}${unit}` : `${v}${unit}`;
};
const clock = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

type Row<T> = [string, (t: T) => string, string?];

const Table = <T,>({ teams, names, rows }: { teams: Record<TeamKey, T>; names: [string, string]; rows: Row<T>[] }) => (
  <div className="table-scroll">
    <table>
      <thead><tr><th>Measure</th>{KEYS.map((k) => <th key={k} style={{ textAlign: "right" }}><span className="swatch" style={{ background: tv(k) }} />{names[Number(k) as 0 | 1]}</th>)}</tr></thead>
      <tbody>
        {rows.map(([label, get, help]) => (
          <tr key={label} title={help}>
            <td>{label}{help && <small className="muted" style={{ display: "block" }}>{help}</small>}</td>
            {KEYS.map((k) => <td key={k} style={{ textAlign: "right" }} className="mono">{get(teams[k])}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

const arrowHead = (x0: number, y0: number, x1: number, y1: number, h = 2) => {
  const a = Math.atan2(y1 - y0, x1 - x0);
  const p = (da: number) => `${x1 - h * Math.cos(a + da)},${y1 - h * Math.sin(a + da)}`;
  return `${x1},${y1} ${p(0.45)} ${p(-0.45)}`;
};

const LaneBars = ({ counts, colour }: { counts: Record<string, number>; colour: string }) => {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  return (
    <div className="bars">
      {(["left", "centre", "right"] as const).map((k) => {
        const n = counts[k] ?? 0;
        const pct = total ? (100 * n) / total : 0;
        return (
          <div className="bar-row" key={k}>
            <span>{k.charAt(0).toUpperCase() + k.slice(1)}: {n}{total ? ` (${Math.round(pct)}%)` : ""}</span>
            <div style={{ background: "var(--bg-2)", borderRadius: 4, height: 10 }}><div style={{ width: `${pct}%`, background: colour, height: 10, borderRadius: 4 }} /></div>
          </div>
        );
      })}
    </div>
  );
};

/** Pressing and the defensive block, both teams. */
export const PressingTab = ({ d, names }: { d: Analysis; names: [string, string] }) => {
  const pr = d.match.pressing;
  if (!pr) return <NeedsUpdate what="pressing and the defensive block" />;
  const teams = pr.teams as Record<TeamKey, PressTeam>;
  return (
    <div className="stack">
      <div className="grid2">
        {KEYS.map((k) => {
          const tm = Number(k);
          const b = teams[k].block;
          const c = tv(k);
          return (
            <div className="card" key={k}>
              <div className="card-head"><h2>{names[tm as 0 | 1]} without the ball</h2><span>{b ? `${b.style} block` : "block not measured"}</span></div>
              <Pitch label={`${names[tm as 0 | 1]}: defensive block, balls lost and press beaten`}>
                {b && (
                  <g>
                    <rect x={Math.min(b.draw.back_x, b.draw.front_x)} y={b.draw.y0} width={Math.abs(b.draw.front_x - b.draw.back_x)} height={b.draw.y1 - b.draw.y0}
                      fill={c} fillOpacity={0.16} stroke={c} strokeWidth={0.3} />
                    {([["back_x", "Back"], ["mid_x", "Mid"], ["front_x", "Front"]] as const).map(([key, lab]) => b.draw[key] != null && (
                      <g key={key}>
                        <line x1={b.draw[key]!} x2={b.draw[key]!} y1={b.draw.y0} y2={b.draw.y1} stroke={c} strokeWidth={0.6} strokeDasharray={key === "mid_x" ? "1.2 0.8" : undefined} />
                        <text x={b.draw[key]! + 0.6} y={b.draw.y0 - 0.8} fontSize={2} fill="#fff">{lab}</text>
                      </g>
                    ))}
                  </g>
                )}
                {pr.losses.filter((x) => x.team === tm && x.x != null).map((x, i) => {
                  const fast = x.regained_s != null && x.regained_s <= 5;
                  return (
                    <g key={`l${i}`}>
                      <title>{`Ball lost ${clock(x.t)} in the ${x.half === "own" ? "own" : "opponent's"} half${x.regained_s != null ? `, won back in ${x.regained_s} s` : ", not won back in play"}`}</title>
                      <path d={`M${x.x - 1},${x.y - 1}L${x.x + 1},${x.y + 1}M${x.x + 1},${x.y - 1}L${x.x - 1},${x.y + 1}`} stroke={fast ? "var(--accent)" : "#fff"} strokeWidth={0.55} />
                    </g>
                  );
                })}
                {pr.breaks.filter((x) => x.against === tm).map((x, i) => (
                  <g key={`b${i}`}>
                    <title>{`${clock(x.t)}: ${names[x.team as 0 | 1]} beat the press with a ${x.how} through the ${x.lane}`}</title>
                    <line x1={x.x0} y1={x.y0} x2={x.x1} y2={x.y1} stroke="var(--live)" strokeWidth={0.6} />
                    <polygon points={arrowHead(x.x0, x.y0, x.x1, x.y1)} fill="var(--live)" />
                  </g>
                ))}
              </Pitch>
              <div className="legend" style={{ marginTop: 6 }}>
                <span><span className="swatch" style={{ background: c }} />median block (back, mid and front lines)</span>
                <span style={{ color: "var(--accent)" }}>✕ ball lost, won back in 5 s</span>
                <span>✕ ball lost, not won back fast</span>
                <span style={{ color: "var(--live)" }}>→ opponent beats the press</span>
              </div>
            </div>
          );
        })}
      </div>
      <div className="card">
        <div className="card-head"><h2>Pressing and block</h2><span>measured while the other team has the ball</span></div>
        <Table teams={teams} names={names} rows={[
          ["Block style", (t) => t.block ? `${t.block.style} (high ${fmt(t.block.style_share_pct.high, "%")}, mid ${fmt(t.block.style_share_pct.mid, "%")}, low ${fmt(t.block.style_share_pct.low, "%")})` : "–", "from the back line: 40 m or more from goal is high, under 25 m low"],
          ["Back line from own goal", (t) => fmt(t.block?.line_height_m, " m", 1), "the 4 deepest outfielders"],
          ["Front line from own goal", (t) => fmt(t.block?.front_m, " m", 1), "the 2 most advanced players"],
          ["Block length", (t) => fmt(t.block?.length_m, " m", 1)],
          ["Block width", (t) => fmt(t.block?.width_m, " m", 1)],
          ["Gap defence to midfield", (t) => fmt(t.block?.gap_def_mid_m, " m", 1)],
          ["Gap midfield to attack", (t) => fmt(t.block?.gap_mid_att_m, " m", 1)],
          ["Back line when the ball is in the opponent's third", (t) => fmt(t.block?.by_ball_zone?.their_third?.line_height_m, " m", 1), "how far the block pushes up when it presses high"],
          ["Back line when the ball is in its own third", (t) => fmt(t.block?.by_ball_zone?.our_third?.line_height_m, " m", 1)],
          ["Opponent touches under pressure", (t) => fmt(t.pressure?.pressed_pct, "%"), "a defender within 5 m of the ball"],
          ["  in the opponent's defensive third", (t) => fmt(t.pressure?.by_zone_pct?.high, "%"), "a high press"],
          ["  in the middle third", (t) => fmt(t.pressure?.by_zone_pct?.middle, "%")],
          ["Nearest defender to the ball (median)", (t) => fmt(t.pressure?.nearest_m, " m", 1)],
          ["PPDA", (t) => t.ppda?.value != null ? `${t.ppda.value.toFixed(1)} (${t.ppda.passes} / ${t.ppda.defensive_actions})` : "–", "opponent passes in their own 60% per interception or duel won there; lower = more pressing"],
          ["Balls lost in play", (t) => fmt(t.regains?.losses), ""],
          ["  won back within 5 s", (t) => fmt(t.regains?.pct_5s, "%")],
          ["  won back within 10 s", (t) => fmt(t.regains?.pct_10s, "%")],
          ["  median time to win it back", (t) => fmt(t.regains?.median_s, " s", 1)],
          ["  lost in their own half", (t) => fmt(t.regains?.lost_in_own_half)],
          ["Pressed possessions faced", (t) => fmt(t.press_broken?.pressed_possessions), "opponent possessions starting in their own half with the ball under pressure"],
          ["  that beat the press", (t) => t.press_broken ? `${t.press_broken.broken} (${fmt(t.press_broken.broken_pct, "%")})` : "–", "the ball got 20 m further and into this team's half"],
          ["  through left / centre / right", (t) => t.press_broken ? `${t.press_broken.by_lane.left ?? 0} / ${t.press_broken.by_lane.centre ?? 0} / ${t.press_broken.by_lane.right ?? 0}` : "–", "lanes as the attacking team sees them"],
          ["  by a pass / a carry", (t) => t.press_broken ? `${t.press_broken.by_how.pass ?? 0} / ${t.press_broken.by_how.carry ?? 0}` : "–"],
        ]} />
        <p className="muted">Pressure is the distance from the ball to the nearest defender only: body shape and how fast the defender closes in are not measured. The ball has no height in video, so a ball played over the press looks like a pass along the ground. Every moment here is in the Clips tab: Ball lost, Won back within 5 s, Beat the press.</p>
      </div>
    </div>
  );
};

const PHASES: [PhaseKey, string][] = [["build_up", "Build-up (own third)"], ["progression", "Progression (middle third)"], ["final_third", "Final third"]];

/** Build-up patterns: networks by phase, progression, final-third and box entries. */
export const BuildUpTab = ({ d, names }: { d: Analysis; names: [string, string] }) => {
  const bu = d.match.buildup;
  const [phase, setPhase] = useState<PhaseKey>("build_up");
  if (!bu) return <NeedsUpdate what="build-up patterns" />;
  const teams = bu.teams as Record<TeamKey, BuildTeam>;
  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <h2>Passing networks by phase</h2>
          <span className="row" style={{ gap: 6 }}>
            {PHASES.map(([k, lab]) => <button key={k} className={`btn small${phase === k ? " on" : ""}`} aria-pressed={phase === k} onClick={() => setPhase(k)}>{lab}</button>)}
          </span>
        </div>
        <div className="grid2">
          {KEYS.map((k) => {
            const net = teams[k]?.networks?.[phase];
            const pp = teams[k]?.passes_by_phase?.[phase];
            return (
              <div key={k}>
                <h3><span className="swatch" style={{ background: tv(k) }} />{names[Number(k) as 0 | 1]}: {pp ? `${pp.completed} of ${pp.attempts} passes completed (${fmt(pp.completion_pct, "%")}), ${fmt(pp.forward_pct, "%")} forward` : ""}</h3>
                {net && net.nodes.length ? <PassNetwork net={net} team={k} name={names[Number(k) as 0 | 1]} /> : <p className="muted">No passes in this phase.</p>}
              </div>
            );
          })}
        </div>
        <p className="muted">Passes are split by where they start, counted from each team's own goal line. Dots sit where each player touched the ball in that phase.</p>
      </div>
      <div className="grid2">
        {KEYS.map((k) => {
          const tm = Number(k);
          const t = teams[k];
          const c = tv(k);
          return (
            <div className="card" key={k}>
              <div className="card-head"><h2>{names[tm as 0 | 1]}: getting into the final third</h2><span>{t.final_third_entries.count} entries · {t.box_entries.count} into the box</span></div>
              <Pitch label={`${names[tm as 0 | 1]}: final-third and box entries`}>
                <line x1={tm === 0 ? 70 : 35} x2={tm === 0 ? 70 : 35} y1={0} y2={68} stroke="#fff" strokeOpacity={0.5} strokeWidth={0.3} strokeDasharray="1 1" />
                {bu.entries.filter((e) => e.team === tm).map((e, i) => (
                  <g key={i}>
                    <title>{`${clock(e.t)}: into the ${e.kind === "box" ? "box" : "final third"} by a ${e.how} down the ${e.lane}`}</title>
                    {e.x0 != null && e.y0 != null && <line x1={e.x0} y1={e.y0} x2={e.x} y2={e.y} stroke={c} strokeOpacity={0.6} strokeWidth={0.35} />}
                    {e.kind === "box"
                      ? <polygon points={`${e.x},${e.y - 1.8} ${e.x + 1.8},${e.y} ${e.x},${e.y + 1.8} ${e.x - 1.8},${e.y}`} fill={c} stroke="#fff" strokeWidth={0.3} />
                      : <circle cx={e.x} cy={e.y} r={0.9} fill={c} stroke="#fff" strokeWidth={0.25} />}
                  </g>
                ))}
              </Pitch>
              <div className="legend" style={{ margin: "6px 0 12px" }}>
                <span><svg width="10" height="10" aria-hidden><circle cx="5" cy="5" r="4" fill={c} /></svg> final-third entry</span>
                <span><svg width="12" height="12" aria-hidden><polygon points="6,1 11,6 6,11 1,6" fill={c} /></svg> box entry</span>
                <span>line: the pass that took it there</span>
              </div>
              <h3>Final-third entries by lane (as {names[tm as 0 | 1]} attack)</h3>
              <LaneBars counts={t.final_third_entries.by_lane} colour={c} />
            </div>
          );
        })}
      </div>
      <div className="card">
        <div className="card-head"><h2>Build-up and progression</h2><span>build-ups are possessions that start in the team's own third</span></div>
        <Table teams={teams} names={names} rows={[
          ["Build-ups from the own third", (t) => fmt(t.build_ups.count)],
          ["  reaching the middle third", (t) => fmt(t.build_ups.reached_pct.middle_third, "%")],
          ["  reaching the final third", (t) => fmt(t.build_ups.reached_pct.final_third, "%")],
          ["  reaching the box", (t) => fmt(t.build_ups.reached_pct.box, "%")],
          ["  ending in a shot", (t) => fmt(t.build_ups.reached_pct.shot, "%")],
          ["  starting with a long pass", (t) => fmt(t.build_ups.long_start_pct, "%"), "first pass of 30 m or more"],
          ["  median time to the final third", (t) => fmt(t.build_ups.median_s_to_final_third, " s", 1)],
          ["Forward metres by passing", (t) => fmt(t.progression.forward_m_by_pass, " m")],
          ["Forward metres by carrying", (t) => `${fmt(t.progression.forward_m_by_carry, " m")} (${fmt(t.progression.carry_share_pct, "%")})`],
          ["Progressive passes", (t) => fmt(t.progression.progressive_passes), "10 m or more toward goal"],
          ["Progressive carries", (t) => fmt(t.progression.progressive_carries), "10 m or more toward goal with the ball"],
          ["Final-third entries by pass / carry", (t) => `${t.final_third_entries.by_how.pass ?? 0} / ${t.final_third_entries.by_how.carry ?? 0}`],
          ["Box entries by lane (left / centre / right)", (t) => `${t.box_entries.by_lane.left ?? 0} / ${t.box_entries.by_lane.centre ?? 0} / ${t.box_entries.by_lane.right ?? 0}`],
        ]} />
        <p className="muted">Passes come from who is nearest the ball, and the ball has no height, so a header and a pass on the ground count alike. Watch these moments in the Clips tab: Build-up from the back, Final-third entry, Box entry, Progressive carry.</p>
      </div>
    </div>
  );
};

const NeedsUpdate = ({ what }: { what: string }) => (
  <div className="card"><p className="muted" style={{ margin: 0 }}>This match was analysed before {what} existed. Press “Update the analysis” above to add it from the tracking it already has.</p></div>
);

type PCol = { key: keyof PlayerPerf; label: string; digits?: number; help?: string };
const PCOLS: PCol[] = [
  { key: "minutes", label: "Min", digits: 1, help: "minutes this track was on the pitch" },
  { key: "distance_m", label: "Dist (m)" },
  { key: "m_per_min", label: "m/min" },
  { key: "hsr_m", label: "HSR (m)", help: "metres above 19.8 km/h" },
  { key: "sprints", label: "Sprints", help: "1 s or more above 25.2 km/h" },
  { key: "top_speed_kmh", label: "Top ≈ km/h", digits: 1, help: "an estimate from the pitch mapping" },
  { key: "touches", label: "Touches" },
  { key: "passes", label: "Passes" },
  { key: "pass_pct", label: "Pass %" },
  { key: "progressive_passes", label: "Prog." , help: "progressive passes, 10 m or more toward goal" },
  { key: "received", label: "Received" },
  { key: "ball_losses", label: "Lost", help: "passes intercepted and duels lost" },
  { key: "interceptions", label: "Int." },
  { key: "recoveries", label: "Recov." },
  { key: "high_intensity_runs", label: "HI runs", help: "runs above 28 km/h for 10 m or more" },
  { key: "drives", label: "Drives" },
  { key: "shots", label: "Shots" },
];

/** Every tracked player in one table: running, on the ball and off it. */
export const PlayersTab = ({ d, names }: { d: Analysis; names: [string, string] }) => {
  const rows = d.match.players;
  const [team, setTeam] = useState<"all" | "0" | "1">("all");
  const [sort, setSort] = useState<keyof PlayerPerf>("distance_m");
  const [desc, setDesc] = useState(true);
  if (!rows) return <NeedsUpdate what="the per-player table" />;
  const list = rows.filter((r) => team === "all" || String(r.team) === team).slice().sort((a, b) => {
    const x = (a[sort] ?? -1) as number;
    const y = (b[sort] ?? -1) as number;
    return desc ? y - x : x - y;
  });
  const by = (k: keyof PlayerPerf) => { if (k === sort) setDesc(!desc); else { setSort(k); setDesc(true); } };
  const top = (k: keyof PlayerPerf) => [...rows].filter((r) => team === "all" || String(r.team) === team).sort((a, b) => ((b[k] ?? -1) as number) - ((a[k] ?? -1) as number))[0];
  const kpi = (k: keyof PlayerPerf, label: string, unit: string) => {
    const r = top(k);
    return r ? <div className="kpi"><span>{label}</span><b>{fmt(r[k] as number, unit)}</b><small>#{num(r.track_id)}, {names[r.team as 0 | 1]}</small></div> : null;
  };
  return (
    <div className="stack">
      <div className="kpis" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))" }}>
        {kpi("distance_m", "Most distance", " m")}
        {kpi("sprints", "Most sprints", "")}
        {kpi("passes_completed", "Most passes completed", "")}
        {kpi("recoveries", "Most recoveries", "")}
      </div>
      <div className="card">
        <div className="card-head">
          <h2>Players</h2>
          <select value={team} onChange={(e) => setTeam(e.target.value as typeof team)} aria-label="Team">
            <option value="all">Both teams</option><option value="0">{names[0]}</option><option value="1">{names[1]}</option>
          </select>
        </div>
        <div className="table-scroll">
          <table className="perf">
            <thead>
              <tr>
                <th>Player</th>
                {PCOLS.map((c) => <th key={c.key} title={c.help} style={{ textAlign: "right", cursor: "pointer" }} onClick={() => by(c.key)} aria-sort={sort === c.key ? (desc ? "descending" : "ascending") : undefined}>{c.label}{sort === c.key ? (desc ? " ↓" : " ↑") : ""}</th>)}
              </tr>
            </thead>
            <tbody>
              {list.map((r) => (
                <tr key={r.track_id}>
                  <td><span className="swatch" style={{ background: tv(r.team) }} />#{num(r.track_id)}{r.keeper ? " (GK)" : ""}{spanOf(r.track_id) && <small className="muted" style={{ display: "block" }}>{spanOf(r.track_id)}</small>}</td>
                  {PCOLS.map((c) => {
                    const v = r[c.key] as number | null;
                    const unsure = c.key === "top_speed_kmh" && !r.top_speed_reliable;
                    return <td key={c.key} className="mono" style={{ textAlign: "right", opacity: unsure ? 0.55 : 1 }} title={unsure ? "followed for under a minute: a rough estimate" : undefined}>{fmt(v, "", c.digits ?? 0)}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">Numbers are tracked players from 1 to 99, not shirt numbers: one player who leaves the picture or comes back after a camera cut is a new track with a new number. Two players in view at the same time never share a number; when a number was used again later in the match, its row shows when it was in use. Tracks shorter than 20 s are left out. Speeds and distances come from the pitch mapping, so they are estimates; a top speed in grey was measured over less than a minute. Passes, losses and recoveries come from who is nearest the ball.</p>
      </div>
    </div>
  );
};
