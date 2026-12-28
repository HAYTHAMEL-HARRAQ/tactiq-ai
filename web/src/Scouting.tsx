import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { Pitch } from "./charts";
import type { ScoutReport, ScoutTeam } from "./types";

const fmt = (v: number | null | undefined, unit = "", digits = 0) => (v == null ? "–" : `${v.toFixed(digits)}${unit}`);
const arrowHead = (x0: number, y0: number, x1: number, y1: number, h = 2) => {
  const a = Math.atan2(y1 - y0, x1 - x0);
  const p = (da: number) => `${x1 - h * Math.cos(a + da)},${y1 - h * Math.sin(a + da)}`;
  return `${x1},${y1} ${p(0.45)} ${p(-0.45)}`;
};

/** Opponent scouting: pick a team and the matches it played, get its habits in one report. */
export const Scouting = () => {
  const [teams, setTeams] = useState<ScoutTeam[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [report, setReport] = useState<ScoutReport | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { api.scoutTeams().then(setTeams).catch((e: Error) => setError(e.message)); }, []);
  const team = teams?.find((t) => t.name === name);
  const choose = (n: string) => {
    setName(n);
    setReport(null);
    const t = teams?.find((x) => x.name === n);
    setPicked(new Set((t?.matches ?? []).map((m) => `${m.match_id}:${m.team}`)));
  };
  const picks = useMemo(() => Array.from(picked).join(","), [picked]);
  const build = async () => {
    setBusy(true);
    setError(null);
    try { setReport(await api.scoutReport(picks, name)); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <div className="stack">
      <div className="view-head">
        <div><p className="crumbs"><a href="#/">Overview</a> / Scouting</p><h1>Opponent scouting</h1></div>
      </div>
      <div className="card stack">
        <p className="muted" style={{ margin: 0 }}>Pick a team, tick the analysed matches it played, and build one report of its habits. Teams are found by the names you give them on each match (the Names button on a match page), so name the same team the same way in every match.</p>
        {error && <p className="error">{error}</p>}
        {teams && teams.length === 0 && <p className="muted">No analysed matches yet.</p>}
        {teams && teams.length > 0 && (
          <div className="row">
            <select value={name} onChange={(e) => choose(e.target.value)} aria-label="Team to scout">
              <option value="">Choose a team…</option>
              {teams.map((t) => <option key={t.name} value={t.name}>{t.name} ({t.matches.length} match{t.matches.length !== 1 ? "es" : ""})</option>)}
            </select>
            <button className="btn primary" disabled={!name || !picked.size || busy} onClick={build}>{busy ? "Building…" : "Build the report"}</button>
            {report && <a className="btn" href={api.scoutPdf(picks, name)}>Download the PDF</a>}
          </div>
        )}
        {team && (
          <div className="chips">
            {team.matches.map((m) => {
              const key = `${m.match_id}:${m.team}`;
              const on = picked.has(key);
              return (
                <label key={key} className={`chip${on ? " on" : ""}`}>
                  <input type="checkbox" checked={on} onChange={() => setPicked((s) => { const n = new Set(s); if (on) n.delete(key); else n.add(key); return n; })} />{" "}
                  {m.title} <small>v {m.opponent}{m.coach_tools ? "" : " · needs an update"}</small>
                </label>
              );
            })}
          </div>
        )}
      </div>
      {report && <ScoutView r={report} />}
    </div>
  );
};

const ScoutView = ({ r }: { r: ScoutReport }) => (
  <div className="stack">
    {r.needs_update.length > 0 && (
      <div className="card"><p className="muted" style={{ margin: 0 }}>{r.needs_update.length} of these matches were analysed before pressing and build-up existed, so some numbers are missing for them. Open each one and press “Update the analysis” in its Clips tab.</p></div>
    )}
    <div className="grid2">
      <div className="card">
        <div className="card-head"><h2>{r.team}: habits</h2><span>{r.n_matches} match{r.n_matches !== 1 ? "es" : ""} · {r.minutes.toFixed(0)} min</span></div>
        <p className="muted">{r.sample_note}</p>
        {r.habits.map((h, i) => (
          <div key={i} className="insight" style={{ marginBottom: 8 }}>
            <span className="tag">{h.area}</span> <b>{h.text}</b>
            <div className="muted">{h.evidence}</div>
          </div>
        ))}
      </div>
      <div className="card">
        <div className="card-head"><h2>How to play against them</h2><span>rules over the numbers, not certainties</span></div>
        <ul>{r.advice.map((a) => <li key={a}>{a}</li>)}</ul>
        {r.formations.length > 0 && <p className="muted">Formations: {r.formations.map((f) => `${f.formation} (${f.matches})`).join(", ")}.</p>}
      </div>
    </div>
    <div className="grid2">
      <div className="card">
        <div className="card-head"><h2>Where they lose the ball, and where their press is beaten</h2><span>they attack left to right</span></div>
        <Pitch label={`${r.team}: balls lost and press beaten`}>
          {r.points.losses.map((x, i) => x.x != null && (
            <path key={`l${i}`} d={`M${x.x - 1},${x.y - 1}L${x.x + 1},${x.y + 1}M${x.x + 1},${x.y - 1}L${x.x - 1},${x.y + 1}`} stroke={x.regained ? "var(--accent)" : "#fff"} strokeWidth={0.55} />
          ))}
          {r.points.breaks_against.map((b, i) => b.x0 != null && (
            <g key={`b${i}`}><line x1={b.x0} y1={b.y0} x2={b.x1} y2={b.y1} stroke="var(--live)" strokeWidth={0.6} /><polygon points={arrowHead(b.x0, b.y0, b.x1, b.y1)} fill="var(--live)" /></g>
          ))}
        </Pitch>
        <div className="legend" style={{ marginTop: 6 }}>
          <span>✕ ball lost</span><span style={{ color: "var(--accent)" }}>✕ won back within 5 s</span><span style={{ color: "var(--live)" }}>→ opponents get past their press</span>
        </div>
      </div>
      <div className="card">
        <div className="card-head"><h2>How they attack</h2><span>they attack left to right</span></div>
        <Pitch label={`${r.team}: entries and shots`}>
          {r.points.entries.map((e, i) => e.x != null && (e.kind === "box"
            ? <polygon key={i} points={`${e.x},${e.y - 1.8} ${e.x + 1.8},${e.y} ${e.x},${e.y + 1.8} ${e.x - 1.8},${e.y}`} fill="var(--team-0)" stroke="#fff" strokeWidth={0.3} />
            : <circle key={i} cx={e.x} cy={e.y} r={0.9} fill="var(--team-0)" stroke="#fff" strokeWidth={0.25} />))}
          {r.points.shots.map((s, i) => s.x != null && <circle key={`s${i}`} cx={s.x} cy={s.y} r={1.3} fill={s.outcome === "goal" ? "var(--gold)" : "none"} stroke="var(--gold)" strokeWidth={0.4} />)}
        </Pitch>
        <div className="legend" style={{ marginTop: 6 }}>
          <span>● final-third entry</span><span>◆ box entry</span><span style={{ color: "var(--gold)" }}>○ shot (filled: goal)</span>
        </div>
        <table style={{ marginTop: 10 }}>
          <thead><tr><th>Lane (as they attack)</th><th>Left</th><th>Centre</th><th>Right</th></tr></thead>
          <tbody>
            {([["final_third", "Final-third entries"], ["box", "Box entries"], ["build_up_end", "Build-ups reaching the final third"], ["press_broken_against", "Press beaten against them*"]] as const).map(([k, lab]) => (
              <tr key={k}><td>{lab}</td>{(["left", "centre", "right"] as const).map((l) => <td key={l} className="mono">{r.lanes[k]?.[l] ?? 0}</td>)}</tr>
            ))}
          </tbody>
        </table>
        <p className="muted">* lanes seen from the team that beat the press.</p>
      </div>
    </div>
    <div className="card">
      <div className="card-head"><h2>Numbers by match</h2><span>the last column is the median of the matches</span></div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr><th>Measure</th>{r.matches.map((m) => <th key={m.match_id} style={{ textAlign: "right" }}><a href={`#/match/${m.match_id}`}>v {m.opponent}</a>{m.score ? ` (${m.score})` : ""}</th>)}<th style={{ textAlign: "right" }}>Median</th></tr>
          </thead>
          <tbody>
            <tr><td>Formation</td>{r.matches.map((m) => <td key={m.match_id} style={{ textAlign: "right" }}>{m.formation ?? "–"}</td>)}<td style={{ textAlign: "right" }}>{r.formations[0]?.formation ?? "–"}</td></tr>
            {r.measures.map((x) => (
              <tr key={x.key}>
                <td>{x.label}</td>
                {r.matches.map((m) => <td key={m.match_id} className="mono" style={{ textAlign: "right" }}>{fmt(m.values[x.key], x.unit, x.digits)}</td>)}
                <td className="mono" style={{ textAlign: "right" }}><b>{fmt(x.value, x.unit, x.digits)}</b></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">Every number comes from tracked positions in video, so passes, pressure and shots are estimates. A habit seen in one match is a sample, not a habit.</p>
    </div>
  </div>
);
