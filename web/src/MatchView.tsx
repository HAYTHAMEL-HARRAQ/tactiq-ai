import { useEffect, useMemo, useState } from "react";
import { setNumbering } from "./numbers";
import { api } from "./api";
import { DetectPreview } from "./DetectPreview";
import { PitchPreview } from "./PitchPreview";
import { Icon } from "./Icons";
import { LiveView } from "./LiveView";
import { ClipsTab } from "./Clips";
import { BuildUpTab, PlayersTab, PressingTab } from "./Coach";
import { TaggingTab } from "./Tagging";
import { ActionsPitch, AveragePositions, EventPitch, Heatmap, Legend, PassNetwork, PossessionBar, Replay } from "./charts";
import type { ActionTeam, Analysis, Insight, MatchEvent, MatchRow, TeamKey, TeamStats } from "./types";

const TABS = ["Overview", "Tagging", "Clips", "Players", "Pressing", "Build-up", "Positions", "Passing", "Actions", "Halves", "Key events", "Replay", "Video", "Report"] as const;
type Tab = (typeof TABS)[number];
const KEYS: TeamKey[] = ["0", "1"];

const fmt = (v: number | string | null | undefined, unit = "", digits = 0) => {
  if (v == null || (typeof v === "number" && !Number.isFinite(v))) return "–";
  return typeof v === "number" ? `${v.toFixed(digits)}${unit}` : `${v}${unit}`;
};

const pct = (v: number | null | undefined) => (v == null ? "–" : String(Math.round(v)));

export const MatchView = ({ id }: { id: number }) => {
  const [row, setRow] = useState<MatchRow | null>(null);
  const [data, setData] = useState<Analysis | null>(null);
  const [tab, setTab] = useState<Tab>("Overview");
  const [error, setError] = useState<string | null>(null);
  const [hasSound, setHasSound] = useState<boolean | null>(null);
  useEffect(() => {
    if (row?.status !== "done") return;
    api.sound(id).then((r) => setHasSound(r.sound)).catch(() => setHasSound(null));
  }, [id, row?.status]);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const poll = async () => {
      try {
        const r = await api.get(id);
        if (!alive) return;
        setRow(r);
        if (r.status === "done") {
          const a = await api.analysis(id);
          setNumbering(a.numbers);
          setData(a);
        }
        else if (r.status === "queued" || r.status === "processing") timer = window.setTimeout(poll, 1500);
      } catch (e) {
        if (alive) setError((e as Error).message);
      }
    };
    poll();
    return () => { alive = false; window.clearTimeout(timer); };
  }, [id]);

  if (error) return <p className="error">{error}</p>;
  if (!row) return <p className="muted">Loading…</p>;
  if (row.status !== "done" || !data) return <Waiting row={row} onRow={setRow} />;

  const names: [string, string] = [row.teams[0] || data.teams["0"].name, row.teams[1] || data.teams["1"].name];
  const tabs = TABS.filter((t) => !["Video", "Clips", "Tagging"].includes(t) || row.kind === "video");
  const coach = Boolean(data.match.pressing && data.match.players);
  const live = data.live && data.live.frames.length > 0 ? data.live : null;
  const score = data.match.actions?.score;
  const initials = (n: string) => n.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase() || "?";
  return (
    <div>
      <div className="view-head" style={{ marginBottom: 16 }}>
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / <a href="#/matches">Match Analysis</a> / {row.title}</p>
          <h1>{row.title}</h1>
        </div>
        <div className="row">
          <Names row={row} onRow={setRow} analysed />
          <a className="btn" href={api.file(id, "report.pdf")}><Icon.report />PDF report</a>
          {row.kind === "video" && <a className="btn" href={api.file(id, "match-view.mp4")} download>Download video</a>}
        </div>
      </div>
      <div className="scoreboard">
        <div className="team">
          <span className="crest" style={{ background: "var(--team-0)" }}>{initials(names[0])}</span>
          <span>{names[0]}<small>Light shirts</small></span>
        </div>
        <div className="score">
          {score ? `${score.end[0]} – ${score.end[1]}` : `${pct(data.match.teams["0"].possession_pct)} – ${pct(data.match.teams["1"].possession_pct)}`}
          <small>{score ? (score.goals_from === "given" ? "score you entered" : "score, goals detected from the ball") : "possession %"} · {data.match.minutes.toFixed(1)} min analysed</small>
        </div>
        <div className="team away">
          <span>{names[1]}<small>Dark shirts</small></span>
          <span className="crest" style={{ background: "var(--team-1)" }}>{initials(names[1])}</span>
        </div>
      </div>
      {live ? (
        <LiveView live={live} names={names} match={data.match} matchId={id} video={row.kind === "video" ? api.file(id, "annotated.mp4") : undefined} hasSound={hasSound} />
      ) : (
        <div className="card row" style={{ justifyContent: "space-between" }}>
          <p className="muted" style={{ margin: 0 }}>This match was analysed before the synced video and pitch view existed. Run it again to get it.</p>
          <button className="btn primary" onClick={() => api.process(id).then(() => window.location.reload())}>Analyse again</button>
        </div>
      )}
      {!coach && (
        <div className="card row" style={{ justifyContent: "space-between", marginTop: 16 }}>
          <p className="muted" style={{ margin: 0 }}>New for coaches: clips by event type, a per-player table, pressing and the defensive block, build-up patterns and scouting. This match was analysed before some of them; update it to add them. It reuses the tracking, so it takes a minute or two, not a full run.</p>
          <button className="btn primary" onClick={() => api.reanalyse(id).then(() => window.location.reload())}>Update the analysis</button>
        </div>
      )}
      <div className="tabs" role="tablist" aria-label="Deeper analysis">
        {tabs.map((t) => <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}
      </div>
      {tab === "Overview" && (
        <>
          <h2 className="headline">{data.report.headline}</h2>
          <div style={{ marginBottom: 16 }}><Legend names={names} /></div>
          <Overview d={data} names={names} />
        </>
      )}
      {tab === "Tagging" && <TaggingTab id={id} names={names} />}
      {tab === "Clips" && <ClipsTab id={id} names={names} title={row.title} />}
      {tab === "Players" && <PlayersTab d={data} names={names} />}
      {tab === "Pressing" && <PressingTab d={data} names={names} />}
      {tab === "Build-up" && <BuildUpTab d={data} names={names} />}
      {tab === "Positions" && <Positions d={data} names={names} />}
      {tab === "Passing" && <Passing d={data} names={names} />}
      {tab === "Actions" && <ActionsTab d={data} names={names} />}
      {tab === "Halves" && <Halves d={data} names={names} />}
      {tab === "Key events" && <Events d={data} names={names} />}
      {tab === "Replay" && <ReplayTab d={data} />}
      {tab === "Video" && <div className="card"><video src={api.file(id, "match-view.mp4")} controls /><p className="muted" style={{ marginTop: 10 }}>The match with each player ringed in team colours and numbered, and the same moment on the 2D pitch underneath. <a href={api.file(id, "match-view.mp4")} download>Download this video</a> or <a href={api.file(id, "annotated.mp4")} download>the match video alone</a>.</p></div>}
      {tab === "Report" && <Report d={data} id={id} names={names} />}
    </div>
  );
};

const STEPS: { label: string; stages: string[] }[] = [
  { label: "Uploaded", stages: ["queued"] },
  { label: "Finding the pitch", stages: ["preparing", "finding the pitch"] },
  { label: "Tracking players and the ball", stages: ["tracking"] },
  { label: "Building the match video", stages: ["encoding video"] },
  { label: "Measures and report", stages: ["analysis", "report", "done"] },
];

/** Rename the match and the two teams; the analysis keeps running meanwhile. */
const Names = ({ row, onRow, analysed }: { row: MatchRow; onRow: (r: MatchRow) => void; analysed?: boolean }) => {
  const [open, setOpen] = useState(false);
  const [title, setTitle] = useState(row.title);
  const [t0, setT0] = useState(row.teams[0]);
  const [t1, setT1] = useState(row.teams[1]);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = (e: React.FormEvent) => {
    e.preventDefault();
    api.rename(row.id, { title: title.trim() || row.title, team0: t0.trim() || "Light shirts", team1: t1.trim() || "Dark shirts" })
      .then((r) => { onRow(r); setSaved(true); setOpen(false); })
      .catch((err: Error) => setError(err.message));
  };
  if (!open) return <button className="btn" onClick={() => { setOpen(true); setSaved(false); }}>Rename match and teams</button>;
  return (
    <form className="names-pop card stack" onSubmit={save}>
      <label className="field">Match<input type="text" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={200} autoFocus /></label>
      <div className="row">
        <label className="field">Team in light shirts<input type="text" value={t0} onChange={(e) => setT0(e.target.value)} maxLength={80} /></label>
        <label className="field">Team in dark shirts<input type="text" value={t1} onChange={(e) => setT1(e.target.value)} maxLength={80} /></label>
      </div>
      {analysed && <p className="muted" style={{ margin: 0 }}>The page uses the new names at once; the PDF and the written report take them the next time the match is analysed.</p>}
      {error && <p className="error">{error}</p>}
      <div className="row">
        <button className="btn primary">Save names</button>
        <button type="button" className="btn" onClick={() => setOpen(false)}>Cancel</button>
        {saved && <span className="muted">Saved</span>}
      </div>
    </form>
  );
};

const Waiting = ({ row, onRow }: { row: MatchRow; onRow: (r: MatchRow) => void }) => {
  const at = Math.max(0, STEPS.findIndex((s) => s.stages.includes(row.stage ?? "queued")));
  const running = row.status === "queued" || row.status === "processing";
  return (
    <div className="stack">
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / <a href="#/matches">Match Analysis</a> / {row.title}</p>
          <h1>{row.title}</h1>
          <p className="lede">{row.teams[0]} v {row.teams[1]}</p>
        </div>
        <Names row={row} onRow={onRow} />
      </div>
      <div className="card stack">
        {row.status === "failed" ? (
          <>
            <p className="error">The analysis stopped: {row.error}</p>
            <div className="row">
              <button className="btn primary" onClick={() => api.process(row.id).then(() => window.location.reload())}>Analyse again</button>
            </div>
          </>
        ) : row.status === "uploaded" ? (
          <div className="row"><p style={{ margin: 0 }}>This video hasn't been analysed yet.</p><button className="btn primary" onClick={() => api.process(row.id).then(() => window.location.reload())}>Start the analysis</button></div>
        ) : (
          <>
            <ol className="steps" aria-label="Analysis progress">
              {STEPS.map((s, i) => (
                <li key={s.label} className={i < at || (i === 0 && row.status === "processing") ? "done" : i === at && running ? "now" : ""}>
                  <span>{s.label}</span>
                  {i === at && row.status === "processing" && i > 0 && <small>{Math.round(row.progress * 100)}%</small>}
                </li>
              ))}
            </ol>
            <div className="progress" style={{ width: "100%" }}><div style={{ width: `${((at + (row.status === "processing" ? row.progress : 0)) / STEPS.length) * 100}%` }} /></div>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <p className="muted" style={{ margin: 0 }}>{row.status === "queued" ? "Waiting for the previous match to finish." : "You can leave this page; the analysis keeps running and the match opens here when it's done."}</p>
              {running && <button className="btn small" onClick={() => api.stop(row.id).then(onRow)}>Stop</button>}
            </div>
          </>
        )}
      </div>
      {row.kind === "video" && row.status === "failed" && <PitchPreview id={row.id} />}
      {row.kind === "video" && (row.status === "failed" || row.status === "uploaded") && <DetectPreview id={row.id} />}
    </div>
  );
};

type P = { d: Analysis; names: [string, string] };

const KEY_ROWS: [string, (t: TeamStats) => string][] = [
  ["Possession", (t) => fmt(t.possession_pct, "%")],
  ["Formation", (t) => t.formation ?? "–"],
  ["Passes completed", (t) => (t.passing ? `${t.passing.completed} of ${t.passing.attempts}` : "–")],
  ["Pass completion", (t) => fmt(t.passing?.completion_pct, "%")],
  ["Progressive passes", (t) => fmt(t.passing?.progressive)],
  ["Distance a minute (per player)", (t) => fmt(t.m_per_min, " m")],
  ["High-speed running", (t) => fmt(t.hsr_m, " m")],
  ["Sprints", (t) => fmt(t.sprints)],
  ["Defensive line height, out of possession", (t) => fmt(t.shape?.out_of_possession?.line_height_m, " m", 1)],
  ["Gap defence to midfield, out of possession", (t) => fmt(t.shape?.out_of_possession?.gap_def_mid_m, " m", 1)],
  ["Team width, in possession", (t) => fmt(t.shape?.in_possession?.width_m, " m", 1)],
  ["Pitch controlled", (t) => fmt(t.pitch_control_pct, "%")],
];

const TeamTable = ({ d, names, rows }: P & { rows: typeof KEY_ROWS }) => (
  <table>
    <thead><tr><th /><th className="num">{names[0]}</th><th className="num">{names[1]}</th></tr></thead>
    <tbody>
      {rows.map(([label, f]) => (
        <tr key={label}><td>{label}</td>{KEYS.map((k) => <td key={k} className="num">{f(d.match.teams[k])}</td>)}</tr>
      ))}
    </tbody>
  </table>
);

const KIND_LABEL: Record<Insight["kind"], string> = { weakness: "Weakness", strength: "Strength", change: "Change after the break" };

const InsightCard = ({ i, names }: { i: Insight; names: [string, string] }) => (
  <div className="insight" style={{ borderLeftColor: `var(--team-${i.team})` }}>
    <div className="tag">{names[i.team]} · {KIND_LABEL[i.kind]}</div>
    <div style={{ fontWeight: 600 }}>{i.title}</div>
    <div>{i.detail}</div>
    {i.evidence.map((e) => (
      <div key={e.measure} className="ev">Evidence: {e.measure} = {e.value}{e.unit && e.unit !== "%" ? ` ${e.unit}` : e.unit} ({e.context})</div>
    ))}
  </div>
);

export const Overview = ({ d, names }: P) => {
  const pa = d.match.teams["0"].possession_pct;
  const pb = d.match.teams["1"].possession_pct;
  return (
    <div className="stack">
      <div className="card stack">
        <p style={{ margin: 0 }}>{d.report.summary}</p>
        {pa != null && pb != null && <PossessionBar a={pa} b={pb} names={names} />}
      </div>
      <div className="grid2">
        <div className="card"><h3>Key numbers</h3><TeamTable d={d} names={names} rows={KEY_ROWS} /></div>
        <div className="card stack">
          <h3>What the numbers say</h3>
          {d.insights.length === 0 ? <p className="muted">Nothing stood out past the thresholds.</p> : d.insights.map((i, n) => <InsightCard key={n} i={i} names={names} />)}
        </div>
      </div>
      <Source d={d} />
    </div>
  );
};

const Source = ({ d }: { d: Analysis }) => (
  <p className="muted">
    Source: {d.source.note ?? `${d.source.detector} detector`}; {d.source.frames} frames at {d.source.fps} fps
    {d.source.ball_seen_pct != null && `, ball seen in ${d.source.ball_seen_pct}% of frames`}
    {d.source.calibration?.mean_reprojection_error_m != null && `, calibration error ${d.source.calibration.mean_reprojection_error_m} m`}.
    Each half is mirrored so {d.teams["0"].name} always attack left to right. Report written by {d.report.writer === "llm" ? "an LLM from the measured numbers" : "the rule-based writer"}.
  </p>
);

export const Positions = ({ d, names }: P) => (
  <div className="stack">
    <div className="grid2">
      {KEYS.map((k) => (
        <div className="card" key={k}><h3>{names[Number(k) as 0 | 1]}: where they spent their time</h3><Heatmap grid={d.heatmaps[k]} name={names[Number(k) as 0 | 1]} /></div>
      ))}
    </div>
    <div className="card"><h3>Average positions</h3><AveragePositions pos={d.average_positions} names={names} /></div>
    <div className="card">
      <h3>Shape (median over the match)</h3>
      <TeamTable d={d} names={names} rows={(["in_possession", "out_of_possession"] as const).flatMap((ph) => {
        const lab = ph === "in_possession" ? "with the ball" : "without the ball";
        return [
          [`Length, ${lab}`, (t: TeamStats) => fmt(t.shape?.[ph]?.length_m, " m", 1)],
          [`Width, ${lab}`, (t: TeamStats) => fmt(t.shape?.[ph]?.width_m, " m", 1)],
          [`Back line from own goal, ${lab}`, (t: TeamStats) => fmt(t.shape?.[ph]?.line_height_m, " m", 1)],
          [`Defence to midfield, ${lab}`, (t: TeamStats) => fmt(t.shape?.[ph]?.gap_def_mid_m, " m", 1)],
          [`Midfield to attack, ${lab}`, (t: TeamStats) => fmt(t.shape?.[ph]?.gap_mid_att_m, " m", 1)],
        ] as [string, (t: TeamStats) => string][];
      })} />
    </div>
  </div>
);

export const Passing = ({ d, names }: P) => {
  const nets = d.match.networks;
  return (
    <div className="stack">
      <div className="grid2">
        {KEYS.map((k) => (
          <div className="card" key={k}>
            <h3>{names[Number(k) as 0 | 1]}</h3>
            {nets?.[k] && nets[k].nodes.length > 0 ? <PassNetwork net={nets[k]} team={k} name={names[Number(k) as 0 | 1]} /> : <p className="muted">No passes found (the ball may not have been tracked).</p>}
          </div>
        ))}
      </div>
      <div className="card">
        <h3>Passing</h3>
        <TeamTable d={d} names={names} rows={[
          ["Attempted", (t) => fmt(t.passing?.attempts)],
          ["Completed", (t) => fmt(t.passing?.completed)],
          ["Completion", (t) => fmt(t.passing?.completion_pct, "%")],
          ["Progressive (10 m or more toward goal)", (t) => fmt(t.passing?.progressive)],
          ["Average length", (t) => fmt(t.passing?.avg_length_m, " m", 1)],
          ["Intercepted", (t) => fmt(t.passing?.intercepted)],
          ["Lost in a duel", (t) => fmt(t.passing?.duels_lost)],
        ]} />
        <p className="muted">Passes are read from who is nearest the ball: a spell of control by one player followed by a spell by a teammate. A failed pass is one the other team picks up.</p>
      </div>
    </div>
  );
};

type ARow = [string, (t: ActionTeam) => string, string?];

const ActionTable = ({ teams, names, rows }: { teams: Record<TeamKey, ActionTeam>; names: [string, string]; rows: ARow[] }) => (
  <table>
    <thead><tr><th /><th className="num">{names[0]}</th><th className="num">{names[1]}</th></tr></thead>
    <tbody>
      {rows.map(([label, f, help]) => (
        <tr key={label}>
          <td>{label}{help && <div className="muted" style={{ fontSize: 12 }}>{help}</div>}</td>
          {KEYS.map((k) => <td key={k} className="num">{f(teams[k])}</td>)}
        </tr>
      ))}
    </tbody>
  </table>
);

export const ActionsTab = ({ d, names }: P) => {
  const a = d.match.actions;
  if (!a) return <div className="card"><p className="muted">This analysis was made before the action measures existed. Run it again to see them.</p></div>;
  const sc = a.score;
  const states = ["winning", "drawing", "losing"] as const;
  return (
    <div className="stack">
      <div className="card">
        <p style={{ margin: 0 }}>
          Ball in play {fmt(a.ball_in_play_pct, "%")} of the clip. Score {sc.start[0]}-{sc.start[1]} at the start and {sc.end[0]}-{sc.end[1]} at the end,
          {sc.goals_from === "given" ? " from the goals you entered" : " from goals detected in the ball's path"}. {a.shots.length} shots detected.
        </p>
      </div>
      <div className="grid2">
        <div className="card">
          <h3>Possession</h3>
          <ActionTable teams={a.teams} names={names} rows={[
            ["Possessions", (t) => fmt(t.players_per_possession.possessions)],
            ["Players per possession", (t) => fmt(t.players_per_possession.mean, "", 1), "Everyone who touched the ball, including whoever won and lost it"],
            ["Dangerous possessions", (t) => `${t.dangerous_possessions.count} (${fmt(t.dangerous_possessions.share_pct, "%")})`, "Ended in an unblocked shot on goal, a goal, or an own goal"],
            ["Shots, unblocked on goal / all", (t) => `${t.dangerous_possessions.shots_on_goal_unblocked} / ${t.dangerous_possessions.shots}`],
            ["Rivals overtaken by pass", (t) => fmt(t.rivals_overtaken.total), "Opponents bypassed by completed forward passes"],
            ["  per forward pass", (t) => fmt(t.rivals_overtaken.per_forward_pass, "", 2)],
            ["  nearest opponent at reception", (t) => fmt(t.rivals_overtaken.nearest_opponent_m, " m", 1)],
            ["Drives past the defensive line", (t) => fmt(t.drives_past_line.count), "Past 2+ opponents incl. a defender (1 from the defensive third), over 15 km/h average or 21 km/h peak"],
            ["High-impact actions", (t) => fmt(t.high_impact.count), "Carries of 10 m and 3 s into the opponent half, then a shot on goal within 10 s"],
            ["Recoveries in advantageous positions", (t) => `${t.recoveries.advantageous} of ${t.recoveries.count}`, "No more opponents than team-mates between the ball and the goal attacked"],
          ]} />
        </div>
        <div className="card">
          <h3>Running and shape</h3>
          <ActionTable teams={a.teams} names={names} rows={[
            ["High intensity actions", (t) => fmt(t.high_intensity.count), "Over 28 km/h for 10 m or more, ball in play"],
            ["  total distance", (t) => fmt(t.high_intensity.distance_m, " m")],
            ["  average per action", (t) => fmt(t.high_intensity.avg_m, " m", 1)],
            ["  with / without the ball", (t) => `${t.high_intensity.with_ball.count} / ${t.high_intensity.without_ball.count}`],
            ["Distance in 5 s after losing the ball", (t) => fmt(t.distance_after_loss.team_m_per_loss, " m"), "All players together, per loss"],
            ["  per player", (t) => fmt(t.distance_after_loss.player_m_per_loss, " m", 1)],
            ["Convex hull (median)", (t) => fmt(t.convex_hull_m2.all, " m²"), "Area of the outfield players, keeper left out"],
            ["  with the ball", (t) => fmt(t.convex_hull_m2.in_possession, " m²")],
            ["  without the ball", (t) => fmt(t.convex_hull_m2.out_of_possession, " m²")],
            ...states.map((s): ARow => [`  when ${s}`, (t) => fmt(t.convex_hull_m2.by_state?.[s]?.all, " m²")]),
          ]} />
        </div>
      </div>
      <div className="grid2">
        {KEYS.map((k) => (
          <div className="card" key={k}><h3>{names[Number(k) as 0 | 1]}</h3><ActionsPitch acts={a} team={k} name={names[Number(k) as 0 | 1]} /></div>
        ))}
      </div>
      <p className="muted">
        Shots and goals are read from the ball's path on a flat pitch, so a lob or a shot over the bar can be misread and a shot off camera is missed.
        Enter the real goals to make the game state exact. The README rates how far each measure can be trusted from video.
      </p>
    </div>
  );
};

export const Halves = ({ d, names }: P) => {
  if (d.halves.length < 2) return <div className="card"><p className="muted">The clip is too short to split into halves (each needs at least 30 seconds).</p></div>;
  const measures = [...new Set(d.comparison.map((c) => c.measure))];
  return (
    <div className="stack">
      {d.report.halves && <div className="card"><p style={{ margin: 0 }}>{d.report.halves}</p></div>}
      <div className="card">
        <p className="muted">Second half starts {d.half_time.split_s} s into the clip.</p>
        <table>
          <thead><tr><th /><th>Team</th><th className="num">First half</th><th className="num">Second half</th><th className="num">Change</th></tr></thead>
          <tbody>
            {measures.flatMap((m) => d.comparison.filter((c) => c.measure === m).map((c, i) => (
              <tr key={m + c.team}>
                <td>{i === 0 ? m : ""}</td>
                <td><span className="swatch" style={{ background: `var(--team-${c.team})` }} />{names[c.team]}</td>
                <td className="num">{fmt(c.first, "", 1)}</td>
                <td className="num">{fmt(c.second, "", 1)}</td>
                <td className="num">{c.change == null ? "–" : `${c.change > 0 ? "+" : ""}${c.change.toFixed(1)}`}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

const TYPE_LABEL: Record<string, string> = {
  regain: "Ball won", high_regain: "Ball won high", counter: "Counter-attack", interception: "Interception",
  long_pass: "Long pass", progressive_pass: "Progressive pass", long_possession: "Long spell on the ball", box_entry: "Into the box",
};

export const Events = ({ d, names }: P) => {
  const [team, setTeam] = useState<"all" | "0" | "1">("all");
  const [type, setType] = useState("all");
  const [onlyKey, setOnlyKey] = useState(true);
  const [active, setActive] = useState<MatchEvent | null>(null);
  const types = useMemo(() => [...new Set(d.events.map((e) => e.type))], [d]);
  const list = d.events.filter((e) => (team === "all" || String(e.team) === team) && (type === "all" || e.type === type) && (!onlyKey || e.importance >= 2));
  return (
    <div className="grid2">
      <div className="card">
        <div className="row" style={{ marginBottom: 8 }}>
          <select value={team} onChange={(e) => setTeam(e.target.value as typeof team)} aria-label="Team">
            <option value="all">Both teams</option>{KEYS.map((k) => <option key={k} value={k}>{names[Number(k) as 0 | 1]}</option>)}
          </select>
          <select value={type} onChange={(e) => setType(e.target.value)} aria-label="Event type">
            <option value="all">All events</option>{types.map((t) => <option key={t} value={t}>{TYPE_LABEL[t] ?? t}</option>)}
          </select>
          <label className="muted"><input type="checkbox" checked={onlyKey} onChange={(e) => setOnlyKey(e.target.checked)} /> key moments only</label>
        </div>
        <div style={{ maxHeight: 520, overflowY: "auto" }}>
          {list.length === 0 && <p className="muted">No events match.</p>}
          {list.map((e, i) => (
            <div key={i} className={`event ${active === e ? "active" : ""}`} onMouseEnter={() => setActive(e)}>
              <span className="muted" style={{ fontVariantNumeric: "tabular-nums" }}>{e.clock}</span>
              <span><span className="swatch" style={{ background: `var(--team-${e.team})` }} />{e.text}</span>
            </div>
          ))}
        </div>
      </div>
      <div className="card" style={{ alignSelf: "start", position: "sticky", top: 12 }}>
        <h3>Where it happened</h3>
        <EventPitch ev={active} names={names} />
        <p className="muted">{active ? `${TYPE_LABEL[active.type] ?? active.type}, ${active.where}` : "Hover an event in the list."}</p>
      </div>
    </div>
  );
};

export const ReplayTab = ({ d }: { d: Analysis }) => (
  <div className="card">
    <Replay frames={d.replay.frames} fps={d.replay.fps} nHome={d.replay.teams.home.players.length} />
    <p className="muted">Tracked positions on the pitch, five times a second (the white dot is the ball). Each half is mirrored so the first team always attacks left to right.</p>
  </div>
);

export const Report = ({ d, id, names }: P & { id: number }) => (
  <div className="stack">
    <div className="card stack">
      <div className="row">
        <a className="btn primary" href={api.file(id, "report.pdf")}>Download the PDF report</a>
        <a className="btn" href={api.file(id, "match.json")}>Download the analysis (JSON)</a>
      </div>
      <p className="muted">Written by {d.report.writer === "llm" ? "an LLM, given only the measured numbers" : "the rule-based writer (set ANTHROPIC_API_KEY for an LLM-written report)"}.{d.report.llm_error ? ` The LLM writer failed (${d.report.llm_error}), so the rules wrote it.` : ""}</p>
    </div>
    <div className="grid2">
      {d.report.teams.map((t) => (
        <div className="card" key={t.team}>
          <h3><span className="swatch" style={{ background: `var(--team-${t.team})` }} />{names[t.team]}</h3>
          {(["strengths", "weaknesses", "advice"] as const).map((k) => t[k].length > 0 && (
            <div key={k}><b>{k[0]!.toUpperCase() + k.slice(1)}</b><ul>{t[k].map((s) => <li key={s}>{s}</li>)}</ul></div>
          ))}
        </div>
      ))}
    </div>
    <div className="card"><h3>Key moments</h3><ul>{d.report.key_moments.map((k) => <li key={k}>{k}</li>)}</ul></div>
  </div>
);
