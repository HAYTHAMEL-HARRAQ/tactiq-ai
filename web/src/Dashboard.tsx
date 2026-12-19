import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Icon } from "./Icons";
import type { MatchRow } from "./types";

export const statusText = (m: MatchRow, auto: boolean) => {
  if (m.status === "processing") return `${m.stage ?? "working"} ${Math.round(m.progress * 100)}%`;
  if (m.status === "uploaded") return m.calibrated || auto ? "Ready to analyse" : "Needs pitch points";
  if (m.status === "done") return "Analysed";
  if (m.status === "failed") return "Stopped";
  return m.status === "queued" ? "Queued" : m.status;
};
const statusClass = (m: MatchRow) => `status ${m.status === "done" ? "done" : m.status === "processing" || m.status === "queued" ? "processing" : m.status === "failed" ? "failed" : ""}`;
const href = (m: MatchRow) => (m.status === "uploaded" ? `#/match/${m.id}/calibrate` : `#/match/${m.id}`);

const useAuto = () => {
  const [auto, setAuto] = useState(false);
  useEffect(() => { api.health().then((h) => setAuto(Boolean(h.auto_pitch))).catch(() => undefined); }, []);
  return auto;
};

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v)}%`);
const sum = (v: (number | undefined)[]) => v.reduce<number>((a, b) => a + (b ?? 0), 0);

/** A small top-down pitch, for a match with no video frame to show. */
const PitchThumb = () => (
  <svg viewBox="0 0 160 90" preserveAspectRatio="xMidYMid slice" aria-hidden>
    <rect width="160" height="90" fill="var(--pitch)" />
    {[0, 2, 4, 6].map((i) => <rect key={i} x={10 + i * 17.5} y={8} width={17.5} height={74} fill="var(--pitch-stripe)" />)}
    <g fill="none" stroke="var(--pitch-line)" strokeWidth={0.8}>
      <rect x={10} y={8} width={140} height={74} />
      <line x1={80} y1={8} x2={80} y2={82} />
      <circle cx={80} cy={45} r={9} />
      <rect x={10} y={27} width={22} height={36} />
      <rect x={128} y={27} width={22} height={36} />
    </g>
  </svg>
);

const PossBar = ({ m }: { m: MatchRow }) => {
  const [a, b] = m.summary?.possession ?? [null, null];
  if (a == null || b == null) return null;
  return (
    <div>
      <div className="poss"><i style={{ width: `${a}%`, background: "var(--team-0)" }} /><i style={{ width: `${b}%`, background: "var(--team-1)" }} /></div>
      <div className="poss-label"><span>{m.teams[0]} {pct(a)}</span><span>{pct(b)} {m.teams[1]}</span></div>
    </div>
  );
};

const MatchCard = ({ m, auto }: { m: MatchRow; auto: boolean }) => (
  <a className="match-card" href={href(m)}>
    <div className="thumb">
      {m.has_video ? <img src={api.frame(m.id)} alt="" loading="lazy" /> : <PitchThumb />}
      <span className={statusClass(m)}>{statusText(m, auto)}</span>
    </div>
    <div className="body">
      <div className="title">{m.title}</div>
      <div className="teams">{m.teams[0]} v {m.teams[1]}{m.summary?.minutes ? ` · ${m.summary.minutes.toFixed(1)} min` : ""}</div>
      {m.status === "processing" && <div className="progress" style={{ width: "100%" }}><div style={{ width: `${m.progress * 100}%` }} /></div>}
      <PossBar m={m} />
    </div>
  </a>
);

/** The home page: what has been analysed, and the way to analyse more. */
export const Dashboard = ({ rows, error }: { rows: MatchRow[]; error: string | null }) => {
  const auto = useAuto();
  const done = rows.filter((m) => m.status === "done" && m.summary);
  const minutes = sum(done.map((m) => m.summary?.minutes));
  const players = sum(done.map((m) => m.summary?.players_tracked));
  const times = done.map((m) => m.summary?.processing_s).filter((v): v is number => v != null);
  const avgTime = times.length ? sum(times) / times.length : null;

  return (
    <div>
      <div className="hero">
        <div>
          <p className="eyebrow">Match analysis workspace</p>
          <h1>Upload a match and explore what the AI finds.</h1>
          <p>Players, goalkeepers, referees and the ball are detected and tracked, put on a real pitch, and turned into possession, passing, shape, running and nine match measures.</p>
        </div>
        <div className="row">
          <a className="btn primary big" href="#/upload"><Icon.plus />Analyze new match</a>
        </div>
      </div>

      <div className="tiles">
        <div className="tile"><span>Matches analysed</span><b>{done.length}</b><small>{rows.length} in the workspace</small></div>
        <div className="tile"><span>Minutes of football</span><b>{minutes ? minutes.toFixed(0) : "0"}</b><small>across analysed matches</small></div>
        <div className="tile"><span>Players tracked</span><b>{players || "–"}</b><small>tracks seen half a second or more</small></div>
        <div className="tile"><span>Processing time</span><b>{avgTime == null ? "–" : avgTime < 90 ? `${avgTime.toFixed(0)} s` : `${(avgTime / 60).toFixed(1)} min`}</b><small>average per match</small></div>
      </div>

      {error && <p className="error">{error}</p>}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-head"><h2>Recent matches</h2><a className="btn small" href="#/matches">All matches</a></div>
        {rows.length === 0 ? (
          <div className="empty-note">No matches yet. Upload one to see the full analysis.</div>
        ) : (
          <div className="match-cards">{rows.slice(0, 6).map((m) => <MatchCard key={m.id} m={m} auto={auto} />)}</div>
        )}
      </div>

      <div className="grid2">
        <div className="card">
          <div className="card-head"><h2>Possession by match</h2><span>first team's share</span></div>
          {done.length === 0 ? <div className="empty-note">Analysed matches show up here.</div> : (
            <div className="bars">
              {done.slice(0, 8).map((m) => (
                <div className="bar-row" key={m.id}>
                  <span title={m.title}>{m.title}</span>
                  <PossBar m={m} />
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="card">
          <div className="card-head"><h2>Latest reports</h2><span>PDF</span></div>
          {done.length === 0 ? <div className="empty-note">Each analysed match gets a written report.</div> : (
            <div className="activity">
              {done.slice(0, 5).map((m) => (
                <a className="item" key={m.id} href={`#/match/${m.id}`}>
                  <span className="ico"><Icon.report /></span>
                  <span><b>{m.title}</b><small>{m.summary?.headline ?? `${m.teams[0]} v ${m.teams[1]}`}</small></span>
                  <span className="muted">{m.summary?.events ?? 0} events</span>
                </a>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

/** Every match, as a table. */
export const Matches = ({ rows, setRows, error, query }: {
  rows: MatchRow[]; setRows: (f: (r: MatchRow[]) => MatchRow[]) => void; error: string | null; query: string;
}) => {
  const auto = useAuto();
  const q = query.trim().toLowerCase();
  const shown = q ? rows.filter((m) => `${m.title} ${m.teams.join(" ")}`.toLowerCase().includes(q)) : rows;
  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / Match Analysis</p>
          <h1>Match Analysis</h1>
          <p className="lede">Open a match to see the video and the 2D pitch side by side, with every measure on the same clock.</p>
        </div>
        <a className="btn primary" href="#/upload"><Icon.plus />Analyze new match</a>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="card">
        <div className="card-head"><h2>{q ? `Matches matching "${query}"` : "All matches"}</h2><span>{shown.length} of {rows.length}</span></div>
        {shown.length === 0 ? <div className="empty-note">{q ? "No match has that in its title or team names." : "Nothing here yet."}</div> : (
          <div className="table-scroll"><table>
            <thead><tr><th>Match</th><th>Status</th><th>Headline</th><th className="num">Possession</th><th /></tr></thead>
            <tbody>
              {shown.map((m) => (
                <tr key={m.id}>
                  <td><a href={href(m)}>{m.title}</a><div className="muted">{m.teams[0]} v {m.teams[1]}</div></td>
                  <td>
                    <span className={statusClass(m)}>{statusText(m, auto)}</span>
                    {m.status === "processing" && <div className="progress"><div style={{ width: `${m.progress * 100}%` }} /></div>}
                    {m.status === "failed" && <div className="error muted">{m.error}</div>}
                  </td>
                  <td>{m.summary?.headline ?? ""}</td>
                  <td className="num">{m.summary ? m.summary.possession.map(pct).join(" / ") : ""}</td>
                  <td className="num">
                    <button className="btn small" disabled={m.status === "processing"} onClick={() => api.remove(m.id).then(() => setRows((r) => r.filter((x) => x.id !== m.id)))}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </div>
    </div>
  );
};

/** Upload a match video: drop it on the pitch and the analysis starts by itself. */
export const Upload = () => {
  const [auto, setAuto] = useState<boolean | null>(null);
  useEffect(() => { api.health().then((h) => setAuto(Boolean(h.auto_pitch))).catch(() => setAuto(null)); }, []);
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [sent, setSent] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const send = (f: File) => {
    if (!f.type.startsWith("video/") && !/\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(f.name)) {
      setError(`${f.name} is not a video. Choose an MP4, MOV, MKV, AVI or WebM file.`);
      return;
    }
    setError(null);
    setFile(f);
    setSent(0);
    api.uploadVideo(f, setSent)
      .then((m) => { window.location.hash = m.status === "uploaded" ? `#/match/${m.id}/calibrate` : `#/match/${m.id}`; })
      .catch((e: Error) => { setError(e.message); setFile(null); });
  };
  const busy = file !== null;
  const mb = (n: number) => `${(n / 1048576).toFixed(n < 104857600 ? 1 : 0)} MB`;

  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / <a href="#/matches">Match Analysis</a> / New match</p>
          <h1>Analyze a new match</h1>
        </div>
      </div>
      <div
        className={`dropzone${over ? " over" : ""}${busy ? " busy" : ""}`}
        onDragOver={(e) => { e.preventDefault(); if (!busy) setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f && !busy) send(f); }}
      >
        <svg className="dz-pitch" viewBox="0 0 105 68" preserveAspectRatio="none" aria-hidden="true">
          <rect className="dz-fill" x="0" y="0" height="68" width={busy ? 105 * sent : 0} />
          <g className="dz-lines">
            <rect x="0.5" y="0.5" width="104" height="67" />
            <line x1="52.5" y1="0.5" x2="52.5" y2="67.5" />
            <rect x="0.5" y="13.84" width="16.5" height="40.32" />
            <rect x="88" y="13.84" width="16.5" height="40.32" />
            <rect x="0.5" y="24.84" width="5.5" height="18.32" />
            <rect x="99" y="24.84" width="5.5" height="18.32" />
          </g>
        </svg>
        <svg className="dz-circle" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9.15" /></svg>
        <div className="dz-text">
          {busy ? (
            <>
              <b className="dz-pct">{Math.round(sent * 100)}%</b>
              <span>{sent < 1 ? `Uploading ${file.name}` : "Starting the analysis"}</span>
              <small>{sent < 1 ? `${mb(file.size * sent)} of ${mb(file.size)}. Keep this tab open until it reaches 100%.` : "Opening the match page"}</small>
            </>
          ) : (
            <>
              <b>Drop a match video on the pitch</b>
              <button className="btn primary big" onClick={() => input.current?.click()}><Icon.plus />Choose a video</button>
              <small>MP4, MOV, MKV or WebM. {auto === false ? "You'll mark a few pitch lines first, then it runs." : "The analysis starts as soon as it's uploaded: pitch, players, teams, ball and every measure."}</small>
            </>
          )}
        </div>
        <input ref={input} type="file" accept="video/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) send(f); e.target.value = ""; }} />
      </div>
      {error && <p className="error">{error}</p>}
      <p className="muted dz-note">Teams are told apart by shirt colour and start as Light shirts and Dark shirts. Rename the match and the teams on its page.</p>
    </div>
  );
};

const SECTIONS: Record<string, { title: string; lede: string; items: string[]; tab?: string }> = {
  players: {
    title: "Players",
    lede: "Individual profiles across matches. Today each match already shows every tracked player's distance, speed and sprints; click a player on the pitch in Match Analysis.",
    items: ["Player profile: position, team, minutes played", "Distance covered, average and top speed", "Personal heatmap and passing links", "Performance over several matches", "Later: player comparisons and scouting notes"],
  },
  teams: {
    title: "Teams",
    lede: "Team identity over time. Today each match shows both teams' formations, shape and passing networks.",
    items: ["Formations used and how often", "Defensive line height, width and compactness", "Average positions and passing networks", "Pressing intensity and transitions", "Trends across matches"],
  },
  analytics: {
    title: "Analytics",
    lede: "Heatmaps, passing networks and the nine match measures across matches. Today they are in each match's deeper tabs.",
    items: ["Heatmaps by team and player", "Passing networks", "The nine measures, compared across matches", "Ask questions of the tracking data (AI assistant)"],
  },
  projects: {
    title: "Projects",
    lede: "Group matches by competition, season or opponent.",
    items: ["Folders for competitions and seasons", "Shared notes on a match", "Reports for a whole project"],
  },
};

/** A section that is on the roadmap, with what it will hold and where that lives today. */
export const Roadmap = ({ section, rows }: { section: string; rows: MatchRow[] }) => {
  const s = SECTIONS[section];
  const latest = rows.find((m) => m.status === "done");
  if (!s) return null;
  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / {s.title}</p>
          <h1>{s.title}</h1>
          <p className="lede">{s.lede}</p>
        </div>
        {latest && <a className="btn" href={`#/match/${latest.id}`}>Open the latest match</a>}
      </div>
      <div className="card">
        <div className="card-head"><h2>Coming to this page</h2><span>roadmap</span></div>
        <ul className="roadmap">{s.items.map((i) => <li key={i}>{i}</li>)}</ul>
      </div>
    </div>
  );
};
