import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Icon } from "./Icons";
import type { MatchRow } from "./types";

export const statusText = (m: MatchRow, auto: boolean) => {
  if (m.status === "processing") {
    const stage = m.stage ?? "working";
    return `${stage[0]!.toUpperCase()}${stage.slice(1)}, ${Math.round(m.progress * 100)}%`;
  }
  if (m.status === "uploaded") return auto ? "Ready to analyse" : "Waiting";
  if (m.status === "done") return "Analysed";
  if (m.status === "failed") return "Stopped";
  return m.status === "queued" ? "Queued" : m.status;
};
/** The server's message without its error class, starting with a capital. */
export const plainError = (e: string | null | undefined) => {
  const t = (e ?? "").replace(/^\w*(Error|Exception): /, "");
  return t.charAt(0).toUpperCase() + t.slice(1);
};
const statusClass = (m: MatchRow) => `status ${m.status === "done" ? "done" : m.status === "processing" || m.status === "queued" ? "processing" : m.status === "failed" ? "failed" : ""}`;
const href = (m: MatchRow) => `#/match/${m.id}`;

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
      <div className="poss-label"><span><b>{pct(a)}</b> {m.teams[0]}</span><span>{m.teams[1]} <b>{pct(b)}</b></span></div>
      <div className="poss" role="img" aria-label={`Possession: ${m.teams[0]} ${pct(a)}, ${m.teams[1]} ${pct(b)}`}><i style={{ width: `${a}%`, background: "var(--team-0)" }} /><i style={{ width: `${b}%`, background: "var(--team-1)" }} /></div>
    </div>
  );
};

const length = (min: number) => `${Math.floor(min)}:${String(Math.round((min % 1) * 60)).padStart(2, "0")}`;

/** A frame of the match, or a plain pitch when there is no picture. */
const Thumb = ({ m }: { m: MatchRow }) => {
  const [broken, setBroken] = useState(false);
  return (
    <a className="thumb" href={href(m)} tabIndex={-1} aria-hidden>
      {m.has_video && !broken ? <img src={api.frame(m.id)} alt="" loading="lazy" onError={() => setBroken(true)} /> : <PitchThumb />}
      {m.summary?.minutes ? <time>{length(m.summary.minutes)}</time> : null}
    </a>
  );
};

/** The match library: one row per match with its picture, state, finding, possession and files. */
const Library = ({ rows, auto, onDelete }: { rows: MatchRow[]; auto: boolean; onDelete?: (m: MatchRow) => void }) => (
  <div className={onDelete ? "library editable" : "library"}>
    {rows.map((m) => (
      <div className="lib-row" key={m.id}>
        <Thumb m={m} />
        <div>
          <a className="lib-title" href={href(m)}>{m.title}</a>
          {m.title !== `${m.teams[0]} v ${m.teams[1]}` && <p className="muted">{m.teams[0]} v {m.teams[1]}</p>}
          <span className={statusClass(m)}>{statusText(m, auto)}</span>
          {m.status === "processing" && <div className="progress"><div style={{ width: `${m.progress * 100}%` }} /></div>}
          {m.status === "failed" && m.error && <p className="muted">{plainError(m.error)}</p>}
        </div>
        <div className="lib-headline">
          {m.summary?.headline && <p>{m.summary.headline}</p>}
          {m.summary?.events ? <p className="muted">{m.summary.events} events</p> : null}
        </div>
        <div className="lib-poss"><PossBar m={m} /></div>
        <div className="actions">
          {m.status === "done" && <a className="btn small" href={api.file(m.id, "report.pdf")}>PDF report</a>}
          {onDelete && <button className="btn small" disabled={m.status === "processing"} onClick={() => onDelete(m)}>Delete</button>}
        </div>
      </div>
    ))}
  </div>
);

const NoMatches = () => (
  <div className="lib-none">
    <h2>No matches yet</h2>
    <p>Upload a match video. The players and the ball are tracked and placed on the pitch, and you get the video with a timeline, clips, team shape, passing and a PDF report.</p>
    <a className="btn primary" href="#/upload"><Icon.plus />Upload match</a>
  </div>
);

/** The home page: the matches you are working on, newest first. */
export const Dashboard = ({ rows, error }: { rows: MatchRow[]; error: string | null }) => {
  const auto = useAuto();
  const done = rows.filter((m) => m.status === "done" && m.summary);
  const minutes = sum(done.map((m) => m.summary?.minutes));
  const players = sum(done.map((m) => m.summary?.players_tracked));
  const times = done.map((m) => m.summary?.processing_s).filter((v): v is number => v != null);
  const avg = times.length ? sum(times) / times.length : null;
  return (
    <div>
      <div className="view-head">
        <div>
          <h1>Recent matches</h1>
          {done.length > 0 && (
            <p className="lede">
              <b>{done.length}</b> of {rows.length} analysed, <b>{minutes.toFixed(0)}</b> minutes of football{players ? <>, <b>{players}</b> player tracks</> : null}
              {avg != null && <>, <b>{avg < 90 ? `${avg.toFixed(0)} s` : `${(avg / 60).toFixed(1)} min`}</b> to analyse a match on average</>}.
            </p>
          )}
        </div>
        {rows.length > 8 && <a className="btn" href="#/matches">All {rows.length} matches</a>}
      </div>
      {error && <p className="error">{error}</p>}
      {rows.length === 0 ? <NoMatches /> : <Library rows={rows.slice(0, 8)} auto={auto} />}
    </div>
  );
};

/** Every match in the library. */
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
          <h1>{q ? `Matches with “${query}”` : "All matches"}</h1>
          <p className="lede">{shown.length === rows.length ? `${rows.length}` : `${shown.length} of ${rows.length}`} in the library. Open one to see the video and the pitch on the same clock.</p>
        </div>
        <a className="btn primary" href="#/upload"><Icon.plus />Upload match</a>
      </div>
      {error && <p className="error">{error}</p>}
      {rows.length === 0 ? <NoMatches /> : shown.length === 0 ? <div className="empty-note">No match has that in its title or team names.</div>
        : <Library rows={shown} auto={auto} onDelete={(m) => { void api.remove(m.id).then(() => setRows((r) => r.filter((x) => x.id !== m.id))); }} />}
    </div>
  );
};

/** Upload a match video: drop it on the pitch and the analysis starts by itself. */
export const Upload = () => {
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
      .then((m) => { window.location.hash = `#/match/${m.id}`; })
      .catch((e: Error) => { setError(e.message); setFile(null); });
  };
  const busy = file !== null;
  const mb = (n: number) => `${(n / 1048576).toFixed(n < 104857600 ? 1 : 0)} MB`;

  return (
    <div>
      <div className="view-head">
        <div>
          <h1>Upload a match</h1>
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
              <small>MP4, MOV, MKV or WebM. The analysis starts as soon as it's uploaded. Broadcast footage is fine: camera cuts, close-ups and replays are found and left out of the map.</small>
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
    lede: "Individual profiles across matches. Today each match already shows every tracked player's distance, speed and sprints; click a player on the pitch in Match analysis.",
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
          <h1>{s.title}</h1>
          <p className="lede">{s.lede}</p>
        </div>
        {latest && <a className="btn" href={`#/match/${latest.id}`}>Open the latest match</a>}
      </div>
      <div className="card">
        <div className="card-head"><h2>Planned for this page</h2></div>
        <ul className="roadmap">{s.items.map((i) => <li key={i}>{i}</li>)}</ul>
      </div>
    </div>
  );
};
