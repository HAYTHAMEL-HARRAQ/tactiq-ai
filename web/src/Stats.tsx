import { Fragment, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Icon } from "./Icons";
import type { Credit, FootballDataStatus, Game, PlayerProfile, StatRow, StatsSources, StatSummary, TeamProfile } from "./types";

type Kind = "players" | "teams";

const fmt = (v: number | null | undefined, digits = 0) =>
  v == null || Number.isNaN(v) ? "–" : v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
const sum = (rows: StatRow[], k: string) => rows.reduce((a, r) => a + (Number(r.stats[k]) || 0), 0);
const per90 = (v: number, min: number) => (min >= 90 ? (v / min) * 90 : null);
const pct = (a: number, b: number) => (b ? (100 * a) / b : null);
const sourceName = (s: string) => (s === "fbref" ? "FBref" : s === "football-data" ? "football-data.org" : s);

const Credits = ({ credits }: { credits: Credit[] }) =>
  credits.length ? (
    <p className="muted credit">
      Data:{" "}
      {credits.map((c, i) => (
        <span key={c.source}>{i > 0 && " · "}<a href={c.url} target="_blank" rel="noreferrer">{c.name}</a></span>
      ))}
    </p>
  ) : null;

const useSources = () => {
  const [src, setSrc] = useState<StatsSources | null>(null);
  const load = () => api.statsSources().then(setSrc).catch(() => setSrc(null));
  useEffect(() => { load(); }, []);
  return { src, reload: load };
};

/** Search page for players or teams. */
export const StatsSearch = ({ kind }: { kind: Kind }) => {
  const [q, setQ] = useState(() => sessionStorage.getItem(`q-${kind}`) ?? "");
  const [rows, setRows] = useState<StatSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { src, reload } = useSources();
  const title = kind === "players" ? "Players" : "Teams";

  useEffect(() => {
    sessionStorage.setItem(`q-${kind}`, q);
    const id = window.setTimeout(() => {
      api.statsSearch(q, kind).then((r) => { setRows(r); setError(null); }).catch((e: Error) => setError(e.message));
    }, 180);
    return () => window.clearTimeout(id);
  }, [q, kind]);

  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / {title}</p>
          <h1>{title}</h1>
          <p className="lede">
            Search {kind === "players" ? "a player" : "a team"} by name: league tables, fixtures and results from football-data.org, plus FBref season stats from the leagues you import.
            {src ? ` ${fmt(kind === "players" ? src.players : src.teams)} ${kind} so far.` : ""}
          </p>
        </div>
      </div>
      <div className="card">
        <label className="search wide">
          <Icon.search />
          <input type="search" autoFocus placeholder={kind === "players" ? "Search a player, e.g. Messi or Hakimi" : "Search a team, e.g. Morocco or Arsenal"}
            value={q} onChange={(e) => setQ(e.target.value)} aria-label={`Search ${kind}`} />
        </label>
        {error && <p className="error">{error}</p>}
        {rows && rows.length === 0 && (
          <div className="empty-note">{src && src.players + src.teams === 0 ? "No data yet. football-data.org fills this once its token is on the server; FBref files can be imported below." : `No ${kind} match "${q}".`}</div>
        )}
        {rows && rows.length > 0 && (
          <div className="table-scroll"><table>
            <thead>
              {kind === "players"
                ? <tr><th>Player</th><th>Team</th><th>Seasons</th><th className="num">Matches</th><th className="num">Minutes</th><th className="num">Goals</th><th className="num">Assists</th></tr>
                : <tr><th>Team</th><th>Seasons</th><th className="num">Matches</th><th className="num">W-D-L</th><th className="num">Goals</th></tr>}
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td><a href={`#/${kind}/${r.id}`}>{r.name}</a>{kind === "players" && <div className="muted">{[r.position, r.country].filter(Boolean).join(" · ")}</div>}</td>
                  {kind === "players" && <td>{(r.teams ?? []).slice(0, 3).join(", ")}</td>}
                  <td><span className="muted">{r.competitions.slice(0, 3).join(", ")}{r.competitions.length > 3 ? ` +${r.competitions.length - 3}` : ""}</span></td>
                  <td className="num">{fmt(r.matches)}</td>
                  {kind === "players"
                    ? <><td className="num">{fmt(r.minutes)}</td><td className="num">{fmt(r.goals)}</td><td className="num">{fmt(r.assists)}</td></>
                    : <><td className="num">{r.wins}-{r.draws}-{r.losses}</td><td className="num">{r.goals_for}:{r.goals_against}</td></>}
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </div>
      {src && <Sources src={src} reload={reload} />}
    </div>
  );
};

/** Where the numbers come from, and the FBref import. */
const Sources = ({ src, reload }: { src: StatsSources; reload: () => void }) => {
  const file = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const upload = async () => {
    const files = file.current?.files;
    if (!files?.length) return;
    const form = new FormData();
    Array.from(files).forEach((f) => form.append("files", f));
    setBusy(true);
    setMsg(null);
    try {
      const r = await api.statsImport(form);
      setMsg(`${r.saved.length} table${r.saved.length === 1 ? "" : "s"} imported${r.errors.length ? `; skipped: ${r.errors.join("; ")}` : "."}`);
      reload();
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const comps = src.competitions;
  return (
    <div className="grid2">
      <div className="card">
        <div className="card-head"><h2>Competitions</h2><span>{comps.length}</span></div>
        <div className="table-scroll"><table>
          <thead><tr><th>Competition</th><th>Season</th><th>Source</th><th className="num">Players</th><th className="num">Teams</th></tr></thead>
          <tbody>
            {comps.map((c) => (
              <tr key={`${c.source}-${c.competition}-${c.season}`}>
                <td>{c.competition}</td><td>{c.season}</td><td>{sourceName(c.source)}</td><td className="num">{fmt(c.players)}</td><td className="num">{fmt(c.teams)}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        {comps.length === 0 && <div className="empty-note">Nothing here yet.</div>}
        <Credits credits={src.sources} />
      </div>
      <FootballData fd={src.football_data} />
      <div className="card">
        <div className="card-head"><h2>Add FBref data</h2><span>from your own computer</span></div>
        <p className="muted">The server never contacts FBref. In the tactiq-ai folder on your computer, collect a league, then send its files here:</p>
        <pre className="code">{`pip install -e ".[fbref]"
python -m tactiq.data_collection --league "ENG-Premier League" --season "2025-2026"
python -m tactiq.stats.upload data/fbref/processed --url ${window.location.origin}`}</pre>
        <p className="muted">Or pick the CSV files from data/fbref/processed (or a zip of that folder):</p>
        <div className="row">
          <input ref={file} type="file" multiple accept=".csv,.zip" aria-label="FBref CSV or zip files" />
          <button className="btn primary" disabled={busy} onClick={upload}>{busy ? "Importing…" : "Import"}</button>
        </div>
        {msg && <p className="muted">{msg}</p>}
        {src.imports.length > 0 && <p className="muted">{src.imports.length} FBref table{src.imports.length === 1 ? "" : "s"} imported so far.</p>}
      </div>
    </div>
  );
};

const FootballData = ({ fd }: { fd: FootballDataStatus }) => (
  <div className="card">
    <div className="card-head"><h2>football-data.org</h2><span>{fd.configured ? (fd.syncing ? "updating…" : "connected") : "waiting for the token"}</span></div>
    <p className="muted">{fd.coverage}</p>
    {!fd.configured && (
      <p className="muted">Add the repository secret <b>{fd.token_env}</b> in GitHub (Settings, Secrets and variables, Actions) and run the deploy again. The server then fetches the data on its own, about 5 minutes for all 12 competitions.</p>
    )}
    {fd.error && <p className="error">Last update failed: {fd.error}</p>}
    {fd.fetched_at && <p className="muted">Updated {new Date(fd.fetched_at).toLocaleString()} · refreshed every 12 hours, one request every 6.5 seconds to stay inside the free limit.</p>}
    {fd.configured && !fd.fetched_at && !fd.error && <p className="muted">The first update is running; the pages fill in about 5 minutes.</p>}
    {fd.competitions.length > 0 && (
      <div className="table-scroll"><table>
        <thead><tr><th>Competition</th><th>Season</th><th className="num">Teams</th><th className="num">Matches</th><th>Not in your plan</th></tr></thead>
        <tbody>
          {fd.competitions.map((c) => (
            <tr key={c.code}>
              <td>{c.name}</td><td>{c.season}</td><td className="num">{c.teams}</td><td className="num">{c.matches}</td>
              <td className="muted">{c.not_in_plan.length ? c.not_in_plan.join(", ") : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
    )}
    <Credits credits={[fd.credit]} />
  </div>
);

const useProfile = <T,>(load: () => Promise<T>, deps: unknown[]) => {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setData(null);
    load().then(setData).catch((e: Error) => setError(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return { data, error };
};

/** One player, every season we have. */
export const PlayerPage = ({ id }: { id: string }) => {
  const { data: p, error } = useProfile<PlayerProfile>(() => api.statsPlayer(id), [id]);
  const [open, setOpen] = useState<string | null>(null);
  if (error) return <p className="error">{error}</p>;
  if (!p) return <p className="muted">Loading…</p>;
  const rows = p.rows;
  const min = sum(rows, "minutes");
  const goals = sum(rows, "goals");
  const xg = sum(rows, "xg");
  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / <a href="#/players">Players</a> / {p.name}</p>
          <h1>{p.name}</h1>
          <p className="lede">{[p.position, p.country, (p.teams ?? []).join(", ")].filter(Boolean).join(" · ")}</p>
        </div>
      </div>
      <div className="tiles">
        <div className="tile"><span>Matches</span><b>{fmt(sum(rows, "matches"))}</b><small>{fmt(sum(rows, "starts"))} starts · {p.seasons} season rows</small></div>
        <div className="tile"><span>Minutes</span><b>{fmt(min)}</b><small>in these competitions</small></div>
        <div className="tile"><span>Goals and assists</span><b>{fmt(goals)} + {fmt(sum(rows, "assists"))}</b><small>{fmt(per90(goals + sum(rows, "assists"), min), 2)} per 90</small></div>
        <div className="tile"><span>Expected goals</span><b>{fmt(xg, 1)}</b><small>{fmt(per90(xg, min), 2)} per 90 · xA {fmt(sum(rows, "xa"), 1)}</small></div>
      </div>
      <div className="card">
        <div className="card-head"><h2>Season by season</h2><span>{rows.length}</span></div>
        <div className="table-scroll"><table>
          <thead><tr>
            <th>Competition</th><th>Team</th><th className="num">MP</th><th className="num">Min</th><th className="num">G</th><th className="num">A</th>
            <th className="num">xG</th><th className="num">xA</th><th className="num">Shots</th><th className="num">Pass %</th><th className="num">Key passes</th>
            <th className="num">Dribbles</th><th className="num">Tackles</th><th className="num">Int</th><th className="num">Cards</th><th>Source</th>
          </tr></thead>
          <tbody>
            {rows.map((r) => {
              const s = r.stats;
              const key = `${r.source}-${r.competition}-${r.season}-${r.team}`;
              return (
                <Fragment key={key}>
                  <tr>
                    <td>{r.competition} <span className="muted">{r.season}</span></td>
                    <td><a href={`#/teams/${slugOf(r.team)}`}>{r.team}</a><div className="muted">{r.position}</div></td>
                    <td className="num">{fmt(s.matches)}</td><td className="num">{fmt(s.minutes)}</td>
                    <td className="num">{fmt(s.goals)}</td><td className="num">{fmt(s.assists)}</td>
                    <td className="num">{fmt(s.xg, 1)}</td><td className="num">{fmt(s.xa, 1)}</td>
                    <td className="num">{fmt(s.shots)}</td>
                    <td className="num">{fmt(pct(Number(s.passes_completed), Number(s.passes)))}</td>
                    <td className="num">{fmt(s.key_passes)}</td>
                    <td className="num">{s.dribbles != null ? `${fmt(s.dribbles_completed)}/${fmt(s.dribbles)}` : "–"}</td>
                    <td className="num">{fmt(s.tackles)}</td><td className="num">{fmt(s.interceptions)}</td>
                    <td className="num">{fmt(s.yellow_cards)}{s.red_cards ? ` / ${s.red_cards}` : ""}</td>
                    <td>{sourceName(r.source)}{r.extra && <> · <button className="link" onClick={() => setOpen(open === key ? null : key)}>{open === key ? "less" : "all columns"}</button></>}</td>
                  </tr>
                  {open === key && r.extra && (
                    <tr><td colSpan={16}><Extra extra={r.extra} /></td></tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table></div>
        <Credits credits={p.credits} />
      </div>
    </div>
  );
};

const slugOf = (s: string) =>
  s.normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "unknown";

const Extra = ({ extra }: { extra: Record<string, Record<string, number>> }) => (
  <div className="extra">
    {Object.entries(extra).map(([table, cols]) => (
      <div key={table}>
        <b>{table}</b>
        <dl>{Object.entries(cols).map(([k, v]) => <div key={k}><dt>{k.replace(/_/g, " ")}</dt><dd>{fmt(v, Number.isInteger(v) ? 0 : 2)}</dd></div>)}</dl>
      </div>
    ))}
  </div>
);

/** One team, every season we have, with its squad. */
export const TeamPage = ({ id }: { id: string }) => {
  const { data: t, error } = useProfile<TeamProfile>(() => api.statsTeam(id), [id]);
  if (error) return <p className="error">{error}</p>;
  if (!t) return <p className="muted">Loading…</p>;
  const rows = t.rows;
  const mp = sum(rows, "matches");
  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / <a href="#/teams">Teams</a> / {t.name}</p>
          <h1 className="with-crest">{t.info.crest && <img src={String(t.info.crest)} alt="" />}{t.name}</h1>
          <p className="lede">{t.competitions.join(" · ")}</p>
          <p className="muted">{[t.info.country, t.info.venue, t.info.founded && `founded ${t.info.founded}`, t.info.coach && `coach ${t.info.coach}`, t.info.form && `form ${t.info.form}`].filter(Boolean).join(" · ")}</p>
        </div>
      </div>
      <div className="tiles">
        <div className="tile"><span>Record</span><b>{t.wins}-{t.draws}-{t.losses}</b><small>{fmt(mp)} matches · wins, draws, losses</small></div>
        <div className="tile"><span>Goals</span><b>{fmt(t.goals_for)} : {fmt(t.goals_against)}</b><small>{fmt(mp ? (t.goals_for ?? 0) / mp : null, 2)} scored per match</small></div>
        <div className="tile"><span>Expected goals</span><b>{fmt(sum(rows, "xg_for"), 1)} : {fmt(sum(rows, "xg_against"), 1)}</b><small>for and against</small></div>
        <div className="tile"><span>Possession</span><b>{fmt(avg(rows, "possession"), 1)}%</b><small>average across seasons</small></div>
      </div>
      <div className="card">
        <div className="card-head"><h2>Season by season</h2><span>{rows.length}</span></div>
        <div className="table-scroll"><table>
          <thead><tr><th>Competition</th><th className="num">Pos</th><th className="num">Pts</th><th className="num">MP</th><th className="num">W-D-L</th><th className="num">Goals</th><th className="num">xG</th><th className="num">Shots</th><th className="num">Pass %</th><th className="num">Poss %</th><th>Source</th></tr></thead>
          <tbody>
            {rows.map((r) => {
              const s = r.stats;
              return (
                <tr key={`${r.source}-${r.competition}-${r.season}`}>
                  <td>{r.competition} <span className="muted">{r.season}</span></td>
                  <td className="num">{fmt(s.position)}</td><td className="num">{fmt(s.points)}</td>
                  <td className="num">{fmt(s.matches)}</td>
                  <td className="num">{s.wins != null ? `${s.wins}-${s.draws}-${s.losses}` : "–"}</td>
                  <td className="num">{fmt(s.goals_for)}:{fmt(s.goals_against)}</td>
                  <td className="num">{fmt(s.xg_for, 1)}{s.xg_against != null ? `:${fmt(s.xg_against, 1)}` : ""}</td>
                  <td className="num">{fmt(s.shots)}</td>
                  <td className="num">{fmt(pct(Number(s.passes_completed), Number(s.passes)))}</td>
                  <td className="num">{fmt(s.possession, 1)}</td>
                  <td>{sourceName(r.source)}</td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      </div>
      <Fixtures rows={rows} team={t.name} />
      {t.squad.length > 0 && <div className="card">
        <div className="card-head"><h2>Squad</h2><span>{t.squad.length}</span></div>
        <div className="table-scroll"><table>
          <thead><tr><th>Player</th><th>Competition</th><th className="num">MP</th><th className="num">Min</th><th className="num">G</th><th className="num">A</th><th className="num">xG</th></tr></thead>
          <tbody>
            {t.squad.map((p) => (
              <tr key={`${p.id}-${p.source}-${p.competition}-${p.season}`}>
                <td><a href={`#/players/${p.id}`}>{p.name}</a><div className="muted">{p.position}</div></td>
                <td className="muted">{p.competition} {p.season}</td>
                <td className="num">{fmt(p.matches)}</td><td className="num">{fmt(p.minutes)}</td>
                <td className="num">{fmt(p.goals)}</td><td className="num">{fmt(p.assists)}</td><td className="num">{fmt(p.xg, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
      </div>}
      <Credits credits={t.credits} />
    </div>
  );
};

const DONE = new Set(["FINISHED", "AWARDED"]);

/** Latest results and next fixtures, from football-data.org. */
const Fixtures = ({ rows, team }: { rows: StatRow[]; team: string }) => {
  const games = rows.flatMap((r) => (r.matches ?? []).map((g) => ({ ...g, competition: r.competition })));
  if (!games.length) return null;
  const played = games.filter((g) => DONE.has(g.status)).sort((a, b) => (b.date ?? "").localeCompare(a.date ?? "")).slice(0, 8);
  const next = games.filter((g) => !DONE.has(g.status) && g.status !== "CANCELLED").sort((a, b) => (a.date ?? "").localeCompare(b.date ?? "")).slice(0, 5);
  const result = (g: Game) => {
    if (g.home_goals == null || g.away_goals == null) return "";
    const us = g.home === team ? g.home_goals : g.away_goals;
    const them = g.home === team ? g.away_goals : g.home_goals;
    return us > them ? "W" : us < them ? "L" : "D";
  };
  const day = (d: string | null) => (d ? new Date(d).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "");
  return (
    <div className="grid2">
      <div className="card">
        <div className="card-head"><h2>Latest results</h2><span>scores are delayed on the free plan</span></div>
        {played.length === 0 ? <div className="empty-note">No results yet.</div> : (
          <div className="table-scroll"><table><tbody>
            {played.map((g, i) => (
              <tr key={i}><td className="muted">{day(g.date)}</td><td>{g.home} <b>{g.home_goals}-{g.away_goals}</b> {g.away}</td><td className="num"><b>{result(g)}</b></td></tr>
            ))}
          </tbody></table></div>
        )}
      </div>
      <div className="card">
        <div className="card-head"><h2>Next fixtures</h2><span>{next.length}</span></div>
        {next.length === 0 ? <div className="empty-note">No fixtures scheduled.</div> : (
          <div className="table-scroll"><table><tbody>
            {next.map((g, i) => (
              <tr key={i}><td className="muted">{day(g.date)}</td><td>{g.home} v {g.away}</td><td className="muted">{g.competition}</td></tr>
            ))}
          </tbody></table></div>
        )}
      </div>
    </div>
  );
};

const avg = (rows: StatRow[], k: string) => {
  const v = rows.map((r) => Number(r.stats[k])).filter((x) => !Number.isNaN(x) && r0(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
};
const r0 = (x: number) => x > 0;
