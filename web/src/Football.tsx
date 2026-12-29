import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { Icon } from "./Icons";
import type { Competition, CompetitionDetail, FbMatch, FbTeam, FootballDataStatus, MatchRow, StatSummary, TeamDetail } from "./types";

// ------------------------------------------------------------------ small pieces

const Crest = ({ src, size = 20, alt = "" }: { src?: string; size?: number; alt?: string }) =>
  src ? <img className="crest" src={src} width={size} height={size} alt={alt} loading="lazy" /> : <span className="crest blank" style={{ width: size, height: size }} />;

const DONE = new Set(["FINISHED", "AWARDED"]);
const LIVE = new Set(["IN_PLAY", "PAUSED"]);

const dayKey = (d: string | null) => (d ? new Date(d).toDateString() : "Date to be confirmed");
const dayLabel = (d: string | null) => {
  if (!d) return "Date to be confirmed";
  const date = new Date(d);
  const today = new Date();
  const diff = Math.round((new Date(date.toDateString()).getTime() - new Date(today.toDateString()).getTime()) / 86400000);
  if (diff === 0) return "Today";
  if (diff === 1) return "Tomorrow";
  if (diff === -1) return "Yesterday";
  return date.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: date.getFullYear() === today.getFullYear() ? undefined : "numeric" });
};
const clock = (d: string | null) => (d ? new Date(d).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" }) : "");

const groupByDay = (ms: FbMatch[]) => {
  const out: { key: string; label: string; matches: FbMatch[] }[] = [];
  for (const m of ms) {
    const key = dayKey(m.date);
    const last = out[out.length - 1];
    if (last && last.key === key) last.matches.push(m);
    else out.push({ key, label: dayLabel(m.date), matches: [m] });
  }
  return out;
};

const Form = ({ form }: { form: string[] }) => (
  <span className="form">{form.map((f, i) => <span key={i} className={`f-${f}`}>{f}</span>)}</span>
);

const statusText = (m: FbMatch) =>
  LIVE.has(m.status) ? (m.status === "PAUSED" ? "HT" : "Live") : m.status === "POSTPONED" ? "Postponed" : m.status === "CANCELLED" ? "Cancelled" : m.status === "SUSPENDED" ? "Suspended" : DONE.has(m.status) ? "FT" : clock(m.date);

const TeamName = ({ t, align }: { t: FbTeam; align: "left" | "right" }) => (
  <a className={`mt ${align}`} href={t.id ? `#/teams/${t.id}` : undefined}>
    {align === "right" && <span>{t.short || t.name}</span>}
    <Crest src={t.crest} />
    {align === "left" && <span>{t.short || t.name}</span>}
  </a>
);

/** One match on one line: home, score or kick-off time, away. */
const MatchLine = ({ m, highlight, showComp }: { m: FbMatch; highlight?: number; showComp?: boolean }) => {
  const played = DONE.has(m.status) || LIVE.has(m.status);
  const win = (id: number | null) => highlight != null && id === highlight;
  return (
    <div className={`mline${LIVE.has(m.status) ? " live" : ""}`}>
      {showComp && m.competition && <a className="mcomp" href={`#/competitions/${m.competition.code}`} title={m.competition.name}><Crest src={m.competition.emblem} size={16} /></a>}
      <span className={win(m.home.id) ? "me" : ""}><TeamName t={m.home} align="right" /></span>
      <span className={`mscore${played ? "" : " upcoming"}`}>
        {played && m.score[0] != null ? `${m.score[0]} - ${m.score[1]}` : clock(m.date) || "TBC"}
        <small>{played ? statusText(m) : m.status === "POSTPONED" ? "Postponed" : ""}</small>
      </span>
      <span className={win(m.away.id) ? "me" : ""}><TeamName t={m.away} align="left" /></span>
      {m.result && <span className={`res f-${m.result}`}>{m.result}</span>}
    </div>
  );
};

const MatchList = ({ matches, highlight, showComp, empty }: { matches: FbMatch[]; highlight?: number; showComp?: boolean; empty: string }) =>
  matches.length === 0 ? <div className="empty-note">{empty}</div> : (
    <div className="mlist">
      {groupByDay(matches).map((g) => (
        <div key={g.key} className="mday">
          <div className="mday-head">{g.label}</div>
          {g.matches.map((m) => <MatchLine key={m.id ?? `${m.date}-${m.home.id}`} m={m} highlight={highlight} showComp={showComp} />)}
        </div>
      ))}
    </div>
  );

const Tabs = <T extends string>({ tabs, value, onChange }: { tabs: [T, string][]; value: T; onChange: (t: T) => void }) => (
  <div className="seg" role="tablist">
    {tabs.map(([k, label]) => <button key={k} role="tab" aria-selected={value === k} className={value === k ? "on" : ""} onClick={() => onChange(k)}>{label}</button>)}
  </div>
);

// ------------------------------------------------------------------ search

type SearchHits = { teams: (FbTeam & { competition: { code: string; name: string; emblem: string } })[]; competitions: Competition[] };

/** The search in the top bar: clubs, competitions and your analysed matches as you type. */
export const GlobalSearch = ({ matches }: { matches: MatchRow[] }) => {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<SearchHits | null>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!q.trim()) { setHits(null); return; }
    const id = window.setTimeout(() => api.footballSearch(q).then(setHits).catch(() => setHits(null)), 120);
    return () => window.clearTimeout(id);
  }, [q]);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const mine = q.trim() ? matches.filter((m) => `${m.title} ${m.teams.join(" ")}`.toLowerCase().includes(q.trim().toLowerCase())).slice(0, 4) : [];
  const items = useMemo(() => [
    ...(hits?.teams ?? []).map((t) => ({ href: `#/teams/${t.id}`, icon: t.crest, title: t.name, sub: t.competition?.name ?? "" })),
    ...(hits?.competitions ?? []).map((c) => ({ href: `#/competitions/${c.code}`, icon: c.emblem, title: c.name, sub: `Competition · ${c.season}` })),
    ...mine.map((m) => ({ href: `#/match/${m.id}`, icon: "", title: m.title, sub: "Your analysed match" })),
  ], [hits, mine]);

  const go = (href: string) => { window.location.hash = href; setOpen(false); setQ(""); };
  return (
    <div className="gsearch" ref={box}>
      <label className="search">
        <Icon.search />
        <input type="search" placeholder="Search teams, competitions and matches" value={q}
          onChange={(e) => { setQ(e.target.value); setOpen(true); setActive(0); }}
          onFocus={() => setOpen(true)}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(a + 1, items.length - 1)); }
            else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(a - 1, 0)); }
            else if (e.key === "Enter" && items[active]) go(items[active].href);
            else if (e.key === "Escape") setOpen(false);
          }}
          aria-label="Search teams, competitions and matches" />
      </label>
      {open && q.trim() && (
        <div className="gsearch-pop" role="listbox">
          {items.length === 0 ? <div className="empty-note">Nothing found for "{q}".</div> : items.map((it, i) => (
            <a key={it.href} href={it.href} role="option" aria-selected={i === active} className={i === active ? "on" : ""}
              onMouseEnter={() => setActive(i)} onClick={(e) => { e.preventDefault(); go(it.href); }}>
              {it.icon ? <Crest src={it.icon} size={24} /> : <span className="crest blank" style={{ width: 24, height: 24 }}><Icon.match /></span>}
              <span><b>{it.title}</b><small>{it.sub}</small></span>
            </a>
          ))}
        </div>
      )}
    </div>
  );
};

// ------------------------------------------------------------------ teams home

const useCompetitions = () => {
  const [data, setData] = useState<{ competitions: Competition[]; status: FootballDataStatus } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.footballCompetitions().then(setData).catch((e: Error) => setError(e.message)); }, []);
  return { data, error };
};

const Status = ({ st }: { st: FootballDataStatus }) => (
  <div className="card">
    <div className="card-head"><h2>football-data.org</h2><span>{st.configured ? (st.syncing ? "updating…" : "connected") : "waiting for the token"}</span></div>
    {!st.configured && <p className="muted">Add the repository secret <b>{st.token_env}</b> in GitHub (Settings, Secrets and variables, Actions) and run the deploy again.</p>}
    {st.error && <p className="error">Last update failed: {st.error}</p>}
    {st.configured && !st.fetched_at && !st.error && <p className="muted">The first update is running; this page fills in about 5 minutes.</p>}
    <p className="muted">{st.coverage}</p>
    {st.fetched_at && <p className="muted">Updated {new Date(st.fetched_at).toLocaleString()}, refreshed every 12 hours.</p>}
    <p className="muted credit">Data: <a href={st.credit.url} target="_blank" rel="noreferrer">{st.credit.name}</a></p>
  </div>
);

/** Teams: competitions to browse, plus FBref teams you imported. */
export const TeamsHome = () => {
  const { data, error } = useCompetitions();
  const [fb, setFb] = useState<StatSummary[]>([]);
  useEffect(() => { api.statsSearch("", "teams").then((r) => setFb(r.filter((t) => t.sources.includes("fbref")))).catch(() => setFb([])); }, []);
  const comps = data?.competitions ?? [];
  const leagues = comps.filter((c) => c.type !== "CUP");
  const cups = comps.filter((c) => c.type === "CUP");
  const grid = (list: Competition[]) => (
    <div className="comp-grid">
      {list.map((c) => (
        <a key={c.code} className="comp-card" href={`#/competitions/${c.code}`}>
          <Crest src={c.emblem} size={40} />
          <span><b>{c.name}</b><small>{[c.area, c.season, c.matchday ? `matchday ${c.matchday}` : ""].filter(Boolean).join(" · ")}</small></span>
          {c.live > 0 && <span className="live-dot">{c.live} live</span>}
        </a>
      ))}
    </div>
  );
  return (
    <div>
      <div className="view-head">
        <div>
          <p className="crumbs"><a href="#/">Overview</a> / Teams</p>
          <h1>Teams and fixtures</h1>
          <p className="lede">Pick a competition for its table and fixtures, or search any club in the bar at the top.</p>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      {leagues.length > 0 && <div className="card"><div className="card-head"><h2>Leagues</h2><span>{leagues.length}</span></div>{grid(leagues)}</div>}
      {cups.length > 0 && <div className="card"><div className="card-head"><h2>Cups and tournaments</h2><span>{cups.length}</span></div>{grid(cups)}</div>}
      {fb.length > 0 && (
        <div className="card">
          <div className="card-head"><h2>From your FBref files</h2><span>{fb.length}</span></div>
          <div className="chips">{fb.map((t) => <a key={t.id} className="chip" href={`#/teams/${t.id}`}>{t.name}</a>)}</div>
        </div>
      )}
      {data && <Status st={data.status} />}
    </div>
  );
};

// ------------------------------------------------------------------ competition

const Table = ({ rows, highlight }: { rows: CompetitionDetail["tables"][number]["rows"]; highlight?: number }) => (
  <div className="table-scroll"><table className="league">
    <thead><tr><th className="num">#</th><th>Team</th><th className="num">P</th><th className="num">W</th><th className="num">D</th><th className="num">L</th><th className="num">+/-</th><th className="num">GD</th><th className="num">Pts</th><th className="hide-sm">Form</th></tr></thead>
    <tbody>
      {rows.map((r) => (
        <tr key={r.team.id ?? r.position} className={r.team.id === highlight ? "me" : ""}>
          <td className="num">{r.position}</td>
          <td><a className="tt" href={`#/teams/${r.team.id}`}><Crest src={r.team.crest} />{r.team.short || r.team.name}</a></td>
          <td className="num">{r.played}</td><td className="num">{r.won}</td><td className="num">{r.draw}</td><td className="num">{r.lost}</td>
          <td className="num">{r.goals_for}-{r.goals_against}</td><td className="num">{r.goal_difference != null && r.goal_difference > 0 ? `+${r.goal_difference}` : r.goal_difference}</td>
          <td className="num"><b>{r.points}</b></td>
          <td className="hide-sm"><Form form={r.form} /></td>
        </tr>
      ))}
    </tbody>
  </table></div>
);

export const CompetitionPage = ({ code }: { code: string }) => {
  const [c, setC] = useState<CompetitionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"table" | "fixtures">("table");
  const [round, setRound] = useState<number>(-1);
  useEffect(() => {
    setC(null);
    api.footballCompetition(code).then((d) => {
      setC(d);
      setTab(d.tables.some((t) => t.rows.length) ? "table" : "fixtures");
      setRound(Math.max(0, d.rounds.findIndex((r) => r.name === d.current_round)));
    }).catch((e: Error) => setError(e.message));
  }, [code]);
  if (error) return <p className="error">{error}</p>;
  if (!c) return <p className="muted">Loading…</p>;
  const r = c.rounds[round];
  return (
    <div>
      <div className="club-head">
        <Crest src={c.emblem} size={64} />
        <div>
          <p className="crumbs"><a href="#/teams">Teams</a> / {c.name}</p>
          <h1>{c.name}</h1>
          <p className="muted">{[c.area, c.season, c.matchday ? `matchday ${c.matchday}` : ""].filter(Boolean).join(" · ")}</p>
        </div>
      </div>
      <Tabs tabs={[["table", "Table"], ["fixtures", "Fixtures and results"]]} value={tab} onChange={setTab} />
      {tab === "table" && (
        c.tables.every((t) => !t.rows.length) ? <div className="card"><div className="empty-note">No table for this competition yet.</div></div> :
          c.tables.filter((t) => t.rows.length).map((t, i) => (
            <div className="card" key={i}>
              {t.group && <div className="card-head"><h2>{t.group}</h2></div>}
              <Table rows={t.rows} />
            </div>
          ))
      )}
      {tab === "fixtures" && (
        <div className="card">
          {c.rounds.length === 0 ? <div className="empty-note">No fixtures yet.</div> : (
            <>
              <div className="round-nav">
                <button className="btn small" disabled={round <= 0} onClick={() => setRound(round - 1)} aria-label="Previous round">‹</button>
                <select value={round} onChange={(e) => setRound(Number(e.target.value))} aria-label="Round">
                  {c.rounds.map((x, i) => <option key={x.name} value={i}>{x.name}</option>)}
                </select>
                <button className="btn small" disabled={round >= c.rounds.length - 1} onClick={() => setRound(round + 1)} aria-label="Next round">›</button>
              </div>
              {r && <MatchList matches={r.matches} empty="No matches in this round." />}
            </>
          )}
        </div>
      )}
      <p className="muted credit">Data: <a href="https://www.football-data.org" target="_blank" rel="noreferrer">football-data.org</a> · scores are delayed on the free plan</p>
    </div>
  );
};

// ------------------------------------------------------------------ club

const ordinal = (n: number) => `${n}${["th", "st", "nd", "rd"][(n % 100 > 10 && n % 100 < 14) || n % 10 > 3 ? 0 : n % 10]}`;

export const ClubPage = ({ id }: { id: number }) => {
  const [t, setT] = useState<TeamDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"overview" | "fixtures" | "results" | "table" | "squad">("overview");
  useEffect(() => { setT(null); setTab("overview"); api.footballTeam(id).then(setT).catch((e: Error) => setError(e.message)); }, [id]);
  if (error) return <p className="error">{error}</p>;
  if (!t) return <p className="muted">Loading…</p>;
  const lg = t.league;
  const n = t.next;
  const tabs: [typeof tab, string][] = [["overview", "Overview"], ["fixtures", "Fixtures"], ["results", "Results"], ["table", "Table"]];
  if (t.squad.length) tabs.push(["squad", "Squad"]);
  return (
    <div>
      <div className="club-head">
        <Crest src={t.crest} size={72} alt={t.name} />
        <div>
          <p className="crumbs"><a href="#/teams">Teams</a>{lg && <> / <a href={`#/competitions/${lg.competition.code}`}>{lg.competition.name}</a></>} / {t.short}</p>
          <h1>{t.name}</h1>
          <p className="club-meta">
            {lg && <a href={`#/competitions/${lg.competition.code}`}><Crest src={lg.competition.emblem} size={16} />{ordinal(lg.row.position)} in {lg.competition.name}{lg.group ? ` · ${lg.group}` : ""} · {lg.row.points} pts</a>}
            {t.form.length > 0 && <Form form={t.form} />}
          </p>
          <p className="muted">{[t.info.country, t.info.venue, t.info.founded && `founded ${t.info.founded}`, t.info.coach && `coach ${t.info.coach}`].filter(Boolean).join(" · ")}</p>
        </div>
      </div>
      <Tabs tabs={tabs} value={tab} onChange={setTab} />

      {tab === "overview" && (
        <div className="grid2">
          <div className="stack">
            {t.live.length > 0 && <div className="card"><div className="card-head"><h2>Live now</h2></div><MatchList matches={t.live} highlight={t.id ?? undefined} showComp empty="" /></div>}
            <div className="card next-match">
              <div className="card-head"><h2>Next match</h2>{n?.competition && <span>{n.competition.name}</span>}</div>
              {n ? (
                <div className="nm">
                  <a href={`#/teams/${n.home.id}`}><Crest src={n.home.crest} size={48} /><b>{n.home.short}</b></a>
                  <div><b>{clock(n.date) || "TBC"}</b><small>{dayLabel(n.date)}</small>{n.matchday && <small>Matchday {n.matchday}</small>}</div>
                  <a href={`#/teams/${n.away.id}`}><Crest src={n.away.crest} size={48} /><b>{n.away.short}</b></a>
                </div>
              ) : <div className="empty-note">No match scheduled.</div>}
            </div>
            <div className="card">
              <div className="card-head"><h2>Latest results</h2><button className="link" onClick={() => setTab("results")}>All results</button></div>
              <MatchList matches={t.results.slice(0, 5)} highlight={t.id ?? undefined} showComp empty="No results yet." />
            </div>
          </div>
          <div className="stack">
            {lg && (
              <div className="card">
                <div className="card-head"><h2>{lg.competition.name}</h2><a className="link" href={`#/competitions/${lg.competition.code}`}>Full table</a></div>
                <Table rows={lg.nearby} highlight={t.id ?? undefined} />
              </div>
            )}
            <div className="card">
              <div className="card-head"><h2>Coming up</h2><button className="link" onClick={() => setTab("fixtures")}>All fixtures</button></div>
              <MatchList matches={t.fixtures.slice(1, 6)} showComp empty="Nothing else scheduled." />
            </div>
          </div>
        </div>
      )}
      {tab === "fixtures" && <div className="card"><MatchList matches={t.fixtures} showComp empty="No fixtures scheduled." /></div>}
      {tab === "results" && <div className="card"><MatchList matches={t.results} highlight={t.id ?? undefined} showComp empty="No results yet." /></div>}
      {tab === "table" && (t.standings.length === 0 ? <div className="card"><div className="empty-note">No table.</div></div> :
        t.standings.map((s, i) => (
          <div className="card" key={i}>
            <div className="card-head"><h2>{s.competition.name}{s.group ? ` · ${s.group}` : ""}</h2><a className="link" href={`#/competitions/${s.competition.code}`}>Full table</a></div>
            <Table rows={s.nearby} highlight={t.id ?? undefined} />
          </div>
        )))}
      {tab === "squad" && (
        <div className="card"><div className="table-scroll"><table>
          <thead><tr><th>Player</th><th>Position</th><th>Nationality</th><th>Born</th></tr></thead>
          <tbody>{t.squad.map((p) => <tr key={p.name}><td><a href={`#/players/${slug(p.name)}`}>{p.name}</a></td><td>{p.position}</td><td>{p.nationality}</td><td className="muted">{p.date_of_birth}</td></tr>)}</tbody>
        </table></div></div>
      )}
      <p className="muted credit">Data: <a href="https://www.football-data.org" target="_blank" rel="noreferrer">football-data.org</a> · scores are delayed on the free plan</p>
    </div>
  );
};

const slug = (s: string) =>
  s.normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "unknown";
