import { useEffect, useState } from "react";
import { api } from "./api";
import { Calibrate } from "./Calibrate";
import { Dashboard, Matches, Roadmap, Upload } from "./Dashboard";
import { Icon } from "./Icons";
import { MatchView } from "./MatchView";
import { ServerStatus } from "./ServerStatus";
import { PlayerPage, StatsSearch, TeamPage } from "./Stats";
import type { MatchRow } from "./types";

const useHash = () => {
  const [hash, setHash] = useState(window.location.hash || "#/");
  useEffect(() => {
    const on = () => setHash(window.location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash;
};

/** All matches, refreshed every 2 seconds so processing progress moves on its own. */
const useMatches = () => {
  const [rows, setRows] = useState<MatchRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () =>
      api.list()
        .then((r) => { if (alive) { setRows(r); setError(null); } })
        .catch((e: Error) => { if (alive) setError(e.message); });
    load();
    const id = window.setInterval(load, 2000);
    return () => { alive = false; window.clearInterval(id); };
  }, []);
  return { rows, setRows, error };
};

const NAV = [
  { href: "#/", label: "Overview", icon: Icon.overview, on: (h: string) => h === "#/" || h === "#" },
  { href: "#/matches", label: "Match Analysis", icon: Icon.match, on: (h: string) => /^#\/(matches|match\/|upload)/.test(h) },
  { href: "#/players", label: "Players", icon: Icon.players, on: (h: string) => h.startsWith("#/players") },
  { href: "#/teams", label: "Teams", icon: Icon.teams, on: (h: string) => h.startsWith("#/teams") },
  { href: "#/analytics", label: "Analytics", icon: Icon.analytics, on: (h: string) => h.startsWith("#/analytics"), soon: true },
  { href: "#/projects", label: "Projects", icon: Icon.projects, on: (h: string) => h.startsWith("#/projects"), soon: true },
];

export const App = () => {
  const hash = useHash();
  const [query, setQuery] = useState("");
  const { rows, setRows, error } = useMatches();
  const calib = hash.match(/^#\/match\/(\d+)\/calibrate/);
  const match = hash.match(/^#\/match\/(\d+)/);
  const section = hash.match(/^#\/(analytics|projects)/)?.[1];
  const stat = hash.match(/^#\/(players|teams)(?:\/([^/?]+))?/);

  const search = (q: string) => {
    setQuery(q);
    if (q && !hash.startsWith("#/matches")) window.location.hash = "#/matches";
  };

  let page;
  if (calib) page = <Calibrate id={Number(calib[1])} />;
  else if (match) page = <MatchView id={Number(match[1])} />;
  else if (hash.startsWith("#/upload")) page = <Upload />;
  else if (hash.startsWith("#/matches")) page = <Matches rows={rows} setRows={setRows} error={error} query={query} />;
  else if (stat?.[1] === "players") page = stat[2] ? <PlayerPage id={decodeURIComponent(stat[2])} /> : <StatsSearch key="players" kind="players" />;
  else if (stat?.[1] === "teams") page = stat[2] ? <TeamPage id={decodeURIComponent(stat[2])} /> : <StatsSearch key="teams" kind="teams" />;
  else if (section) page = <Roadmap section={section} rows={rows} />;
  else page = <Dashboard rows={rows} error={error} />;

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="#/" aria-label="TACTIQ AI home">
          <span className="brand-mark">TQ</span>
          <span className="brand-word">TACTIQ <b>AI</b></span>
        </a>
        <nav className="nav" aria-label="Main">
          <span className="nav-label">Workspace</span>
          {NAV.map((n) => (
            <a key={n.href} href={n.href} className={n.on(hash) ? "active" : ""}>
              <n.icon />
              {n.label}
              {n.soon && <span className="soon">next</span>}
            </a>
          ))}
        </nav>
        <div className="side-foot">
          <b>Football video in, tactical analysis out.</b>
          Detection, tracking, pitch mapping and nine match measures.
        </div>
      </aside>
      <div>
        <header className="topbar">
          <label className="search">
            <Icon.search />
            <input type="search" placeholder="Search matches and teams" value={query} onChange={(e) => search(e.target.value)} aria-label="Search matches and teams" />
          </label>
          <a className="btn primary" href="#/upload"><Icon.plus />Analyze new match</a>
        </header>
        <main className="app">
          <ServerStatus />
          {page}
        </main>
      </div>
    </div>
  );
};
