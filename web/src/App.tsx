import { useEffect, useState } from "react";
import { api } from "./api";
import { Dashboard, Matches, Roadmap, Upload } from "./Dashboard";
import { Icon } from "./Icons";
import { MatchView } from "./MatchView";
import { Playlists } from "./Clips";
import { Scouting } from "./Scouting";
import { ServerStatus } from "./ServerStatus";
import { ClubPage, CompetitionPage, GlobalSearch, TeamsHome } from "./Football";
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
  { href: "#/playlists", label: "Clips & playlists", icon: Icon.clips, on: (h: string) => h.startsWith("#/playlists") },
  { href: "#/scouting", label: "Scouting", icon: Icon.scout, on: (h: string) => h.startsWith("#/scouting") },
  { href: "#/players", label: "Players", icon: Icon.players, on: (h: string) => h.startsWith("#/players") },
  { href: "#/teams", label: "Teams", icon: Icon.teams, on: (h: string) => h.startsWith("#/teams") || h.startsWith("#/competitions") },
  { href: "#/analytics", label: "Analytics", icon: Icon.analytics, on: (h: string) => h.startsWith("#/analytics"), soon: true },
  { href: "#/projects", label: "Projects", icon: Icon.projects, on: (h: string) => h.startsWith("#/projects"), soon: true },
];

export const App = () => {
  const hash = useHash();
  const { rows, setRows, error } = useMatches();
  const calib = hash.match(/^#\/match\/(\d+)\/calibrate/);
  const match = hash.match(/^#\/match\/(\d+)/);
  const section = hash.match(/^#\/(analytics|projects)/)?.[1];
  const comp = hash.match(/^#\/competitions\/([A-Za-z0-9]+)/);
  const stat = hash.match(/^#\/(players|teams)(?:\/([^/?]+))?/);

  let page;
  if (calib) page = <MatchView id={Number(calib[1])} />; // old links to the removed pitch-marking page
  else if (match) page = <MatchView id={Number(match[1])} />;
  else if (hash.startsWith("#/upload")) page = <Upload />;
  else if (hash.startsWith("#/playlists")) page = <Playlists />;
  else if (hash.startsWith("#/scouting")) page = <Scouting />;
  else if (hash.startsWith("#/matches")) page = <Matches rows={rows} setRows={setRows} error={error} query="" />;
  else if (stat?.[1] === "players") page = stat[2] ? <PlayerPage id={decodeURIComponent(stat[2])} /> : <StatsSearch key="players" kind="players" />;
  else if (stat?.[1] === "teams") page = !stat[2] ? <TeamsHome /> : /^\d+$/.test(stat[2]) ? <ClubPage id={Number(stat[2])} /> : <TeamPage id={decodeURIComponent(stat[2])} />;
  else if (comp?.[1]) page = <CompetitionPage code={comp[1]} />;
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
          Tracking, nine match measures, clips, pressing, build-up and scouting for coaches.
        </div>
      </aside>
      <div>
        <header className="topbar">
          <GlobalSearch matches={rows} />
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
