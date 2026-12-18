import { useEffect, useState } from "react";
import { api } from "./api";
import { Calibrate } from "./Calibrate";
import { MatchView } from "./MatchView";
import { ServerStatus } from "./ServerStatus";
import type { MatchRow } from "./types";

const useHash = () => {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash;
};

export const App = () => {
  const hash = useHash();
  const calib = hash.match(/^#\/match\/(\d+)\/calibrate/);
  const match = hash.match(/^#\/match\/(\d+)/);
  const onMatches = !calib && !match;
  return (
    <>
      <header className="masthead">
        <div className="masthead-inner">
          <a className="brand" href="#/" aria-label="TACTIQ AI home">
            <span className="brand-mark" aria-hidden />
            <span className="brand-word">TACTIQ</span>
            <span className="brand-tag">AI</span>
          </a>
          <nav aria-label="Main">
            <a href="#/" className={onMatches ? "active" : ""}>Matches</a>
            {match && <a href={`#/match/${match[1]}`} className={!calib ? "active" : ""}>Analysis</a>}
            {match && <a href={`#/match/${match[1]}/calibrate`} className={calib ? "active" : ""}>Calibration</a>}
          </nav>
        </div>
      </header>
      <main className="app">
        <ServerStatus />
        {calib ? <Calibrate id={Number(calib[1])} /> : match ? <MatchView id={Number(match[1])} /> : <Home />}
      </main>
      <footer className="foot">
        <div className="foot-inner">
          <span><strong>TACTIQ AI</strong> &nbsp;Football video in, tactical analysis out.</span>
          <span>Positions in metres from your own pitch markings.</span>
        </div>
      </footer>
    </>
  );
};

const statusText = (m: MatchRow, auto: boolean) => {
  if (m.status === "processing") return `${m.stage ?? "working"} ${Math.round(m.progress * 100)}%`;
  if (m.status === "uploaded") return m.calibrated || auto ? "ready to analyse" : "needs calibration";
  return m.status;
};

const statusClass = (m: MatchRow) => `status ${m.status === "done" ? "done" : m.status === "processing" ? "processing" : m.status === "failed" ? "failed" : ""}`;

const Home = () => {
  const [rows, setRows] = useState<MatchRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [auto, setAuto] = useState(false);

  useEffect(() => {
    api.health().then((h) => setAuto(Boolean(h.auto_pitch))).catch(() => undefined);
  }, []);

  useEffect(() => {
    let alive = true;
    const load = () => api.list().then((r) => alive && setRows(r)).catch((e: Error) => alive && setError(e.message));
    load();
    const id = window.setInterval(load, 2000);
    return () => { alive = false; window.clearInterval(id); };
  }, []);

  const upload = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const m = await api.upload(new FormData(e.currentTarget));
      window.location.hash = `#/match/${m.id}/calibrate`;
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const demo = async () => {
    const m = await api.demo().catch((e: Error) => { setError(e.message); return null; });
    if (m) window.location.hash = `#/match/${m.id}`;
  };

  return (
    <div className="stack">
      <div className="view-head">
        <div>
          <p className="eyebrow">Match video analysis</p>
          <h1>Football video in, tactical analysis out.</h1>
          <p className="lede">Upload a match, mark a few pitch lines, and get possession, passing, shape, key events and a PDF report for both teams.</p>
        </div>
      </div>
      <div className="grid2">
        <form className="card stack" onSubmit={upload}>
          <div className="card-head"><h2>Analyse a match video</h2><span>Upload</span></div>
          <input type="file" name="video" accept="video/*" required />
          <div className="row">
            <label className="field">Title<input type="text" name="title" placeholder="e.g. U19 vs Raja" /></label>
          </div>
          <div className="row">
            <label className="field">Light shirts<input type="text" name="team0" defaultValue="Light shirts" /></label>
            <label className="field">Dark shirts<input type="text" name="team1" defaultValue="Dark shirts" /></label>
          </div>
          <div className="row">
            <label className="field">Second half starts at (s)<input type="number" name="half_time_s" min={0} step="any" placeholder="middle of clip" /></label>
            <label className="field">Only the first N frames<input type="number" name="max_frames" min={1} placeholder="all" /></label>
          </div>
          <p className="muted">Teams are told apart by shirt colour: the lighter kit is the first team. A wide, fixed camera works best. After the upload the pitch markings are found for you (or you click a few), so positions are measured in metres.</p>
          <div><button className="btn primary" disabled={busy}>{busy ? "Uploading…" : "Upload"}</button></div>
        </form>
        <div className="card accent stack">
          <div className="card-head"><h2>No video at hand?</h2><span>Demo</span></div>
          <p className="muted">The demo simulates a three-minute match with known passes and shapes and runs the same analysis on it. It takes a few seconds and needs no GPU.</p>
          <div><button className="btn" onClick={demo}>Run the demo match</button></div>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="card">
        <div className="card-head" style={{ marginBottom: 4 }}><h2>Matches</h2><span>{rows.length} {rows.length === 1 ? "match" : "matches"}</span></div>
        {rows.length === 0 ? <p className="muted" style={{ marginTop: 12 }}>Nothing here yet.</p> : (
          <div className="table-scroll"><table>
            <thead><tr><th>Match</th><th>Status</th><th>Headline</th><th className="num">Possession</th><th /></tr></thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.id}>
                  <td><a href={m.status === "uploaded" && !m.calibrated ? `#/match/${m.id}/calibrate` : `#/match/${m.id}`}>{m.title}</a><div className="muted">{m.teams[0]} v {m.teams[1]}</div></td>
                  <td>
                    <span className={statusClass(m)}>{statusText(m, auto)}</span>
                    {m.status === "processing" && <div className="progress"><div style={{ width: `${m.progress * 100}%` }} /></div>}
                    {m.status === "failed" && <div className="error muted">{m.error}</div>}
                  </td>
                  <td>{m.summary?.headline ?? ""}</td>
                  <td className="num">{m.summary ? m.summary.possession.map((p) => (p == null ? "–" : `${Math.round(p)}%`)).join(" / ") : ""}</td>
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
