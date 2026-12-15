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
  return (
    <div className="app">
      <header className="top">
        <h1><a href="#/">TACTIQ AI</a></h1>
        <span>football video in, tactical analysis out</span>
      </header>
      <ServerStatus />
      {calib ? <Calibrate id={Number(calib[1])} /> : match ? <MatchView id={Number(match[1])} /> : <Home />}
    </div>
  );
};

const statusText = (m: MatchRow) => {
  if (m.status === "processing") return `${m.stage ?? "working"} ${Math.round(m.progress * 100)}%`;
  if (m.status === "uploaded") return m.calibrated ? "ready to analyse" : "needs calibration";
  return m.status;
};

const Home = () => {
  const [rows, setRows] = useState<MatchRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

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
      <div className="grid2">
        <form className="card stack" onSubmit={upload}>
          <h2>Analyse a match video</h2>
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
          <p className="muted">Teams are told apart by shirt colour: the lighter kit is the first team. A wide, fixed camera works best. After the upload you click a few pitch markings so positions can be measured in metres.</p>
          <div><button className="btn primary" disabled={busy}>{busy ? "Uploading…" : "Upload"}</button></div>
        </form>
        <div className="card stack">
          <h2>No video at hand?</h2>
          <p className="muted">The demo simulates a three-minute match with known passes and shapes and runs the same analysis on it. It takes a few seconds and needs no GPU.</p>
          <div><button className="btn" onClick={demo}>Run the demo match</button></div>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="card">
        <h2>Matches</h2>
        {rows.length === 0 ? <p className="muted">Nothing here yet.</p> : (
          <table>
            <thead><tr><th>Match</th><th>Status</th><th>Headline</th><th className="num">Possession</th><th /></tr></thead>
            <tbody>
              {rows.map((m) => (
                <tr key={m.id}>
                  <td><a href={m.status === "uploaded" && !m.calibrated ? `#/match/${m.id}/calibrate` : `#/match/${m.id}`}>{m.title}</a><div className="muted">{m.teams[0]} v {m.teams[1]}</div></td>
                  <td>
                    {statusText(m)}
                    {m.status === "processing" && <div className="progress"><div style={{ width: `${m.progress * 100}%` }} /></div>}
                    {m.status === "failed" && <div className="error muted">{m.error}</div>}
                  </td>
                  <td>{m.summary?.headline ?? ""}</td>
                  <td className="num">{m.summary ? m.summary.possession.map((p) => (p == null ? "–" : `${Math.round(p)}%`)).join(" / ") : ""}</td>
                  <td className="num">
                    <button className="btn" disabled={m.status === "processing"} onClick={() => api.remove(m.id).then(() => setRows((r) => r.filter((x) => x.id !== m.id)))}>Delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
