import { useState } from "react";
import { api } from "./api";

type Shot = { url: string; counts: Record<string, number>; t: number };

export const DetectPreview = ({ id }: { id: number }) => {
  const [t, setT] = useState(0);
  const [shot, setShot] = useState<Shot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await fetch(api.detect(id, t));
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : `${r.status} ${r.statusText}`);
      }
      const counts = JSON.parse(r.headers.get("X-Detections") ?? "{}") as Record<string, number>;
      const url = URL.createObjectURL(await r.blob());
      setShot((old) => { if (old) URL.revokeObjectURL(old.url); return { url, counts, t }; });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const found = shot ? Object.entries(shot.counts) : [];
  return (
    <div className="card stack">
      <div>
        <h3 style={{ margin: 0 }}>Check what the player model sees</h3>
        <p className="muted" style={{ margin: "8px 0 0" }}>Runs your detector on one frame and draws its boxes with the class and confidence: players, goalkeepers, referees and the ball. Referees stay out of both teams; goalkeepers join the team whose goal they guard.</p>
      </div>
      <div className="row">
        <label className="field">Second of the clip<input type="number" min={0} step={0.5} value={t} onChange={(e) => setT(Number(e.target.value) || 0)} /></label>
        <button className="btn primary" onClick={run} disabled={busy}>{busy ? "Detecting…" : "Detect"}</button>
      </div>
      {error && <p className="error">{error}</p>}
      {shot && (
        <>
          <p className="muted" style={{ margin: 0 }}>
            At {shot.t} s: {found.length ? found.map(([k, n]) => `${n} ${k}`).join(", ") : "nothing found at 0.25 confidence or more"}.
          </p>
          <img src={shot.url} alt={`Detections at ${shot.t} seconds`} style={{ width: "100%", borderRadius: 6 }} />
        </>
      )}
    </div>
  );
};
