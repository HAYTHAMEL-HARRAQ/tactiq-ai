import { useState } from "react";
import { api } from "./api";

type Shot = { url: string; keypoints: number; error?: number; t: number };

/** Runs the pitch keypoint model on one frame and shows the pitch it fits, drawn back on. */
export const PitchPreview = ({ id }: { id: number }) => {
  const [t, setT] = useState(0);
  const [shot, setShot] = useState<Shot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await fetch(api.pitch(id, t));
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        throw new Error(typeof body.detail === "string" ? body.detail : `${r.status} ${r.statusText}`);
      }
      const info = JSON.parse(r.headers.get("X-Pitch") ?? "{}") as { keypoints?: number; mean_error_m?: number };
      const url = URL.createObjectURL(await r.blob());
      setShot((old) => {
        if (old) URL.revokeObjectURL(old.url);
        return { url, keypoints: info.keypoints ?? 0, error: info.mean_error_m, t };
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const verdict = (s: Shot) => {
    if (s.keypoints < 4) return `only ${s.keypoints} pitch point${s.keypoints === 1 ? "" : "s"} found, too few to place players. Try another second, or click the markings below.`;
    const fit = s.error == null ? "" : `, fitting within ${s.error} m on average`;
    return `${s.keypoints} pitch points found${fit}. The gold lines are the whole pitch drawn back through that camera: they should sit on the painted lines.`;
  };

  return (
    <div className="card stack">
      <h3 style={{ margin: 0 }}>Check the pitch it finds</h3>
      <div className="row">
        <label className="field">Second of the clip<input type="number" min={0} step={0.5} value={t} onChange={(e) => setT(Number(e.target.value) || 0)} /></label>
        <button className="btn" onClick={run} disabled={busy}>{busy ? "Finding the pitch…" : "Show the pitch it finds"}</button>
      </div>
      {error && <p className="error">{error}</p>}
      {shot && (
        <>
          <p className="muted" style={{ margin: 0 }}>At {shot.t} s: {verdict(shot)}</p>
          <img src={shot.url} alt={`Pitch keypoints at ${shot.t} seconds`} style={{ width: "100%", borderRadius: 2 }} />
        </>
      )}
    </div>
  );
};
