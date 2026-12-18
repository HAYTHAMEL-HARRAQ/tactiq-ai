import { useEffect, useState } from "react";
import { api } from "./api";
import { DetectPreview } from "./DetectPreview";
import { PitchPreview } from "./PitchPreview";
import { Pitch } from "./charts";
import type { MatchRow } from "./types";

type Pt = [number, number];

const pretty = (n: string) => n.replace(/_/g, " ");

/** Click pitch markings on the first frame so image pixels can be turned into metres. */
export const Calibrate = ({ id }: { id: number }) => {
  const [match, setMatch] = useState<MatchRow | null>(null);
  const [marks, setMarks] = useState<Record<string, Pt>>({});
  const [points, setPoints] = useState<Record<string, Pt>>({});
  const [selected, setSelected] = useState<string | null>(null);
  const [size, setSize] = useState<Pt | null>(null);
  const [result, setResult] = useState<{ mean_error_m: number; outliers: string[]; hint: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [auto, setAuto] = useState(false);

  useEffect(() => {
    api.get(id).then(setMatch).catch((e: Error) => setError(e.message));
    api.landmarks().then((d) => {
      setMarks(d.landmarks);
      setAuto(Boolean(d.auto_pitch));
      setSelected(Object.keys(d.landmarks)[0] ?? null);
    });
  }, [id]);

  const names = Object.keys(marks);
  const click = (e: React.MouseEvent<HTMLImageElement>) => {
    if (!selected || !size) return;
    const box = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - box.left) / box.width) * size[0];
    const y = ((e.clientY - box.top) / box.height) * size[1];
    setPoints((p) => ({ ...p, [selected]: [Math.round(x * 10) / 10, Math.round(y * 10) / 10] }));
    setResult(null);
    const next = names.slice(names.indexOf(selected) + 1).find((n) => !(n in points));
    if (next) setSelected(next);
  };

  const save = async () => {
    if (!size) return;
    setError(null);
    try {
      setResult(await api.calibrate(id, { image_size: size, points }));
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const analyse = async () => {
    try {
      await api.process(id);
      window.location.hash = `#/match/${id}`;
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const n = Object.keys(points).length;
  return (
    <div className="stack">
      <div className="view-head">
        <div>
          <p className="eyebrow">Step 2 of 2: put the players on the pitch</p>
          <h1>{match ? match.title : "Map the pitch"}</h1>
          <p className="lede">
            {auto
              ? "The pitch model finds the pitch markings by itself, every second of the clip, so it follows the camera as it pans. Check it on a frame, then analyse."
              : "Click a few pitch markings so positions can be measured in metres."}
          </p>
        </div>
      </div>
      {auto ? (
        <div className="card accent stack">
          <div className="card-head"><h2>Automatic pitch mapping</h2><span>Pitch model</span></div>
          <PitchPreview id={id} />
          <div className="row">
            <button className="btn primary" onClick={analyse}>Analyse with automatic mapping</button>
            <span className="muted">Clicked markings below, if you save them, are used instead.</span>
          </div>
          {error && <p className="error">{error}</p>}
        </div>
      ) : (
        <div className="card">
          <p className="muted" style={{ margin: 0 }}>No pitch model is installed on this server, so the markings are clicked by hand below. The Docker build normally downloads the SoccerNet-trained pitch model into models/nbjw (scripts/fetch_nbjw.py does it by hand).</p>
        </div>
      )}
      <DetectPreview id={id} />
      <div className="card-head" style={{ marginTop: 8 }}>
        <h2>{auto ? "Or click the markings yourself" : "Click the pitch markings"}</h2>
        <span>Manual</span>
      </div>
      <p className="muted" style={{ margin: 0 }}>Pick a pitch marking on the right (or on the small pitch), then click where it is on the frame. Four points are the minimum; six or more spread across the picture give better positions. A fixed camera needs this once.</p>
      <div className="calib">
        <div className="card">
          <div className="chart">
            <img src={api.frame(id)} alt="First frame of the video" onClick={click}
              onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} />
            {size && (
              <svg viewBox={`0 0 ${size[0]} ${size[1]}`} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}>
                {Object.entries(points).map(([k, [x, y]]) => (
                  <g key={k}>
                    <circle cx={x} cy={y} r={size[0] / 160} fill={k === selected ? "var(--team-1)" : "var(--team-0)"} stroke="#fff" strokeWidth={size[0] / 640} />
                    <text x={x + size[0] / 120} y={y - size[0] / 160} fontSize={size[0] / 70} fill="#fff" stroke="#000" strokeWidth={size[0] / 900} paintOrder="stroke">{pretty(k)}</text>
                  </g>
                ))}
              </svg>
            )}
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <button className="btn" onClick={save} disabled={n < 4}>Check {n} point{n === 1 ? "" : "s"}</button>
            <button className="btn primary" onClick={analyse} disabled={!result && !match?.calibrated}>Analyse the match</button>
            {result && (
              <span className={result.mean_error_m < 1 ? "muted" : "error"}>
                Points fit within {result.mean_error_m} m on average ({result.hint}).
                {result.outliers.length > 0 && ` Check: ${result.outliers.map(pretty).join(", ")}.`}
              </span>
            )}
          </div>
          {error && <p className="error">{error}</p>}
        </div>
        <div className="card">
          <Pitch label="Pitch landmarks">
            {Object.entries(marks).map(([k, [x, y]]) => (
              <circle key={k} cx={x} cy={y} r={k === selected ? 1.8 : 1.1} style={{ cursor: "pointer" }}
                fill={k === selected ? "var(--team-1)" : k in points ? "var(--team-0)" : "var(--axis)"}
                onClick={() => setSelected(k)}><title>{pretty(k)}</title></circle>
            ))}
          </Pitch>
          <div style={{ maxHeight: 360, overflowY: "auto", marginTop: 8 }}>
            {names.map((k) => (
              <div key={k} className={`landmark ${k === selected ? "sel" : ""}`} onClick={() => setSelected(k)}>
                <span>{pretty(k)}</span>
                {k in points && (
                  <span>
                    <span className="done">clicked</span>{" "}
                    <button className="btn" style={{ padding: "0 6px" }} onClick={(e) => { e.stopPropagation(); setPoints((p) => { const q = { ...p }; delete q[k]; return q; }); }}>×</button>
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
