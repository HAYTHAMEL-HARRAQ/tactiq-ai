import { useEffect, useRef, useState, type PointerEvent as RPointerEvent, type RefObject } from "react";
import { num } from "./numbers";
import { api } from "./api";
import { nearestPlayer, type Seen } from "./Labels";
import type { Drawing, DrawShape, ShapeKind } from "./types";

/** Drawing on a paused frame of the match video (telestration). Shapes are saved with points
 * from 0 to 1 across the video picture, so they line up whatever size the video is shown at,
 * and the server draws the same shapes onto the frame for the picture and the playlist video. */

const COLORS = ["#ffd43b", "#ff5c5c", "#22d37f", "#4dabf7", "#ffffff"];
type Tool = { id: string; label: string; kind: ShapeKind; dashed?: boolean; spot?: boolean; hint: string };
const TOOLS: Tool[] = [
  { id: "arrow", label: "Arrow", kind: "arrow", hint: "Drag from where the move starts to where it ends" },
  { id: "run", label: "Run", kind: "arrow", dashed: true, hint: "A dashed arrow for a run off the ball" },
  { id: "line", label: "Line", kind: "line", hint: "Drag to draw a line, such as a defensive line" },
  { id: "rect", label: "Zone", kind: "rect", hint: "Drag a box over the space you want to show" },
  { id: "ellipse", label: "Area", kind: "ellipse", hint: "Drag an oval over the space you want to show" },
  { id: "highlight", label: "Player", kind: "highlight", hint: "Click a player's feet; drag to make the ring bigger" },
  { id: "spot", label: "Spotlight", kind: "highlight", spot: true, hint: "Click a player to light them up and dim the rest" },
  { id: "pen", label: "Pen", kind: "pen", hint: "Draw freely" },
  { id: "label", label: "Label", kind: "label", hint: "Click a player to tag them with their number and speed; it follows them while the video plays" },
  { id: "text", label: "Text", kind: "text", hint: "Click where the words go, type, then press Enter" },
];

/** Where the picture sits inside a video element shown with object-fit: contain. */
export const useContentRect = (video: RefObject<HTMLVideoElement | null>) => {
  const [rect, setRect] = useState<{ left: number; top: number; width: number; height: number } | null>(null);
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const measure = () => {
      const cw = v.clientWidth;
      const ch = v.clientHeight;
      const vw = v.videoWidth || 16;
      const vh = v.videoHeight || 9;
      if (!cw || !ch) return;
      const s = Math.min(cw / vw, ch / vh);
      const width = vw * s;
      const height = vh * s;
      setRect({ left: v.offsetLeft + (cw - width) / 2, top: v.offsetTop + (ch - height) / 2, width, height });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(v);
    v.addEventListener("loadedmetadata", measure);
    window.addEventListener("resize", measure);
    return () => { ro.disconnect(); v.removeEventListener("loadedmetadata", measure); window.removeEventListener("resize", measure); };
  }, [video]);
  return rect;
};

const W = 1000;

/** The shapes as SVG, in a viewBox W wide and as tall as the picture's shape. */
export const ShapesSvg = ({ shapes, aspect, live, follow }: { shapes: DrawShape[]; aspect: number; live?: DrawShape | null; follow?: Map<number, Seen> | null }) => {
  const H = W * aspect;
  // shapes tied to a player move with them; while following, a player out of the picture hides theirs
  const placed = (live ? [...shapes, live] : shapes).flatMap((s) => {
    if (s.track == null || !follow) return [s];
    const p = follow.get(s.track);
    return p ? [{ ...s, points: [[p.x, p.y] as [number, number]], _v: p.v }] : [];
  });
  const all = placed as (DrawShape & { _v?: number | null })[];
  const px = (p: [number, number]) => [p[0] * W, p[1] * H] as const;
  const spots = all.filter((s) => s.kind === "highlight" && s.spot);
  const id = useRef(`m${Math.random().toString(36).slice(2, 8)}`).current;
  const th = 3.2;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} aria-hidden>
      <defs>
        {all.map((s, i) => s.kind === "arrow" && (
          <marker key={i} id={`${id}a${i}`} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill={s.color} />
          </marker>
        ))}
        {spots.length > 0 && (
          <mask id={`${id}spot`}>
            <rect x={0} y={0} width={W} height={H} fill="white" />
            {spots.map((s, i) => {
              const [x, y] = px(s.points[0]!);
              const r = (s.r ?? 0.03) * W;
              return <ellipse key={i} cx={x} cy={y - r / 2} rx={r * 1.1} ry={r * 2.2} fill="black" />;
            })}
          </mask>
        )}
      </defs>
      {spots.length > 0 && <rect x={0} y={0} width={W} height={H} fill="rgba(0,0,0,0.55)" mask={`url(#${id}spot)`} />}
      {all.map((s, i) => {
        const pts = s.points.map(px);
        const a = pts[0]!;
        const b = pts[pts.length - 1]!;
        const dash = s.dashed ? "14 10" : undefined;
        switch (s.kind) {
          case "arrow":
          case "line":
            return <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke={s.color}
              strokeWidth={th + 1} strokeDasharray={dash} strokeLinecap="round" markerEnd={s.kind === "arrow" ? `url(#${id}a${i})` : undefined} />;
          case "rect": {
            return <rect key={i} x={Math.min(a[0], b[0])} y={Math.min(a[1], b[1])} width={Math.abs(b[0] - a[0])} height={Math.abs(b[1] - a[1])}
              fill={s.color} fillOpacity={0.28} stroke={s.color} strokeWidth={th} />;
          }
          case "ellipse": {
            return <ellipse key={i} cx={(a[0] + b[0]) / 2} cy={(a[1] + b[1]) / 2} rx={Math.abs(b[0] - a[0]) / 2} ry={Math.abs(b[1] - a[1]) / 2}
              fill={s.color} fillOpacity={0.28} stroke={s.color} strokeWidth={th} />;
          }
          case "poly":
            return <polygon key={i} points={pts.map((p) => p.join(",")).join(" ")} fill={s.color} fillOpacity={0.28} stroke={s.color} strokeWidth={th} />;
          case "pen":
            return <polyline key={i} points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={s.color} strokeWidth={th + 1} strokeLinecap="round" strokeLinejoin="round" />;
          case "highlight": {
            const r = (s.r ?? 0.03) * W;
            return <ellipse key={i} cx={a[0]} cy={a[1]} rx={r} ry={Math.max(3, r / 3)} fill="none" stroke={s.color} strokeWidth={th + 1} />;
          }
          case "label": {
            const r = 0.02 * W;
            const words = `${s.text ?? ""}${s.speed && s._v != null ? ` · ≈${Math.round(s._v)} km/h` : ""}`;
            const size = 24;
            const wText = words.length * size * 0.56;
            return (
              <g key={i}>
                <ellipse cx={a[0]} cy={a[1]} rx={r} ry={r / 3} fill="none" stroke={s.color} strokeWidth={th + 1} />
                <line x1={a[0]} y1={a[1] - r / 3} x2={a[0]} y2={a[1] - 0.09 * H + 8} stroke={s.color} strokeWidth={2} />
                <rect x={a[0] - 6 - r} y={a[1] - 0.09 * H - size} width={wText + 12} height={size + 10} fill="rgba(20,20,20,0.92)" stroke={s.color} strokeWidth={2} rx={4} />
                <text x={a[0] - r} y={a[1] - 0.09 * H} fontSize={size} fill="#fff" style={{ fontWeight: 700, fontFamily: "Inter, sans-serif" }}>{words}</text>
              </g>
            );
          }
          case "text": {
            const size = 26;
            const wText = (s.text ?? "").length * size * 0.56;
            return (
              <g key={i}>
                <rect x={a[0] - 6} y={a[1] - size} width={wText + 12} height={size + 10} fill="rgba(20,20,20,0.92)" rx={4} />
                <text x={a[0]} y={a[1]} fontSize={size} fill={s.color} style={{ fontWeight: 700, fontFamily: "Inter, sans-serif" }}>{s.text}</text>
              </g>
            );
          }
          default:
            return null;
        }
      })}
    </svg>
  );
};

/** The drawing layer over a paused video, with its toolbar. */
export const DrawLayer = ({ video, matchId, t, clipId, onClose, onSaved, seen }: {
  video: RefObject<HTMLVideoElement | null>; matchId: number; t: number; clipId?: string | null;
  onClose: () => void; onSaved?: (d: Drawing) => void; seen?: Seen[];
}) => {
  const [hold, setHold] = useState<number>(0);
  const rect = useContentRect(video);
  const [tool, setTool] = useState<Tool>(TOOLS[0]!);
  const [color, setColor] = useState<string>(COLORS[0]!);
  const [shapes, setShapes] = useState<DrawShape[]>([]);
  const [live, setLive] = useState<DrawShape | null>(null);
  const [typing, setTyping] = useState<{ p: [number, number]; text: string } | null>(null);
  const [title, setTitle] = useState("");
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<Drawing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const v = video.current;
  const aspect = v && v.videoWidth ? v.videoHeight / v.videoWidth : 9 / 16;

  useEffect(() => { video.current?.pause(); }, [video]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if ((e.ctrlKey || e.metaKey) && e.key === "z") { setShapes((s) => s.slice(0, -1)); e.preventDefault(); }
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);

  const at = (e: RPointerEvent): [number, number] => {
    const r = box.current!.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };
  const down = (e: RPointerEvent) => {
    if (saved) return;
    const p = at(e);
    if (tool.kind === "text") { setTyping({ p, text: "" }); return; }
    if (tool.kind === "label") {
      const who = seen ? nearestPlayer(seen, p, aspect) : null;
      if (who) setShapes((s) => [...s, { kind: "label", points: [[who.x, who.y]], color, text: `#${num(who.id)}`, track: who.id, speed: true }]);
      else setTyping({ p, text: "" });
      return;
    }
    if (tool.kind === "highlight" && seen) {
      const who = nearestPlayer(seen, p, aspect);
      if (who) {
        setShapes((s) => [...s, { kind: "highlight", points: [[who.x, who.y]], color, r: Math.max(0.02, who.h * aspect * 0.45), spot: tool.spot, track: who.id }]);
        return;
      }
    }
    (e.target as Element).setPointerCapture?.(e.pointerId);
    setLive({ kind: tool.kind, points: tool.kind === "highlight" ? [p] : [p, p], color, dashed: tool.dashed, spot: tool.spot, r: tool.kind === "highlight" ? 0.03 : undefined });
  };
  const move = (e: RPointerEvent) => {
    if (!live) return;
    const p = at(e);
    if (live.kind === "pen") setLive({ ...live, points: [...live.points, p] });
    else if (live.kind === "highlight") {
      const c = live.points[0]!;
      setLive({ ...live, r: Math.max(0.015, Math.min(0.2, Math.hypot(p[0] - c[0], (p[1] - c[1]) * aspect))) });
    } else setLive({ ...live, points: [live.points[0]!, p] });
  };
  const up = () => {
    if (!live) return;
    const a = live.points[0]!;
    const b = live.points[live.points.length - 1]!;
    const tiny = live.kind !== "highlight" && Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.01;
    if (!tiny) setShapes((s) => [...s, live]);
    setLive(null);
  };
  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      const d = await api.addDrawing(matchId, { t, title: title.trim(), shapes, clip_id: clipId ?? null, hold_s: hold || null });
      setSaved(d);
      onSaved?.(d);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {rect && (
        <div ref={box} className="draw-surface" style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height, cursor: saved ? "default" : "crosshair" }}
          onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
          <ShapesSvg shapes={shapes} aspect={aspect} live={live} follow={seen ? new Map(seen.map((p) => [p.id, p])) : null} />
          {typing && (
            <input autoFocus className="draw-text" style={{ left: `${typing.p[0] * 100}%`, top: `${typing.p[1] * 100}%` }} value={typing.text}
              placeholder="Type, then Enter" onPointerDown={(e) => e.stopPropagation()}
              onChange={(e) => setTyping({ ...typing, text: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter" && typing.text.trim()) { setShapes((s) => [...s, { kind: tool.kind === "label" ? "label" : "text", points: [typing.p], color, text: typing.text.trim() }]); setTyping(null); }
                if (e.key === "Escape") setTyping(null);
              }} onBlur={() => setTyping(null)} />
          )}
        </div>
      )}
      <div className="draw-bar">
        {saved ? (
          <div className="row">
            <b>Drawing saved at {clock(t)}.</b>
            <a className="btn small" href={api.drawingPng(matchId, saved.id)} target="_blank" rel="noreferrer">Open the picture</a>
            <button className="btn small" onClick={() => { setSaved(null); setShapes([]); setTitle(""); }}>Draw another</button>
            <button className="btn small primary" onClick={onClose}>Done</button>
          </div>
        ) : (
          <>
            <div className="row" role="toolbar" aria-label="Drawing tools">
              {TOOLS.map((x) => (
                <button key={x.id} className={`btn small${tool.id === x.id ? " on" : ""}`} aria-pressed={tool.id === x.id} title={x.hint} onClick={() => setTool(x)}>{x.label}</button>
              ))}
              <span className="row" style={{ gap: 4 }} aria-label="Colour">
                {COLORS.map((c) => (
                  <button key={c} className={`swatch-btn${color === c ? " on" : ""}`} style={{ background: c }} aria-label={`Colour ${c}`} aria-pressed={color === c} onClick={() => setColor(c)} />
                ))}
              </span>
            </div>
            <div className="row">
              <span className="muted">{tool.hint}.</span>
            </div>
            <div className="row">
              <input type="text" value={title} maxLength={200} placeholder="Title, e.g. Close the gap to the 6" onChange={(e) => setTitle(e.target.value)} style={{ flex: 1, minWidth: 180 }} />
              <select value={hold} onChange={(e) => setHold(Number(e.target.value))} aria-label="When the video plays" title="What happens when the video reaches this drawing">
                <option value={0}>When played: stop here</option>
                <option value={3}>Show for 3 s while playing</option>
                <option value={5}>Show for 5 s while playing</option>
                <option value={8}>Show for 8 s while playing</option>
              </select>
              <button className="btn small" disabled={!shapes.length} onClick={() => setShapes((s) => s.slice(0, -1))}>Undo</button>
              <button className="btn small" disabled={!shapes.length} onClick={() => setShapes([])}>Clear</button>
              <button className="btn small" onClick={onClose}>Cancel</button>
              <button className="btn small primary" disabled={!shapes.length || busy} onClick={save}>{busy ? "Saving…" : "Save drawing"}</button>
            </div>
            {error && <p className="error">{error}</p>}
          </>
        )}
      </div>
    </>
  );
};

const clock = (s: number) => `${Math.floor(Math.max(0, s) / 60)}:${String(Math.floor(Math.max(0, s) % 60)).padStart(2, "0")}`;

/** A saved drawing shown over the video (read only). */
export const DrawingOverlay = ({ video, drawing, follow }: { video: RefObject<HTMLVideoElement | null>; drawing: Drawing; follow?: Map<number, Seen> | null }) => {
  const rect = useContentRect(video);
  const v = video.current;
  const aspect = v && v.videoWidth ? v.videoHeight / v.videoWidth : 9 / 16;
  if (!rect) return null;
  return (
    <div className="draw-surface" style={{ left: rect.left, top: rect.top, width: rect.width, height: rect.height, pointerEvents: "none" }}>
      <ShapesSvg shapes={drawing.shapes} aspect={aspect} follow={follow} />
      {drawing.title && <span className="draw-title">{drawing.title}</span>}
    </div>
  );
};

/** The match's saved drawings: jump to one, show it, download its picture, delete it. */
export const DrawingList = ({ matchId, drawings, onShow, onDeleted, shown }: {
  matchId: number; drawings: Drawing[]; onShow: (d: Drawing) => void; onDeleted: (id: number) => void; shown?: number | null;
}) => {
  if (!drawings.length) return <p className="muted">No drawings yet. Pause the video and press Draw to make one.</p>;
  return (
    <div>
      {drawings.map((d) => (
        <div key={d.id} className={`event${shown === d.id ? " active" : ""}`} style={{ gridTemplateColumns: "46px minmax(0,1fr) auto" }}>
          <span>{clock(d.t)}{d.hold_s ? <small className="muted" style={{ display: "block" }}>{d.hold_s} s</small> : null}</span>
          <button className="linkish" onClick={() => onShow(d)}>{d.title || `Drawing ${d.id}`} <small className="muted">({d.shapes.length} shape{d.shapes.length !== 1 ? "s" : ""})</small></button>
          <span className="row" style={{ gap: 4 }}>
            <a className="btn small" href={api.drawingPng(matchId, d.id)} target="_blank" rel="noreferrer">Picture</a>
            <button className="btn small" onClick={() => api.deleteDrawing(matchId, d.id).then(() => onDeleted(d.id))}>Delete</button>
          </span>
        </div>
      ))}
    </div>
  );
};
