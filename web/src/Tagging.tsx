import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { num } from "./numbers";
import { api } from "./api";
import { PlayerLabels, playersAt, useVideoTracks } from "./Labels";
import type { Clip, CodeButton } from "./types";

const clock = (s: number | null | undefined) => {
  const v = Math.max(0, s ?? 0);
  return `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, "0")}.${Math.floor((v % 1) * 10)}`;
};
const teamColour = (t: number | null | undefined) => (t === 0 || t === 1 ? `var(--team-${t})` : "var(--faint)");

/** Live event coding: a code window of buttons with keyboard keys. Press one while the video
 * plays and the event is saved around that moment (a few seconds before and after), for the
 * team picked with 1 or 2. Span buttons start on the first press and end on the second. Every
 * coded event can be edited, and lands in the Clips tab and the playlists. */
export const TaggingTab = ({ id, names }: { id: number; names: [string, string] }) => {
  const video = useRef<HTMLVideoElement>(null);
  const [buttons, setButtons] = useState<CodeButton[]>([]);
  const [events, setEvents] = useState<Clip[]>([]);
  const [team, setTeam] = useState<0 | 1 | null>(0);
  const [open, setOpen] = useState<Record<string, number>>({}); // span buttons running: code -> start
  const [sel, setSel] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [now, setNow] = useState(0);
  const [dur, setDur] = useState(0);
  const [labels, setLabels] = useState(false);
  const vt = useVideoTracks(id);

  const load = useCallback(() => api.clips(id).then((r) => setEvents(r.clips.filter((c) => c.type.startsWith("code:") || c.type === "mine"))).catch((e: Error) => setMsg(e.message)), [id]);
  useEffect(() => {
    api.codeWindow().then((r) => setButtons(r.buttons)).catch((e: Error) => setMsg(e.message));
    void load();
  }, [load]);

  const press = useCallback(async (b: CodeButton) => {
    const v = video.current;
    if (!v) return;
    const t = v.currentTime;
    if (b.mode === "span") {
      const started = open[b.code];
      if (started == null) { setOpen((o) => ({ ...o, [b.code]: t })); setMsg(`${b.code} started at ${clock(t)}; press again to end it`); return; }
      setOpen((o) => { const n = { ...o }; delete n[b.code]; return n; });
      if (t - started < 0.5) { setMsg(`${b.code} was under half a second, so it was not saved`); return; }
      const c = await api.addClip(id, { start: started, end: t, label: b.code, code: b.code, team });
      setEvents((e) => [...e, c].sort((x, y) => x.start - y.start));
      setMsg(`${b.code} saved, ${clock(started)} to ${clock(t)}`);
      return;
    }
    const c = await api.addClip(id, { start: Math.max(0, t - b.before), end: t + Math.max(0.5, b.after), label: b.code, code: b.code, team });
    setEvents((e) => [...e, c].sort((x, y) => x.start - y.start));
    setSel(c.id);
    setMsg(`${b.code}${team != null ? ` (${names[team]})` : ""} saved at ${clock(t)}`);
  }, [id, open, team, names]);

  // keyboard: the buttons' keys, 1 and 2 for the team, 0 for no team, space to play or pause,
  // the arrows for 2 s back or forward, comma and full stop for one frame
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || editing || e.ctrlKey || e.metaKey || e.altKey) return;
      const v = video.current;
      const k = e.key.toLowerCase();
      if (k === "1") setTeam(0);
      else if (k === "2") setTeam(1);
      else if (k === "0") setTeam(null);
      else if (k === " " && v) { if (v.paused) void v.play(); else v.pause(); }
      else if (k === "arrowleft" && v) v.currentTime = Math.max(0, v.currentTime - 2);
      else if (k === "arrowright" && v) v.currentTime = v.currentTime + 2;
      else if (k === "," && v) { v.pause(); v.currentTime = Math.max(0, v.currentTime - 0.04); }
      else if (k === "." && v) { v.pause(); v.currentTime = v.currentTime + 0.04; }
      else {
        const b = buttons.find((x) => x.key && x.key === k);
        if (!b) return;
        void press(b).catch((err: Error) => setMsg(err.message));
      }
      e.preventDefault();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [buttons, press, editing]);

  const colourOf = useMemo(() => new Map(buttons.map((b) => [b.code, b.color])), [buttons]);
  const selected = events.find((e) => e.id === sel) ?? null;
  const seen = labels && vt ? playersAt(vt, now) : [];

  return (
    <div className="stack">
      <div className="tag-layout">
        <div className="card" style={{ padding: 0, overflow: "hidden" }}>
          <div className="live-head">
            <span><span className="dot" />Code window · {clock(now)}</span>
            <span className="row" style={{ gap: 6 }}>
              {vt && vt.frames.length > 0 && <button className={`btn small${labels ? " on" : ""}`} aria-pressed={labels} onClick={() => setLabels((x) => !x)}>Labels</button>}
              <a className="btn small" href={api.eventsCsv(id)} download>All events (CSV)</a>
            </span>
          </div>
          <div className="vwrap">
            <video ref={video} src={api.file(id, "annotated.mp4")} playsInline controls
              onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)} onSeeked={(e) => setNow(e.currentTarget.currentTime)}
              onLoadedMetadata={(e) => setDur(e.currentTarget.duration)} />
            {labels && <PlayerLabels video={video} seen={seen} speed={Boolean(vt?.speed.shown)} />}
          </div>
          <Timeline events={events} dur={dur} now={now} colourOf={colourOf} onSeek={(t, cid) => { if (video.current) video.current.currentTime = t; if (cid) setSel(cid); }} />
        </div>
        <div className="card stack">
          <div className="card-head"><h2>Code buttons</h2><button className="btn small" onClick={() => setEditing((x) => !x)}>{editing ? "Done" : "Edit buttons"}</button></div>
          <div className="row" role="radiogroup" aria-label="Team">
            {([[0, names[0], "1"], [1, names[1], "2"], [null, "No team", "0"]] as const).map(([v, lab, k]) => (
              <button key={k} role="radio" aria-checked={team === v} className={`btn small${team === v ? " on" : ""}`} onClick={() => setTeam(v)}>
                <span className="swatch" style={{ background: teamColour(v) }} />{lab} <kbd>{k}</kbd>
              </button>
            ))}
          </div>
          {editing ? <ButtonEditor buttons={buttons} onSaved={(b) => { setButtons(b); setEditing(false); }} /> : (
            <div className="code-grid">
              {buttons.map((b) => (
                <button key={b.code} className={`code-btn${open[b.code] != null ? " running" : ""}`} style={{ borderColor: b.color }} onClick={() => void press(b).catch((e: Error) => setMsg(e.message))}>
                  <span className="code-dot" style={{ background: b.color }} />
                  <b>{b.code}</b>
                  {b.key && <kbd>{b.key.toUpperCase()}</kbd>}
                  <small>{b.mode === "span" ? (open[b.code] != null ? `recording since ${clock(open[b.code])}` : "start / stop") : `−${b.before} s / +${b.after} s`}</small>
                </button>
              ))}
            </div>
          )}
          {msg && <p className="muted" style={{ margin: 0 }} aria-live="polite">{msg}</p>}
          <p className="muted" style={{ margin: 0 }}>Keys: a button's letter codes it; 1 and 2 pick the team, 0 none; space plays or pauses; ← → move 2 s; , and . step one frame.</p>
        </div>
      </div>
      {selected && <EventEditor key={selected.id} id={id} ev={selected} names={names} buttons={buttons} video={video} seen={vt ? playersAt(vt, video.current?.currentTime ?? 0) : []}
        onChange={(c) => setEvents((e) => e.map((x) => (x.id === c.id ? { ...x, ...c } : x)))}
        onDelete={() => { void api.deleteClip(id, selected.id).then(() => { setEvents((e) => e.filter((x) => x.id !== selected.id)); setSel(null); }); }} />}
      <div className="card">
        <div className="card-head"><h2>Coded events</h2><span>{events.length} · also in the Clips tab under “Coded”</span></div>
        {events.length === 0 && <p className="muted">Nothing coded yet. Play the video and press a button or its key.</p>}
        {events.map((e) => (
          <button key={e.id} className={`event clip-row${sel === e.id ? " active" : ""}`} onClick={() => { setSel(e.id); if (video.current) video.current.currentTime = e.start; }}>
            <span>{clock(e.start).slice(0, -2)}</span>
            <span>
              <span className="code-dot" style={{ background: colourOf.get(e.code ?? "") ?? "var(--faint)" }} />
              <b>{e.label}</b> <span className="swatch" style={{ background: teamColour(e.team) }} /><span className="muted">{e.team === 0 || e.team === 1 ? names[e.team] : "no team"}
                {e.player != null ? ` · #${num(e.player)}` : ""} · {(e.end - e.start).toFixed(1)} s</span>
              {(e.tags.length > 0 || e.comment) && <span className="clip-tags">{e.tags.map((t) => <span key={t} className="tag">{t}</span>)}{e.comment && <span className="muted"> “{e.comment.slice(0, 60)}”</span>}</span>}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
};

/** The coded events on a bar under the video; click one to jump to it. */
const Timeline = ({ events, dur, now, colourOf, onSeek }: { events: Clip[]; dur: number; now: number; colourOf: Map<string, string>; onSeek: (t: number, id?: string) => void }) => {
  if (!dur) return null;
  return (
    <div className="code-timeline" onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); onSeek(((e.clientX - r.left) / r.width) * dur); }}>
      {events.map((e) => (
        <span key={e.id} title={`${e.label} ${clock(e.start)}`} style={{ left: `${(e.start / dur) * 100}%`, width: `${Math.max(0.4, ((e.end - e.start) / dur) * 100)}%`, background: colourOf.get(e.code ?? "") ?? "var(--blue)" }}
          onClick={(ev) => { ev.stopPropagation(); onSeek(e.start, e.id); }} />
      ))}
      <i style={{ left: `${(now / dur) * 100}%` }} />
    </div>
  );
};

/** Change one coded event: name, team, player, start and end, tags, comment. */
const EventEditor = ({ id, ev, names, buttons, video, seen, onChange, onDelete }: {
  id: number; ev: Clip; names: [string, string]; buttons: CodeButton[]; video: React.RefObject<HTMLVideoElement | null>;
  seen: { id: number; team: number; role: string }[]; onChange: (c: Clip) => void; onDelete: () => void;
}) => {
  const [msg, setMsg] = useState<string | null>(null);
  const [comment, setComment] = useState(ev.comment);
  const [tag, setTag] = useState("");
  const save = async (body: Parameters<typeof api.editClip>[2]) => {
    try {
      const c = await api.editClip(id, ev.id, body);
      onChange(c);
      setMsg("Saved");
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const t = () => video.current?.currentTime ?? 0;
  const players = seen.filter((p) => p.role !== "referee" && (ev.team == null || p.team === ev.team));
  return (
    <div className="card stack">
      <div className="card-head"><h2>Edit: {ev.label} · {clock(ev.start)} to {clock(ev.end)}</h2><button className="btn small" onClick={onDelete}>Delete event</button></div>
      <div className="row">
        <select value={ev.code ?? ""} onChange={(e) => save({ code: e.target.value, label: e.target.value })} aria-label="Event">
          {!buttons.some((b) => b.code === ev.code) && <option value={ev.code ?? ""}>{ev.label}</option>}
          {buttons.map((b) => <option key={b.code} value={b.code}>{b.code}</option>)}
        </select>
        <select value={ev.team == null ? "" : String(ev.team)} onChange={(e) => save({ team: e.target.value === "" ? null : Number(e.target.value) })} aria-label="Team">
          <option value="0">{names[0]}</option><option value="1">{names[1]}</option><option value="">No team</option>
        </select>
        <select value={ev.player == null ? "" : String(ev.player)} onChange={(e) => save({ player: e.target.value === "" ? null : Number(e.target.value) })} aria-label="Player">
          <option value="">No player</option>
          {ev.player != null && !players.some((p) => p.id === ev.player) && <option value={ev.player}>#{num(ev.player)}</option>}
          {players.map((p) => <option key={p.id} value={p.id}>#{num(p.id)} (in the picture now)</option>)}
        </select>
      </div>
      <div className="row">
        <span className="muted">Start {clock(ev.start)}</span>
        <button className="btn small" onClick={() => save({ start: Math.max(0, ev.start - 1) })}>−1 s</button>
        <button className="btn small" onClick={() => save({ start: ev.start + 1 })}>+1 s</button>
        <button className="btn small" onClick={() => save({ start: t() })}>Start here</button>
        <span className="muted">End {clock(ev.end)}</span>
        <button className="btn small" onClick={() => save({ end: Math.max(ev.start + 0.5, ev.end - 1) })}>−1 s</button>
        <button className="btn small" onClick={() => save({ end: ev.end + 1 })}>+1 s</button>
        <button className="btn small" onClick={() => save({ end: t() })}>End here</button>
        <button className="btn small" onClick={() => { const v = video.current; if (v) { v.currentTime = ev.start; void v.play(); } }}>Play it</button>
      </div>
      <div className="row">
        {ev.tags.map((x) => <span key={x} className="tag">{x} <button className="linkish" aria-label={`Remove tag ${x}`} onClick={() => save({ tags: ev.tags.filter((y) => y !== x) })}>×</button></span>)}
        <input type="text" placeholder="Add a tag" value={tag} maxLength={40} onChange={(e) => setTag(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && tag.trim()) { void save({ tags: [...ev.tags, tag.trim()] }); setTag(""); } }} style={{ width: 160 }} />
      </div>
      <textarea rows={2} placeholder="Comment" value={comment} maxLength={4000} onChange={(e) => setComment(e.target.value)} onBlur={() => { if (comment !== ev.comment) void save({ comment }); }} />
      {msg && <span className="muted">{msg}</span>}
    </div>
  );
};

/** Add, remove and change the code buttons (shared by every match). */
const ButtonEditor = ({ buttons, onSaved }: { buttons: CodeButton[]; onSaved: (b: CodeButton[]) => void }) => {
  const [rows, setRows] = useState<CodeButton[]>(buttons);
  const [err, setErr] = useState<string | null>(null);
  const set = (i: number, patch: Partial<CodeButton>) => setRows((r) => r.map((x, j) => (j === i ? { ...x, ...patch } : x)));
  return (
    <div className="stack">
      <div className="table-scroll">
        <table>
          <thead><tr><th>Name</th><th>Key</th><th>Before (s)</th><th>After (s)</th><th>Kind</th><th>Colour</th><th /></tr></thead>
          <tbody>
            {rows.map((b, i) => (
              <tr key={i}>
                <td><input type="text" value={b.code} maxLength={40} onChange={(e) => set(i, { code: e.target.value })} style={{ width: 120 }} /></td>
                <td><input type="text" value={b.key} maxLength={1} onChange={(e) => set(i, { key: e.target.value.toLowerCase() })} style={{ width: 40 }} /></td>
                <td><input type="number" min={0} max={60} value={b.before} onChange={(e) => set(i, { before: Number(e.target.value) })} style={{ width: 60 }} /></td>
                <td><input type="number" min={0} max={60} value={b.after} onChange={(e) => set(i, { after: Number(e.target.value) })} style={{ width: 60 }} /></td>
                <td><select value={b.mode} onChange={(e) => set(i, { mode: e.target.value as CodeButton["mode"] })}><option value="instant">moment</option><option value="span">start / stop</option></select></td>
                <td><input type="color" value={b.color} onChange={(e) => set(i, { color: e.target.value })} aria-label="Colour" /></td>
                <td><button className="btn small" onClick={() => setRows((r) => r.filter((_, j) => j !== i))}>Remove</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="row">
        <button className="btn small" onClick={() => setRows((r) => [...r, { code: `Event ${r.length + 1}`, key: "", before: 4, after: 4, mode: "instant", color: "#4dabf7" }])}>Add a button</button>
        <button className="btn small primary" onClick={() => api.saveCodeWindow(rows).then((r) => onSaved(r.buttons)).catch((e: Error) => setErr(e.message))}>Save buttons</button>
        <span className="muted">Keys 0, 1 and 2 are kept for the team. A key used twice is dropped.</span>
      </div>
      {err && <p className="error">{err}</p>}
    </div>
  );
};
