import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "./api";
import { DrawingList, DrawingOverlay, DrawLayer } from "./Draw";
import { Timeline } from "./Timeline";
import type { Clip, ClipsResponse, Drawing, Playlist, PlaylistItem } from "./types";

const clock = (s: number | null | undefined) => {
  const v = Math.max(0, s ?? 0);
  return `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, "0")}`;
};
const teamColour = (t: number | null) => (t === 0 || t === 1 ? `var(--team-${t})` : "var(--muted)");

/** Plays a list of clips back to back on one video element. */
const useSequence = (video: React.RefObject<HTMLVideoElement | null>, queue: { start: number; end: number }[]) => {
  const [index, setIndex] = useState(-1);
  const [auto, setAuto] = useState(true);
  const play = (i: number) => {
    const v = video.current;
    const c = queue[i];
    if (!v || !c) return;
    setIndex(i);
    v.currentTime = c.start;
    void v.play();
  };
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const on = () => {
      const c = queue[index];
      if (!c || v.paused) return;
      if (v.currentTime >= c.end) {
        if (auto && index + 1 < queue.length) play(index + 1);
        else v.pause();
      }
    };
    v.addEventListener("timeupdate", on);
    return () => v.removeEventListener("timeupdate", on);
  });
  return { index, setIndex, play, auto, setAuto };
};

/** The clip library of one match: every moment of a type, back to back, with your tags,
 * comments, playlists and drawings. */
export const ClipsTab = ({ id, names, title }: { id: number; names: [string, string]; title: string }) => {
  const [data, setData] = useState<ClipsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [types, setTypes] = useState<Set<string>>(new Set(["ball_lost"]));
  const [team, setTeam] = useState<"all" | "0" | "1">("all");
  const [half, setHalf] = useState<"all" | "own" | "opponent">("all");
  const [tag, setTag] = useState("");
  const [q, setQ] = useState("");
  const [sel, setSel] = useState<Clip | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [drawings, setDrawings] = useState<Drawing[]>([]);
  const [shown, setShown] = useState<Drawing | null>(null);
  const [now, setNow] = useState(0);
  const video = useRef<HTMLVideoElement>(null);

  const load = () => api.clips(id).then((r) => {
    setData(r);
    // start on balls lost when there are some, otherwise show every type
    setTypes((cur) => (cur.size === 1 && cur.has("ball_lost") && !r.types.some((t) => t.type === "ball_lost") ? new Set() : cur));
  }).catch((e: Error) => setError(e.message));
  useEffect(() => {
    load();
    api.drawings(id).then(setDrawings).catch(() => undefined);
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  const list = useMemo(() => {
    if (!data) return [];
    const words = q.trim().toLowerCase();
    return data.clips.filter((c) =>
      (types.size === 0 || types.has(c.type)) &&
      (team === "all" || String(c.team) === team) &&
      (half === "all" || c.half === half) &&
      (!tag || c.tags.includes(tag)) &&
      (!words || `${c.label} ${c.text} ${c.comment} ${c.tags.join(" ")}`.toLowerCase().includes(words)));
  }, [data, types, team, half, tag, q]);
  const seq = useSequence(video, list);
  const current = seq.index >= 0 ? list[seq.index] : null;
  useEffect(() => { if (current) setSel(current); }, [current]);

  const rows = useMemo(() => {
    const by = new Map<string, { label: string; list: Clip[] }>();
    for (const c of list) {
      const r = by.get(c.type) ?? { label: c.label, list: [] };
      r.list.push(c);
      by.set(c.type, r);
    }
    return [...by.entries()].map(([key, r]) => ({
      key, label: data?.types.find((t) => t.type === key)?.label ?? r.label,
      items: r.list.map((c) => ({ id: c.id, start: c.start, end: c.end, team: c.team, colour: c.team === 0 || c.team === 1 ? teamColour(c.team) : "#96a4ad", title: `${clock(c.t ?? c.start)} ${c.text}`, selected: c.id === sel?.id })),
    }));
  }, [list, data, sel]);
  const [dur, setDur] = useState(0);

  const updateClip = (c: Clip) => setData((d) => d && { ...d, clips: d.clips.map((x) => (x.id === c.id ? c : x)), tags: Array.from(new Set([...d.tags, ...c.tags])) });
  const flipType = (t: string) => setTypes((s) => { const n = new Set(s); if (n.has(t)) n.delete(t); else n.add(t); return n; });

  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="muted">Loading the clips…</p>;
  const groups = data.groups.filter((g) => data.types.some((t) => t.group === g));
  const overlay = shown && Math.abs(now - shown.t) < 0.4 ? shown : null;

  return (
    <div className="stack">
      {!data.complete && (
        <div className="notice">
          <p>This match was analysed before the coach tools, so balls lost, pressing and build-up clips are missing. Update the analysis to add them; it reuses the tracking and takes a minute or two.</p>
          <button className="btn primary" onClick={() => api.reanalyse(id).then(() => window.location.reload())}>Update the analysis</button>
        </div>
      )}
      <div className="clips-layout">
        <div className="card stack clip-filters">
          <div className="card-head"><h2>Find moments</h2><span>{list.length} of {data.clips.length}</span></div>
          <div className="stack" style={{ gap: 6 }}>
            <select value={team} onChange={(e) => setTeam(e.target.value as typeof team)} aria-label="Team">
              <option value="all">Both teams</option>
              <option value="0">{names[0]}</option>
              <option value="1">{names[1]}</option>
            </select>
            <select value={half} onChange={(e) => setHalf(e.target.value as typeof half)} aria-label="Where on the pitch">
              <option value="all">Anywhere</option>
              <option value="own">In their own half</option>
              <option value="opponent">In the opponent's half</option>
            </select>
            <select value={tag} onChange={(e) => setTag(e.target.value)} aria-label="Tag">
              <option value="">Any tag</option>
              {data.tags.map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
            <input type="search" placeholder="Search labels, comments, tags" value={q} onChange={(e) => setQ(e.target.value)} />
          </div>
          {groups.map((g) => (
            <div key={g}>
              <h3>{g}</h3>
              <div className="type-list">
                {data.types.filter((t) => t.group === g).map((t) => (
                  <button key={t.type} aria-pressed={types.has(t.type)} onClick={() => flipType(t.type)}>
                    {t.label} <small>{t.count}</small>
                  </button>
                ))}
              </div>
            </div>
          ))}
          <div className="row">
            <button className="btn small" onClick={() => setTypes(new Set())}>All types</button>
            <button className="btn small" onClick={() => setTypes(new Set(["ball_lost"]))}>Reset</button>
          </div>
        </div>

        <div className="stack">
          <div className="stage panel-stage">
            <div className="live-head">
              <span>{current ? `${seq.index + 1} of ${list.length}: ${current.label}` : `${list.length} clips`}</span>
              <span className="row">
                <button className="btn small primary" disabled={!list.length} onClick={() => seq.play(0)}>Play all {list.length}</button>
                <button className="btn small" disabled={seq.index <= 0} onClick={() => seq.play(seq.index - 1)}>Previous</button>
                <button className="btn small" disabled={seq.index < 0 || seq.index + 1 >= list.length} onClick={() => seq.play(seq.index + 1)}>Next</button>
                <button className={`btn small${seq.auto ? " on" : ""}`} aria-pressed={seq.auto} onClick={() => seq.setAuto(!seq.auto)}>Auto next</button>
                <button className="btn small" onClick={() => { video.current?.pause(); setShown(null); setDrawing(true); }}>Draw</button>
              </span>
            </div>
            <div className="vwrap">
              <video ref={video} src={api.file(id, "annotated.mp4")} playsInline controls={!drawing}
                onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)} onSeeked={(e) => setNow(e.currentTarget.currentTime)} onLoadedMetadata={(e) => setDur(e.currentTarget.duration)} />
              {drawing && <DrawLayer video={video} matchId={id} t={video.current?.currentTime ?? 0} clipId={sel?.id}
                onClose={() => setDrawing(false)} onSaved={(d) => setDrawings((x) => [...x, d].sort((a, b) => a.t - b.t))} />}
              {!drawing && overlay && <DrawingOverlay video={video} drawing={overlay} />}
            </div>
            {!drawing && <Timeline rows={rows} dur={dur} now={now} onSeek={(t) => { if (video.current) video.current.currentTime = t; }}
              onItem={(cid) => { const i = list.findIndex((c) => c.id === cid); if (i >= 0) { setSel(list[i]!); seq.play(i); } }} />}
          </div>
          {sel && <ClipEditor key={sel.id} id={id} clip={sel} names={names} title={title} onChange={(c) => { setSel(c); updateClip(c); }} />}
          <MarkClip id={id} names={names} video={video} onAdded={() => load()} />
        </div>

        <div className="card clip-list">
          <div className="card-head"><h2>Clips</h2><span>click to play</span></div>
          {list.length === 0 && <p className="muted">No clips match. Pick other types, or both teams.</p>}
          {list.map((c, i) => (
            <button key={c.id} className={`event clip-row${current?.id === c.id || sel?.id === c.id ? " active" : ""}`} onClick={() => { setSel(c); seq.play(i); }}>
              <span>{clock(c.t ?? c.start)}</span>
              <span>
                <span className="swatch" style={{ background: teamColour(c.team) }} />
                <b>{c.label}</b> <span className="muted">{c.text.startsWith(c.label) ? c.text.slice(c.label.length) : c.text}</span>
                {(c.tags.length > 0 || c.comment) && (
                  <span className="clip-tags">{c.tags.map((t) => <span key={t} className="tag">{t}</span>)}{c.comment && <span className="muted"> “{c.comment.slice(0, 60)}”</span>}</span>
                )}
              </span>
            </button>
          ))}
        </div>
      </div>
      <div className="card">
        <div className="card-head"><h2>Drawings on this match</h2><span>shown over the video when you reach them</span></div>
        <DrawingList matchId={id} drawings={drawings} shown={shown?.id}
          onShow={(d) => { setShown(d); setDrawing(false); const v = video.current; if (v) { v.pause(); v.currentTime = d.t; } }}
          onDeleted={(did) => { setDrawings((x) => x.filter((d) => d.id !== did)); if (shown?.id === did) setShown(null); }} />
      </div>
    </div>
  );
};

/** Tags, comment and "add to playlist" for one clip. */
const ClipEditor = ({ id, clip, names, title, onChange }: { id: number; clip: Clip; names: [string, string]; title: string; onChange: (c: Clip) => void }) => {
  const [tags, setTags] = useState(clip.tags);
  const [newTag, setNewTag] = useState("");
  const [comment, setComment] = useState(clip.comment);
  const [state, setState] = useState<string | null>(null);
  const [lists, setLists] = useState<Playlist[]>([]);
  const [pick, setPick] = useState<string>("");
  const [newList, setNewList] = useState("");
  useEffect(() => { api.playlists().then(setLists).catch(() => undefined); }, []);

  const save = async (nextTags = tags, nextComment = comment) => {
    setState("Saving…");
    try {
      const r = await api.saveNote(id, clip.id, { tags: nextTags, comment: nextComment });
      setTags(r.tags);
      onChange({ ...clip, tags: r.tags, comment: r.comment });
      setState("Saved");
    } catch (e) {
      setState((e as Error).message);
    }
  };
  const addTag = () => {
    const t = newTag.trim();
    if (!t) return;
    const next = [...tags.filter((x) => x.toLowerCase() !== t.toLowerCase()), t];
    setNewTag("");
    void save(next, comment);
  };
  const item: PlaylistItem = { match_id: id, clip_id: clip.id, start: clip.start, end: clip.end, label: clip.label, note: comment };
  const addTo = async () => {
    setState("Adding…");
    try {
      let p: Playlist;
      if (pick === "new" || !lists.length) p = await api.createPlaylist(newList.trim() || `${title}: clips`, [item]);
      else {
        const cur = (lists.find((x) => String(x.id) === pick) ?? lists[0])!;
        p = await api.editPlaylist(cur.id, { items: [...cur.items, item] });
      }
      setLists((ls) => [p, ...ls.filter((x) => x.id !== p.id)]);
      setPick(String(p.id));
      setState(`Added to “${p.name}” (${p.items.length} clips)`);
    } catch (e) {
      setState((e as Error).message);
    }
  };

  return (
    <div className="card stack">
      <div className="card-head">
        <h2><span className="swatch" style={{ background: teamColour(clip.team) }} />{clip.label}, {clock(clip.start)} to {clock(clip.end)}</h2>
        <span>{clip.team === 0 || clip.team === 1 ? names[clip.team] : ""}{clip.half ? `, ${clip.half === "own" ? "own half" : "opponent's half"}` : ""}</span>
      </div>
      <p style={{ margin: 0 }}>{clip.text}</p>
      <div className="row">
        {tags.map((t) => (
          <span key={t} className="tag">{t} <button className="linkish" aria-label={`Remove tag ${t}`} onClick={() => save(tags.filter((x) => x !== t), comment)}>×</button></span>
        ))}
        <input type="text" placeholder="Add a tag, e.g. Press trigger" value={newTag} maxLength={40} onChange={(e) => setNewTag(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") addTag(); }} style={{ width: 200 }} />
        <button className="btn small" onClick={addTag} disabled={!newTag.trim()}>Add tag</button>
      </div>
      <textarea rows={2} placeholder="Comment for the team meeting" value={comment} maxLength={4000} onChange={(e) => setComment(e.target.value)} />
      <div className="row">
        <button className="btn small" onClick={() => save()}>Save comment</button>
        <select value={pick} onChange={(e) => setPick(e.target.value)} aria-label="Playlist">
          {lists.map((p) => <option key={p.id} value={p.id}>{p.name} ({p.items.length})</option>)}
          <option value="new">New playlist…</option>
        </select>
        {(pick === "new" || !lists.length) && <input type="text" placeholder="Playlist name" value={newList} onChange={(e) => setNewList(e.target.value)} />}
        <button className="btn small primary" onClick={addTo}>Add to playlist</button>
        <a className="btn small" href="#/playlists">Open playlists</a>
        {state && <span className="muted">{state}</span>}
      </div>
    </div>
  );
};

/** Mark your own clip around the moment the video is at. */
const MarkClip = ({ id, names, video, onAdded }: { id: number; names: [string, string]; video: React.RefObject<HTMLVideoElement | null>; onAdded: () => void }) => {
  const [label, setLabel] = useState("");
  const [before, setBefore] = useState(5);
  const [after, setAfter] = useState(5);
  const [team, setTeam] = useState<"" | "0" | "1">("");
  const [msg, setMsg] = useState<string | null>(null);
  const mark = async () => {
    const t = video.current?.currentTime ?? 0;
    try {
      await api.addClip(id, { start: Math.max(0, t - before), end: t + after, label: label.trim() || "Marked by you", team: team === "" ? null : Number(team) });
      setMsg(`Clip marked at ${clock(t)}. It is under “Marked by you”.`);
      setLabel("");
      onAdded();
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  return (
    <div className="card row">
      <b>Mark a clip here</b>
      <input type="text" placeholder="What happens" value={label} onChange={(e) => setLabel(e.target.value)} style={{ flex: 1, minWidth: 160 }} />
      <label className="muted">from <input type="number" min={0} max={60} value={before} onChange={(e) => setBefore(Number(e.target.value))} style={{ width: 60 }} /> s before</label>
      <label className="muted">to <input type="number" min={1} max={60} value={after} onChange={(e) => setAfter(Number(e.target.value))} style={{ width: 60 }} /> s after</label>
      <select value={team} onChange={(e) => setTeam(e.target.value as typeof team)} aria-label="Team">
        <option value="">No team</option>
        <option value="0">{names[0]}</option>
        <option value="1">{names[1]}</option>
      </select>
      <button className="btn small primary" onClick={mark}>Mark clip</button>
      {msg && <span className="muted">{msg}</span>}
    </div>
  );
};

/** All playlists: play them across matches, reorder, add notes, export one video. */
export const Playlists = () => {
  const [lists, setLists] = useState<Playlist[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  useEffect(() => {
    api.playlists().then((l) => { setLists(l); if (l.length && open == null) setOpen(l[0]!.id); }).catch((e: Error) => setError(e.message));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const cur = lists?.find((p) => p.id === open) ?? null;
  const replace = (p: Playlist) => setLists((ls) => (ls ?? []).map((x) => (x.id === p.id ? p : x)));
  return (
    <div className="stack">
      <div className="view-head">
        <div><h1>Playlists</h1><p className="lede">Clips from one or several matches, in order, to play or export for the team meeting.</p></div>
        <div className="row">
          <input type="text" placeholder="New playlist name" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 220 }} />
          <button className="btn primary" onClick={() => api.createPlaylist(name.trim() || "New playlist").then((p) => { setLists((l) => [p, ...(l ?? [])]); setOpen(p.id); setName(""); })}>New playlist</button>
        </div>
      </div>
      {error && <p className="error">{error}</p>}
      {lists && lists.length === 0 && (
        <div className="lib-none"><h2>No playlists yet</h2><p>Open a match, go to its Clips tab, and add clips to a playlist from there.</p><a className="btn" href="#/matches">Open the match library</a></div>
      )}
      {lists && lists.length > 0 && (
        <div className="playlists-layout">
          <div className="card">
            {lists.map((p) => (
              <button key={p.id} className={`event clip-row${p.id === open ? " active" : ""}`} onClick={() => setOpen(p.id)}>
                <span>{p.items.length}</span>
                <span><b>{p.name}</b> <span className="muted">{clock(p.seconds)} long</span></span>
              </button>
            ))}
          </div>
          {cur && <PlaylistView key={cur.id} p={cur} onChange={replace} onDeleted={() => { setLists((l) => (l ?? []).filter((x) => x.id !== cur.id)); setOpen(null); }} />}
        </div>
      )}
    </div>
  );
};

const PlaylistView = ({ p, onChange, onDeleted }: { p: Playlist; onChange: (p: Playlist) => void; onDeleted: () => void }) => {
  const video = useRef<HTMLVideoElement>(null);
  const [index, setIndex] = useState(-1);
  const [title, setTitle] = useState(p.name);
  const [err, setErr] = useState<string | null>(null);
  const items = p.items;
  const it = index >= 0 ? items[index] : null;

  const play = (i: number) => setIndex(i);
  useEffect(() => {
    const v = video.current;
    if (!v || !it) return;
    const go = () => { v.currentTime = it.start; void v.play(); };
    if (v.readyState >= 1) go();
    else v.addEventListener("loadedmetadata", go, { once: true });
  }, [index, it?.match_id]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const on = () => {
      if (it && !v.paused && v.currentTime >= it.end) {
        if (index + 1 < items.length) setIndex(index + 1);
        else v.pause();
      }
    };
    v.addEventListener("timeupdate", on);
    return () => v.removeEventListener("timeupdate", on);
  });
  // the export finishes in the background: look again while it runs
  useEffect(() => {
    if (p.export.state !== "working") return;
    const t = window.setTimeout(() => api.playlist(p.id).then(onChange).catch(() => undefined), 2000);
    return () => window.clearTimeout(t);
  }, [p, onChange]);

  const save = (next: PlaylistItem[]) => api.editPlaylist(p.id, { items: next.map(({ match_title: _m, ...rest }) => rest) }).then(onChange).catch((e: Error) => setErr(e.message));
  const moveItem = (i: number, d: number) => {
    const next = [...items];
    const j = i + d;
    if (j < 0 || j >= next.length) return;
    [next[i], next[j]] = [next[j]!, next[i]!];
    void save(next);
  };
  const ex = p.export;
  return (
    <div className="stack">
      <div className="stage panel-stage">
        <div className="live-head">
          <span>{it ? `${index + 1} of ${items.length}: ${it.label}, ${it.match_title ?? ""}` : p.name}</span>
          <span className="row">
            <button className="btn small primary" disabled={!items.length} onClick={() => play(0)}>Play all</button>
            <button className="btn small" disabled={index <= 0} onClick={() => play(index - 1)}>Previous</button>
            <button className="btn small" disabled={index < 0 || index + 1 >= items.length} onClick={() => play(index + 1)}>Next</button>
          </span>
        </div>
        <video ref={video} src={it ? api.file(it.match_id, "annotated.mp4") : undefined} playsInline controls />
        {it?.note && <p style={{ margin: 12 }}><b>Note:</b> {it.note}</p>}
      </div>
      <div className="card stack">
        <div className="row">
          <input type="text" value={title} onChange={(e) => setTitle(e.target.value)} style={{ flex: 1 }} aria-label="Playlist name" />
          <button className="btn small" onClick={() => api.editPlaylist(p.id, { name: title }).then(onChange)}>Rename</button>
          <button className="btn small" onClick={() => { if (window.confirm(`Delete the playlist “${p.name}”? The clips stay in their matches.`)) void api.deletePlaylist(p.id).then(onDeleted); }}>Delete playlist</button>
        </div>
        <div className="row">
          <b>For the team meeting</b>
          {ex.state === "working"
            ? <span className="muted">Making the video… {Math.round((ex.progress ?? 0) * 100)}%</span>
            : <button className="btn small primary" disabled={!items.length} onClick={() => api.exportPlaylist(p.id).then(() => api.playlist(p.id)).then(onChange).catch((e: Error) => setErr(e.message))}>
                {ex.state === "ready" ? "Make the video again" : "Make one video"}
              </button>}
          {(ex.state === "ready" || ex.state === "stale") && <a className="btn small" href={api.playlistVideo(p.id)} download>Download the video{ex.size_mb ? ` (${ex.size_mb} MB)` : ""}</a>}
          <a className="btn small" href={api.playlistCsv(p.id)} download>Clip list (CSV)</a>
        </div>
        <p className="muted" style={{ margin: 0 }}>
          {ex.state === "stale" ? "The playlist or its drawings changed since the video was made: make it again to include the changes. " : ""}
          {ex.state === "failed" ? `The video could not be made: ${ex.error}. ` : ""}
          The video puts the clips back to back, each after a title card with its note, and stops for 4 seconds on every drawing made inside a clip. It has no sound.
        </p>
        {err && <p className="error">{err}</p>}
      </div>
      <div className="card">
        <div className="card-head"><h2>Clips in order</h2><span>{items.length} clips, {clock(p.seconds)}</span></div>
        {items.length === 0 && <p className="muted">Empty. Add clips from a match's Clips tab.</p>}
        {items.map((x, i) => (
          <div key={`${x.match_id}-${x.clip_id}-${i}`} className={`event${i === index ? " active" : ""}`} style={{ gridTemplateColumns: "28px minmax(0,1fr) auto" }}>
            <span>{i + 1}</span>
            <span>
              <button className="linkish" onClick={() => play(i)}><b>{x.label}</b></button> <span className="muted">{x.match_title}, {clock(x.start)} to {clock(x.end)}</span>
              <input type="text" className="note-input" placeholder="Note for this clip" defaultValue={x.note} maxLength={500}
                onBlur={(e) => { if (e.target.value !== x.note) void save(items.map((y, j) => (j === i ? { ...y, note: e.target.value } : y))); }} />
            </span>
            <span className="row" style={{ gap: 4 }}>
              <button className="btn small" aria-label="Move up" disabled={i === 0} onClick={() => moveItem(i, -1)}>↑</button>
              <button className="btn small" aria-label="Move down" disabled={i === items.length - 1} onClick={() => moveItem(i, 1)}>↓</button>
              <button className="btn small" onClick={() => save(items.filter((_, j) => j !== i))}>Remove</button>
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};
