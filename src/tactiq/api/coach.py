"""Coach tools on the API: the clip library (tags, comments, your own clips), playlists and
their video export, drawings on paused frames, and the opponent scouting report.

Clips themselves come from the analysis (`match.json`); everything a coach adds lives in the
database, keyed by match and clip id, so running an analysis again keeps it.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..analysis import clips as clips_mod
from . import db

router = APIRouter(prefix="/api")


# --------------------------------------------------------------------------- helpers


def _match(match_id: int) -> db.Match:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            raise HTTPException(404, "no such match")
        return m


def _analysis(m: db.Match) -> dict | None:
    path = m.folder() / "run" / "match.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    from .app import with_numbers

    return with_numbers(data, path.parent)


def _video(match_id: int) -> Path | None:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            return None
    p = m.folder() / "run" / "annotated.mp4"
    return p if p.exists() else None


def _auto_clips(m: db.Match, a: dict | None) -> list[dict]:
    if not a:
        return []
    if "clips" in a:
        return a["clips"]
    live = a.get("live") or {}  # analyses from before the clip library: what their actions allow
    fps = float(live.get("video_fps") or (a.get("source") or {}).get("fps") or 25.0)
    lo = int(live.get("first_frame") or 1)
    hi = lo + int(float(live.get("seconds") or (a.get("match") or {}).get("seconds") or 0) * fps)
    return clips_mod.build(a.get("match") or {}, fps, lo, max(lo, hi))


def _notes(match_id: int) -> list[db.ClipNote]:
    with db.session() as s:
        return list(s.scalars(select(db.ClipNote).where(db.ClipNote.match_id == match_id)).all())


def _custom(n: db.ClipNote) -> dict:
    coded = bool(n.code)
    return {
        "id": n.clip_id,
        "type": f"code:{n.code}" if coded else "mine",
        "label": n.label or n.code or "Marked by you",
        "group": "Coded" if coded else "Mine",
        "code": n.code,
        "player": n.player,
        "team": n.team,
        "frame": None,
        "t": n.start,
        "start": n.start,
        "end": n.end,
        "text": n.label or "Marked by you",
        "x": None,
        "y": None,
        "half": None,
        "third": None,
        "players": [n.player] if n.player is not None else [],
    }


def match_clips(match_id: int) -> dict:
    m = _match(match_id)
    a = _analysis(m)
    clips = [dict(c) for c in _auto_clips(m, a)]
    notes = {n.clip_id: n for n in _notes(match_id)}
    clips += [_custom(n) for n in notes.values() if n.custom]
    for c in clips:
        n = notes.get(c["id"])
        c["tags"] = (n.tags or []) if n else []
        c["comment"] = (n.comment or "") if n else ""
    nums = ((a or {}).get("numbers") or {}).get("numbers") or {}
    for c in clips:
        c["numbers"] = [nums.get(str(p)) for p in c.get("players") or []]
    clips.sort(key=lambda c: (c["start"] or 0, c["type"]))
    return {
        "clips": clips,
        "types": clips_mod.type_list(clips),
        "groups": clips_mod.GROUPS,
        "tags": all_tags(),
        "complete": bool(a and "clips" in a),
    }


def all_tags() -> list[str]:
    with db.session() as s:
        rows = s.scalars(select(db.ClipNote.tags)).all()
    seen: dict[str, int] = {}
    for tags in rows:
        for t in tags or []:
            seen[t] = seen.get(t, 0) + 1
    return [t for t, _ in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0].lower()))]


def _clean_tags(tags: list[str] | None) -> list[str]:
    out: list[str] = []
    for t in tags or []:
        t = " ".join(str(t).split())[:40]
        if t and t.lower() not in {x.lower() for x in out}:
            out.append(t)
    return out[:20]


# --------------------------------------------------------------------------- clips


@router.get("/matches/{match_id}/clips")
def get_clips(match_id: int):
    return match_clips(match_id)


class NoteIn(BaseModel):
    tags: list[str] | None = None
    comment: str | None = Field(default=None, max_length=4000)


@router.put("/matches/{match_id}/clips/{clip_id}")
def put_note(match_id: int, clip_id: str, body: NoteIn):
    _match(match_id)
    clip_id = clip_id[:80]
    with db.session() as s, s.begin():
        n = s.scalars(select(db.ClipNote).where(db.ClipNote.match_id == match_id, db.ClipNote.clip_id == clip_id)).first()
        if n is None:
            n = db.ClipNote(match_id=match_id, clip_id=clip_id, custom=False)
            s.add(n)
        if body.tags is not None:
            n.tags = _clean_tags(body.tags)
        if body.comment is not None:
            n.comment = body.comment.strip()
    return {"id": clip_id, "tags": n.tags or [], "comment": n.comment or ""}


class CustomIn(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = Field(default="", max_length=200)
    team: int | None = None
    tags: list[str] | None = None
    comment: str | None = Field(default=None, max_length=4000)
    code: str | None = Field(default=None, max_length=80)
    player: int | None = None


@router.post("/matches/{match_id}/clips", status_code=201)
def add_clip(match_id: int, body: CustomIn):
    _match(match_id)
    if body.end <= body.start or body.end - body.start > 600:
        raise HTTPException(400, "a clip ends after it starts and lasts 10 minutes at most")
    code = " ".join((body.code or "").split())[:80] or None
    with db.session() as s, s.begin():
        n = db.ClipNote(match_id=match_id, clip_id="pending", custom=True, start=round(body.start, 2), end=round(body.end, 2),
                        label=body.label.strip() or code or "Marked by you", team=body.team if body.team in (0, 1) else None,
                        tags=_clean_tags(body.tags), comment=(body.comment or "").strip(), code=code, player=body.player)  # fmt: skip
        s.add(n)
        s.flush()
        n.clip_id = f"{'code' if code else 'mine'}-{n.id}"
        clip = {**_custom(n), "tags": n.tags or [], "comment": n.comment or ""}
    return clip


class ClipEdit(BaseModel):
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, gt=0)
    label: str | None = Field(default=None, max_length=200)
    team: int | None = None
    player: int | None = None
    code: str | None = Field(default=None, max_length=80)
    tags: list[str] | None = None
    comment: str | None = Field(default=None, max_length=4000)


@router.patch("/matches/{match_id}/clips/{clip_id}")
def edit_clip(match_id: int, clip_id: str, body: ClipEdit):
    """Edit an event you coded or a clip you marked: times, name, team, player, tags, comment."""
    fields = body.model_dump(exclude_unset=True)
    with db.session() as s, s.begin():
        n = s.scalars(select(db.ClipNote).where(db.ClipNote.match_id == match_id, db.ClipNote.clip_id == clip_id)).first()
        if n is None or not n.custom:
            raise HTTPException(404, "no such clip of yours (clips from the analysis take tags and comments only)")
        start = fields.get("start", n.start)
        end = fields.get("end", n.end)
        if start is None or end is None or end <= start or end - start > 600:
            raise HTTPException(400, "a clip ends after it starts and lasts 10 minutes at most")
        n.start, n.end = round(start, 2), round(end, 2)
        if "label" in fields and fields["label"] is not None:
            n.label = fields["label"].strip() or n.label
        if "team" in fields:
            n.team = fields["team"] if fields["team"] in (0, 1) else None
        if "player" in fields:
            n.player = fields["player"]
        if "code" in fields and fields["code"]:
            n.code = " ".join(fields["code"].split())[:80]
        if "tags" in fields and fields["tags"] is not None:
            n.tags = _clean_tags(fields["tags"])
        if "comment" in fields and fields["comment"] is not None:
            n.comment = fields["comment"].strip()
        clip = {**_custom(n), "tags": n.tags or [], "comment": n.comment or ""}
    return clip


@router.get("/matches/{match_id}/events.csv")
def events_csv(match_id: int):
    """Every clip of the match, coded and found, with tags and comments, as a spreadsheet."""
    m = _match(match_id)
    data = match_clips(match_id)
    names = {0: m.team0, 1: m.team1}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["start_s", "end_s", "moment_s", "group", "event", "team", "player", "half", "third", "x_m", "y_m", "tags", "comment", "detail"])
    for c in data["clips"]:
        shown = [n for n in c.get("numbers") or [] if n is not None]
        w.writerow([c["start"], c["end"], c.get("t"), c.get("group"), c.get("label"), names.get(c.get("team"), ""),
                    f"#{shown[0]}" if shown else "", c.get("half") or "", c.get("third") or "", c.get("x") if c.get("x") is not None else "",
                    c.get("y") if c.get("y") is not None else "", "; ".join(c.get("tags") or []), c.get("comment") or "", c.get("text") or ""])  # fmt: skip
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="tactiq-{match_id}-events.csv"'})


# --------------------------------------------------------------------------- the code window

DEFAULT_CODES = [
    {"code": "Shot", "key": "s", "before": 6, "after": 3, "mode": "instant", "color": "#ffd43b"},
    {"code": "Goal", "key": "g", "before": 10, "after": 5, "mode": "instant", "color": "#22d37f"},
    {"code": "Ball lost", "key": "l", "before": 4, "after": 4, "mode": "instant", "color": "#ff5c5c"},
    {"code": "Ball won", "key": "w", "before": 3, "after": 5, "mode": "instant", "color": "#4dabf7"},
    {"code": "Press", "key": "p", "before": 3, "after": 5, "mode": "instant", "color": "#ff922b"},
    {"code": "Counter", "key": "c", "before": 2, "after": 8, "mode": "instant", "color": "#cc5de8"},
    {"code": "Cross", "key": "x", "before": 4, "after": 3, "mode": "instant", "color": "#94d82d"},
    {"code": "Set piece", "key": "f", "before": 2, "after": 10, "mode": "instant", "color": "#adb5bd"},
    {"code": "Foul", "key": "o", "before": 4, "after": 2, "mode": "instant", "color": "#f06595"},
    {"code": "Possession", "key": "a", "before": 0, "after": 0, "mode": "span", "color": "#15aabf"},
]


def _clean_codes(codes) -> list[dict]:
    out, keys = [], set()
    for c in codes or []:
        if not isinstance(c, dict):
            continue
        name = " ".join(str(c.get("code") or "").split())[:40]
        if not name or name.lower() in {x["code"].lower() for x in out}:
            continue
        key = str(c.get("key") or "").lower()[:1]
        if not key.isalnum() or key in keys or key in "012":
            key = ""
        keys.add(key)
        try:
            before = min(60.0, max(0.0, float(c.get("before", 4))))
            after = min(60.0, max(0.0, float(c.get("after", 4))))
        except (TypeError, ValueError):
            before, after = 4.0, 4.0
        color = str(c.get("color") or "#ffd43b")[:9]
        out.append({"code": name, "key": key, "before": before, "after": after,
                    "mode": "span" if c.get("mode") == "span" else "instant", "color": color})  # fmt: skip
    return out[:40]


@router.get("/code-window")
def get_codes():
    with db.session() as s:
        row = s.get(db.Setting, "code_window")
        return {"buttons": (row.value if row is not None and row.value else DEFAULT_CODES)}


class CodesIn(BaseModel):
    buttons: list[dict]


@router.put("/code-window")
def put_codes(body: CodesIn):
    codes = _clean_codes(body.buttons)
    if not codes:
        raise HTTPException(400, "keep at least one button")
    with db.session() as s, s.begin():
        row = s.get(db.Setting, "code_window")
        if row is None:
            s.add(db.Setting(key="code_window", value=codes))
        else:
            row.value = codes
    return {"buttons": codes}


# --------------------------------------------------------------------------- players in the picture


@router.get("/matches/{match_id}/video-tracks")
def video_tracks(match_id: int):
    """Where each tracked player is in the video picture, with speed estimates: player labels,
    speed labels and drawings that follow a player."""
    from ..analysis import video_tracks as vt

    m = _match(match_id)
    run = m.folder() / "run"
    if not (run / "tracks.txt").exists():
        raise HTTPException(404, "this match has no tracking yet")
    return vt.cached(run)


@router.delete("/matches/{match_id}/clips/{clip_id}", status_code=204)
def delete_clip(match_id: int, clip_id: str):
    """Deletes a clip you marked; for a clip from the analysis, clears your tags and comment."""
    with db.session() as s, s.begin():
        n = s.scalars(select(db.ClipNote).where(db.ClipNote.match_id == match_id, db.ClipNote.clip_id == clip_id)).first()
        if n is not None:
            s.delete(n)
    return Response(status_code=204)


# --------------------------------------------------------------------------- playlists


class Item(BaseModel):
    match_id: int
    clip_id: str = Field(max_length=80)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=500)


class PlaylistIn(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    items: list[Item] | None = None


def _titles(ids: set[int]) -> dict[int, str]:
    if not ids:
        return {}
    with db.session() as s:
        return {m.id: m.title for m in s.scalars(select(db.Match).where(db.Match.id.in_(ids))).all()}


def _playlist_public(p: db.Playlist) -> dict:
    out = p.public()
    titles = _titles({int(i["match_id"]) for i in out["items"]})
    out["items"] = [{**i, "match_title": titles[int(i["match_id"])]} for i in out["items"] if int(i["match_id"]) in titles]
    out["export"] = _export_state(p.id, out["items"])
    return out


def _playlist(pid: int) -> db.Playlist:
    with db.session() as s:
        p = s.get(db.Playlist, pid)
        if p is None:
            raise HTTPException(404, "no such playlist")
        return p


@router.get("/playlists")
def list_playlists():
    with db.session() as s:
        rows = s.scalars(select(db.Playlist).order_by(db.Playlist.updated_at.desc())).all()
    return [_playlist_public(p) for p in rows]


@router.post("/playlists", status_code=201)
def create_playlist(body: PlaylistIn):
    with db.session() as s, s.begin():
        p = db.Playlist(name=(body.name or "").strip() or "New playlist", items=[i.model_dump() for i in body.items or []])
        s.add(p)
        s.flush()
        pid = p.id
    return _playlist_public(_playlist(pid))


@router.get("/playlists/{pid}")
def get_playlist(pid: int):
    return _playlist_public(_playlist(pid))


@router.patch("/playlists/{pid}")
def edit_playlist(pid: int, body: PlaylistIn):
    with db.session() as s, s.begin():
        p = s.get(db.Playlist, pid)
        if p is None:
            raise HTTPException(404, "no such playlist")
        if body.name is not None:
            p.name = body.name.strip() or p.name
        if body.items is not None:
            if len(body.items) > 300:
                raise HTTPException(400, "a playlist holds 300 clips at most")
            p.items = [i.model_dump() for i in body.items]
    return _playlist_public(_playlist(pid))


@router.delete("/playlists/{pid}", status_code=204)
def delete_playlist(pid: int):
    with db.session() as s, s.begin():
        p = s.get(db.Playlist, pid)
        if p is not None:
            s.delete(p)
    (db.data_dir() / "playlists" / f"{pid}.mp4").unlink(missing_ok=True)
    return Response(status_code=204)


@router.get("/playlists/{pid}/export.csv")
def playlist_csv(pid: int):
    p = _playlist_public(_playlist(pid))
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["#", "match", "clip", "start_s", "end_s", "note"])
    for i, it in enumerate(p["items"], 1):
        w.writerow([i, it.get("match_title"), it.get("label"), it["start"], it["end"], it.get("note", "")])
    name = "".join(ch if ch.isalnum() else "-" for ch in p["name"]).strip("-") or "playlist"
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})


_EXPORTS: dict[int, dict] = {}
_LOCK = threading.Lock()


def _drawings_of(match_id: int) -> list[dict]:
    with db.session() as s:
        return [d.public() for d in s.scalars(select(db.Drawing).where(db.Drawing.match_id == match_id)).all()]


def _export_key(items: list[dict]) -> str:
    draw = {int(i["match_id"]): _drawings_of(int(i["match_id"])) for i in items}
    raw = json.dumps([items, draw], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _export_path(pid: int) -> Path:
    d = db.data_dir() / "playlists"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{pid}.mp4"


def _export_state(pid: int, items: list[dict]) -> dict:
    with _LOCK:
        job = dict(_EXPORTS.get(pid) or {})
    path = _export_path(pid)
    meta = path.with_suffix(".json")
    if job.get("state") == "working":
        return {"state": "working", "progress": job.get("progress", 0.0)}
    if path.exists() and meta.exists():
        try:
            fresh = json.loads(meta.read_text()).get("key") == _export_key(items)
        except ValueError:
            fresh = False
        return {"state": "ready" if fresh else "stale", "progress": 1.0, "size_mb": round(path.stat().st_size / 1e6, 1)}
    if job.get("state") == "failed":
        return {"state": "failed", "error": job.get("error")}
    return {"state": "none"}


@router.post("/playlists/{pid}/export", status_code=202)
def start_export(pid: int):
    from ..report import playlist_video

    p = _playlist_public(_playlist(pid))
    if not p["items"]:
        raise HTTPException(400, "the playlist is empty")
    with _LOCK:
        if (_EXPORTS.get(pid) or {}).get("state") == "working":
            return {"state": "working"}
        _EXPORTS[pid] = {"state": "working", "progress": 0.0}
    items = p["items"]
    key = _export_key(items)

    def run():
        path = _export_path(pid)
        tmp = path.with_name(f"{pid}.part.mp4")

        def prog(f: float):
            with _LOCK:
                _EXPORTS[pid] = {"state": "working", "progress": round(f, 3)}

        try:
            playlist_video.export(items, _video, _drawings_of, tmp, title=p["name"], progress=prog)
            tmp.replace(path)
            path.with_suffix(".json").write_text(json.dumps({"key": key}))
            with _LOCK:
                _EXPORTS.pop(pid, None)
        except Exception as e:  # shown on the page
            tmp.unlink(missing_ok=True)
            with _LOCK:
                _EXPORTS[pid] = {"state": "failed", "error": f"{type(e).__name__}: {e}"[:500]}

    threading.Thread(target=run, daemon=True, name=f"export-{pid}").start()
    return {"state": "working"}


@router.get("/playlists/{pid}/export.mp4")
def download_export(pid: int):
    p = _playlist(pid)
    path = _export_path(pid)
    if not path.exists():
        raise HTTPException(404, "not exported yet")
    name = "".join(ch if ch.isalnum() else "-" for ch in p.name).strip("-") or "playlist"
    return FileResponse(path, media_type="video/mp4", filename=f"{name}.mp4")


# --------------------------------------------------------------------------- drawings


class DrawingIn(BaseModel):
    hold_s: float | None = Field(default=None, ge=0, le=30)
    t: float | None = Field(default=None, ge=0)
    title: str | None = Field(default=None, max_length=200)
    shapes: list[dict] | None = None
    clip_id: str | None = Field(default=None, max_length=80)


@router.get("/matches/{match_id}/drawings")
def list_drawings(match_id: int):
    _match(match_id)
    return sorted(_drawings_of(match_id), key=lambda d: d["t"])


@router.post("/matches/{match_id}/drawings", status_code=201)
def add_drawing(match_id: int, body: DrawingIn):
    from ..report import drawing

    _match(match_id)
    shapes = drawing.clean_shapes(body.shapes)
    if body.t is None or not shapes:
        raise HTTPException(400, "a drawing needs a time and at least one shape")
    with db.session() as s, s.begin():
        d = db.Drawing(match_id=match_id, t=round(body.t, 3), title=(body.title or "").strip(), shapes=shapes, clip_id=body.clip_id,
                       hold_s=body.hold_s or None)  # fmt: skip
        s.add(d)
        s.flush()
        out = d.public()
    return out


@router.patch("/matches/{match_id}/drawings/{did}")
def edit_drawing(match_id: int, did: int, body: DrawingIn):
    from ..report import drawing

    with db.session() as s, s.begin():
        d = s.get(db.Drawing, did)
        if d is None or d.match_id != match_id:
            raise HTTPException(404, "no such drawing")
        if body.title is not None:
            d.title = body.title.strip()
        if body.shapes is not None:
            shapes = drawing.clean_shapes(body.shapes)
            if not shapes:
                raise HTTPException(400, "a drawing needs at least one shape")
            d.shapes = shapes
        if body.t is not None:
            d.t = round(body.t, 3)
        if "hold_s" in body.model_fields_set:
            d.hold_s = body.hold_s or None
        out = d.public()
    return out


@router.delete("/matches/{match_id}/drawings/{did}", status_code=204)
def delete_drawing(match_id: int, did: int):
    with db.session() as s, s.begin():
        d = s.get(db.Drawing, did)
        if d is not None and d.match_id == match_id:
            s.delete(d)
    return Response(status_code=204)


@router.get("/matches/{match_id}/drawings/{did}.png")
def drawing_png(match_id: int, did: int):
    from ..report import drawing

    with db.session() as s:
        d = s.get(db.Drawing, did)
        if d is None or d.match_id != match_id:
            raise HTTPException(404, "no such drawing")
        data = d.public()
    video = _video(match_id)
    frame = drawing.frame_at(video, data["t"]) if video else None
    if frame is None:
        raise HTTPException(404, "the match video is not there")
    img = drawing.render(frame, drawing.clean_shapes(data["shapes"]), data["title"] or None)
    ok, png = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(500, "could not draw the picture")
    return Response(png.tobytes(), media_type="image/png",
                    headers={"Content-Disposition": f'inline; filename="tactiq-{match_id}-drawing-{did}.png"'})  # fmt: skip


def delete_for_match(match_id: int) -> None:
    """Clip notes and drawings go with their match; playlists drop its clips on their own."""
    with db.session() as s, s.begin():
        for model in (db.ClipNote, db.Drawing):
            for row in s.scalars(select(model).where(model.match_id == match_id)).all():
                s.delete(row)


# --------------------------------------------------------------------------- scouting


def _done_matches() -> list[db.Match]:
    with db.session() as s:
        return list(s.scalars(select(db.Match).where(db.Match.status == "done").order_by(db.Match.id.desc())).all())


@router.get("/scouting/teams")
def scouting_teams():
    """Team names across analysed matches, with the matches each played in. Default shirt
    names are listed too, so matches can be picked before teams are named."""
    teams: dict[str, dict] = {}
    for m in _done_matches():
        for side, name in ((0, m.team0), (1, m.team1)):
            key = " ".join((name or "").split()).lower()
            if not key:
                continue
            t = teams.setdefault(key, {"name": " ".join(name.split()), "matches": []})
            t["matches"].append({"match_id": m.id, "title": m.title, "team": side, "opponent": m.team1 if side == 0 else m.team0,
                                 "date": m.created_at.isoformat() if m.created_at else None,
                                 "coach_tools": bool((m.summary or {}).get("coach_tools"))})  # fmt: skip
    generic = {"light shirts", "dark shirts"}
    return sorted(teams.values(), key=lambda t: (t["name"].lower() in generic, -len(t["matches"]), t["name"].lower()))


def _picks(matches: str) -> list[tuple[int, int]]:
    out = []
    for part in (matches or "").split(","):
        if not part.strip():
            continue
        try:
            mid, side = part.split(":")
            out.append((int(mid), int(side)))
        except ValueError:
            raise HTTPException(400, "matches is a list like 3:0,5:1 (match id : side)") from None
        if out[-1][1] not in (0, 1):
            raise HTTPException(400, "the side is 0 or 1")
    if not out:
        raise HTTPException(400, "pick at least one match")
    return out[:30]


def scouting_report(matches: str, name: str = "") -> dict:
    from ..analysis import scouting

    picks = _picks(matches)
    entries = []
    missing = []
    for mid, side in picks:
        with db.session() as s:
            m = s.get(db.Match, mid)
        a = _analysis(m) if m is not None else None
        if a is None:
            missing.append(mid)
            continue
        entries.append({"analysis": a, "team": side, "match_id": mid, "title": m.title, "opponent": m.team1 if side == 0 else m.team0,
                        "complete": "pressing" in (a.get("match") or {})})  # fmt: skip
    if not entries:
        raise HTTPException(404, "none of those matches has an analysis")
    if not name:
        first = entries[0]
        with db.session() as s:
            m = s.get(db.Match, first["match_id"])
        name = m.team0 if first["team"] == 0 else m.team1
    report = scouting.build(entries, name)
    report["missing"] = missing
    report["needs_update"] = [e["match_id"] for e in entries if not e["complete"]]
    return report


@router.get("/scouting/report")
def get_scouting(matches: str, name: str = ""):
    return scouting_report(matches, name)


@router.get("/scouting/report.pdf")
def scouting_pdf(matches: str, name: str = ""):
    from ..report import pdf

    report = scouting_report(matches, name)
    data = pdf.build_scouting(report)
    fname = "".join(ch if ch.isalnum() else "-" for ch in report["team"]).strip("-") or "team"
    return Response(data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="scouting-{fname}.pdf"'})
