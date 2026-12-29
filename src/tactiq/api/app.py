"""The TACTIQ AI web API.

    uvicorn tactiq.api.app:app        # or: tactiq serve

Upload a video, click pitch landmarks on its first frame, start processing, then read the
analysis as JSON, download the PDF or watch the annotated video. The React dashboard in web/
is served from the same address when it has been built.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from sqlalchemy import select

from . import coach, db, worker

VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
FILES = {
    "annotated.mp4": "video/mp4",
    "match-view.mp4": "video/mp4",
    "report.pdf": "application/pdf",
    "match.json": "application/json",
    "pitch.csv": "text/csv",
    "teams.csv": "text/csv",
    "ball.csv": "text/csv",
    "summary.json": "application/json",
}
MAX_UPLOAD_MB = int(os.environ.get("TACTIQ_MAX_UPLOAD_MB", "2048"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    from ..stats import footballdata

    db.engine()
    _remove_demo_matches()
    stop = None
    if os.environ.get("TACTIQ_WORKER", "inline") == "inline":
        _, stop = worker.start_thread()
    fd_stop = footballdata.start_background(db.data_dir(), on_done=lambda: _stats().reload())
    yield
    if stop is not None:
        stop.set()
    if fd_stop is not None:
        fd_stop.set()


app = FastAPI(title="TACTIQ AI", version="0.1.0", lifespan=lifespan)

# The dashboard can be hosted apart from the API (for example on Vercel, with the API on a
# Hugging Face Space). Browsers then need CORS: Vercel addresses and localhost are allowed,
# and $TACTIQ_CORS_ORIGINS (comma-separated) adds others, such as a custom domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("TACTIQ_CORS_ORIGINS", "").split(",") if o.strip()],
    allow_origin_regex=r"https://[a-z0-9-]+\.vercel\.app|http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Detections", "X-Pitch"],
)


# --------------------------------------------------------------------------- helpers


def _get(match_id: int) -> db.Match:
    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            raise HTTPException(404, "no such match")
        return m


def _safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:120]
    return stem or "video.mp4"


def _run_folder(m: db.Match) -> Path:
    return m.folder() / "run"


# --------------------------------------------------------------------------- player and team stats
# Season stats from files only: StatsBomb open data shipped with the package, plus FBref tables
# that you collect yourself and import here. The server never contacts FBref.

STATS_IMPORT_MB = 100


def _stats():
    from ..stats.store import get_store

    return get_store(db.data_dir() / "imports")


@app.get("/api/stats/sources")
def stats_sources():
    return _stats().sources()


@app.get("/api/stats/search")
def stats_search(q: str = "", kind: str = "players", limit: int = 20):
    if kind not in ("players", "teams"):
        raise HTTPException(400, "kind is players or teams")
    return _stats().search(q, kind, max(1, min(limit, 100)))


@app.get("/api/stats/players/{pid}")
def stats_player(pid: str):
    p = _stats().player(pid)
    if p is None:
        raise HTTPException(404, "no player with that name")
    return p


@app.get("/api/stats/teams/{tid}")
def stats_team(tid: str):
    t = _stats().team(tid)
    if t is None:
        raise HTTPException(404, "no team with that name")
    return t


@app.get("/api/football/competitions")
def football_competitions():
    from ..stats import football, footballdata

    return {"competitions": football.competitions(footballdata.load(db.data_dir())),
            "status": footballdata.status(db.data_dir())}


@app.get("/api/football/competitions/{code}")
def football_competition(code: str):
    from ..stats import football, footballdata

    c = football.competition(footballdata.load(db.data_dir()), code)
    if c is None:
        raise HTTPException(404, "no such competition in the football-data.org data")
    return c


@app.get("/api/football/teams/{team_id}")
def football_team(team_id: int):
    from ..stats import football, footballdata

    t = football.team(footballdata.load(db.data_dir()), team_id)
    if t is None:
        raise HTTPException(404, "no such team in the football-data.org data")
    return t


@app.get("/api/football/search")
def football_search(q: str = ""):
    from ..stats import football, footballdata

    return football.search(footballdata.load(db.data_dir()), q)


@app.post("/api/stats/import")
async def stats_import(files: list[UploadFile] = File(...)):
    got, total = [], 0
    for f in files:
        data = await f.read()
        total += len(data)
        if total > STATS_IMPORT_MB * 1024 * 1024:
            raise HTTPException(413, f"imports are limited to {STATS_IMPORT_MB} MB at a time")
        got.append((f.filename or "file.csv", data))
    return _stats().import_files(got)


# --------------------------------------------------------------------------- matches


@app.get("/api/health")
def health():
    from ..vision.pitch_model import default_pitch_weights

    return {"ok": True, "database": db.engine().dialect.name, "auto_pitch": default_pitch_weights() is not None}


@app.get("/api/matches")
def list_matches():
    with db.session() as s:
        rows = s.scalars(select(db.Match).order_by(db.Match.id.desc())).all()
        return [m.public() for m in rows]


@app.post("/api/matches", status_code=201)
async def upload(
    video: UploadFile = File(...),
    title: str = Form(""),
    team0: str = Form("Light shirts"),
    team1: str = Form("Dark shirts"),
    half_time_s: float | None = Form(None),
    max_frames: int | None = Form(None),
    start: bool = Form(True),
):
    """Save the video and queue the analysis straight away; the pitch is found automatically."""
    name = _safe_name(video.filename or "video.mp4")
    if Path(name).suffix.lower() not in VIDEO_TYPES:
        raise HTTPException(400, f"expected a video file ({', '.join(sorted(VIDEO_TYPES))})")
    with db.session() as s, s.begin():
        m = db.Match(
            title=(title or Path(name).stem)[:200],
            team0=team0[:80] or "Light shirts",
            team1=team1[:80] or "Dark shirts",
            half_time_s=half_time_s,
            max_frames=max_frames,
            video=name,
            kind="video",
        )
        s.add(m)
        s.flush()
        match_id = m.id
    dest = _get(match_id).folder() / name
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with dest.open("wb") as f:
        while chunk := await video.read(1 << 20):
            size += len(chunk)
            if size > limit:
                f.close()
                _delete(match_id)
                raise HTTPException(413, f"video is larger than {MAX_UPLOAD_MB} MB")
            f.write(chunk)
    if start:  # queued only once the whole file is on disk, so the worker never reads half a video
        db.update(match_id, status="queued", stage="queued", progress=0.0)
    return _get(match_id).public()


@app.get("/api/matches/{match_id}")
def get_match(match_id: int):
    return _get(match_id).public()


class ScoreIn(BaseModel):
    """The real score, so game state (winning, drawing, losing) does not rest on goal detection."""

    start: tuple[int, int] = (0, 0)
    goals: list[tuple[float, int]] = []

    @field_validator("goals")
    @classmethod
    def _teams(cls, v):
        if any(t not in (0, 1) or s < 0 for s, t in v):
            raise ValueError("each goal is [seconds, team] with team 0 or 1")
        return sorted(v)


class MatchEdit(BaseModel):
    title: str | None = None
    team0: str | None = None
    team1: str | None = None
    half_time_s: float | None = None
    max_frames: int | None = None
    score: ScoreIn | None = None


@app.patch("/api/matches/{match_id}")
def edit_match(match_id: int, body: MatchEdit):
    fields = {k: v for k, v in body.model_dump(exclude_unset=True).items()}
    for k in ("title", "team0", "team1"):
        if k in fields and fields[k] is not None:
            fields[k] = fields[k][:200 if k == "title" else 80]
    db.update(match_id, **fields)
    return _get(match_id).public()


def _remove_demo_matches() -> None:
    """The simulated demo match is gone from the app; clear any left in the database."""
    with db.session() as s:
        ids = s.scalars(select(db.Match.id).where(db.Match.kind == "demo")).all()
    for match_id in ids:
        _delete(match_id)


def _delete(match_id: int) -> None:
    coach.delete_for_match(match_id)
    with db.session() as s, s.begin():
        m = s.get(db.Match, match_id)
        if m is not None:
            s.delete(m)
    shutil.rmtree(db.data_dir() / "matches" / str(match_id), ignore_errors=True)


@app.delete("/api/matches/{match_id}", status_code=204)
def delete_match(match_id: int):
    m = _get(match_id)
    if m.status == "processing":
        raise HTTPException(409, "the match is being processed")
    _delete(match_id)
    return Response(status_code=204)


# --------------------------------------------------------------------------- frames and the pitch check


@app.get("/api/matches/{match_id}/frame.jpg")
def first_frame(match_id: int, t: float = 0.0):
    """A frame of the uploaded video (at `t` seconds) to click landmarks on."""
    import cv2

    m = _get(match_id)
    if not m.video:
        raise HTTPException(404, "this match has no video")
    cap = cv2.VideoCapture(str(m.folder() / m.video))
    if t > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(422, "could not read a frame from the video")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


_DETECTOR = {}
KIND_COLOURS = {0: (60, 200, 60), 1: (0, 200, 255), 2: (40, 40, 230), 3: (255, 255, 255)}  # BGR


def _detector():
    """One detector per process, built the way a run builds it ($TACTIQ_DETECTOR, $TACTIQ_WEIGHTS)."""
    from ..vision import detectors
    from .worker import vision_config

    cfg = vision_config()
    key = (cfg.detector, cfg.weights, cfg.imgsz, cfg.device)
    if key not in _DETECTOR:
        _DETECTOR.clear()
        _DETECTOR[key] = detectors.make(
            cfg.detector, weights=cfg.weights, imgsz=cfg.imgsz, conf=0.25, device=cfg.device
        )
    return _DETECTOR[key]


@app.get("/api/matches/{match_id}/detect.jpg")
def detect_frame(match_id: int, t: float = 0.0):
    """The frame at `t` seconds with the detector's boxes drawn on it. No calibration needed:
    this is for checking what the model sees before running the full analysis."""
    import cv2

    m = _get(match_id)
    if not m.video:
        raise HTTPException(404, "this match has no video")
    cap = cv2.VideoCapture(str(m.folder() / m.video))
    if t > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(422, "could not read a frame at that time")
    try:
        boxes = _detector()(img)
    except Exception as e:
        raise HTTPException(500, f"the detector could not run: {e}") from e
    counts: dict[str, int] = {}
    thick = max(2, img.shape[1] // 640)
    for (x1, y1, x2, y2), c, k, lab in zip(boxes.xyxy, boxes.confidence, boxes.kind, boxes.label, strict=True):
        colour = KIND_COLOURS.get(int(k), (200, 200, 200))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, colour, thick)
        cv2.putText(img, f"{lab} {c:.2f}", (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * thick, colour, max(1, thick // 2), cv2.LINE_AA)
        counts[lab] = counts.get(lab, 0) + 1
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(
        buf.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "X-Detections": json.dumps(counts)},
    )


_PITCH = {}


def _pitch_model():
    """One pitch keypoint model per process, or None when no weights are installed."""
    from ..vision.pitch_model import PitchModel, default_pitch_weights

    weights = default_pitch_weights()
    if weights is None:
        return None
    if weights not in _PITCH:
        _PITCH[weights] = PitchModel(weights)
    return _PITCH[weights]


@app.get("/api/matches/{match_id}/pitch.jpg")
def pitch_frame(match_id: int, t: float = 0.0):
    """The frame at `t` seconds with the pitch keypoints the model found and, through the camera
    they give, the whole pitch drawn back on: how good the automatic mapping is on this clip."""
    import cv2

    from ..vision.calibration import fit_homography as fit
    from ..vision.calibration import reprojection_error as reproj
    from ..vision.pitch_model import draw

    m = _get(match_id)
    if not m.video:
        raise HTTPException(404, "this match has no video")
    model = _pitch_model()
    if model is None:
        raise HTTPException(404, "no pitch model installed: put pitch.pt in models/ (see notebooks/)")
    cap = cv2.VideoCapture(str(m.folder() / m.video))
    if t > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(422, "could not read a frame at that time")
    try:
        pts, pitch, _ = model(img)
        out = draw(img, pts, pitch)
    except Exception as e:
        raise HTTPException(500, f"the pitch model could not run: {e}") from e
    info: dict = {"keypoints": int(len(pts))}
    if len(pts) >= 4:
        h, inl = fit(pts, pitch)
        info["mean_error_m"] = round(reproj(h, pts[inl], pitch[inl]), 2)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(
        buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Pitch": json.dumps(info)}
    )


# --------------------------------------------------------------------------- processing


@app.post("/api/matches/{match_id}/process", status_code=202)
def process(match_id: int):
    m = _get(match_id)
    if m.status in ("queued", "processing"):
        raise HTTPException(409, f"already {m.status}")
    db.update(match_id, status="queued", stage="queued", progress=0.0, error=None, job=None)
    return _get(match_id).public()


@app.post("/api/matches/{match_id}/stop")
def stop(match_id: int):
    """Stop a queued or running analysis; the worker stops at its next progress step."""
    m = _get(match_id)
    if m.status not in ("queued", "processing"):
        raise HTTPException(409, f"not running ({m.status})")
    db.update(match_id, status="failed", stage="stopped", error="stopped by you; press Analyse again to run it")
    return _get(match_id).public()


@app.get("/api/matches/{match_id}/analysis")
def analysis(match_id: int):
    path = _run_folder(_get(match_id)) / "match.json"
    if not path.exists():
        raise HTTPException(404, "not analysed yet")
    return JSONResponse(with_numbers(json.loads(path.read_text()), path.parent))


def with_numbers(data: dict, run: Path) -> dict:
    """An analysis saved before players had display numbers gets them now, from its tracking
    files, with its texts rewritten to the numbers (see analysis/numbers.py)."""
    from ..analysis import numbers

    if data.get("numbers_applied"):
        return data
    nums = numbers.for_folder(run)
    data = numbers.relabel(data, nums["numbers"])
    data["numbers"] = nums
    data["numbers_applied"] = True
    return data


_SOUND: dict = {}


@app.get("/api/matches/{match_id}/sound")
def sound(match_id: int):
    """Whether the analysed video has a sound track (analyses made before Dec 19, 2026 have none)."""
    path = _run_folder(_get(match_id)) / "annotated.mp4"
    if not path.exists():
        return {"sound": None}
    key = (str(path), path.stat().st_mtime)
    if key not in _SOUND:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return {"sound": None}
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                           capture_output=True, check=False, timeout=30)
        _SOUND[key] = bool(r.stdout.strip()) if r.returncode == 0 else None
    return {"sound": _SOUND[key]}


@app.get("/api/matches/{match_id}/files/{name}")
def file(match_id: int, name: str):
    if name not in FILES:
        raise HTTPException(404, "unknown file")
    m = _get(match_id)
    path = _run_folder(m) / name
    if not path.exists():
        raise HTTPException(404, f"{name} is not there yet")
    filename = f"tactiq-{m.id}-{name}" if name == "report.pdf" else None
    return FileResponse(path, media_type=FILES[name], filename=filename)


@app.post("/api/matches/{match_id}/reanalyse", status_code=202)
def reanalyse(match_id: int):
    """Run only the analysis and the PDF again, from the tracking the match already has: new
    measures (clips, pressing, build-up) for an old match without tracking the video again."""
    m = _get(match_id)
    if m.status in ("queued", "processing"):
        raise HTTPException(409, f"already {m.status}")
    if not (_run_folder(m) / "pitch.csv").exists():
        raise HTTPException(409, "this match has no tracking yet; press Analyse to run it from the video")
    db.update(match_id, status="queued", stage="queued", progress=0.0, error=None, job="analysis")
    return _get(match_id).public()


app.include_router(coach.router)


# --------------------------------------------------------------------------- dashboard


def _web_dist() -> Path | None:
    for p in (os.environ.get("TACTIQ_WEB"), Path(__file__).resolve().parents[3] / "web" / "dist", Path("web/dist")):
        if p and (Path(p) / "index.html").exists():
            return Path(p)
    return None


_dist = _web_dist()
if _dist is not None:
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "no such endpoint")
        target = (_dist / path).resolve()
        if path and target.is_file() and _dist in target.parents:
            return FileResponse(target)
        return FileResponse(_dist / "index.html")
else:

    @app.get("/", include_in_schema=False)
    def root():
        return {"tactiq": "API is running; build the dashboard with `make web`, or open /docs"}
