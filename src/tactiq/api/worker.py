"""Background processing of uploaded matches.

The API runs one worker thread inside its own process by default, which is all a laptop needs.
In Docker a separate `tactiq worker` container takes jobs from the same PostgreSQL table, so a
long video never blocks the web server. Kafka or a task queue can replace the table later
without touching the pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import traceback
from pathlib import Path

from . import db

log = logging.getLogger(__name__)


# Light mode for small CPU hosts such as a free Hugging Face Space. Both are off unless set.
#   TACTIQ_MAX_SECONDS  analyse only the first N seconds of an upload
#   TACTIQ_TARGET_FPS   keep every k-th frame so the clip runs at about this rate or less
LIGHT_ENV = ("TACTIQ_MAX_SECONDS", "TACTIQ_TARGET_FPS")


def _env_float(name: str) -> float | None:
    v = os.environ.get(name, "").strip()
    return float(v) if v else None


def _env_int(name: str) -> int | None:
    v = os.environ.get(name, "").strip()
    return int(v) if v else None


def light_copy(
    src, dest, target_fps: float | None, max_seconds: float | None, max_width: int | None = None
) -> tuple[object, int, float, float]:
    """A shorter, lower-frame-rate and, with `max_width`, narrower copy of `src` for a small CPU.

    Returns (path, stride, fps of the copy, scale). A calibration clicked on the original is
    moved onto the copy by `light_calibration`: frame numbers divided by `stride`, pixel
    positions multiplied by `scale`. With nothing to change, `src` itself comes back with
    stride 1 and scale 1.
    """
    import math
    from pathlib import Path

    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, math.ceil(fps / target_fps - 1e-9)) if target_fps else 1
    keep = int(max_seconds * fps) if max_seconds else 0
    scale = max_width / w if max_width and w > max_width else 1.0
    if stride == 1 and scale == 1.0 and (not keep or (total and total <= keep)):
        cap.release()
        return Path(src), 1, fps, 1.0
    size = (round(w * scale / 2) * 2, round(h * scale / 2) * 2) if scale != 1.0 else (w, h)
    dest = Path(dest)
    out = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, size)
    i = 0
    while True:
        if keep and i >= keep:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            out.write(frame if size == (w, h) else cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    out.release()
    return dest, stride, fps / stride, size[0] / w


def light_calibration(calibration: dict, stride: int, scale: float = 1.0) -> dict:
    """A calibration moved onto a light copy: 1-based frame numbers onto a copy that keeps every
    `stride`-th frame, and pixel positions onto a copy resized by `scale`."""
    if stride == 1 and scale == 1.0:
        return calibration
    cal = json.loads(json.dumps(calibration))
    for k in cal.get("keyframes", []):
        k["frame"] = 1 + (int(k.get("frame", 1)) - 1) // stride
        if scale != 1.0:
            k["points"] = {n: [x * scale, y * scale] for n, (x, y) in k.get("points", {}).items()}
    if scale != 1.0 and cal.get("image_size"):
        cal["image_size"] = [round(v * scale) for v in cal["image_size"]]
    return cal


def _score_args(score: dict) -> dict:
    goals = score.get("goals")
    return {
        "goals": [(float(sec), int(t)) for sec, t in goals] if goals else None,
        "score_start": tuple(score.get("start") or (0, 0)),
    }


def vision_config():
    from ..vision.tracking import VisionConfig

    cfg = VisionConfig()
    cfg.detector = os.environ.get("TACTIQ_DETECTOR", cfg.detector)
    cfg.device = os.environ.get("TACTIQ_DEVICE", cfg.device)
    if os.environ.get("TACTIQ_IMGSZ"):
        cfg.imgsz = int(os.environ["TACTIQ_IMGSZ"])
    return cfg


def summary_of(result: dict) -> dict:
    """The few numbers the match list shows."""
    teams = result["match"]["teams"]
    return {
        "headline": result["report"].get("headline"),
        "writer": result["report"].get("writer"),
        "minutes": result["match"].get("minutes"),
        "possession": [teams[t].get("possession_pct") for t in ("0", "1")],
        "formations": [teams[t].get("formation") for t in ("0", "1")],
        "insights": len(result.get("insights", [])),
        "events": len(result.get("events", [])),
        "players_tracked": len((result.get("live") or {}).get("tracks", [])) or len(result["match"].get("physical", [])),
        "distance_km": [round((teams[t].get("distance_m") or 0) / 1000, 1) for t in ("0", "1")],
        "pass_accuracy": [(teams[t].get("passing") or {}).get("completion_pct") for t in ("0", "1")],
        "shots": (result.get("source") or {}).get("shots"),
        "clips": len(result.get("clips", [])),
        "coach_tools": 1,  # this analysis has clips, pressing and build-up
    }


def process(match_id: int) -> None:
    """Run one claimed match to the end and record the outcome."""
    from .. import pipeline

    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            return
        folder, kind, names = m.folder(), m.kind, (m.team0, m.team1)
        video, calibration = m.video, m.calibration
        half_time_s, max_frames = m.half_time_s, m.max_frames
        score = m.score or {}
        job = m.job

    last = [0.0]
    started = time.monotonic()
    stage_s: dict[str, float] = {}
    current = ["starting", started]

    def progress(stage: str, frac: float) -> None:
        t = time.monotonic()
        if stage != current[0]:  # time spent in each stage, kept in the summary
            stage_s[current[0]] = round(stage_s.get(current[0], 0.0) + t - current[1], 1)
            current[0], current[1] = stage, t
        if frac in (0.0, 1.0) or t - last[0] > 1.0:  # at most one write a second
            last[0] = t
            if db.status_of(match_id) != "processing":  # stopped from the dashboard
                raise Stopped()
            db.update(match_id, stage=stage, progress=float(frac))

    run = folder / "run"
    if job == "analysis":
        return _analysis_only(match_id, run, names, half_time_s, score, progress, started)
    try:
        if kind == "demo":
            raise ValueError("the demo match has been removed")
        if not video:
            raise ValueError("no video uploaded")
        from ..vision.pitch_model import default_pitch_weights

        # the pitch is always found by the model, shot by shot; there is no manual marking
        pitch_weights = default_pitch_weights()
        if not pitch_weights:
            raise ValueError("the pitch model is not installed on this server (models/nbjw)")
        source, stride = folder / video, 1
        target_fps, max_seconds = _env_float("TACTIQ_TARGET_FPS"), _env_float("TACTIQ_MAX_SECONDS")
        max_width = _env_int("TACTIQ_MAX_WIDTH")
        if target_fps or max_seconds or max_width:
            progress("preparing", 0.0)
            source, stride, _, scale = light_copy(source, folder / "light.mp4", target_fps, max_seconds, max_width)
            if max_frames:
                max_frames = max(1, max_frames // stride)
        calibration = auto_pitch(source, pitch_weights, max_frames, progress)
        cal_path = folder / "calibration.json"
        cal_path.write_text(json.dumps(calibration))
        result = pipeline.run(
            source,
            run,
            calibration=cal_path,
            cfg=vision_config(),
            names=names,
            half_time_s=half_time_s,
            max_frames=max_frames,
            **_score_args(score),
            progress=progress,
            audio_from=folder / video,  # the sound of the upload (a light copy has none)
        )
        stage_s[current[0]] = round(stage_s.get(current[0], 0.0) + time.monotonic() - current[1], 1)
        summary = {**summary_of(result), "processing_s": round(time.monotonic() - started, 1), "stage_s": stage_s}
        db.update(match_id, status="done", stage="done", progress=1.0, summary=summary, error=None, job=None)
    except Stopped:
        log.info("match %s stopped", match_id)
    except Exception as e:  # the match is marked failed; the worker carries on
        log.error("match %s failed: %s", match_id, traceback.format_exc())
        db.update(match_id, status="failed", error=f"{type(e).__name__}: {e}"[:2000], job=None)


def _analysis_only(match_id: int, run: Path, names, half_time_s, score: dict, progress, started: float) -> None:
    """Run the analysis and the PDF again from the tracking files the match already has: new
    measures for an old match in seconds, without tracking the video again."""
    from ..analysis import match as match_mod
    from ..report import pdf as pdf_mod

    try:
        if not (run / "pitch.csv").exists():
            raise ValueError("this match has no tracking files yet; press Analyse to run it from the video")
        progress("analysis", 0.0)
        result = match_mod.analyse(run, names=names, half_time_s=half_time_s, writer="auto", **_score_args(score))
        progress("report", 0.0)
        pdf_mod.build(result, run / "report.pdf")
        with db.session() as s:
            m = s.get(db.Match, match_id)
            old = dict(m.summary or {}) if m is not None else {}
        summary = {**old, **summary_of(result), "analysis_updated_s": round(time.monotonic() - started, 1)}
        db.update(match_id, status="done", stage="done", progress=1.0, summary=summary, error=None, job=None)
    except Stopped:
        log.info("match %s stopped", match_id)
    except Exception as e:
        log.error("match %s analysis failed: %s", match_id, traceback.format_exc())
        # the earlier analysis is still there: keep showing it, with the reason the update failed
        status = "done" if (run / "match.json").exists() else "failed"
        db.update(match_id, status=status, stage=status, progress=1.0 if status == "done" else 0.0,
                  error=f"Updating the analysis failed: {type(e).__name__}: {e}"[:2000], job=None)


def _seconds(source, max_frames: int | None) -> float:
    import cv2

    cap = cv2.VideoCapture(str(source))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 25.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return (min(n, max_frames) if max_frames else n) / fps


_PITCH_MODELS: dict = {}


def auto_pitch(source, weights: str, max_frames: int | None, progress) -> dict:
    """A calibration from the pitch keypoint model, made on the copy that will be tracked."""
    from ..vision.pitch_model import PitchModel, auto_calibration, every_s_for

    progress("finding the pitch", 0.0)
    every = _env_float("TACTIQ_PITCH_EVERY_S") or every_s_for(weights)
    if not _env_float("TACTIQ_PITCH_EVERY_S") and os.environ.get("TACTIQ_FLOW", "1") == "0" and _seconds(source, max_frames) <= 180:
        every = min(every, 1.0)  # without optical flow, short clips read the pitch every second
    # the models stay loaded between matches: loading the SoccerNet pair takes 15 to 20 s each time
    model = _PITCH_MODELS.get(weights)
    if model is None:
        model = _PITCH_MODELS[weights] = PitchModel(weights)
    if getattr(model, "used", None) is not None:
        model.used = dict.fromkeys(model.used, 0)
    cal = auto_calibration(
        source, model, every_s=every, max_frames=max_frames, progress=lambda f: progress("finding the pitch", f)
    )
    if getattr(model, "used", None):  # which model gave each sampled frame: Haitam's YOLO or the SoccerNet fallback
        cal.setdefault("fit", {})["models_used"] = dict(model.used)
    return cal


def run_once() -> bool:
    match_id = db.claim_next()
    if match_id is None:
        return False
    process(match_id)
    return True


class Stopped(Exception):
    """The match was stopped while it ran."""


def run_forever(poll: float = 2.0, stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    log.info("worker started on %s", db.database_url().split("@")[-1])
    n = db.fail_interrupted("stopped: the server restarted while it ran; press Analyse again")
    if n:
        log.info("%s interrupted match(es) marked as stopped", n)
    while not stop.is_set():
        try:
            busy = run_once()
        except Exception:
            log.exception("worker loop error")
            busy = False
        if not busy:
            stop.wait(poll)


def start_thread(poll: float = 1.0) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    t = threading.Thread(target=run_forever, kwargs={"poll": poll, "stop": stop}, name="tactiq-worker", daemon=True)
    t.start()
    return t, stop
