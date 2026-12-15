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

from . import db

log = logging.getLogger(__name__)

DEMO_SECONDS = 180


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
    }


def process(match_id: int) -> None:
    """Run one claimed match to the end and record the outcome."""
    from .. import pipeline
    from ..analysis import match as match_mod
    from ..report import pdf as pdf_mod

    with db.session() as s:
        m = s.get(db.Match, match_id)
        if m is None:
            return
        folder, kind, names = m.folder(), m.kind, (m.team0, m.team1)
        video, calibration = m.video, m.calibration
        half_time_s, max_frames = m.half_time_s, m.max_frames
        score = m.score or {}

    last = [0.0]

    def progress(stage: str, frac: float) -> None:
        t = time.monotonic()
        if frac in (0.0, 1.0) or t - last[0] > 1.0:  # at most one write a second
            last[0] = t
            db.update(match_id, stage=stage, progress=float(frac))

    run = folder / "run"
    try:
        if kind == "demo":
            from .. import synthetic

            progress("simulating", 0.0)
            sim = synthetic.simulate(seconds=DEMO_SECONDS)
            synthetic.as_tracking_folder(sim, run)
            progress("analysis", 0.0)
            result = match_mod.analyse(run, names=names, half_time_s=half_time_s, **_score_args(score))
            progress("report", 0.0)
            pdf_mod.build(result, run / "report.pdf")
        else:
            if not video:
                raise ValueError("no video uploaded")
            if not calibration:
                raise ValueError("calibrate the camera first: click at least 4 pitch landmarks on the first frame")
            cal_path = folder / "calibration.json"
            cal_path.write_text(json.dumps(calibration))
            result = pipeline.run(
                folder / video,
                run,
                calibration=cal_path,
                cfg=vision_config(),
                names=names,
                half_time_s=half_time_s,
                max_frames=max_frames,
                **_score_args(score),
                progress=progress,
            )
        db.update(match_id, status="done", stage="done", progress=1.0, summary=summary_of(result), error=None)
    except Exception as e:  # the match is marked failed; the worker carries on
        log.error("match %s failed: %s", match_id, traceback.format_exc())
        db.update(match_id, status="failed", error=f"{type(e).__name__}: {e}"[:2000])


def run_once() -> bool:
    match_id = db.claim_next()
    if match_id is None:
        return False
    process(match_id)
    return True


def run_forever(poll: float = 2.0, stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    log.info("worker started on %s", db.database_url().split("@")[-1])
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
