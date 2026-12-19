"""Video in, match analysis out: tracking, then analysis, then the PDF.

    run("match.mp4", "runs/match", calibration="cal.json")

writes runs/match/ with the tracking tables, `annotated.mp4` (H.264 when ffmpeg is installed, so
browsers can play it), `match.json` and `report.pdf`.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from .analysis import match as match_mod
from .vision.tracking import VisionConfig, track

log = logging.getLogger(__name__)


def browser_video(path: Path, audio_from: str | Path | None = None) -> Path:
    """Re-encode OpenCV's mp4v output to H.264 so it plays in a browser, with the sound of
    `audio_from` (the uploaded match: OpenCV writes pictures only). Both start at the first frame,
    so the sound stays in sync. No-op without ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not path.exists():
        return path
    tmp = path.with_name(path.stem + ".h264.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(path)]
    if audio_from and Path(audio_from).exists():
        # "?": a match uploaded without sound is fine
        cmd += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        cmd += ["-an"]
    r = subprocess.run(
        cmd + ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
        capture_output=True,
        check=False,
    )
    if r.returncode == 0 and tmp.exists():
        tmp.replace(path)
    else:
        log.warning("ffmpeg could not re-encode %s: %s", path, r.stderr.decode()[-300:])
        tmp.unlink(missing_ok=True)
    return path


def run(
    video: str | Path,
    out: str | Path,
    calibration: str | Path | None,
    cfg: VisionConfig | None = None,
    names: tuple[str, str] | None = None,
    half_time_s: float | None = None,
    goals: list[tuple[float, int]] | None = None,
    score_start: tuple[int, int] = (0, 0),
    writer: str = "auto",
    max_frames: int | None = None,
    progress: Callable[[str, float], None] | None = None,
    pdf: bool = True,
    audio_from: str | Path | None = None,
) -> dict:
    """The whole chain. `progress(stage, fraction)` is called along the way."""
    out = Path(out)
    say = progress or (lambda stage, f: None)
    if calibration is None:
        raise ValueError(
            "a calibration is needed to put players on the pitch: click at least 4 pitch landmarks "
            "on a frame in the dashboard, or pass a calibration JSON"
        )
    say("tracking", 0.0)
    track(
        video,
        out,
        cfg or VisionConfig(),
        max_frames=max_frames,
        homography=calibration,
        minimap=True,
        progress=lambda n, total: say("tracking", min(0.99, n / total) if total else 0.5),
    )
    if not (out / "pitch.csv").exists():
        raise ValueError(
            "no players were tracked on the pitch: the detector found nobody in this clip, or the "
            "calibration points do not match the camera view. Try a clip from a wide broadcast camera "
            "and check the clicked landmarks"
        )
    say("encoding video", 0.0)
    sound = audio_from or video
    browser_video(out / "annotated.mp4", sound)
    if (out / "match-view.mp4").exists():
        browser_video(out / "match-view.mp4", sound)
    say("analysis", 0.0)
    result = match_mod.analyse(
        out, names=names, half_time_s=half_time_s, writer=writer, goals=goals, score_start=score_start
    )
    if pdf:
        say("report", 0.0)
        from .report import pdf as pdf_mod

        pdf_mod.build(result, out / "report.pdf")
    say("done", 1.0)
    return result
