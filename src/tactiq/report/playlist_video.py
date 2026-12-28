"""A playlist as one MP4 for the team meeting: the clips back to back, each opened by a short
title card, with any drawing made inside a clip shown as a still for a few seconds at the
moment it was drawn.

Every piece is cut from the match's analysed video (`annotated.mp4`) and re-encoded to the
same size and frame rate, so pieces from different matches join without problems. Sound is
left out, as some videos have none and the pieces must match.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import drawing

SIZE = (1280, 720)
FPS = 25
CARD_S = 1.5
STILL_S = 4.0
MAX_TOTAL_S = 20 * 60


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is not installed on this server")
    return exe


def _fit(img: np.ndarray) -> np.ndarray:
    """Letterbox a picture into the export size."""
    h, w = img.shape[:2]
    s = min(SIZE[0] / w, SIZE[1] / h)
    nw, nh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    out = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    x, y = (SIZE[0] - nw) // 2, (SIZE[1] - nh) // 2
    out[y : y + nh, x : x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def card(lines: list[str]) -> np.ndarray:
    img = np.full((SIZE[1], SIZE[0], 3), (28, 22, 16), np.uint8)
    cv2.rectangle(img, (0, SIZE[1] - 8), (SIZE[0], SIZE[1]), (127, 211, 34), -1)
    y = SIZE[1] // 2 - 30 * (len(lines) - 1)
    for i, text in enumerate(lines):
        scale = 1.3 if i == 0 else 0.8
        thick = 3 if i == 0 else 2
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(img, text, ((SIZE[0] - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255) if i == 0 else (200, 200, 200), thick, cv2.LINE_AA)  # fmt: skip
        y += 70 if i == 0 else 48
    return img


def _still(ffmpeg: str, img: np.ndarray, seconds: float, out: Path) -> None:
    png = out.with_suffix(".png")
    cv2.imwrite(str(png), _fit(img))
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-loop", "1", "-i", str(png), "-t", f"{seconds:.2f}", "-r", str(FPS),
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(out)],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip


def _cut(ffmpeg: str, src: Path, start: float, end: float, out: Path) -> None:
    w, h = SIZE
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={FPS},format=yuv420p"
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(src), "-t", f"{max(0.2, end - start):.3f}",
         "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", str(out)],
        check=True, capture_output=True, timeout=900,
    )  # fmt: skip


def export(
    items: list[dict],
    video_of: Callable[[int], Path | None],
    drawings_of: Callable[[int], list[dict]],
    out: Path,
    title: str = "Playlist",
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Write the playlist to `out`. `items` are playlist entries (match_id, start, end, label,
    note); `video_of(match_id)` is that match's video; `drawings_of(match_id)` its drawings."""
    ffmpeg = _ffmpeg()
    say = progress or (lambda f: None)
    total = sum(max(0.0, float(i["end"]) - float(i["start"])) for i in items)
    if total > MAX_TOTAL_S:
        raise ValueError(f"the playlist is {total / 60:.0f} minutes long; exports stop at {MAX_TOTAL_S // 60} minutes")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts: list[Path] = []
        n = 0

        def part() -> Path:
            nonlocal n
            n += 1
            return tmp / f"p{n:04d}.mp4"

        p = part()
        _still(ffmpeg, card([title, f"{len(items)} clip{'s' if len(items) != 1 else ''}"]), 2.0, p)
        parts.append(p)
        for i, it in enumerate(items):
            src = video_of(int(it["match_id"]))
            if src is None or not Path(src).exists():
                continue
            start, end = float(it["start"]), float(it["end"])
            lines = [f"{i + 1}. {it.get('label') or 'Clip'}"]
            if it.get("note"):
                lines.append(str(it["note"])[:90])
            if it.get("match_title"):
                lines.append(str(it["match_title"])[:90])
            p = part()
            _still(ffmpeg, card(lines), CARD_S, p)
            parts.append(p)
            cuts = sorted((d for d in drawings_of(int(it["match_id"])) if start <= float(d["t"]) <= end), key=lambda d: float(d["t"]))
            at = start
            for d in cuts:
                t = float(d["t"])
                if t - at >= 0.2:
                    p = part()
                    _cut(ffmpeg, src, at, t, p)
                    parts.append(p)
                frame = drawing.frame_at(src, t)
                if frame is not None:
                    p = part()
                    _still(ffmpeg, drawing.render(frame, drawing.clean_shapes(d.get("shapes")), d.get("title") or None), STILL_S, p)
                    parts.append(p)
                at = t
            if end - at >= 0.2:
                p = part()
                _cut(ffmpeg, src, at, end, p)
                parts.append(p)
            say((i + 1) / max(1, len(items)) * 0.95)
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{q.name}'\n" for q in parts))
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)],
            check=True, capture_output=True, timeout=600, cwd=tmp,
        )  # fmt: skip
    say(1.0)
    return out
