"""Drawings on a paused video frame (telestration): arrows, lines, zones, player highlights,
free pen and text, rendered onto the frame as a picture for the playlist export and download.

Shapes are what the dashboard saves: points from 0 to 1 across the frame (x to the right, y
down), a colour as #rrggbb, and for text the words. The dashboard draws the same shapes as
SVG over the video, so the picture here matches what the coach drew.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

KINDS = ("arrow", "line", "rect", "ellipse", "poly", "highlight", "pen", "text", "label")
DEFAULT_COLOR = "#ffd43b"


def color_bgr(c: str | None) -> tuple[int, int, int]:
    c = (c or DEFAULT_COLOR).lstrip("#")
    if len(c) != 6:
        c = DEFAULT_COLOR.lstrip("#")
    try:
        r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except ValueError:
        r, g, b = 255, 212, 59
    return b, g, r


def clean_shapes(shapes) -> list[dict]:
    """Keep only well-formed shapes, with points clipped to the frame (input comes from a browser)."""
    out = []
    for s in shapes or []:
        if not isinstance(s, dict) or s.get("kind") not in KINDS:
            continue
        pts = []
        for p in (s.get("points") or [])[:400]:
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append([round(min(1.2, max(-0.2, x)), 4), round(min(1.2, max(-0.2, y)), 4)])
        need = {"arrow": 2, "line": 2, "rect": 2, "ellipse": 2, "poly": 3, "highlight": 1, "pen": 2, "text": 1, "label": 1}[s["kind"]]
        if len(pts) < need:
            continue
        shape = {"kind": s["kind"], "points": pts, "color": str(s.get("color") or DEFAULT_COLOR)[:9]}
        if s["kind"] in ("text", "label"):
            shape["text"] = str(s.get("text") or "")[:120]
            if not shape["text"].strip():
                continue
        if s.get("track") is not None:  # tied to a tracked player: follows them while the video plays
            try:
                shape["track"] = int(s["track"])
            except (TypeError, ValueError):
                pass
        if s["kind"] == "label":
            shape["speed"] = bool(s.get("speed"))
        if s.get("dashed"):
            shape["dashed"] = True
        if s["kind"] == "highlight":
            try:
                shape["r"] = round(min(0.2, max(0.005, float(s.get("r") or 0.03))), 4)
            except (TypeError, ValueError):
                shape["r"] = 0.03
            shape["spot"] = bool(s.get("spot"))
        out.append(shape)
    return out[:200]


def _dashed(img, p0, p1, color, th, dash):
    d = math.dist(p0, p1)
    n = max(1, int(d // (dash * 2)))
    for i in range(n + 1):
        a = i * 2 * dash / max(d, 1e-6)
        b = min(1.0, (i * 2 + 1) * dash / max(d, 1e-6))
        if a >= 1:
            break
        q0 = (int(p0[0] + (p1[0] - p0[0]) * a), int(p0[1] + (p1[1] - p0[1]) * a))
        q1 = (int(p0[0] + (p1[0] - p0[0]) * b), int(p0[1] + (p1[1] - p0[1]) * b))
        cv2.line(img, q0, q1, color, th, cv2.LINE_AA)


def render(frame: np.ndarray, shapes: list[dict], title: str | None = None) -> np.ndarray:
    """The frame with the shapes drawn on it (a copy)."""
    img = frame.copy()
    h, w = img.shape[:2]
    th = max(2, round(w / 320))
    px = lambda p: (int(round(p[0] * w)), int(round(p[1] * h)))  # noqa: E731

    # spotlights first: darken everything but the highlighted players
    spots = [s for s in shapes if s["kind"] == "highlight" and s.get("spot")]
    if spots:
        mask = np.zeros((h, w), np.uint8)
        for s in spots:
            c = px(s["points"][0])
            r = int(s.get("r", 0.03) * w)
            cv2.ellipse(mask, (c[0], c[1] - r // 2), (int(r * 1.1), int(r * 2.2)), 0, 0, 360, 255, -1)
        dark = (img * 0.45).astype(np.uint8)
        img = np.where(mask[..., None] > 0, img, dark)

    overlay = img.copy()
    fills = False
    for s in shapes:
        if s["kind"] in ("rect", "ellipse", "poly"):
            col = color_bgr(s.get("color"))
            pts = [px(p) for p in s["points"]]
            if s["kind"] == "rect":
                cv2.rectangle(overlay, pts[0], pts[1], col, -1)
            elif s["kind"] == "ellipse":
                c = ((pts[0][0] + pts[1][0]) // 2, (pts[0][1] + pts[1][1]) // 2)
                ax = (abs(pts[1][0] - pts[0][0]) // 2, abs(pts[1][1] - pts[0][1]) // 2)
                cv2.ellipse(overlay, c, ax, 0, 0, 360, col, -1, cv2.LINE_AA)
            else:
                cv2.fillPoly(overlay, [np.array(pts, np.int32)], col, cv2.LINE_AA)
            fills = True
    if fills:
        img = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)

    for s in shapes:
        col = color_bgr(s.get("color"))
        pts = [px(p) for p in s["points"]]
        k = s["kind"]
        if k == "rect":
            cv2.rectangle(img, pts[0], pts[1], col, th, cv2.LINE_AA)
        elif k == "ellipse":
            c = ((pts[0][0] + pts[1][0]) // 2, (pts[0][1] + pts[1][1]) // 2)
            ax = (abs(pts[1][0] - pts[0][0]) // 2, abs(pts[1][1] - pts[0][1]) // 2)
            cv2.ellipse(img, c, ax, 0, 0, 360, col, th, cv2.LINE_AA)
        elif k == "poly":
            cv2.polylines(img, [np.array(pts, np.int32)], True, col, th, cv2.LINE_AA)
        elif k in ("line", "arrow"):
            p0, p1 = pts[0], pts[-1]
            if s.get("dashed"):
                _dashed(img, p0, p1, col, th + 1, th * 5)
            else:
                cv2.line(img, p0, p1, col, th + 1, cv2.LINE_AA)
            if k == "arrow":
                a = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                size = th * 7
                head = np.array(
                    [p1, (int(p1[0] - size * math.cos(a - 0.45)), int(p1[1] - size * math.sin(a - 0.45))),
                     (int(p1[0] - size * math.cos(a + 0.45)), int(p1[1] - size * math.sin(a + 0.45)))], np.int32)  # fmt: skip
                cv2.fillPoly(img, [head], col, cv2.LINE_AA)
        elif k == "pen":
            cv2.polylines(img, [np.array(pts, np.int32)], False, col, th + 1, cv2.LINE_AA)
        elif k == "highlight":
            c = pts[0]
            r = int(s.get("r", 0.03) * w)
            cv2.ellipse(img, (c[0], c[1]), (r, max(3, r // 3)), 0, 0, 360, col, th + 1, cv2.LINE_AA)
        elif k == "text":
            _label(img, s.get("text", ""), pts[0], col, w)
        elif k == "label":  # a tag above a player's head: a ring at the feet, the words above
            c = pts[0]
            r = int(0.02 * w)
            cv2.ellipse(img, c, (r, max(3, r // 3)), 0, 0, 360, col, th, cv2.LINE_AA)
            _label(img, s.get("text", ""), (c[0] - r, c[1] - int(0.09 * h)), col, w)
    if title:
        _label(img, title, (int(0.02 * w), int(0.06 * h)), (255, 255, 255), w, box=(20, 20, 20))
    return img


def _label(img, text: str, at, col, w: int, box=None):
    scale = max(0.5, w / 1600)
    thick = max(1, round(scale * 2))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(at[0]), int(at[1])
    pad = int(6 * scale)
    bg = box or (20, 20, 20)
    cv2.rectangle(img, (x - pad, y - tht - pad), (x + tw + pad, y + base + pad // 2), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def frame_at(video: str | Path, t: float) -> np.ndarray | None:
    """The video frame at `t` seconds."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
        ok, frame = cap.read()
        if not ok:  # past the end: the last frame
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
            ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()
