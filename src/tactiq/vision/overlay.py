"""Pieces of the video report that need positions on the pitch, vendored from BALDCRO's
`match_video`: the minimap drawn into the annotated video, heatmaps, pitch control (nearest
player, once a second), the replay format the dashboard plays back, per-team running totals,
and draft labels (every Nth frame with the detector's boxes, as YOLO txt and COCO json) so
uncertain frames can be reviewed and fed back into training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detectors
from .calibration import LENGTH, WIDTH

TEAM_BGR = ((246, 130, 59), (22, 115, 249), (163, 163, 163))  # TEAM_COLOURS in tracking.py, as BGR
BALL_BGR = (21, 204, 250)
HEAT_BINS = (21, 14)  # 5 m cells on a 105 x 68 pitch


# --------------------------------------------------------------------------- draft labels


def yolo_lines(boxes: detectors.Boxes, width: int, height: int) -> list[str]:
    """`class cx cy w h`, normalised to the image and clipped to it."""
    out = []
    for (x1, y1, x2, y2), k in zip(boxes.xyxy, boxes.kind, strict=True):
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            continue
        out.append(
            f"{int(k)} {(x1 + w / 2) / width:.6f} {(y1 + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}"
        )
    return out


class DraftLabels:
    """Writes a detector's boxes as a dataset to review and retrain on.

    Layout: `images/*.jpg`, `labels/*.txt` (YOLO), `data.yaml`, `annotations.coco.json`.
    Classes are BALDCRO's four kinds, in `detectors.KINDS` order. The labels are drafts:
    nobody has checked them, so review them before training on them.
    """

    def __init__(self, out: str | Path, every: int = 25, prefix: str = "clip", write_image=None):
        self.out = Path(out)
        (self.out / "images").mkdir(parents=True, exist_ok=True)
        (self.out / "labels").mkdir(parents=True, exist_ok=True)
        self.every, self.prefix = max(1, int(every)), prefix
        self._write = write_image
        self.images: list[dict] = []
        self.annotations: list[dict] = []
        self.detector = ""

    def _imwrite(self, path: Path, image: np.ndarray) -> None:
        if self._write is not None:
            self._write(path, image)
            return
        import cv2

        cv2.imwrite(str(path), image)

    def add(self, frame_no: int, image: np.ndarray, boxes: detectors.Boxes) -> bool:
        if (frame_no - 1) % self.every:
            return False
        h, w = image.shape[:2]
        name = f"{self.prefix}_{frame_no:06d}"
        self._imwrite(self.out / "images" / f"{name}.jpg", image)
        (self.out / "labels" / f"{name}.txt").write_text("\n".join(yolo_lines(boxes, w, h)) + "\n")
        image_id = len(self.images) + 1
        self.images.append(
            {"id": image_id, "file_name": f"images/{name}.jpg", "width": w, "height": h, "frame": frame_no}
        )
        for (x1, y1, x2, y2), k, conf, lab in zip(
            boxes.xyxy, boxes.kind, boxes.confidence, boxes.label, strict=True
        ):
            x1, x2 = (float(v) for v in np.clip([x1, x2], 0, w))
            y1, y2 = (float(v) for v in np.clip([y1, y2], 0, h))
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                continue
            self.annotations.append(
                {
                    "id": len(self.annotations) + 1,
                    "image_id": image_id,
                    "category_id": int(k) + 1,  # COCO ids start at 1
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                    "area": round((x2 - x1) * (y2 - y1), 1),
                    "iscrowd": 0,
                    "score": round(float(conf), 4),
                    "attributes": {"model_label": str(lab), "draft": True},
                }
            )
        return True

    def close(self) -> dict:
        names = "\n".join(f"  {i}: {k}" for i, k in enumerate(detectors.KINDS))
        (self.out / "data.yaml").write_text(
            f"# Draft labels from BALDCRO ({self.detector or 'detector'}). Review before training.\n"
            f"path: .\ntrain: images\nval: images\nnames:\n{names}\n"
        )
        coco = {
            "info": {
                "description": "BALDCRO draft labels: model output, not checked by a person",
                "detector": self.detector,
            },
            "categories": [
                {"id": i + 1, "name": k, "supercategory": "football"} for i, k in enumerate(detectors.KINDS)
            ],
            "images": self.images,
            "annotations": self.annotations,
        }
        (self.out / "annotations.coco.json").write_text(json.dumps(coco))
        per_kind = pd.Series([a["category_id"] - 1 for a in self.annotations], dtype=int).value_counts()
        return {
            "folder": str(self.out),
            "images": len(self.images),
            "boxes": len(self.annotations),
            "boxes_per_class": {detectors.KINDS[int(k)]: int(v) for k, v in per_kind.items()},
        }


# --------------------------------------------------------------------------- minimap


def draw_minimap(
    canvas: np.ndarray,
    xy: np.ndarray,
    teams: np.ndarray,
    ball: np.ndarray | None = None,
    width_px: int = 210,
    margin: int = 12,
) -> np.ndarray:
    """A small pitch in the bottom-right corner with a square per player. Numpy only.

    `xy` is in calibration metres (x along the pitch, y from the far touchline down), which
    is also how the camera sees the pitch, so the map reads the same way as the picture.
    """
    H, W = canvas.shape[:2]
    scale = width_px / LENGTH
    mh, mw = int(round(WIDTH * scale)), width_px
    y0, x0 = H - mh - margin, W - mw - margin
    if y0 < 0 or x0 < 0:
        return canvas
    roi = canvas[y0 : y0 + mh, x0 : x0 + mw]
    roi[:] = (roi * 0.35 + np.array([40, 110, 40]) * 0.65).astype(canvas.dtype)  # see-through green
    white = np.array([235, 235, 235], canvas.dtype)
    roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1] = white, white, white, white
    roi[:, mw // 2] = white

    def dot(x, y, colour, r):
        cx, cy = int(round(x * scale)), int(round(y * scale))
        if 0 <= cx < mw and 0 <= cy < mh:
            roi[max(0, cy - r) : cy + r + 1, max(0, cx - r) : cx + r + 1] = colour

    for (x, y), t in zip(np.asarray(xy, float).reshape(-1, 2), np.asarray(teams, int), strict=True):
        if np.isfinite(x) and np.isfinite(y):
            dot(x, y, TEAM_BGR[t if t in (0, 1) else 2], 2)
    if ball is not None and np.isfinite(ball).all():
        dot(ball[0], ball[1], BALL_BGR, 1)
    return canvas


# --------------------------------------------------------------------------- report


def _positions(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    pos = pd.read_csv(folder / "pitch.csv").rename(columns={"x_m": "x", "y_m": "y"})
    teams = pd.read_csv(folder / "teams.csv")
    pos = pos.merge(teams[["track_id", "team"]], on="track_id", how="left")
    pos["team"] = pos["team"].where(pos["team"].isin([0, 1]), -1).astype(int)
    from ..tactics.metrics import in_bounds

    pos = pos[in_bounds(pos["x"].to_numpy(), pos["y"].to_numpy())]
    ball = None
    if (folder / "ball.csv").exists():
        ball = pd.read_csv(folder / "ball.csv").rename(columns={"x_m": "x", "y_m": "y"})
    return pos, ball


def heatmaps(pos: pd.DataFrame, bins: tuple[int, int] = HEAT_BINS) -> dict:
    """Share of each team's player-frames in each 5 m cell (rows from the far touchline down)."""
    out = {}
    for team in (0, 1):
        p = pos[pos["team"] == team]
        h, _, _ = np.histogram2d(p["y"], p["x"], bins=(bins[1], bins[0]), range=[[0, WIDTH], [0, LENGTH]])
        out[str(team)] = np.round(h / max(h.sum(), 1), 4).tolist()
    return out


def pitch_control(pos: pd.DataFrame, fps: float, per_second: int = 1, nx: int = 42) -> dict:
    """Each team's share of the pitch by nearest player, sampled once a second."""
    ny = int(round(nx * WIDTH / LENGTH))
    gx = (np.arange(nx) + 0.5) * LENGTH / nx
    gy = (np.arange(ny) + 0.5) * WIDTH / ny
    grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    step = max(1, int(round(fps / per_second)))
    shares = []
    p = pos[pos["team"].isin([0, 1])]
    for f in range(int(p["frame"].min()), int(p["frame"].max()) + 1, step) if len(p) else []:
        g = p[p["frame"] == f]
        if (g["team"] == 0).sum() < 3 or (g["team"] == 1).sum() < 3:
            continue  # too few players in shot to say who controls what
        pts = g[["x", "y"]].to_numpy(float)
        owner = g["team"].to_numpy()[((grid[:, None, :] - pts[None]) ** 2).sum(-1).argmin(1)]
        shares.append(float((owner == 0).mean() * 100))
    return {
        "frames": len(shares),
        "team0_share_pct": round(float(np.mean(shares)), 1) if shares else None,
        "note": "of the pitch area between the players in shot, by nearest player; off-camera players are missing",
    }


def replay_json(
    pos: pd.DataFrame,
    ball: pd.DataFrame | None,
    fps: float,
    out_fps: int = 5,
    names: tuple[str, str] = ("Team 0", "Team 1"),
) -> dict:
    """The Tracking page's replay format: frames of [ball x,y, team 0 players, team 1 players]."""
    from ..tactics import metrics as video_tactics

    step = max(1, int(round(fps / out_fps)))
    p = pos[pos["team"].isin([0, 1])].copy()
    flip = not video_tactics.attacking_right(p, 0) if len(p) else False
    if flip:  # the page draws team 0 ("home") attacking left to right
        p["x"] = LENGTH - p["x"]
        p["y"] = WIDTH - p["y"]
    p["y"] = WIDTH - p["y"]  # the page has y up
    ids = {t: sorted(p.loc[p["team"] == t, "track_id"].unique()) for t in (0, 1)}
    frames_idx = list(range(int(p["frame"].min()), int(p["frame"].max()) + 1, step)) if len(p) else []
    by = {f: g for f, g in p[p["frame"].isin(frames_idx)].groupby("frame")}
    b = None
    if ball is not None and len(ball):
        b = ball.set_index("frame")[["x", "y"]].astype(float)
        if flip:
            b["x"] = LENGTH - b["x"]
            b["y"] = WIDTH - b["y"]
        b["y"] = WIDTH - b["y"]
    frames = []
    for f in frames_idx:
        g = by.get(f)
        row: list = [None, None]
        if b is not None and f in b.index:
            bx, by_ = b.loc[f]
            row = [round(float(bx), 1), round(float(by_), 1)]
        loc = (
            {}
            if g is None
            else {
                int(t): (round(float(x), 1), round(float(y), 1))
                for t, x, y in g[["track_id", "x", "y"]].itertuples(index=False)
            }
        )
        for t in (0, 1):
            for tid in ids[t]:
                row += list(loc.get(int(tid), (None, None)))
        frames.append(row)
    return {
        "fps": round(fps / step, 2),
        "pitch_m": [LENGTH, WIDTH],
        "period": 1,
        "start_minute": 0.0,
        "teams": {
            side: {
                "name": names[t],
                "players": [{"id": str(i), "name": f"Track {i}", "number": None} for i in ids[t]],
            }
            for side, t in (("home", 0), ("away", 1))
        },
        "columns": "ball, then team 0 players, then team 1 players, as x,y pairs",
        "frames": frames,
    }


def _team_totals(phys: list[dict]) -> dict:
    df = pd.DataFrame(phys)
    if df.empty:
        return {}
    out = {}
    for t, g in df[df["team"].isin([0, 1])].groupby("team"):
        out[str(int(t))] = {
            "tracks": int(len(g)),
            "distance_m": round(float(g["distance_m"].sum()), 1),
            "hsr_m": round(float(g["hsr_m"].sum()), 1),
            "sprint_m": round(float(g["sprint_m"].sum()), 1),
            "sprints": int(g["sprints"].sum()),
            "top_speed_kmh": float(g["top_speed_kmh"].max()),
        }
    return out
