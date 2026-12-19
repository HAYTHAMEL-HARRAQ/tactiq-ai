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

TEAM_BGR = ((232, 155, 63), (51, 115, 238), (163, 163, 163))  # TEAM_COLOURS in tracking.py, as BGR
BALL_BGR = (21, 204, 250)
# the dashboard's look, as BGR: navy page, real pitch green, mown stripe, white lines, ball-trail yellow
PANEL_BGR, PITCH_BGR, STRIPE_BGR = (26, 15, 10), (50, 85, 27), (56, 95, 31)
CHALK_BGR, GOLD_BGR, INK_BGR = (205, 212, 206), (21, 204, 250), (245, 237, 232)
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


def _flat_pitch(width: int) -> tuple[np.ndarray, float, float]:
    """A flat top-down pitch, `width` pixels wide, with mown stripes and chalk lines. Returns
    the image, the pixels per metre and the margin in pixels."""
    import cv2

    pad = 0.035 * width
    s = (width - 2 * pad) / LENGTH
    h = int(round(WIDTH * s + 2 * pad))
    img = np.empty((h, width, 3), np.uint8)
    img[:] = PITCH_BGR
    for i in range(12):
        if i % 2:
            x0, x1 = int(pad + i * LENGTH / 12 * s), int(pad + (i + 1) * LENGTH / 12 * s)
            img[int(pad) : int(h - pad), x0:x1] = STRIPE_BGR

    def p(x, y):
        return int(round(pad + x * s)), int(round(pad + y * s))

    t = max(1, width // 500)
    aa = cv2.LINE_AA
    cv2.rectangle(img, p(0, 0), p(LENGTH, WIDTH), CHALK_BGR, t, aa)
    cv2.line(img, p(LENGTH / 2, 0), p(LENGTH / 2, WIDTH), CHALK_BGR, t, aa)
    cv2.circle(img, p(LENGTH / 2, WIDTH / 2), int(round(9.15 * s)), CHALK_BGR, t, aa)
    cy = WIDTH / 2
    for x0, sg in ((0.0, 1), (LENGTH, -1)):
        cv2.rectangle(img, p(x0, cy - 20.16), p(x0 + sg * 16.5, cy + 20.16), CHALK_BGR, t, aa)
        cv2.rectangle(img, p(x0, cy - 9.16), p(x0 + sg * 5.5, cy + 9.16), CHALK_BGR, t, aa)
        cv2.circle(img, p(x0 + sg * 11, cy), t + 2, CHALK_BGR, -1, aa)
    return img, s, pad


def pitch_panel(
    width: int,
    xy: np.ndarray,
    teams: np.ndarray,
    ids=None,
    ball: np.ndarray | None = None,
    trail: list | None = None,
    tilt: float = 0.16,
    label: str = "2D pitch, same moment",
    note: str | None = None,
) -> np.ndarray:
    """The same moment on a dark, slightly tilted pitch, as wide as the video: a dot per player
    in team colours with its track number, the ball, and the ball's path over the last second.
    Stacked under the broadcast, it makes the exported video read like the dashboard."""
    import cv2

    flat, s, pad = _flat_pitch(width)
    fh = flat.shape[0]
    ph = int(round(fh * 0.66))
    src = np.float32([[0, 0], [width, 0], [width, fh], [0, fh]])
    inset = tilt * width
    dst = np.float32([[inset, 0], [width - inset, 0], [width, ph], [0, ph]])
    m = cv2.getPerspectiveTransform(src, dst)
    panel = cv2.warpPerspective(flat, m, (width, ph), borderValue=PANEL_BGR)

    def to_px(pts):
        q = np.asarray(pts, float).reshape(-1, 2)
        flat_px = np.c_[pad + q[:, 0] * s, pad + q[:, 1] * s].astype(np.float32)
        return cv2.perspectiveTransform(flat_px[None], m)[0]

    aa = cv2.LINE_AA
    r = max(4, width // 150)
    font = 0.32 * max(1.0, width / 900)
    if trail:
        pts = [b for b in trail if b is not None and np.isfinite(b).all()]
        if len(pts) >= 2:
            cv2.polylines(panel, [to_px(pts).astype(np.int32)], False, GOLD_BGR, max(1, r // 3), aa)
    xy = np.asarray(xy, float).reshape(-1, 2)
    teams = np.asarray(teams, int).reshape(-1)
    ids = list(ids) if ids is not None else [None] * len(xy)
    ok = np.isfinite(xy).all(axis=1)
    if ok.any():
        px = to_px(xy[ok])
        # far players first, so near ones are drawn on top
        for j in np.argsort(px[:, 1]):
            u, v = int(px[j, 0]), int(px[j, 1])
            k = int(teams[ok][j])
            colour = TEAM_BGR[k if k in (0, 1) else 2]
            cv2.circle(panel, (u, v), r + 1, PANEL_BGR, -1, aa)
            cv2.circle(panel, (u, v), r, colour, -1, aa)
            tid = np.asarray(ids, dtype=object)[ok][j]
            if tid is not None:
                cv2.putText(panel, str(tid), (u + r + 2, v - r), cv2.FONT_HERSHEY_SIMPLEX, font, INK_BGR, 1, aa)
    if ball is not None and np.isfinite(ball).all():
        u, v = to_px(ball)[0].astype(int)
        cv2.circle(panel, (int(u), int(v)), max(3, r - 2), PANEL_BGR, -1, aa)
        cv2.circle(panel, (int(u), int(v)), max(2, r - 3), INK_BGR, -1, aa)
    if note:  # no tactical view in this shot: dim the pitch and say why
        panel = (panel * 0.35 + np.array(PANEL_BGR) * 0.65).astype(np.uint8)
        scale = font * 2.2
        (tw, th), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(panel, note, ((width - tw) // 2, (ph + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, INK_BGR, 2, aa)
    if label:
        cv2.putText(panel, label.upper(), (int(0.02 * width), int(0.06 * ph) + 8), cv2.FONT_HERSHEY_SIMPLEX,
                    font * 1.1, GOLD_BGR, 1, aa)
    return panel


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


PASS_EVENTS = {"progressive_pass", "long_pass"}  # already in the log as passes


def _attacks_right(p: pd.DataFrame, team: int) -> bool:
    out = p[p["team"].isin([0, 1])]
    t = out.loc[out["team"] == team, "x"].mean()
    o = out.loc[out["team"] != team, "x"].mean()
    return bool(t < o) if np.isfinite(t) and np.isfinite(o) else team == 0


def live_json(
    pos: pd.DataFrame,
    ball: pd.DataFrame | None,
    fps: float,
    passes: list[dict] | None = None,
    events: list[dict] | None = None,
    out_fps: float | None = None,
    actions: dict | None = None,
    shots: list[dict] | None = None,
    keepers: list[int] | None = None,
    spotted: list[dict] | None = None,
) -> dict:
    """The synced match view: positions as the camera sees them (not mirrored by half), a few
    times a second, with the event log on the same clock.

    `frames[i]` is the moment `first_frame + i * step` of the video: `[ball x, ball y, then for
    each player in view: index into tracks, x, y]`, in metres with y from the far touchline.
    The video time of a frame is `(frame - 1) / video_fps`, as frames are counted from 1.
    """
    if pos.empty:
        return {"frames": [], "tracks": [], "log": []}
    lo, hi = int(pos["frame"].min()), int(pos["frame"].max())
    seconds = (hi - lo + 1) / fps
    out_fps = out_fps or (10.0 if seconds <= 900 else 5.0)
    step = max(1, int(round(fps / out_fps)))
    seen = pos.groupby("track_id").size()
    keep = seen[seen >= max(3, fps / 2)].index  # half a second or more: drops flickers
    p = pos[pos["track_id"].isin(keep)]
    team = p.groupby("track_id")["team"].agg(lambda s: int(s.mode().iat[0]))
    gk = {int(k) for k in keepers or []}
    tracks = [{"id": int(t), "team": int(team[t]), **({"keeper": True} if int(t) in gk else {})} for t in sorted(team.index)]
    index = {t["id"]: i for i, t in enumerate(tracks)}
    attack_right = {str(t): _attacks_right(p, t) for t in (0, 1)}
    idx = list(range(lo, hi + 1, step))
    by = {f: g for f, g in p[p["frame"].isin(idx)].groupby("frame")}
    b = ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].astype(float) if ball is not None and len(ball) else None
    frames = []
    for f in idx:
        row: list = [None, None]
        if b is not None and f in b.index:
            bx, by_ = b.loc[f]
            row = [round(float(bx), 1), round(float(by_), 1)]
        g = by.get(f)
        if g is not None:
            for t, x, y in g[["track_id", "x", "y"]].itertuples(index=False):
                row += [index[int(t)], round(float(x), 1), round(float(y), 1)]
        frames.append(row)

    def clock(frame: int) -> str:
        s = (frame - lo) / fps
        return f"{int(s // 60)}:{int(s % 60):02d}"

    a = actions or {}
    overtook = {int(o["frame"]): o for o in a.get("overtaking_passes", [])}
    log = []

    def add(f, team, kind, text, **extra):
        f = int(f)
        log.append({"frame": f, "t": round((f - lo) / fps, 2), "clock": clock(f), "team": team, "kind": kind, "text": text, **extra})

    for ps in passes or []:
        f = int(ps["frame"])
        length = ps.get("length_m")
        far = f", {length:.0f} m" if isinstance(length, (int, float)) else ""
        if ps.get("complete"):
            text = f"#{ps['from_id']} to #{ps['to_id']}{far}" + (", forward" if ps.get("progressive") else "")
            o = overtook.get(f)
            if o:
                near = o.get("nearest_opponent_m")
                text += f", packing {o['overtaken']} (opponent{'s' if o['overtaken'] != 1 else ''} taken out)"
                text += f", nearest {near:.0f} m away" if isinstance(near, (int, float)) else ""
            kind = "Pass"
        else:
            text = f"#{ps['from_id']}, lost{far}"
            kind = "Pass lost"
        o = overtook.get(f) if ps.get("complete") else None
        log.append({"frame": f, "t": round((f - lo) / fps, 2), "clock": clock(f), "team": int(ps["team"]),
                    "kind": kind, "text": text, "length_m": length, "overtaken": o["overtaken"] if o else 0})
    labels = {
        "interception": "Interception", "regain": "Regain", "high_regain": "High regain", "counter": "Counter",
        "box_entry": "Box entry", "long_possession": "Long spell", "shot": "Shot", "goal": "Goal",
    }  # fmt: skip
    for sh in a.get("shots", []):
        what = "unblocked, on goal" if sh.get("on_goal_unblocked") else sh.get("outcome", "")
        add(sh["frame"], int(sh["team"]), "Goal" if sh.get("outcome") == "goal" else "Shot", f"#{sh['track_id']}, {what}")
    for d in a.get("drives", []):
        add(d["frame"], int(d["team"]), "Drive past the line",
            f"#{d['track_id']} passes {d['opponents_passed']} opponents ({d['defenders_passed']} defender"
            f"{'s' if d['defenders_passed'] != 1 else ''}), {d['avg_speed_kmh']:.0f} km/h on average, peak {d['peak_speed_kmh']:.0f}")
    for h in a.get("high_impact", []):
        add(h["frame"], int(h["team"]), "High-impact action",
            f"#{h['track_id']} carries {h['carry_m']:.0f} m in {h['carry_s']:.0f} s, then a shot ({h['shot_outcome']})")
    for r in a.get("recoveries", []):
        add(r["frame"], int(r["team"]), "Recovery",
            f"#{r['track_id']}: {r['opponents_ahead']} opponents ahead, {r['team_mates_ahead']} team-mates"
            + (", advantageous" if r.get("advantageous") else ""), advantageous=bool(r.get("advantageous")))
    for run in a.get("high_intensity_runs", []):
        add(run["frame"], int(run["team"]), "High-intensity run",
            f"#{run['track_id']} runs {run['distance_m']:.0f} m, top {run['top_speed_kmh']:.0f} km/h", distance_m=run["distance_m"])
    after = int(round(5 * fps))
    for x in a.get("losses", []):
        add(int(x["frame"]) + after, int(x["team"]), "After the loss", f"{x['team_m']:.0f} m run by the team in 5 s", team_m=x["team_m"])
    for p in a.get("possessions", []):
        if p.get("end_frame") is None:
            continue
        add(p["end_frame"], int(p["team"]), "Possession", f"{p['players']} player{'s' if p['players'] != 1 else ''}, "
            f"ended {p['end_reason']}" + (", dangerous" if p.get("dangerous") else ""), players=p["players"], dangerous=bool(p.get("dangerous")))
    model_kind = {"Pass": "Spotted pass", "Drive": "Carry", "Throw In": "Throw-in", "High Pass": "High pass",
                  "Ball Player Block": "Block", "Player Successful Tackle": "Tackle", "Free Kick": "Free kick"}
    for e in spotted or []:  # the action model; its shots come in with the shots above
        if e["label"] == "Shot" or not lo <= int(e["frame"]) <= hi:
            continue
        add(e["frame"], e.get("team"), model_kind.get(e["label"], e["label"]),
            f"spotted by the action model ({round(100 * e['score'])}%)", source="model")
    covered = PASS_EVENTS | {"regain", "high_regain"}  # these come in above as recoveries
    for e in events or []:
        if e.get("type") in covered or e.get("frame") is None:
            continue
        f = int(e["frame"])
        log.append({"frame": f, "t": round((f - lo) / fps, 2), "clock": clock(f), "team": e.get("team"),
                    "kind": labels.get(e["type"], str(e["type"]).replace("_", " ").capitalize()), "text": e.get("text", "")})
    log.sort(key=lambda r: r["frame"])
    hull = [r for r in a.get("hull_series", []) if lo <= r[0] <= hi]
    return {
        "video_fps": round(float(fps), 3),
        "first_frame": lo,
        "step": step,
        "fps": round(fps / step, 3),
        "seconds": round(seconds, 2),
        "tracks": tracks,
        "frames": frames,
        "log": log,
        "hull": hull,
        # camera shots of the whole video (frames counted from 1): the page dims the 2D pitch
        # outside the wide ones and says why
        # which way each team attacks in this clip, as the camera sees it: the defensive lines,
        # cover shadows and passing lanes on the page are drawn from it
        "attack_right": attack_right,
        "shots": [{"start": int(x["start"]), "end": int(x["end"]), "kind": x["kind"]} for x in shots or []],
    }
