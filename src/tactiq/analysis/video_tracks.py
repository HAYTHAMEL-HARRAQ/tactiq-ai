"""Where each tracked player stands *in the video picture*, a few times a second, with a speed
estimate when the pitch mapping can support one: the data behind player labels, speed labels
and drawings that follow a player while the video plays.

Built from files the tracking already wrote (`tracks.txt` boxes in picture pixels, `pitch.csv`
positions in metres, `teams.csv`, `summary.json`), so matches tracked before this existed get it
too, without tracking again. Positions are the feet (bottom middle of the box) as fractions of
the picture's width and height; times are seconds into `annotated.mp4`, `(frame - 1) / fps`.

**When a speed is shown.** Speed comes from positions in metres, so it is only as good as the
pitch mapping. A label gets a speed only when all of these hold, and otherwise shows the
player alone:

* the camera shot is a wide one (not a close-up, the crowd or a replay), so the pitch is mapped;
* the calibration's mean reprojection error is 1.5 m or less (with a looser fit, metres per
  second are not trustworthy and the match gets no speed labels at all);
* the player has been mapped without a break for at least 1.5 s, and the moment is at least
  0.4 s from either end of that stretch, where the smoothing is least sure;
* the speed is under the 12 m/s cap that marks a tracking glitch.

Speeds are estimates (smoothed over about half a second) and the dashboard labels them so.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MAX_CAL_ERROR_M = 1.5
MIN_STRETCH_S = 1.5
EDGE_S = 0.4
VERSION = 3  # 2: an empty moment for every step with nobody tracked; 3: display numbers


def _video_size(folder: Path, mot: pd.DataFrame) -> tuple[int, int]:
    import cv2

    p = folder / "annotated.mp4"
    if p.exists():
        cap = cv2.VideoCapture(str(p))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w and h:
            return w, h
    # no video: the picture is at least as big as the boxes in it
    return int(max(1, (mot["left"] + mot["w"]).max())), int(max(1, (mot["top"] + mot["h"]).max()))


def build(folder: str | Path, out_fps: float = 10.0) -> dict:
    """The player positions in the picture with speeds, for one tracked folder."""
    from . import match as match_mod
    from ..tactics import metrics

    folder = Path(folder)
    if not (folder / "tracks.txt").exists():
        return {"version": VERSION, "frames": [], "tracks": [], "speed": {"shown": False, "why": "no tracking boxes"}}
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    fps = float(summary.get("frame_rate", 25.0))
    mot = pd.read_csv(folder / "tracks.txt", header=None, names=["frame", "track_id", "left", "top", "w", "h", "conf", "a", "b", "c"])
    mot = mot[["frame", "track_id", "left", "top", "w", "h"]]
    if mot.empty:
        return {"version": VERSION, "frames": [], "tracks": [], "speed": {"shown": False, "why": "no tracking boxes"}}
    width, height = _video_size(folder, mot)

    teams = pd.read_csv(folder / "teams.csv") if (folder / "teams.csv").exists() else pd.DataFrame(columns=["track_id", "team", "role"])
    team_of = dict(zip(teams["track_id"], teams["team"], strict=False))
    role_of = dict(zip(teams["track_id"], teams.get("role", pd.Series(["player"] * len(teams))), strict=False))

    # speed, from the mapped positions
    cal = summary.get("calibration") or {}
    cal_err = cal.get("mean_reprojection_error_m")
    speed_ok = cal_err is None or cal_err <= MAX_CAL_ERROR_M
    why = None if speed_ok else f"the pitch mapping is too loose for speeds (mean error {cal_err:.1f} m, needs 1.5 m or less)"
    wide = None
    shots = summary.get("shots") or []
    if shots:
        wide = np.zeros(int(mot["frame"].max()) + 2, bool)
        for s in shots:
            if s.get("kind") == "wide":
                wide[max(0, int(s["start"])) : int(s["end"]) + 1] = True
    speed: dict[tuple[int, int], float] = {}
    if speed_ok and (folder / "pitch.csv").exists():
        d = match_mod.load_folder(folder)
        pos = d["pos"]
        if len(pos):
            kin = metrics.kinematics(pos, fps)
            kin = kin[kin["team"] >= 0] if "team" in kin else kin
            seg_len = kin.groupby(["track_id", "segment"])["frame"].agg(["min", "max"])
            kin = kin.join(seg_len, on=["track_id", "segment"])
            edge = int(round(EDGE_S * fps))
            good = ((kin["max"] - kin["min"] + 1) >= MIN_STRETCH_S * fps) & (kin["frame"] - kin["min"] >= edge) & (kin["max"] - kin["frame"] >= edge)
            good &= kin["speed"] < metrics.MAX_SPEED - 1e-6
            k = kin[good]
            speed = {(int(f), int(t)): float(v) for f, t, v in zip(k["frame"], k["track_id"], k["speed"], strict=True)}

    # every step of the whole video gets a moment, an empty one where nobody was tracked (a
    # close-up, a replay, another camera, a wide shot with no pitch found), so the dashboard
    # never carries a label from before a cut across it
    step = max(1, int(round(fps / out_fps)))
    last = max(int(mot["frame"].max()), int(summary.get("frames") or 0))
    every = list(range(1, last + 1, step))
    m = mot[mot["frame"].isin(set(every))]
    seen = mot.groupby("track_id").size()
    m = m[m["track_id"].isin(seen[seen >= fps / 2].index)]  # drop flickers
    ids = sorted(int(t) for t in m["track_id"].unique())
    index = {t: i for i, t in enumerate(ids)}
    from .numbers import for_folder

    shown = for_folder(folder)["numbers"]
    tracks = []
    for t in ids:
        tm = team_of.get(t, -1)
        tracks.append({"id": t, "n": shown.get(str(t)), "team": int(tm) if tm in (0, 1) else -1, "role": str(role_of.get(t, "player"))})
    frames = []
    shown = 0
    by = dict(tuple(m.groupby("frame")))
    for f in every:
        row: list = [round((int(f) - 1) / fps, 3)]
        g = by.get(f)
        if g is None:
            frames.append(row)
            continue
        for t, left, top, w, h in g[["track_id", "left", "top", "w", "h"]].itertuples(index=False):
            x = (left + w / 2) / width
            y = (top + h) / height
            v = speed.get((int(f), int(t)))
            if v is not None and wide is not None and not (int(f) < len(wide) and wide[int(f)]):
                v = None
            if v is not None:
                shown += 1
            row += [index[int(t)], round(float(x), 4), round(float(y), 4), round(float(h / height), 4),
                    round(v * 3.6, 1) if v is not None else None]  # fmt: skip
        frames.append(row)
    return {
        "version": VERSION,
        "video_fps": fps,
        "fps": round(fps / step, 3),
        "width": width,
        "height": height,
        "tracks": tracks,
        # each frame: [seconds into the video, then per player: track index, x, y (feet, 0-1),
        # box height (0-1), speed in km/h or null]; a frame with no players is a moment with
        # no tactical view, where nothing is drawn
        "frames": frames,
        "speed": {
            "shown": bool(speed_ok and shown),
            "why": why if not speed_ok else (None if shown else "no stretch of play was mapped long enough for a speed"),
            "calibration_error_m": cal_err,
            "rule": "speed shown in wide shots, after 1.5 s of unbroken mapping, from a fit within 1.5 m",
        },
    }


def cached(folder: str | Path) -> dict:
    """`build`, saved next to the tracking as `video_tracks.json` and rebuilt when the tracking is newer."""
    folder = Path(folder)
    path = folder / "video_tracks.json"
    src = [folder / n for n in ("tracks.txt", "pitch.csv", "teams.csv", "summary.json") if (folder / n).exists()]
    newest = max((p.stat().st_mtime for p in src), default=0)
    if path.exists() and path.stat().st_mtime >= newest:
        try:
            data = json.loads(path.read_text())
            if data.get("version") == VERSION:
                return data
        except ValueError:
            pass
    data = build(folder)
    path.write_text(json.dumps(data, separators=(",", ":")))
    return data
