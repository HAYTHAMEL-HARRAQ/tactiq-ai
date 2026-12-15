"""Team shape frame by frame: compactness, width, defensive line, space between lines.

`metrics.formations` gives a team's shape from average positions over a window. Here the same
ideas are measured in every frame where enough of the team is in shot, then summarised by
phase (in possession or not), which is where coaches look for problems: a back line that
drops too deep without the ball, or a block that stretches when the ball is lost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH


def frame_shape(points: np.ndarray, to_right: bool) -> dict | None:
    """Shape of one team in one frame from its outfield players' positions (n, 2)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if len(pts) < 7:
        return None
    depth = pts[:, 0] if to_right else LENGTH - pts[:, 0]
    order = np.sort(depth)
    back = order[:4]
    front = order[-2:]
    mid = order[4:-2] if len(order) > 6 else order[3:-1]
    hull = _hull_area(pts)
    return {
        "length_m": float(order[-1] - order[0]),
        "width_m": float(pts[:, 1].max() - pts[:, 1].min()),
        "area_m2": hull,
        "line_height_m": float(back.mean()),
        "gap_def_mid_m": float(mid.mean() - back.mean()) if len(mid) else np.nan,
        "gap_mid_att_m": float(front.mean() - mid.mean()) if len(mid) else np.nan,
    }


def _hull_area(pts: np.ndarray) -> float:
    try:
        from scipy.spatial import ConvexHull

        return float(ConvexHull(pts).volume)
    except Exception:  # degenerate (players in a line)
        return float("nan")


def shape_by_phase(
    pos: pd.DataFrame, owner: pd.Series | None, to_right: dict[int, bool], fps: float, per_second: int = 2
) -> dict:
    """Median shape per team, in and out of possession, sampled `per_second` times a second.

    Goalkeepers are left out (the deepest player when they stand well behind the rest).
    """
    step = max(1, int(round(fps / per_second)))
    frames = np.sort(pos["frame"].unique())[::step]
    rows = []
    by = dict(tuple(pos[pos["frame"].isin(frames)].groupby("frame")))
    for f in frames:
        g = by.get(f)
        if g is None:
            continue
        for team in (0, 1):
            pts = g.loc[g["team"] == team, ["x", "y"]].to_numpy(float)
            if len(pts) < 8:
                continue
            depth = pts[:, 0] if to_right.get(team, True) else LENGTH - pts[:, 0]
            o = np.argsort(depth)
            if depth[o[1]] - depth[o[0]] > 8 and depth[o[0]] < 20:
                pts = np.delete(pts, o[0], axis=0)  # the goalkeeper
            s = frame_shape(pts, to_right.get(team, True))
            if s is None:
                continue
            ph = "unknown"
            if owner is not None and f in owner.index and owner.loc[f] >= 0:
                ph = "in_possession" if int(owner.loc[f]) == team else "out_of_possession"
            rows.append({"frame": int(f), "team": team, "phase": ph, **s})
    df = pd.DataFrame(rows)
    out: dict = {}
    for team in (0, 1):
        t = df[df["team"] == team] if len(df) else df
        res = {"frames": int(len(t))}
        if len(t):
            res["all"] = _median(t)
            for ph in ("in_possession", "out_of_possession"):
                p = t[t["phase"] == ph]
                if len(p) >= 5:
                    res[ph] = _median(p)
        out[str(team)] = res
    return out


def _median(df: pd.DataFrame) -> dict:
    cols = ["length_m", "width_m", "area_m2", "line_height_m", "gap_def_mid_m", "gap_mid_att_m"]
    return {c: round(float(np.nanmedian(df[c])), 1) for c in cols if df[c].notna().any()}
