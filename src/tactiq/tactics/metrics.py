"""From player and ball positions on the pitch (metres) to tactics: running, shape, formations,
possession and transitions. Vendored from BALDCRO (`baldcro.video_tactics`).

The input is what the video pipeline produces once the camera is calibrated: one row per
frame and track with the team and the position of the feet on the pitch. It works the same on
real tracking data, which is how `video_eval` measures it.

    positions: frame, track_id, team, x, y      (team 0 or 1; -1 for referees and unknowns)
    ball:      frame, x, y                      (optional)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from ..vision.calibration import LENGTH, WIDTH

MAX_SPEED = 12.0  # m/s; anything faster is a tracking or calibration glitch
HSR = 5.5  # m/s, 19.8 km/h: high-speed running
SPRINT = 7.0  # m/s, 25.2 km/h
MAX_GAP_S = 0.5  # gaps up to this long are interpolated; longer ones split the track
SMOOTH_S = 1.0  # Savitzky-Golay window: long enough to calm detector jitter, short enough for a sprint
DESPIKE_S = 0.36  # running median first, so one bad box does not become a burst of speed
FORMATIONS = {
    "4-4-2": (4, 4, 2),
    "4-3-3": (4, 3, 3),
    "4-2-3-1": (4, 2, 3, 1),
    "4-1-4-1": (4, 1, 4, 1),
    "4-4-1-1": (4, 4, 1, 1),
    "4-3-1-2": (4, 3, 1, 2),
    "4-5-1": (4, 5, 1),
    "3-5-2": (3, 5, 2),
    "3-4-3": (3, 4, 3),
    "3-4-2-1": (3, 4, 2, 1),
    "5-3-2": (5, 3, 2),
    "5-4-1": (5, 4, 1),
}
LINE_PENALTY = 2.0  # m², cost of one more line: stops every player getting a line of their own


# --------------------------------------------------------------------------- running


def _segments(frames: np.ndarray, max_gap: int) -> list[np.ndarray]:
    cuts = np.flatnonzero(np.diff(frames) > max_gap) + 1
    return np.split(np.arange(len(frames)), cuts)


def smooth_track(
    frames: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fps: float,
    smooth_s: float | None = None,
    despike: bool = True,
) -> pd.DataFrame:
    """One track: fill short gaps, smooth, and add speed. Long gaps split the track."""
    out = []
    max_gap = max(1, int(round(MAX_GAP_S * fps)))
    for seg_id, idx in enumerate(_segments(frames, max_gap)):
        f = frames[idx]
        full = np.arange(f[0], f[-1] + 1)
        xs = np.interp(full, f, x[idx])
        ys = np.interp(full, f, y[idx])
        win = int(round((smooth_s or SMOOTH_S) * fps)) | 1
        med = int(round(DESPIKE_S * fps)) | 1
        if despike and len(full) > med:
            xs = median_filter(xs, med, mode="nearest")
            ys = median_filter(ys, med, mode="nearest")
        if len(full) > win:
            xs = savgol_filter(xs, win, 2)
            ys = savgol_filter(ys, win, 2)
        if len(full) > 1:
            vx, vy = np.gradient(xs) * fps, np.gradient(ys) * fps
            speed = np.hypot(vx, vy)
        else:
            speed = np.zeros(1)
        out.append(
            pd.DataFrame(
                {"frame": full, "x": xs, "y": ys, "speed": np.minimum(speed, MAX_SPEED), "segment": seg_id}
            )
        )
    return (
        pd.concat(out, ignore_index=True)
        if out
        else pd.DataFrame(columns=["frame", "x", "y", "speed", "segment"])
    )


def kinematics(
    positions: pd.DataFrame, fps: float, smooth_s: float | None = None, despike: bool = True
) -> pd.DataFrame:
    """Smoothed positions and speed for every track."""
    parts = []
    for (tid, team), g in positions.sort_values("frame").groupby(["track_id", "team"], sort=False):
        g = g.drop_duplicates("frame")
        s = smooth_track(
            g["frame"].to_numpy(), g["x"].to_numpy(float), g["y"].to_numpy(float), fps, smooth_s, despike
        )
        s["track_id"], s["team"] = tid, team
        parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else positions.assign(speed=[], segment=[])


def physical(kin: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Per track: time seen, distance, high-speed running, sprints and top speed."""
    rows = []
    for (tid, team), g in kin.groupby(["track_id", "team"]):
        v = g["speed"].to_numpy()
        step = v / fps
        sprinting = v >= SPRINT
        starts = np.flatnonzero(np.diff(np.r_[0, sprinting.astype(int)]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[sprinting.astype(int), 0]) == -1)
        sprints = int(sum((e - s + 1) >= fps for s, e in zip(starts, ends, strict=True)))
        secs = len(g) / fps
        rows.append(
            {
                "track_id": tid,
                "team": team,
                "seconds": round(secs, 1),
                "distance_m": round(float(step.sum()), 1),
                "m_per_min": round(float(step.sum() / secs * 60), 1) if secs else None,
                "hsr_m": round(float(step[v >= HSR].sum()), 1),
                "sprint_m": round(float(step[sprinting].sum()), 1),
                "sprints": sprints,
                "top_speed_kmh": round(float(np.percentile(v, 99) * 3.6), 1) if len(v) else None,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- shape and formation


def attacking_right(kin: pd.DataFrame, team) -> bool:
    """A team attacks to the right when its players stand, on average, left of the other team."""
    t = kin.loc[kin["team"] == team, "x"].mean()
    o = kin.loc[(kin["team"] != team) & (kin["team"] >= 0), "x"].mean()
    return bool(t < o) if np.isfinite(o) else bool(t < LENGTH / 2)


def _best_partition(depth: np.ndarray, sizes: tuple[int, ...]) -> float:
    """Within-line variance of depth for a split of the sorted players into lines of these sizes."""
    cost, i = 0.0, 0
    for s in sizes:
        cost += float(depth[i : i + s].var()) * s
        i += s
    return cost


def _partitions(n: int, k: int, lo: int = 1, hi: int = 6):
    if k == 1:
        if lo <= n <= hi:
            yield (n,)
        return
    for first in range(lo, min(hi, n - (k - 1) * lo) + 1):
        for rest in _partitions(n - first, k - 1, lo, hi):
            yield (first, *rest)


def formation(points: np.ndarray, to_right: bool) -> dict | None:
    """Formation from average positions of one team's outfield players (n, 2), back to front.

    Players are sorted by depth (distance from their own goal) and split into lines so that
    each line is tight in depth; a penalty per line keeps the number of lines honest. With ten
    outfield players the split is matched to the usual formations; otherwise any split is
    allowed and named by its line sizes.
    """
    pts = np.asarray(points, float).reshape(-1, 2)
    if len(pts) < 8:
        return None
    depth = np.sort(pts[:, 0] if to_right else LENGTH - pts[:, 0])
    n = len(depth)
    if n == 10:
        cands = {name: sizes for name, sizes in FORMATIONS.items()}
    else:
        cands = {"-".join(map(str, p)): p for k in (3, 4) for p in _partitions(n, k)}
    scored = sorted(
        (
            (_best_partition(depth, sizes) + LINE_PENALTY * len(sizes) * n / 10, name)
            for name, sizes in cands.items()
        )
    )
    if not scored:  # more players than any line split allows (a noisy track list)
        return None
    (best, name), (second, _) = scored[0], scored[1] if len(scored) > 1 else (scored[0][0] * 2 + 1, "")
    return {"formation": name, "players": n, "margin": round(second - best, 2)}


def team_shape(points: np.ndarray, to_right: bool) -> dict:
    pts = np.asarray(points, float).reshape(-1, 2)
    depth = pts[:, 0] if to_right else LENGTH - pts[:, 0]
    d = np.sort(depth)
    return {
        "length_m": round(float(d[-1] - d[0]), 1),
        "width_m": round(float(pts[:, 1].max() - pts[:, 1].min()), 1),
        "line_height_m": round(float(d[: min(4, len(d))].mean()), 1),  # back line, from own goal
        "centroid_depth_m": round(float(depth.mean()), 1),
    }


def _outfield(mean_pos: pd.DataFrame, to_right: bool) -> pd.DataFrame:
    """Drop the goalkeeper: the deepest player when all eleven are there, or when they stand
    well behind the rest."""
    if len(mean_pos) < 2:
        return mean_pos
    depth = mean_pos["x"] if to_right else LENGTH - mean_pos["x"]
    order = depth.sort_values()
    if len(mean_pos) >= 11 or (order.iloc[1] - order.iloc[0] > 8 and order.iloc[0] < 20):
        return mean_pos.drop(order.index[0])
    return mean_pos


def relative_positions(g: pd.DataFrame, min_together: int) -> pd.DataFrame:
    """Each player's average position, from the frames they share with teammates.

    A broadcast camera follows the ball, so a plain average of the frames where a player is in
    shot drifts toward wherever the ball was. Differences between two players seen in the same
    frame do not drift: the camera moves both together. So we average those differences over
    every pair seen together often enough and solve for positions that fit them best (least
    squares, weighted by how long each pair was seen together). The team's overall average
    position anchors the result. With full tracking data this equals the plain average.
    """
    out = {}
    for axis in ("x", "y"):
        wide = g.pivot_table(index="frame", columns="track_id", values=axis)
        ids = list(wide.columns)
        a = wide.to_numpy()
        seen = ~np.isnan(a)
        z = np.nan_to_num(a)
        together = seen.T.astype(float) @ seen.astype(float)
        sums = z.T @ seen.astype(float)  # sums[i, j]: sum of i's position over frames where j is also seen
        rows, rhs, wts = [], [], []
        n = len(ids)
        for i in range(n):
            for j in range(i + 1, n):
                c = together[i, j]
                if c >= min_together:
                    row = np.zeros(n)
                    row[i], row[j] = 1, -1
                    rows.append(row)
                    rhs.append((sums[i, j] - sums[j, i]) / c)
                    wts.append(np.sqrt(c))
        anchor = np.nanmean(a)
        if not rows:
            out[axis] = pd.Series(np.nanmean(a, axis=0), index=ids)
            continue
        m = np.vstack(rows + [np.ones(n) / n])
        r = np.array(rhs + [anchor])
        w = np.array(wts + [max(wts) * 10])
        sol, *_ = np.linalg.lstsq(m * w[:, None], r * w, rcond=None)
        # players never paired keep the plain average
        paired = np.zeros(n, bool)
        for row in rows:
            paired |= row != 0
        sol[~paired] = np.nanmean(a, axis=0)[~paired]
        out[axis] = pd.Series(sol, index=ids)
    return pd.DataFrame(out)


def formations(kin: pd.DataFrame, fps: float, window_s: float = 60.0, min_share: float = 0.2) -> pd.DataFrame:
    """Formation and shape per team for each window, from each player's average position.

    A player counts in a window if seen for at least `min_share` of it; averages come from
    `relative_positions`, so a camera that shows each player only part of the time still gives
    the team's shape rather than where the ball happened to be.
    """
    rows = []
    win = int(window_s * fps)
    kin = kin.assign(window=(kin["frame"] - kin["frame"].min()) // win)
    for team in sorted(t for t in kin["team"].unique() if t >= 0):
        to_right = attacking_right(kin, team)
        tk = kin[kin["team"] == team]
        for w, g in tk.groupby("window"):
            seen = g.groupby("track_id")["frame"].count()
            keep = seen[seen >= min_share * win].index
            g = g[g["track_id"].isin(keep)]
            if g["track_id"].nunique() < 2:
                continue
            mean_pos = relative_positions(g, min_together=int(2 * fps))
            out = _outfield(mean_pos, to_right)
            f = formation(out[["x", "y"]].to_numpy(), to_right)
            row = {
                "team": team,
                "window": int(w),
                "start_s": round(w * window_s, 1),
                "players_seen": len(out),
            }
            if f:
                row |= f | team_shape(out[["x", "y"]].to_numpy(), to_right)
                row["positions"] = out[["x", "y"]].round(1).to_numpy().tolist()
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- possession


@dataclass
class Transition:
    frame: int
    t: float
    to_team: int
    from_team: int
    x: float
    y: float
    counter: bool  # the ball moved 25 m or more toward goal within 10 s of the regain


def possession(
    kin: pd.DataFrame, ball: pd.DataFrame, fps: float, reach: float = 2.0, hold_s: float = 0.4
) -> pd.Series:
    """Team in possession per frame: the team of the nearest player within `reach` metres of
    the ball, carried forward while nobody is close, and switched only after `hold_s` seconds.
    Frames where the ball is off the pitch or unseen have no owner (-1)."""
    b = ball.dropna(subset=["x", "y"]).drop_duplicates("frame")
    b = b[in_bounds(b["x"].to_numpy(), b["y"].to_numpy(), margin=0.5)]
    m = kin.loc[kin["team"] >= 0, ["frame", "team", "x", "y"]].merge(
        b[["frame", "x", "y"]], on="frame", suffixes=("", "_b")
    )
    m["d"] = np.hypot(m["x"] - m["x_b"], m["y"] - m["y_b"])
    m = m.loc[m.groupby("frame")["d"].idxmin()]
    near = dict(zip(m.loc[m["d"] <= reach, "frame"], m.loc[m["d"] <= reach, "team"].astype(int), strict=True))
    frames = np.sort(ball["frame"].unique())
    seen = set(b["frame"])
    owner = np.full(len(frames), -1)
    current, cand, cand_n = -1, -1, 0
    need = max(1, int(round(hold_s * fps)))
    for i, f in enumerate(frames):
        if f not in seen:  # ball out of play: possession ends
            current, cand, cand_n = -1, -1, 0
            continue
        t = near.get(f, -1)
        if t >= 0 and t != current:
            cand_n = cand_n + 1 if t == cand else 1
            cand = t
            if cand_n >= need or current < 0:
                current = t
        elif t == current:
            cand_n = 0
        owner[i] = current
    return pd.Series(owner, index=frames, name="team")


def transitions(owner: pd.Series, ball: pd.DataFrame, kin: pd.DataFrame, fps: float) -> list[Transition]:
    b = ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].interpolate(limit_area="inside")
    direction = {t: (1 if attacking_right(kin, t) else -1) for t in (0, 1)}
    out = []
    last = -1
    for f, team in owner.items():
        if team < 0:
            continue
        if last >= 0 and team != last:
            f = int(f)
            x0, y0 = b.loc[f]
            later = b.loc[f : f + int(10 * fps), "x"]
            gain = float(((later - x0) * direction.get(team, 1)).max()) if len(later) else 0.0
            out.append(
                Transition(
                    f,
                    round(f / fps, 2),
                    int(team),
                    int(last),
                    round(float(x0), 1),
                    round(float(y0), 1),
                    gain >= 25,
                )
            )
        last = team
    return out


def analyse(
    positions: pd.DataFrame, fps: float, ball: pd.DataFrame | None = None, window_s: float = 60.0
) -> dict:
    """Everything above for one clip."""
    kin = kinematics(positions, fps)
    phys = physical(kin[kin["team"] >= 0], fps)
    forms = formations(kin, fps, window_s)
    res = {
        "frames": int(positions["frame"].nunique()),
        "seconds": round(positions["frame"].nunique() / fps, 1),
        "physical": phys.to_dict(orient="records"),
        "formations": forms.to_dict(orient="records"),
    }
    for team in (0, 1):
        f = (
            forms[(forms["team"] == team) & forms.get("formation", pd.Series(dtype=str)).notna()]
            if len(forms)
            else forms
        )
        if len(f) and "formation" in f:
            res[f"team{team}_formation"] = f["formation"].mode().iat[0]
    if ball is not None and len(ball):
        owner = possession(kin, ball, fps)
        tr = transitions(owner, ball, kin, fps)
        known = owner[owner >= 0]
        res["possession_pct"] = (
            {int(t): round(float((known == t).mean() * 100), 1) for t in (0, 1)} if len(known) else {}
        )
        res["transitions"] = [t.__dict__ for t in tr]
        res["counters"] = sum(t.counter for t in tr)
    return res


def in_bounds(x, y, margin: float = 3.0) -> np.ndarray:
    return (x > -margin) & (x < LENGTH + margin) & (y > -margin) & (y < WIDTH + margin)
