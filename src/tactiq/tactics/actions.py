"""Possession and action metrics.

Nine measures, each following a written definition:

* players per possession: distinct players of the team who touch the ball in one possession,
  the one who wins it and the one who loses it included;
* dangerous possessions: possessions that end in an unblocked shot on goal (scored or not),
  or that lead to an own goal;
* convex hull area: the area of the outfield players (goalkeeper left out), with and without
  the ball, and by game state (winning, drawing, losing);
* high-intensity actions: runs above 28 km/h covering at least 10 m while the ball is in play,
  with count, total distance and average distance;
* rivals overtaken by pass: opponents passed on the x-axis between where a completed forward
  pass is played and where it is received, with the distance from the receiver to the nearest
  opponent when the ball arrives;
* drives past the defensive line: carries that pass at least two opponents, one of them a
  defender (at least one defender when the carry starts in the defensive third), at an average
  speed above 15 km/h or a peak above 21 km/h;
* high-impact actions: carries of at least 10 m and 3 s that end past the halfway line and are
  followed by a shot on goal (or the post) within 10 s;
* distance travelled after losing possession: by each player and by the team, in the 5 s after
  the opponent wins the ball;
* recoveries in advantageous positions: ball recoveries where the opponents between the ball
  and their goal are no more than the recovering team's players there.

Everything here works on normalised coordinates (team 0 attacks left to right) and on the
touch spells from `passing.control`. Ball-in-play, shots, goals and possessions are inferred
from the ball and player tracks; `analyse` also takes them ready-made, which is how the tests
compare the inference with a simulation's ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH, WIDTH
from .passing import PassEvent, Spell

KMH = 1 / 3.6
HIA_SPEED = 28 * KMH  # m/s
HIA_MIN_M = 10.0
DRIVE_AVG = 15 * KMH
DRIVE_PEAK = 21 * KMH
IMPACT_MIN_M = 10.0
IMPACT_MIN_S = 3.0
IMPACT_WINDOW_S = 10.0
AFTER_LOSS_S = 5.0
GOAL_HALF = 3.66  # half the goal's width
POST_MARGIN = 0.3  # a shot this close outside a post counts as hitting it
SHOT_MIN_SPEED = 17.0  # m/s; harder than nearly every pass the simulation or a match plays
SHOT_MAX_DIST = 35.0  # m from the centre of the goal
SHOT_MAX_WIDE = 9.0  # m from the centre of the goal where the shot's line crosses the goal line
OUT_MARGIN = 0.5  # m past a line before the ball counts as out (detector jitter)
OUT_MIN_FRAMES = 3
CARRY_JOIN_S = 0.5  # two touch spells of one player this close together are one carry
HULL_PER_SECOND = 2
MIN_OUTFIELD = 8  # a hull from fewer visible outfielders is too small to compare
STATES = ("winning", "drawing", "losing")


@dataclass
class Shot:
    frame: int  # the ball leaves the shooter
    end_frame: int
    team: int
    track_id: int
    x: float
    y: float
    y_goal: float  # where the ball's line crosses the goal line
    on_target: bool
    post: bool
    blocked: bool
    outcome: str  # goal, saved, blocked, wide

    @property
    def on_goal_unblocked(self) -> bool:
        return not self.blocked and (self.on_target or self.outcome == "goal")


@dataclass
class Goal:
    frame: int
    team: int  # the team the goal counts for
    track_id: int | None = None  # last touch
    own_goal: bool = False


@dataclass
class Possession:
    team: int
    start: int
    end: int  # last touch of the team
    next_start: int  # the next possession's first touch (or the end of the clip)
    start_reason: str  # recovery, restart, start
    end_reason: str  # lost, out, goal, end
    players: list[int]
    touches: int
    x0: float
    y0: float
    x1: float
    y1: float
    shots: list[int] = field(default_factory=list)
    dangerous: bool = False
    own_goal: bool = False


# --------------------------------------------------------------------------- positions


class Snap:
    """Player positions frame by frame, with goalkeepers marked.

    A track is a goalkeeper when the detector said so (`keepers`). When a team has no known
    keeper in a frame, its deepest player counts as one if they stand 8 m or more behind the
    next player and within 20 m of their own goal line.
    """

    def __init__(self, kin: pd.DataFrame, keepers, to_right: dict[int, bool]):
        self.kin = kin[kin["team"] >= 0].reset_index(drop=True)
        self.idx = self.kin.groupby("frame").indices
        self.keepers = {int(k) for k in keepers}
        self.to_right = to_right
        self._cache: dict[int, pd.DataFrame] = {}

    def depth(self, team: int, x):
        return x if self.to_right.get(team, True) else LENGTH - x

    def at(self, frame: int) -> pd.DataFrame:
        f = int(frame)
        if f in self._cache:
            return self._cache[f]
        rows = self.idx.get(f)
        if rows is None:
            g = self.kin.iloc[0:0].assign(keeper=[])
        else:
            g = self.kin.iloc[rows].copy()
            g["keeper"] = g["track_id"].isin(self.keepers)
            for t in (0, 1):
                sel = g["team"] == t
                if sel.sum() >= 2 and not g.loc[sel, "keeper"].any():
                    own = self.depth(t, g.loc[sel, "x"].to_numpy())  # distance from own goal
                    o = np.argsort(own)
                    if own[o[0]] < 20 and own[o[1]] - own[o[0]] >= 8:
                        g.loc[g.index[sel][o[0]], "keeper"] = True
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[f] = g
        return g

    def outfield(self, frame: int, team: int) -> pd.DataFrame:
        g = self.at(frame)
        return g[(g["team"] == team) & ~g["keeper"]]

    def is_keeper(self, frame: int, track_id: int) -> bool:
        if track_id in self.keepers:
            return True
        g = self.at(frame)
        hit = g.loc[g["track_id"] == track_id, "keeper"]
        return bool(len(hit) and hit.iat[0])


# --------------------------------------------------------------------------- ball in play and goals


def _ball(ball: pd.DataFrame) -> pd.DataFrame:
    return ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].sort_index()


def _out_runs(b: pd.DataFrame) -> list[tuple[int, int]]:
    """(first, last) frames of each stretch where the ball is past a line."""
    x, y = b["x"].to_numpy(float), b["y"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        out = (x < -OUT_MARGIN) | (x > LENGTH + OUT_MARGIN) | (y < -OUT_MARGIN) | (y > WIDTH + OUT_MARGIN)
    frames = b.index.to_numpy()
    runs, start = [], None
    for i, o in enumerate(out):
        if o and start is None:
            start = i
        elif not o and start is not None:
            if i - start >= OUT_MIN_FRAMES:
                runs.append((int(frames[start]), int(frames[i - 1])))
            start = None
    if start is not None and len(out) - start >= OUT_MIN_FRAMES:
        runs.append((int(frames[start]), int(frames[-1])))
    return runs


def ball_in_play(ball: pd.DataFrame, spells: list[Spell]) -> pd.Series:
    """True per frame while the ball is in play. The ball goes dead when it is past a line for
    a few frames, and comes back to life with the next touch after that."""
    b = _ball(ball)
    frames = b.index.to_numpy()
    play = pd.Series(True, index=frames, name="in_play")
    starts = np.sort(np.array([s.start for s in spells], int))
    for a, z in _out_runs(b):
        k = np.searchsorted(starts, z, side="right")
        live = int(starts[k]) if k < len(starts) else int(frames[-1]) + 1
        play.loc[a : live - 1] = False
    return play


def detect_goals(ball: pd.DataFrame, spells: list[Spell], to_right: dict[int, bool]) -> list[Goal]:
    """The ball leaves the pitch over a goal line between the posts. The goal counts for the
    team attacking that goal; it is an own goal when a defender touched the ball last."""
    b = _ball(ball)
    out = []
    ends = sorted(spells, key=lambda s: s.end)
    for a, _ in _out_runs(b):
        prev = b.loc[: a - 1].dropna()
        if prev.empty:
            continue
        p0, p1 = prev.iloc[-1], b.loc[a]
        for gx in (0.0, LENGTH):
            beyond = p1["x"] < -OUT_MARGIN if gx == 0 else p1["x"] > LENGTH + OUT_MARGIN
            if not beyond or p1["x"] == p0["x"]:
                continue
            yc = p0["y"] + (p1["y"] - p0["y"]) * (gx - p0["x"]) / (p1["x"] - p0["x"])
            if abs(yc - WIDTH / 2) > GOAL_HALF:
                continue
            team = 0 if to_right.get(0, True) == (gx == LENGTH) else 1
            last = [s for s in ends if s.end <= a]
            toucher = last[-1] if last else None
            out.append(
                Goal(
                    int(a),
                    team,
                    toucher.track_id if toucher else None,
                    bool(toucher is not None and toucher.team != team),
                )
            )
    return out


# --------------------------------------------------------------------------- shots


def detect_shots(
    ball: pd.DataFrame,
    spells: list[Spell],
    snap: Snap,
    in_play: pd.Series,
    goals: list[Goal],
    fps: float,
) -> list[Shot]:
    """A shot: the ball leaves a player hard (17 m/s or more), from within 35 m of the goal,
    on a line that crosses the goal line near the goal, and the next touch is not a team-mate's.
    The outcome is the goal, the keeper's touch (saved), an outfield opponent's touch (blocked)
    or the ball going dead (wide)."""
    b = _ball(ball)
    bx = b["x"]
    v = np.hypot(b["x"].diff(), b["y"].diff()) * fps
    dead = in_play[~in_play].index.to_numpy()
    order = sorted(spells, key=lambda s: s.start)
    out = []
    for i, s in enumerate(order):
        r = s.end
        if r not in b.index or not np.isfinite(b.loc[r]).all() or snap.is_keeper(r, s.track_id):
            continue
        nxt = order[i + 1] if i + 1 < len(order) else None
        k = np.searchsorted(dead, r, side="right")
        first_dead = int(dead[k]) if k < len(dead) else None
        stop = r + int(3 * fps)
        if nxt is not None:
            stop = min(stop, nxt.start)
        if first_dead is not None:
            stop = min(stop, first_dead)
        if stop <= r + 1:
            continue
        gx = LENGTH if snap.to_right.get(s.team, True) else 0.0
        p0 = b.loc[r].to_numpy(float)
        if np.hypot(gx - p0[0], WIDTH / 2 - p0[1]) > SHOT_MAX_DIST:
            continue
        look = b.loc[r + 1 : min(stop, r + max(2, int(round(0.12 * fps))) + 1)].dropna()
        if look.empty:
            continue
        p1 = look.iloc[-1].to_numpy(float)
        d = p1 - p0
        if d[0] * (gx - p0[0]) <= 0:
            continue  # not toward the goal
        peak = v.loc[r + 1 : min(stop, r + int(0.4 * fps))].max()
        if not np.isfinite(peak) or peak < SHOT_MIN_SPEED:
            continue
        y_goal = float(p0[1] + d[1] * (gx - p0[0]) / d[0])
        off = abs(y_goal - WIDTH / 2)
        if off > SHOT_MAX_WIDE:
            continue
        goal = next((g for g in goals if r < g.frame <= stop + 1 and g.team == s.team), None)
        on_target = off <= GOAL_HALF
        if goal is not None:
            outcome, on_target, end = "goal", True, goal.frame
        elif nxt is not None and nxt.start <= stop:
            if nxt.team == s.team:
                continue  # a pass (or a cross) to a team-mate
            end = nxt.start
            outcome = "saved" if snap.is_keeper(nxt.start, nxt.track_id) else "blocked"
            if outcome == "saved" and not on_target:
                outcome = "wide"  # the keeper gathered a shot that was going wide
        elif first_dead is not None and first_dead <= stop:
            outcome, end = "wide", first_dead
            _ = bx
        else:
            continue  # the ball runs loose: not enough to call it a shot
        out.append(
            Shot(
                int(r),
                int(end),
                int(s.team),
                int(s.track_id),
                round(float(p0[0]), 1),
                round(float(p0[1]), 1),
                round(y_goal, 2),
                bool(on_target),
                bool(GOAL_HALF < off <= GOAL_HALF + POST_MARGIN),
                outcome == "blocked",
                outcome,
            )
        )
    return out


# --------------------------------------------------------------------------- possessions


def possessions(
    spells: list[Spell], in_play: pd.Series, goals: list[Goal], shots: list[Shot]
) -> list[Possession]:
    """A possession: the team's consecutive touches with the ball in play throughout. It ends
    when the opponent touches the ball (lost), or the ball goes dead (out, or goal)."""
    frames = in_play.index.to_numpy()
    lo = int(frames[0]) if len(frames) else 0
    dead_cum = np.r_[0, np.cumsum(~in_play.to_numpy())]

    def dead_between(a: int, z: int) -> bool:
        i, j = np.clip([a - lo + 1, z - lo], 0, len(frames))
        return bool(j > i and dead_cum[j] - dead_cum[i] > 0)

    out: list[Possession] = []
    cur: list[Spell] = []

    def close(nxt: Spell | None):
        if not cur:
            return
        team = cur[0].team
        end = cur[-1].end
        if nxt is None:
            ns, why = (int(frames[-1]) + 1 if len(frames) else end + 1), "end"
        else:
            ns = nxt.start
            if any(end < g.frame <= ns for g in goals):
                why = "goal"
            elif dead_between(end, ns):
                why = "out"
            else:
                why = "lost"
        if not out:
            reason = "start"
        elif out[-1].team != team and out[-1].end_reason == "lost":
            reason = "recovery"
        else:
            reason = "restart"
        seen: list[int] = []
        for s in cur:
            if s.track_id not in seen:
                seen.append(s.track_id)
        out.append(
            Possession(
                team,
                cur[0].start,
                end,
                ns,
                reason,
                why,
                [int(p) for p in seen],
                len(cur),
                round(cur[0].x, 1),
                round(cur[0].y, 1),
                round(cur[-1].x, 1),
                round(cur[-1].y, 1),
            )
        )

    for s in sorted(spells, key=lambda s: s.start):
        if cur and s.team == cur[0].team and not dead_between(cur[-1].end, s.start):
            cur.append(s)
            continue
        close(s)
        cur = [s]
    close(None)

    for i, sh in enumerate(shots):
        for p in out:
            if p.team == sh.team and p.start <= sh.frame <= p.end:
                p.shots.append(i)
                if sh.on_goal_unblocked:
                    p.dangerous = True
                break
    for g in goals:
        before = [p for p in out if p.team == g.team and p.start <= g.frame]
        if before:
            before[-1].dangerous = True
            before[-1].own_goal = before[-1].own_goal or g.own_goal
    return out


def owner_by_frame(poss: list[Possession], in_play: pd.Series) -> pd.Series:
    """Team in possession per frame (-1 when the ball is dead or nobody has had it yet)."""
    own = pd.Series(-1, index=in_play.index, dtype=int)
    for p in poss:
        own.loc[p.start : p.next_start - 1] = p.team
    own[~in_play] = -1
    return own


def game_state(frames: np.ndarray, goals: list[Goal], start=(0, 0)) -> dict[int, np.ndarray]:
    """'winning', 'drawing' or 'losing' per frame for each team, from the score before it."""
    diff = np.full(len(frames), start[0] - start[1], int)
    for g in goals:
        diff[frames > g.frame] += 1 if g.team == 0 else -1
    lab = np.where(diff > 0, "winning", np.where(diff < 0, "losing", "drawing"))
    flip = {"winning": "losing", "losing": "winning", "drawing": "drawing"}
    return {0: lab, 1: np.vectorize(flip.get)(lab) if len(lab) else lab}


# --------------------------------------------------------------------------- the nine measures


def model_shots(spotted: list[dict], found: list[Shot], b: pd.DataFrame, snap: Snap, fps: float) -> list[Shot]:
    """Shots the action model spotted that the ball-flight rules missed (none within 1.5 s).
    The model can't see the goal frame, so a shot it spots counts as on goal unless it also
    spots a block within a second after it; a goal it spots within 3 s makes it a goal."""
    out = []
    near = int(round(1.5 * fps))
    for e in spotted:
        if e["label"] != "Shot" or e.get("team") not in (0, 1):
            continue
        f, team = int(e["frame"]), int(e["team"])
        if any(abs(s.frame - f) <= near for s in found + out):
            continue
        blocked = any(x["label"] == "Ball Player Block" and 0 <= x["frame"] - f <= fps for x in spotted)
        goal = any(x["label"] == "Goal" and 0 <= x["frame"] - f <= 3 * fps for x in spotted)
        bx, by = _ball_at(b, f, (np.nan, np.nan))
        g = snap.at(f)
        g = g[g["team"] == team] if len(g) else g
        tid = -1
        if len(g) and np.isfinite(bx):
            d = np.hypot(g["x"].to_numpy() - bx, g["y"].to_numpy() - by)
            tid = int(g["track_id"].iloc[int(np.argmin(d))])
        out.append(Shot(f, f + int(fps), team, tid, float(bx), float(by), WIDTH / 2, not blocked, False, blocked,
                        "goal" if goal else ("blocked" if blocked else "on target (model)")))
    return out


def _carries(spells: list[Spell], fps: float) -> list[Spell]:
    """Touch spells of one player with a short break between them, joined into one carry."""
    out: list[Spell] = []
    for s in sorted(spells, key=lambda s: s.start):
        if out and out[-1].track_id == s.track_id and s.start - out[-1].end <= CARRY_JOIN_S * fps:
            out[-1] = Spell(s.track_id, s.team, out[-1].start, s.end, out[-1].x, out[-1].y)
        else:
            out.append(Spell(s.track_id, s.team, s.start, s.end, s.x, s.y))
    return out


def _ball_at(b: pd.DataFrame, frame: int, default) -> np.ndarray:
    if frame in b.index:
        p = b.loc[frame].to_numpy(float)
        if np.isfinite(p).all():
            return p
    return np.asarray(default, float)


def _player_at(snap: Snap, frame: int, track_id: int):
    g = snap.at(frame)
    r = g[g["track_id"] == track_id]
    return r[["x", "y"]].to_numpy(float)[0] if len(r) else None


def overtaken(snap: Snap, p: PassEvent) -> tuple[int, float | None]:
    """Opponents ahead of the ball when the pass is played and behind it when it is received;
    and the distance from the receiver to the nearest opponent at that moment."""
    t, o = p.team, 1 - p.team
    d0, d1 = snap.depth(t, p.x0), snap.depth(t, p.x1)
    before = snap.at(p.frame)
    after = snap.at(p.end_frame)
    before = before[before["team"] == o].set_index("track_id")
    after = after[after["team"] == o].set_index("track_id")
    n = 0
    for tid, r in before.iterrows():
        if snap.depth(t, r["x"]) <= d0:
            continue
        x_end = after.loc[tid, "x"] if tid in after.index else r["x"]
        if np.ndim(x_end):
            x_end = np.asarray(x_end).ravel()[0]
        if snap.depth(t, x_end) < d1:
            n += 1
    rec = _player_at(snap, p.end_frame, p.to_id)
    rec = rec if rec is not None else np.array([p.x1, p.y1])
    nearest = None
    if len(after):
        nearest = float(np.min(np.hypot(after["x"].to_numpy() - rec[0], after["y"].to_numpy() - rec[1])))
    return n, nearest


def drive(snap: Snap, b: pd.DataFrame, c: Spell, fps: float, back_line: dict[int, int]) -> dict | None:
    """A carry that breaks the defensive line, or None."""
    t, o = c.team, 1 - c.team
    p0 = _ball_at(b, c.start, (c.x, c.y))
    p1 = _ball_at(b, c.end, (c.x, c.y))
    d0, d1 = snap.depth(t, p0[0]), snap.depth(t, p1[0])
    if d1 <= d0:
        return None
    start = snap.outfield(c.start, o)
    if start.empty:
        return None
    dep = snap.depth(t, start["x"].to_numpy())
    n_back = back_line.get(o, 4)
    defenders = set(start["track_id"].to_numpy()[np.argsort(-dep)[:n_back]])
    end = snap.at(c.end)
    end = end[end["team"] == o].set_index("track_id")
    passed = []
    for tid, d in zip(start["track_id"], dep, strict=True):
        if d <= d0 or tid not in end.index:
            continue
        x_end = end.loc[tid, "x"]
        x_end = np.asarray(x_end).ravel()[0]
        if snap.depth(t, x_end) < d1:
            passed.append(int(tid))
    n_def = len(set(passed) & defenders)
    own_third = d0 < LENGTH / 3
    if not ((len(passed) >= 2 and n_def >= 1) or (own_third and len(passed) >= 1 and n_def >= 1)):
        return None
    k = snap.kin
    v = k.loc[(k["track_id"] == c.track_id) & k["frame"].between(c.start, c.end), "speed"].to_numpy()
    if not len(v) or not (v.mean() > DRIVE_AVG or v.max() > DRIVE_PEAK):
        return None
    return {
        "frame": int(c.start),
        "end_frame": int(c.end),
        "team": int(t),
        "track_id": int(c.track_id),
        "x0": round(float(p0[0]), 1),
        "y0": round(float(p0[1]), 1),
        "x1": round(float(p1[0]), 1),
        "y1": round(float(p1[1]), 1),
        "opponents_passed": len(passed),
        "defenders_passed": n_def,
        "from_defensive_third": bool(own_third),
        "avg_speed_kmh": round(float(v.mean() * 3.6), 1),
        "peak_speed_kmh": round(float(v.max() * 3.6), 1),
    }


def high_intensity_runs(kin: pd.DataFrame, in_play: pd.Series, owner: pd.Series, fps: float) -> list[dict]:
    """Runs above 28 km/h with the ball in play, 10 m or longer. A stoppage ends a run."""
    out = []
    live = in_play.reindex(kin["frame"].unique(), fill_value=False)
    for (tid, team, seg), g in kin[kin["team"] >= 0].groupby(["track_id", "team", "segment"]):
        f = g["frame"].to_numpy()
        v = g["speed"].to_numpy()
        fast = (v > HIA_SPEED) & live.reindex(f, fill_value=False).to_numpy()
        edges = np.diff(np.r_[0, fast.astype(int), 0])
        for a, z in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            dist = float(v[a:z].sum() / fps)
            if dist < HIA_MIN_M:
                continue
            ow = int(owner.get(int(f[a]), -1))
            out.append(
                {
                    "frame": int(f[a]),
                    "end_frame": int(f[z - 1]),
                    "team": int(team),
                    "track_id": int(tid),
                    "distance_m": round(dist, 1),
                    "top_speed_kmh": round(float(v[a:z].max() * 3.6), 1),
                    "phase": "with_ball" if ow == team else ("without_ball" if ow >= 0 else "unknown"),
                }
            )
    return sorted(out, key=lambda r: r["frame"])


def _hull(pts: np.ndarray) -> float:
    try:
        from scipy.spatial import ConvexHull

        return float(ConvexHull(pts).volume)
    except Exception:  # noqa: BLE001 - players in a line
        return float("nan")


def hull_samples(snap: Snap, in_play: pd.Series, owner: pd.Series, states: dict, fps: float) -> pd.DataFrame:
    step = max(1, int(round(fps / HULL_PER_SECOND)))
    frames = in_play.index.to_numpy()
    pos_of = {int(f): i for i, f in enumerate(frames)}
    rows = []
    for f in frames[::step]:
        if not in_play.loc[f]:
            continue
        for t in (0, 1):
            g = snap.outfield(f, t)
            if len(g) < MIN_OUTFIELD:
                continue
            ow = int(owner.loc[f])
            rows.append(
                {
                    "frame": int(f),
                    "team": t,
                    "area_m2": _hull(g[["x", "y"]].to_numpy(float)),
                    "phase": "in_possession" if ow == t else ("out_of_possession" if ow >= 0 else "unknown"),
                    "state": states[t][pos_of[int(f)]],
                }
            )
    return pd.DataFrame(rows, columns=["frame", "team", "area_m2", "phase", "state"])


def _med(s: pd.Series):
    s = s.dropna()
    return round(float(s.median()), 0) if len(s) else None


def _hull_summary(df: pd.DataFrame, team: int) -> dict:
    t = df[df["team"] == team]
    res = {
        "samples": int(len(t)),
        "all": _med(t["area_m2"]),
        "in_possession": _med(t.loc[t["phase"] == "in_possession", "area_m2"]),
        "out_of_possession": _med(t.loc[t["phase"] == "out_of_possession", "area_m2"]),
        "by_state": {},
    }
    for st in STATES:
        s = t[t["state"] == st]
        if len(s):
            res["by_state"][st] = {
                "samples": int(len(s)),
                "all": _med(s["area_m2"]),
                "in_possession": _med(s.loc[s["phase"] == "in_possession", "area_m2"]),
                "out_of_possession": _med(s.loc[s["phase"] == "out_of_possession", "area_m2"]),
            }
    return res


def analyse(
    kin: pd.DataFrame,
    ball: pd.DataFrame,
    spells: list[Spell],
    passes: list[PassEvent],
    fps: float,
    to_right: dict[int, bool],
    keepers=(),
    back_line: dict[int, int] | None = None,
    goals: list[Goal] | None = None,
    score_start: tuple[int, int] = (0, 0),
    origin: int | None = None,
    in_play: pd.Series | None = None,
    shots: list[Shot] | None = None,
    spotted: list[dict] | None = None,
) -> dict:
    """All nine measures for one stretch of play. `ball` is the filled ball track.

    `goals` replaces goal detection (for example the real scoring times, so the game state is
    right when the camera misses a goal); `score_start` is the score when the clip starts.
    `in_play` and `shots` replace the inferred ones (the tests pass the simulation's truth)."""
    back_line = back_line or {}
    snap = Snap(kin, keepers, to_right)
    b = _ball(ball)
    origin = int(b.index.min()) if origin is None and len(b) else (origin or 0)

    def t(frame):
        return round((int(frame) - origin) / fps, 1)

    play = in_play if in_play is not None else ball_in_play(ball, spells)
    play = play.reindex(b.index, fill_value=False) if len(b) else play
    given_goals = goals is not None
    goals = sorted(goals if given_goals else detect_goals(ball, spells, to_right), key=lambda g: g.frame)
    shots = shots if shots is not None else detect_shots(ball, spells, snap, play, goals, fps)
    if spotted:
        shots = sorted(shots + model_shots(spotted, shots, b, snap, fps), key=lambda s: s.frame)
    poss = possessions(spells, play, goals, shots)
    owner = owner_by_frame(poss, play)
    states = game_state(play.index.to_numpy(), goals, score_start)
    in_clip = [g for g in goals if play.index.min() <= g.frame <= play.index.max()] if len(play) else []

    teams: dict = {}
    lists: dict = {k: [] for k in ("drives", "high_impact", "recoveries", "overtaking_passes", "losses")}

    # players per possession and dangerous possessions
    for tm in (0, 1):
        pp = [p for p in poss if p.team == tm]
        n_players = np.array([len(p.players) for p in pp]) if pp else np.array([], int)
        dist = {str(k): int((n_players == k).sum()) for k in range(1, int(n_players.max()) + 1)} if len(pp) else {}
        sh = [s for s in shots if s.team == tm]
        teams[str(tm)] = {
            "players_per_possession": {
                "possessions": len(pp),
                "mean": round(float(n_players.mean()), 2) if len(pp) else None,
                "median": float(np.median(n_players)) if len(pp) else None,
                "max": int(n_players.max()) if len(pp) else None,
                "distribution": dist,
            },
            "dangerous_possessions": {
                "count": sum(p.dangerous for p in pp),
                "share_pct": round(100 * sum(p.dangerous for p in pp) / len(pp), 1) if pp else None,
                "shots": len(sh),
                "shots_on_goal_unblocked": sum(s.on_goal_unblocked for s in sh),
                "blocked": sum(s.blocked for s in sh),
                "goals": sum(g.team == tm for g in in_clip),
                "own_goals_for": sum(g.team == tm and g.own_goal for g in in_clip),
            },
        }

    # convex hull
    hulls = hull_samples(snap, play, owner, states, fps)
    for tm in (0, 1):
        teams[str(tm)]["convex_hull_m2"] = _hull_summary(hulls, tm)

    # high-intensity actions
    runs = high_intensity_runs(kin, play, owner, fps)
    for tm in (0, 1):
        r = [x for x in runs if x["team"] == tm]
        dist = sum(x["distance_m"] for x in r)
        by_player: dict[int, list] = {}
        for x in r:
            by_player.setdefault(x["track_id"], []).append(x["distance_m"])
        teams[str(tm)]["high_intensity"] = {
            "count": len(r),
            "distance_m": round(dist, 1),
            "avg_m": round(dist / len(r), 1) if r else None,
            **{
                ph: {
                    "count": sum(x["phase"] == ph for x in r),
                    "distance_m": round(sum(x["distance_m"] for x in r if x["phase"] == ph), 1),
                }
                for ph in ("with_ball", "without_ball")
            },
            "top_players": [
                {"track_id": int(k), "count": len(v), "distance_m": round(sum(v), 1)}
                for k, v in sorted(by_player.items(), key=lambda kv: -sum(kv[1]))[:5]
            ],
        }

    # rivals overtaken by pass
    for tm in (0, 1):
        fwd = [
            p
            for p in passes
            if p.team == tm and p.kind == "pass" and p.complete and snap.depth(tm, p.x1) > snap.depth(tm, p.x0)
        ]
        counts, near = [], []
        for p in fwd:
            n, d = overtaken(snap, p)
            counts.append(n)
            if d is not None:
                near.append(d)
            if n:
                lists["overtaking_passes"].append(
                    {
                        "t": t(p.frame),
                        "frame": int(p.frame),
                        "team": tm,
                        "from_id": int(p.from_id),
                        "to_id": int(p.to_id),
                        "x0": p.x0,
                        "y0": p.y0,
                        "x1": p.x1,
                        "y1": p.y1,
                        "overtaken": n,
                        "nearest_opponent_m": round(d, 1) if d is not None else None,
                    }
                )
        teams[str(tm)]["rivals_overtaken"] = {
            "forward_passes": len(fwd),
            "total": int(sum(counts)),
            "per_forward_pass": round(sum(counts) / len(fwd), 2) if fwd else None,
            "passes_overtaking": int(sum(c > 0 for c in counts)),
            "nearest_opponent_m": round(float(np.median(near)), 1) if near else None,
        }

    # drives past the defensive line, and high-impact actions
    carries = _carries(spells, fps)
    path = np.hypot(b["x"].diff(), b["y"].diff()).fillna(0) if len(b) else pd.Series(dtype=float)
    for c in carries:
        dv = drive(snap, b, c, fps, back_line)
        if dv:
            lists["drives"].append({"t": t(c.start), **dv})
        dur = (c.end - c.start + 1) / fps
        if dur < IMPACT_MIN_S:
            continue
        length = float(path.loc[c.start + 1 : c.end].sum())
        p1 = _ball_at(b, c.end, (c.x, c.y))
        if length < IMPACT_MIN_M or snap.depth(c.team, p1[0]) <= LENGTH / 2:
            continue
        p = next((p for p in poss if p.team == c.team and p.start <= c.start <= p.end), None)
        if p is None:
            continue
        hit = next(
            (
                shots[i]
                for i in p.shots
                if c.end <= shots[i].frame <= c.end + IMPACT_WINDOW_S * fps
                and not shots[i].blocked
                and (shots[i].on_target or shots[i].post or shots[i].outcome == "goal")
            ),
            None,
        )
        if hit is not None:
            lists["high_impact"].append(
                {
                    "t": t(c.start),
                    "frame": int(c.start),
                    "team": int(c.team),
                    "track_id": int(c.track_id),
                    "carry_m": round(length, 1),
                    "carry_s": round(dur, 1),
                    "shot_t": t(hit.frame),
                    "shot_outcome": hit.outcome,
                }
            )
    for tm in (0, 1):
        dr = [d for d in lists["drives"] if d["team"] == tm]
        teams[str(tm)]["drives_past_line"] = {
            "count": len(dr),
            "from_defensive_third": sum(d["from_defensive_third"] for d in dr),
            "opponents_passed": sum(d["opponents_passed"] for d in dr),
        }
        teams[str(tm)]["high_impact"] = {"count": sum(h["team"] == tm for h in lists["high_impact"])}

    # distance after losing possession
    last = int(play.index.max()) if len(play) else 0
    k = kin[kin["team"] >= 0]
    for p in poss:
        if p.end_reason != "lost":
            continue
        f0, f1 = p.next_start, p.next_start + int(round(AFTER_LOSS_S * fps))
        if f1 > last:
            continue
        g = k[(k["team"] == p.team) & (k["frame"] > f0) & (k["frame"] <= f1)]
        per = (g.groupby("track_id")["speed"].sum() / fps).round(1)
        lists["losses"].append(
            {"t": t(f0), "frame": int(f0), "team": int(p.team), "team_m": round(float(per.sum()), 1), "players": per.to_dict()}
        )
    for tm in (0, 1):
        ls = [x for x in lists["losses"] if x["team"] == tm]
        by_player: dict = {}
        for x in ls:
            for tid, m in x["players"].items():
                by_player.setdefault(int(tid), []).append(m)
        all_player = [m for v in by_player.values() for m in v]
        teams[str(tm)]["distance_after_loss"] = {
            "losses": len(ls),
            "team_m_per_loss": round(float(np.mean([x["team_m"] for x in ls])), 1) if ls else None,
            "player_m_per_loss": round(float(np.mean(all_player)), 1) if all_player else None,
            "top_players": [
                {"track_id": int(tid), "losses": len(v), "m_per_loss": round(float(np.mean(v)), 1)}
                for tid, v in sorted(by_player.items(), key=lambda kv: -np.mean(kv[1]))
                if len(v) >= max(1, len(ls) // 4)
            ][:5],
        }
    for x in lists["losses"]:
        x["players"] = {str(k): v for k, v in x["players"].items()}

    # recoveries in advantageous positions
    for p in poss:
        if p.start_reason != "recovery":
            continue
        tm, o = p.team, 1 - p.team
        bx = _ball_at(b, p.start, (p.x0, p.y0))
        d = snap.depth(tm, bx[0])
        opp = snap.outfield(p.start, o)
        own = snap.outfield(p.start, tm)
        n_opp = int((snap.depth(tm, opp["x"].to_numpy()) > d).sum())
        n_own = int((snap.depth(tm, own["x"].to_numpy()) >= d - 1.0).sum())
        lists["recoveries"].append(
            {
                "t": t(p.start),
                "frame": int(p.start),
                "team": int(tm),
                "track_id": int(p.players[0]),
                "x": round(float(bx[0]), 1),
                "y": round(float(bx[1]), 1),
                "opponents_ahead": n_opp,
                "team_mates_ahead": n_own,
                "advantageous": n_opp <= n_own,
            }
        )
    for tm in (0, 1):
        rc = [r for r in lists["recoveries"] if r["team"] == tm]
        adv = sum(r["advantageous"] for r in rc)
        teams[str(tm)]["recoveries"] = {
            "count": len(rc),
            "advantageous": adv,
            "share_pct": round(100 * adv / len(rc), 1) if rc else None,
        }

    lists["overtaking_passes"] = sorted(lists["overtaking_passes"], key=lambda r: -r["overtaken"])[:20]
    score_end = list(score_start)
    for g in goals:
        if len(play) and g.frame <= play.index.max():
            score_end[g.team] += 1
    return {
        "ball_in_play_pct": round(float(play.mean() * 100), 1) if len(play) else None,
        "score": {"start": list(score_start), "end": score_end, "goals_from": "given" if given_goals else "detected"},
        "goals": [{"t": t(g.frame), **asdict(g)} for g in in_clip],
        "shots": [{"t": t(s.frame), **asdict(s), "on_goal_unblocked": s.on_goal_unblocked} for s in shots],
        "possessions": [
            {
                "t": t(p.start),
                "frame": int(p.start),
                "end_frame": int(p.end),
                "team": p.team,
                "seconds": round((p.end - p.start + 1) / fps, 1),
                "players": len(p.players),
                "touches": p.touches,
                "start_reason": p.start_reason,
                "end_reason": p.end_reason,
                "dangerous": p.dangerous,
                "own_goal": p.own_goal,
                "x0": p.x0,
                "y0": p.y0,
                "x1": p.x1,
                "y1": p.y1,
            }
            for p in poss
        ],
        "high_intensity_runs": runs,
        "hull_series": [[int(r.frame), int(r.team), round(float(r.area_m2))] for r in hulls.itertuples(index=False)],
        "teams": teams,
        **lists,
        "_owner": owner,
        "_goals": goals,
        "_shots": shots,
        "_in_play": play,
        "_poss": poss,
    }
