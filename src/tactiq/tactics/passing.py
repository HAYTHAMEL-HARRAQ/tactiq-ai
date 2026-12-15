"""Passes and passing networks, rebuilt from player and ball positions.

Video gives no event data, so passes are inferred from who has the ball:

1. **Control.** In each frame the player nearest the ball controls it when they are within
   `reach` metres and the ball is slow enough to be at their feet (a ball flying past a
   player at 15 m/s is not controlled). A player needs `hold_s` seconds of control in a row
   for it to count as a touch spell, so the ball brushing past someone does not count.
2. **Passes.** Two touch spells in a row by different players of the same team are a pass
   from the first to the second. Spells by players of different teams are a turnover:
   an interception when the ball travelled more than `min_pass_m` between them (so a pass
   was played and the other team got it), otherwise a duel won.
3. **Networks.** Per team, nodes are players (tracks) at the average place they touched the
   ball, sized by touches; edges count passes between two players in either direction.

Track ids come from the tracker, not from shirt numbers: a player who leaves the shot and
comes back gets a new id. The network keeps each team's most involved tracks (11 by default)
and says how many passes it left out.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH
from . import metrics


@dataclass
class Spell:
    track_id: int
    team: int
    start: int
    end: int
    x: float
    y: float


@dataclass
class PassEvent:
    frame: int  # frame the ball left the passer
    end_frame: int  # frame the next player controlled it
    team: int
    from_id: int
    to_id: int  # receiver; for an interception, the opponent who got the ball
    complete: bool
    x0: float
    y0: float
    x1: float
    y1: float
    length_m: float
    progressive: bool  # 10 m or more closer to the opponent's goal (completed passes only)
    kind: str  # "pass", "interception" or "duel"


def fill_ball(ball: pd.DataFrame, fps: float, max_gap_s: float = 1.0) -> pd.DataFrame:
    """Interpolate short gaps in the ball track (detectors miss the ball often), and smooth."""
    b = ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].astype(float).sort_index()
    full = pd.RangeIndex(int(b.index.min()), int(b.index.max()) + 1) if len(b) else b.index
    b = b.reindex(full)
    b = b.interpolate(limit=int(max_gap_s * fps), limit_area="inside")
    b = b.rolling(3, center=True, min_periods=1).median()
    b.index.name = "frame"
    return b.reset_index()


def ball_speed(ball: pd.DataFrame, fps: float) -> pd.Series:
    b = ball.set_index("frame")[["x", "y"]]
    v = np.hypot(b["x"].diff(), b["y"].diff()) * fps
    return v.rolling(3, center=True, min_periods=1).mean().reindex(b.index)


def control(
    pos: pd.DataFrame,
    ball: pd.DataFrame,
    fps: float,
    reach: float = 2.5,
    max_ball_speed: float = 10.0,
    hold_s: float = 0.2,
) -> list[Spell]:
    """Touch spells: who had the ball at their feet, and when."""
    b = ball.dropna(subset=["x", "y"]).copy()
    if b.empty:
        return []
    b["speed"] = ball_speed(ball.dropna(subset=["x", "y"]), fps).to_numpy()
    p = pos.loc[pos["team"] >= 0, ["frame", "track_id", "team", "x", "y"]]
    m = p.merge(b[["frame", "x", "y", "speed"]], on="frame", suffixes=("", "_b"))
    if m.empty:
        return []
    m["d"] = np.hypot(m["x"] - m["x_b"], m["y"] - m["y_b"])
    near = m.loc[m.groupby("frame")["d"].idxmin()]
    near = near[(near["d"] <= reach) & ((near["speed"] <= max_ball_speed) | (near["d"] <= 1.0))]
    need = max(1, int(round(hold_s * fps)))
    spells: list[Spell] = []
    run: list = []

    def close():
        if len(run) >= need:
            g = pd.DataFrame(run)
            spells.append(
                Spell(
                    int(g["track_id"].iat[0]),
                    int(g["team"].iat[0]),
                    int(g["frame"].iat[0]),
                    int(g["frame"].iat[-1]),
                    float(g["x_b"].mean()),
                    float(g["y_b"].mean()),
                )
            )

    last_frame = None
    for r in near[["frame", "track_id", "team", "x_b", "y_b"]].itertuples(index=False):
        same = run and r.track_id == run[-1]["track_id"] and r.frame - last_frame <= max(2, need)
        if not same:
            close()
            run = []
        run.append(r._asdict())
        last_frame = r.frame
    close()
    return spells


def passes_from_spells(
    spells: list[Spell],
    ball: pd.DataFrame,
    fps: float,
    to_right: dict[int, bool],
    max_gap_s: float = 4.0,
    min_pass_m: float = 5.0,
) -> list[PassEvent]:
    b = ball.set_index("frame")[["x", "y"]]
    out = []
    for a, c in zip(spells, spells[1:], strict=False):
        if c.start - a.end > max_gap_s * fps or a.track_id == c.track_id:
            continue
        x0, y0 = _at(b, a.end, (a.x, a.y))
        x1, y1 = _at(b, c.start, (c.x, c.y))
        length = float(np.hypot(x1 - x0, y1 - y0))
        if a.team == c.team:
            if length < 2.0:
                continue  # two team-mates around one ball: not a pass
            kind, complete = "pass", True
        else:
            kind, complete = ("interception" if length >= min_pass_m else "duel"), False
        gain = (x1 - x0) if to_right.get(a.team, True) else (x0 - x1)
        out.append(
            PassEvent(
                a.end,
                c.start,
                a.team,
                a.track_id,
                c.track_id,
                complete,
                round(x0, 1),
                round(y0, 1),
                round(x1, 1),
                round(y1, 1),
                round(length, 1),
                bool(complete and gain >= 10.0),
                kind,
            )
        )
    return out


def _at(b: pd.DataFrame, frame: int, default) -> tuple[float, float]:
    if frame in b.index and np.isfinite(b.loc[frame]).all():
        return float(b.loc[frame, "x"]), float(b.loc[frame, "y"])
    return float(default[0]), float(default[1])


def network(passes: list[PassEvent], spells: list[Spell], team: int, max_nodes: int = 11) -> dict:
    """Nodes (average touch position, touches, passes) and edges (pass counts) for one team."""
    sp = pd.DataFrame([asdict(s) for s in spells if s.team == team])
    ps = [p for p in passes if p.team == team and p.kind == "pass"]
    if sp.empty:
        return {"team": team, "nodes": [], "edges": [], "passes": len(ps), "passes_left_out": 0}
    nodes = sp.groupby("track_id").agg(touches=("start", "size"), x=("x", "mean"), y=("y", "mean"))
    made = pd.Series([p.from_id for p in ps], dtype=int).value_counts()
    got = pd.Series([p.to_id for p in ps], dtype=int).value_counts()
    nodes["passes_made"] = made.reindex(nodes.index).fillna(0).astype(int)
    nodes["passes_received"] = got.reindex(nodes.index).fillna(0).astype(int)
    nodes["involvement"] = nodes["touches"] + nodes["passes_made"] + nodes["passes_received"]
    keep = nodes.sort_values("involvement", ascending=False).head(max_nodes)
    pairs: dict[tuple[int, int], int] = {}
    left_out = 0
    for p in ps:
        if p.from_id in keep.index and p.to_id in keep.index:
            k = (min(p.from_id, p.to_id), max(p.from_id, p.to_id))
            pairs[k] = pairs.get(k, 0) + 1
        else:
            left_out += 1
    total = max(len(ps), 1)
    share = (keep["passes_made"] + keep["passes_received"]) / (2 * total)
    return {
        "team": team,
        "nodes": [
            {
                "id": int(i),
                "x": round(float(r.x), 1),
                "y": round(float(r.y), 1),
                "touches": int(r.touches),
                "passes_made": int(r.passes_made),
                "passes_received": int(r.passes_received),
                "share_of_passes": round(float(share.loc[i]), 3),
            }
            for i, r in keep.iterrows()
        ],
        "edges": [{"a": a, "b": b, "passes": n} for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1])],
        "passes": len(ps),
        "passes_left_out": left_out,
    }


def summary(passes: list[PassEvent], team: int) -> dict:
    """Totals for one team: attempts, completion, progressive passes, average length."""
    mine = [p for p in passes if p.team == team and p.kind in ("pass", "interception")]
    done = [p for p in mine if p.complete]
    return {
        "attempts": len(mine),
        "completed": len(done),
        "completion_pct": round(100 * len(done) / len(mine), 1) if mine else None,
        "progressive": sum(p.progressive for p in done),
        "avg_length_m": round(float(np.mean([p.length_m for p in done])), 1) if done else None,
        "intercepted": sum(p.kind == "interception" for p in mine),
        "duels_lost": sum(1 for p in passes if p.team == team and p.kind == "duel"),
    }


def analyse(pos: pd.DataFrame, ball: pd.DataFrame, fps: float, max_nodes: int = 11) -> dict:
    """Spells, passes, networks and totals for both teams."""
    ball = fill_ball(ball, fps)
    spells = control(pos, ball, fps)
    kin_like = pos[pos["team"] >= 0]
    to_right = {t: metrics.attacking_right(kin_like, t) for t in (0, 1)} if len(kin_like) else {}
    passes = passes_from_spells(spells, ball, fps, to_right)
    return {
        "spells": len(spells),
        "attacking_right": {str(t): v for t, v in to_right.items()},
        "passes": [asdict(p) for p in passes],
        "teams": {str(t): summary(passes, t) for t in (0, 1)},
        "networks": {str(t): network(passes, spells, t, max_nodes) for t in (0, 1)},
    }


def third(x: float, to_right: bool) -> str:
    """'defensive', 'middle' or 'final' third, seen from a team attacking `to_right`."""
    d = x if to_right else LENGTH - x
    return "defensive" if d < LENGTH / 3 else ("middle" if d < 2 * LENGTH / 3 else "final")
