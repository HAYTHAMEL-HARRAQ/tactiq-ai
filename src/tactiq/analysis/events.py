"""Key moments, found in the measured data: regains and turnovers, counters, high regains, long
and progressive passes, entries into the penalty area, and long spells of possession.

Everything here is computed from positions; nothing is guessed. Team 0 attacks left to right
(the match analysis normalises the halves before calling this).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH, WIDTH

LONG_PASS_M = 30.0
LONG_SPELL_S = 20.0
BOX_DEPTH = 16.5
BOX_HALF_WIDTH = 20.16


def _clock(t: float) -> str:
    m, s = divmod(int(round(t)), 60)
    return f"{m}:{s:02d}"


def _third(x: float, team: int) -> str:
    d = x if team == 0 else LENGTH - x  # distance from the team's own goal line
    return "defensive" if d < LENGTH / 3 else ("middle" if d < 2 * LENGTH / 3 else "final")


def in_box(x, y, attacking_team: int):
    """Inside the penalty area the team attacks."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    deep = x > LENGTH - BOX_DEPTH if attacking_team == 0 else x < BOX_DEPTH
    return deep & (np.abs(y - WIDTH / 2) < BOX_HALF_WIDTH)


def detect(seg: dict, fps: float, names: tuple[str, str]) -> list[dict]:
    """A time-ordered list of key moments, each with a short plain-language description."""
    out: list[dict] = []
    t0 = None
    kin = seg.get("_kin")
    if kin is not None and len(kin):
        t0 = int(kin["frame"].min())

    def at(frame: int) -> float:
        return (frame - (t0 or 0)) / fps

    for tr in seg.get("transitions", []):
        team = int(tr["to_team"])
        where = _third(tr["x"], team)
        kind = "counter" if tr["counter"] else ("high_regain" if where == "final" else "regain")
        if kind == "regain" and where != "defensive":
            # ordinary midfield regains are many; keep them for the counts, not the timeline
            importance = 1
        else:
            importance = 3 if kind == "counter" else 2
        loser = names[int(tr["from_team"])]
        text = {
            "counter": f"{names[team]} win the ball from {loser} and break: the ball travels 25 m or more forward within 10 s",
            "high_regain": f"{names[team]} win the ball back in the final third, near the goal {loser} defend",
            "regain": f"{names[team]} win the ball back in the {where} third",
        }[kind]
        out.append(
            {
                "t": round(at(tr["frame"]), 1),
                "frame": int(tr["frame"]),
                "team": team,
                "type": kind,
                "where": where,
                "x": tr["x"],
                "y": tr["y"],
                "importance": importance,
                "text": text,
            }
        )

    for p in seg.get("passes", []):
        team = int(p["team"])
        if p["kind"] == "interception":
            other = names[1 - team]
            out.append(
                {
                    "t": round(at(p["frame"]), 1),
                    "frame": int(p["frame"]),
                    "team": 1 - team,
                    "type": "interception",
                    "where": _third(p["x0"], 1 - team) if "x0" in p else None,
                    "x": p.get("x0"),
                    "y": p.get("y0"),
                    "importance": 2 if _third(p.get("x0", LENGTH / 2), team) == "defensive" else 1,
                    "text": f"{other} intercept a pass by {names[team]}",
                }
            )
        elif p["kind"] == "pass" and p["complete"] and (p["length_m"] >= LONG_PASS_M or p["progressive"]):
            long_ = p["length_m"] >= LONG_PASS_M
            out.append(
                {
                    "t": round(at(p["frame"]), 1),
                    "frame": int(p["frame"]),
                    "team": team,
                    "type": "long_pass" if long_ else "progressive_pass",
                    "where": _third(p.get("x0", LENGTH / 2), team),
                    "x": p.get("x0"),
                    "y": p.get("y0"),
                    "importance": 2 if long_ and p["progressive"] else 1,
                    "text": f"{names[team]} complete a {p['length_m']:.0f} m pass"
                    + (" that moves the ball 10 m or more toward goal" if p["progressive"] else ""),
                }
            )

    ball = seg.get("_ball")
    owner = seg.get("_owner")
    if ball is not None and owner is not None and len(ball):
        b = ball.set_index("frame")
        o = owner.reindex(b.index).fillna(-1).astype(int)
        for team in (0, 1):
            inside = pd.Series(in_box(b["x"], b["y"], team), index=b.index) & (o == team)
            starts = inside & ~inside.shift(1, fill_value=False)
            last = -10**9
            for f in inside.index[starts]:
                if f - last < 5 * fps:
                    continue  # one entry per attack
                last = f
                out.append(
                    {
                        "t": round(at(int(f)), 1),
                        "frame": int(f),
                        "team": team,
                        "type": "box_entry",
                        "where": "final",
                        "x": round(float(b.loc[f, "x"]), 1),
                        "y": round(float(b.loc[f, "y"]), 1),
                        "importance": 2,
                        "text": f"{names[team]} take the ball into the penalty area",
                    }
                )
        # long spells of possession
        vals = o.to_numpy()
        frames = o.index.to_numpy()
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[j + 1] == vals[i]:
                j += 1
            dur = (frames[j] - frames[i] + 1) / fps
            if vals[i] >= 0 and dur >= LONG_SPELL_S:
                team = int(vals[i])
                n = sum(
                    1
                    for p in seg.get("passes", [])
                    if p["team"] == team and p["complete"] and p["kind"] == "pass" and frames[i] <= p["frame"] <= frames[j]
                )
                out.append(
                    {
                        "t": round(at(int(frames[i])), 1),
                        "frame": int(frames[i]),
                        "team": team,
                        "type": "long_possession",
                        "where": None,
                        "x": None,
                        "y": None,
                        "importance": 2,
                        "duration_s": round(dur, 1),
                        "text": f"{names[team]} keep the ball for {dur:.0f} s with {n} completed passes",
                    }
                )
            i = j + 1

    out.sort(key=lambda e: e["t"])
    for e in out:
        e["clock"] = _clock(e["t"])
    return out


def counts(events: list[dict]) -> dict:
    """Events by type and team."""
    c: dict = {}
    for e in events:
        c.setdefault(e["type"], {"0": 0, "1": 0})[str(e["team"])] += 1
    return c
