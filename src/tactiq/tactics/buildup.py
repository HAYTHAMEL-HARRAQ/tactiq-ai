"""Build-up patterns: how a team moves the ball from its own third to the opponent's box.

Measured while the team has the ball, in the analysis's coordinates (`to_right[team]` says
which way it attacks). Thirds are counted from the team's own goal line: defensive under
35 m, middle 35 to 70 m, final third beyond.

* **Pass networks by phase.** Passes split by where they start: the build-up (own third),
  progression (middle third) and the final third, each with its own network, so a team that
  builds through its centre-backs but attacks through one winger shows both.
* **Progression.** Forward metres gained by completed passes and by carries (a player's touch
  spell that moves the ball forward), and progressive carries (10 m or more forward).
* **Final-third and box entries.** Each time the ball crosses into the final third, or into
  the opponent's penalty area, during the team's possession: whether a pass or a carry took it
  there, and down which lane (left, centre or right as the attacking team sees it).
* **Build-ups.** Possessions that start in the team's own third, and how far they got: the
  middle third, the final third, the box, a shot. A build-up whose first pass travels 30 m or
  more counts as starting long.

Limits from video: passes are inferred from who is nearest the ball, and the ball has no
height, so a header and a pass on the ground count alike.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH, WIDTH
from . import passing
from .pressing import depth, lane

THIRD = LENGTH / 3
BOX_DEPTH = LENGTH - 16.5
BOX_HALF_WIDTH = 20.16
LONG_PASS_M = 30.0
PROGRESSIVE_CARRY_M = 10.0
PHASES = ("build_up", "progression", "final_third")
PHASE_LABEL = {"build_up": "Build-up (own third)", "progression": "Progression (middle third)", "final_third": "Final third"}


def phase_of(d: float) -> str:
    return "build_up" if d < THIRD else ("progression" if d < 2 * THIRD else "final_third")


def in_box(d: float, y: float) -> bool:
    return d >= BOX_DEPTH and abs(y - WIDTH / 2) <= BOX_HALF_WIDTH


def _pct(a: int, n: int) -> float | None:
    return round(100.0 * a / n, 1) if n else None


def analyse(
    ball: pd.DataFrame,
    spells: list,
    passes: list,
    poss: list,
    fps: float,
    to_right: dict[int, bool],
    origin: int | None = None,
    shots: list | None = None,
) -> dict:
    """Build-up measures for both teams. `ball` is the filled ball track, `poss` the
    possessions from `actions.possessions`, `shots` the shots from `actions.detect_shots`."""
    b = ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].astype(float).sort_index()
    if b.empty:
        return {"teams": {"0": {}, "1": {}}, "entries": [], "build_ups": [], "carries": []}
    origin = int(b.index.min()) if origin is None else int(origin)

    def t(f) -> float:
        return round((int(f) - origin) / fps, 1)

    def ball_at(f: int):
        if f in b.index:
            v = b.loc[f].to_numpy()
            if np.isfinite(v).all():
                return v
        return None

    shots = shots or []
    entries: list[dict] = []
    build_ups: list[dict] = []
    carries: list[dict] = []
    teams: dict = {}

    # progressive carries: one player's touch spell moving the ball forward
    for s in spells:
        a, z = ball_at(int(s.start)), ball_at(int(s.end))
        if a is None or z is None:
            continue
        gain = float(depth(s.team, z[0], to_right) - depth(s.team, a[0], to_right))
        if gain > 0:
            carries.append(
                {
                    "t": t(s.start),
                    "frame": int(s.start),
                    "end_frame": int(s.end),
                    "team": int(s.team),
                    "track_id": int(s.track_id),
                    "x0": round(float(a[0]), 1),
                    "y0": round(float(a[1]), 1),
                    "x1": round(float(z[0]), 1),
                    "y1": round(float(z[1]), 1),
                    "gain_m": round(gain, 1),
                    "progressive": gain >= PROGRESSIVE_CARRY_M,
                }
            )

    for p in sorted(poss, key=lambda p: p.start):
        tm = int(p.team)
        right = to_right.get(tm, True)
        seg = b.loc[p.start : p.end].dropna()
        if seg.empty:
            continue
        d = np.asarray(depth(tm, seg["x"].to_numpy(), to_right), float)
        ys = seg["y"].to_numpy()
        fr = seg.index.to_numpy()
        my_passes = [ps for ps in passes if ps.team == tm and ps.kind in ("pass", "interception") and p.start <= ps.frame <= p.end]

        def how_at(f: int) -> tuple[str, float | None, float | None]:
            for ps in my_passes:
                if ps.frame <= f <= ps.end_frame + 2:
                    return "pass", ps.x0, ps.y0
            return "carry", None, None

        # entries, with a few metres of hysteresis so a ball rolling on the line counts once
        armed_third = d[0] < 2 * THIRD
        armed_box = not in_box(d[0], ys[0])
        for i in range(len(d)):
            if armed_third and d[i] >= 2 * THIRD:
                how, x0, y0 = how_at(int(fr[i]))
                entries.append(_entry("final_third", fr[i], tm, how, seg.iloc[i], x0, y0, right, t))
                armed_third = False
            elif not armed_third and d[i] < 2 * THIRD - 3:
                armed_third = True
            box = in_box(d[i], ys[i])
            if armed_box and box:
                how, x0, y0 = how_at(int(fr[i]))
                entries.append(_entry("box", fr[i], tm, how, seg.iloc[i], x0, y0, right, t))
                armed_box = False
            elif not armed_box and (d[i] < BOX_DEPTH - 3 or abs(ys[i] - WIDTH / 2) > BOX_HALF_WIDTH + 3):
                armed_box = True

        d0 = float(depth(tm, p.x0, to_right))
        if d0 < THIRD:
            reach = float(d.max())
            got_box = bool(np.any([in_box(dd, yy) for dd, yy in zip(d, ys, strict=True)]))
            first = next((ps for ps in my_passes), None)
            hit_final = np.argmax(d >= 2 * THIRD) if (d >= 2 * THIRD).any() else None
            shot = any(s.team == tm and p.start <= s.frame <= p.end for s in shots)
            outcome = "shot" if shot else ("box" if got_box else ("final_third" if reach >= 2 * THIRD else ("middle_third" if reach >= THIRD else "own_third")))
            build_ups.append(
                {
                    "t": t(p.start),
                    "frame": int(p.start),
                    "end_frame": int(p.end),
                    "team": tm,
                    "x0": p.x0,
                    "y0": p.y0,
                    "seconds": round((p.end - p.start + 1) / fps, 1),
                    "furthest_m": round(reach, 1),
                    "outcome": outcome,
                    "end_reason": p.end_reason,
                    "start": "long" if first is not None and first.length_m >= LONG_PASS_M else ("short" if first is not None else "carry"),
                    "to_final_s": round((fr[hit_final] - p.start) / fps, 1) if hit_final is not None else None,
                    "lane": lane(p.y1, right),
                }
            )

    for tm in (0, 1):
        my = [ps for ps in passes if ps.team == tm and ps.kind in ("pass", "interception")]
        by_phase: dict = {}
        nets: dict = {}
        for ph in PHASES:
            sel = [ps for ps in my if phase_of(float(depth(tm, ps.x0, to_right))) == ph]
            done = [ps for ps in sel if ps.complete]
            fwd = [ps for ps in done if depth(tm, ps.x1, to_right) > depth(tm, ps.x0, to_right)]
            by_phase[ph] = {
                "attempts": len(sel),
                "completed": len(done),
                "completion_pct": _pct(len(done), len(sel)),
                "forward_pct": _pct(len(fwd), len(done)),
                "long_pct": _pct(sum(ps.length_m >= LONG_PASS_M for ps in sel), len(sel)),
            }
            sp = [s for s in spells if s.team == tm and phase_of(float(depth(tm, s.x, to_right))) == ph]
            nets[ph] = passing.network(sel, sp, tm)
        done = [ps for ps in my if ps.complete]
        gain_pass = sum(max(0.0, float(depth(tm, ps.x1, to_right) - depth(tm, ps.x0, to_right))) for ps in done)
        mine_c = [c for c in carries if c["team"] == tm]
        gain_carry = sum(c["gain_m"] for c in mine_c)
        ents = [e for e in entries if e["team"] == tm]
        bu = [x for x in build_ups if x["team"] == tm]
        reached = {k: sum(x["outcome"] in v for x in bu) for k, v in {
            "middle_third": ("middle_third", "final_third", "box", "shot"),
            "final_third": ("final_third", "box", "shot"),
            "box": ("box", "shot"),
            "shot": ("shot",),
        }.items()}  # fmt: skip
        teams[str(tm)] = {
            "passes_by_phase": by_phase,
            "networks": nets,
            "progression": {
                "forward_m_by_pass": round(gain_pass, 1),
                "forward_m_by_carry": round(gain_carry, 1),
                "carry_share_pct": _pct(round(gain_carry), round(gain_pass + gain_carry)),
                "progressive_passes": sum(ps.progressive for ps in done),
                "progressive_carries": sum(c["progressive"] for c in mine_c),
            },
            **{
                f"{kind}_entries": {
                    "count": len(sel),
                    "by_lane": {k: sum(e["lane"] == k for e in sel) for k in ("left", "centre", "right")},
                    "by_how": {k: sum(e["how"] == k for e in sel) for k in ("pass", "carry")},
                }
                for kind, sel in (("final_third", [e for e in ents if e["kind"] == "final_third"]), ("box", [e for e in ents if e["kind"] == "box"]))
            },
            "build_ups": {
                "count": len(bu),
                "reached_pct": {k: _pct(v, len(bu)) for k, v in reached.items()},
                "long_start_pct": _pct(sum(x["start"] == "long" for x in bu), sum(x["start"] != "carry" for x in bu)),
                "median_s_to_final_third": _median([x["to_final_s"] for x in bu if x["to_final_s"] is not None]),
            },
        }
    return {"teams": teams, "entries": entries, "build_ups": build_ups, "carries": [c for c in carries if c["progressive"]]}


def _median(v):
    return round(float(np.median(v)), 1) if v else None


def _entry(kind: str, f, tm: int, how: str, row, x0, y0, right: bool, t) -> dict:
    x, y = float(row["x"]), float(row["y"])
    return {
        "t": t(f),
        "frame": int(f),
        "team": tm,
        "kind": kind,
        "how": how,
        "x": round(x, 1),
        "y": round(y, 1),
        "x0": round(float(x0), 1) if x0 is not None else None,
        "y0": round(float(y0), 1) if y0 is not None else None,
        "lane": lane(y0 if y0 is not None else y, right),
    }
