"""Pressing and the defensive block: how high a team defends, how compact it stays, how hard
it presses the ball, how fast it wins the ball back, and where opponents get through its press.

All of it is measured while the *other* team has the ball. Coordinates are the analysis's:
metres on a 105 x 68 pitch, y from the far touchline, and `to_right[team]` says which way a
team attacks.

* **Block.** Sampled a few times a second while the opponent has the ball: the back line
  (mean depth of the 4 deepest outfielders, from the team's own goal line), the front line
  (the 2 most advanced), the gaps between lines, length and width. The block is *high* when
  the back line stands 40 m or more from goal, *low* under 25 m, *mid* in between.
* **Pressure on the ball.** While an opponent controls the ball, the distance from the ball
  to the nearest defender. Under 5 m counts as pressed. Split by where the ball is, so a team
  that presses high shows it in the opponent's defensive third.
* **PPDA** (passes allowed per defensive action): opponent passes in their own 60% of the
  pitch, divided by the team's interceptions and duels won there. Lower means more pressing.
* **Winning the ball back.** After each ball lost in play, the time until the team has it
  again, if it does before the ball goes dead.
* **Press broken.** An opponent possession that starts in the opponent's own half with the
  ball under pressure in its first 4 seconds is a *pressed* possession. It is *broken* when the
  ball then gets 20 m further forward and into the pressing team's half. The pass or carry
  that took it there is where the press was beaten.

Limits from video: the ball has no height, so a long ball over the press and a pass along the
ground look alike; "pressure" is distance only, not body shape or speed of approach.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..vision.calibration import LENGTH, WIDTH

HIGH_LINE_M = 40.0
LOW_LINE_M = 25.0
PRESS_M = 5.0
NEAR_M = 10.0
PRESSED_START_S = 4.0
BREAK_GAIN_M = 20.0
REGAIN_FAST_S = 5.0
REGAIN_SLOW_S = 10.0
PPDA_ZONE = 0.6 * LENGTH  # the opponent's own 60%


def depth(team: int, x, to_right: dict) -> np.ndarray | float:
    """Distance from the team's own goal line."""
    return x if to_right.get(team, True) else LENGTH - x


def lane(y: float, attacking_right: bool) -> str:
    """'left', 'centre' or 'right' as the attacking team sees it (facing the goal it attacks)."""
    y = float(y)
    side = y if attacking_right else WIDTH - y  # small = the attacker's left
    return "left" if side < WIDTH / 3 else ("centre" if side < 2 * WIDTH / 3 else "right")


def third_of(d: float) -> str:
    return "defensive" if d < LENGTH / 3 else ("middle" if d < 2 * LENGTH / 3 else "final")


def _carrier_frames(spells, lo: int, hi: int) -> np.ndarray:
    """Team controlling the ball in each frame from lo to hi (-1 when nobody is on it)."""
    out = np.full(hi - lo + 1, -1, int)
    for s in spells:
        a, b = max(int(s.start), lo), min(int(s.end), hi)
        if b >= a:
            out[a - lo : b - lo + 1] = int(s.team)
    return out


def _ball_xy(b: pd.DataFrame) -> pd.DataFrame:
    return b.drop_duplicates("frame").set_index("frame")[["x", "y"]].astype(float).sort_index()


def _drop_keeper(pts: np.ndarray, team: int, to_right: dict) -> np.ndarray:
    d = depth(team, pts[:, 0], to_right)
    o = np.argsort(d)
    if len(o) >= 2 and d[o[1]] - d[o[0]] > 8 and d[o[0]] < 20:
        return np.delete(pts, o[0], axis=0)
    return pts


def _med(v) -> float | None:
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.median(v)), 1) if v else None


def _pct(a: int, n: int) -> float | None:
    return round(100.0 * a / n, 1) if n else None


def analyse(
    kin: pd.DataFrame,
    ball: pd.DataFrame,
    spells: list,
    passes: list,
    poss: list,
    owner: pd.Series,
    fps: float,
    to_right: dict[int, bool],
    origin: int | None = None,
    per_second: int = 5,
) -> dict:
    """Pressing and block measures for both teams. `ball` is the filled ball track, `poss` the
    possessions from `actions.possessions`, `owner` the team in possession per frame."""
    b = _ball_xy(ball)
    players = kin[kin["team"] >= 0]
    if players.empty or b.empty:
        return {"teams": {"0": {}, "1": {}}, "losses": [], "breaks": []}
    lo, hi = int(players["frame"].min()), int(players["frame"].max())
    origin = lo if origin is None else int(origin)

    def t(f) -> float:
        return round((int(f) - origin) / fps, 1)

    step = max(1, int(round(fps / per_second)))
    frames = np.arange(lo, hi + 1, step)
    by = dict(tuple(players[players["frame"].isin(frames)].groupby("frame")))
    carrier = _carrier_frames(spells, lo, hi)
    own = owner.reindex(frames).fillna(-1).astype(int).to_numpy() if owner is not None else np.full(len(frames), -1)

    block_rows: list[dict] = []
    pressure_rows: list[dict] = []
    for f, o in zip(frames, own, strict=True):
        g = by.get(int(f))
        if g is None or o < 0:
            continue
        defending = 1 - int(o)
        bx = b.loc[f].to_numpy() if f in b.index else np.array([np.nan, np.nan])
        pts = g.loc[g["team"] == defending, ["x", "y"]].to_numpy(float)
        if len(pts) >= 8 and np.isfinite(bx).all():
            out = _drop_keeper(pts, defending, to_right)
            d = np.sort(depth(defending, out[:, 0], to_right))
            if len(d) >= 7:
                back, front = d[:4], d[-2:]
                mid = d[4:-2]
                ball_d = float(depth(defending, bx[0], to_right))
                block_rows.append(
                    {
                        "frame": int(f),
                        "team": defending,
                        "back": float(back.mean()),
                        "mid": float(mid.mean()) if len(mid) else np.nan,
                        "front": float(front.mean()),
                        "length": float(d[-1] - d[0]),
                        "width": float(out[:, 1].max() - out[:, 1].min()),
                        "gap_dm": float(mid.mean() - back.mean()) if len(mid) else np.nan,
                        "gap_ma": float(front.mean() - mid.mean()) if len(mid) else np.nan,
                        "y0": float(out[:, 1].min()),
                        "y1": float(out[:, 1].max()),
                        "zone": "their_third" if ball_d >= 2 * LENGTH / 3 else ("middle" if ball_d >= LENGTH / 3 else "our_third"),
                    }
                )
        # pressure: only while an attacker is actually on the ball
        if carrier[int(f) - lo] == int(o) and np.isfinite(bx).all() and len(pts):
            dist = np.hypot(pts[:, 0] - bx[0], pts[:, 1] - bx[1])
            ball_d_att = float(depth(int(o), bx[0], to_right))  # from the attacker's own goal
            pressure_rows.append(
                {
                    "frame": int(f),
                    "team": defending,
                    "nearest": float(dist.min()),
                    "near": int((dist <= NEAR_M).sum()),
                    "zone": "high" if ball_d_att < LENGTH / 3 else ("middle" if ball_d_att < 2 * LENGTH / 3 else "low"),
                }
            )
    blocks = pd.DataFrame(block_rows)
    press = pd.DataFrame(pressure_rows)
    nearest_at = dict(zip(press["frame"], press["nearest"], strict=True)) if len(press) else {}

    # balls lost and won back
    poss = sorted(poss, key=lambda p: p.start)
    losses: list[dict] = []
    for i, p in enumerate(poss):
        if p.end_reason != "lost":
            continue
        regain = None
        for q in poss[i + 1 :]:
            if q.team == p.team:
                if q.start_reason == "recovery":
                    regain = q
                break
            if q.end_reason in ("out", "goal", "end"):
                break  # the ball went dead before the team got it back
        secs = (regain.start - p.end) / fps if regain is not None else None
        losses.append(
            {
                "t": t(p.end),
                "frame": int(p.end),
                "team": int(p.team),
                "x": p.x1,
                "y": p.y1,
                "half": "own" if depth(p.team, p.x1, to_right) < LENGTH / 2 else "opponent",
                "third": third_of(float(depth(p.team, p.x1, to_right))),
                "regained_s": round(secs, 1) if secs is not None else None,
                "regain_frame": int(regain.start) if regain is not None else None,
                "regain_x": regain.x0 if regain is not None else None,
                "regain_y": regain.y0 if regain is not None else None,
                "countable": (hi - p.end) / fps >= REGAIN_SLOW_S,  # enough clip left to tell
            }
        )

    # pressed possessions and where the press was broken
    breaks: list[dict] = []
    pressed_n = {0: 0, 1: 0}
    passes_by_team = {tm: [ps for ps in passes if ps.team == tm and ps.kind == "pass" and ps.complete] for tm in (0, 1)}
    for p in poss:
        att, dfd = int(p.team), 1 - int(p.team)
        d0 = float(depth(att, p.x0, to_right))
        if d0 >= LENGTH / 2:
            continue
        early = [nearest_at[f] for f in range(p.start, min(p.end, p.start + int(PRESSED_START_S * fps)) + 1) if f in nearest_at]
        if not early or min(early) > PRESS_M:
            continue
        pressed_n[dfd] += 1
        target = max(LENGTH / 2, d0 + BREAK_GAIN_M)
        seg = b.loc[p.start : p.end]
        if seg.empty:
            continue
        reach = depth(att, seg["x"].to_numpy(), to_right) >= target
        if not reach.any():
            continue
        f_hit = int(seg.index[int(np.argmax(reach))])
        how, x0, y0 = "carry", None, None
        for ps in passes_by_team[att]:
            if ps.frame <= f_hit <= ps.end_frame + 2 and p.start <= ps.frame <= p.end:
                how, x0, y0 = "pass", ps.x0, ps.y0
                x1, y1 = ps.x1, ps.y1
                break
        if how == "carry":
            sp = next((s for s in spells if s.team == att and s.start <= f_hit <= s.end + 2), None)
            x0, y0 = (sp.x, sp.y) if sp is not None else (p.x0, p.y0)
            x1, y1 = (float(v) for v in b.loc[f_hit])
        breaks.append(
            {
                "t": t(f_hit),
                "frame": f_hit,
                "possession_frame": int(p.start),
                "team": att,  # the team that beat the press
                "against": dfd,
                "how": how,
                "x0": round(float(x0), 1),
                "y0": round(float(y0), 1),
                "x1": round(float(x1), 1),
                "y1": round(float(y1), 1),
                "lane": lane(y0, to_right.get(att, True)),
                "seconds": round((f_hit - p.start) / fps, 1),
            }
        )

    teams: dict = {}
    for tm in (0, 1):
        opp = 1 - tm
        res: dict = {}
        bk = blocks[blocks["team"] == tm] if len(blocks) else blocks
        if len(bk):
            back = bk["back"].to_numpy()
            style_share = {
                "high": _pct(int((back >= HIGH_LINE_M).sum()), len(back)),
                "mid": _pct(int(((back >= LOW_LINE_M) & (back < HIGH_LINE_M)).sum()), len(back)),
                "low": _pct(int((back < LOW_LINE_M).sum()), len(back)),
            }
            line = float(np.median(back))
            to_x = (lambda d: d) if to_right.get(tm, True) else (lambda d: LENGTH - d)
            res["block"] = {
                "samples": int(len(bk)),
                "style": "high" if line >= HIGH_LINE_M else ("mid" if line >= LOW_LINE_M else "low"),
                "style_share_pct": style_share,
                "line_height_m": _med(bk["back"]),
                "midfield_m": _med(bk["mid"]),
                "front_m": _med(bk["front"]),
                "length_m": _med(bk["length"]),
                "width_m": _med(bk["width"]),
                "gap_def_mid_m": _med(bk["gap_dm"]),
                "gap_mid_att_m": _med(bk["gap_ma"]),
                # the median block drawn on the pitch, in the analysis's coordinates
                "draw": {
                    "back_x": round(float(to_x(np.median(bk["back"]))), 1),
                    "mid_x": round(float(to_x(np.nanmedian(bk["mid"]))), 1) if bk["mid"].notna().any() else None,
                    "front_x": round(float(to_x(np.median(bk["front"]))), 1),
                    "y0": round(float(np.median(bk["y0"])), 1),
                    "y1": round(float(np.median(bk["y1"])), 1),
                },
                "by_ball_zone": {
                    z: {"samples": int(len(g)), "line_height_m": _med(g["back"]), "length_m": _med(g["length"])}
                    for z, g in bk.groupby("zone")
                    if len(g) >= 3
                },
            }
        pr = press[press["team"] == tm] if len(press) else press
        if len(pr):
            res["pressure"] = {
                "samples": int(len(pr)),
                "pressed_pct": _pct(int((pr["nearest"] <= PRESS_M).sum()), len(pr)),
                "nearest_m": _med(pr["nearest"]),
                "near_10m": round(float(pr["near"].mean()), 1),
                "by_zone_pct": {
                    z: _pct(int((g["nearest"] <= PRESS_M).sum()), len(g)) for z, g in pr.groupby("zone") if len(g) >= 3
                },
            }
        # PPDA: the opponent's passes in its own 60%, per interception or duel won there
        opp_passes = [p for p in passes if p.team == opp and p.kind in ("pass", "interception") and depth(opp, p.x0, to_right) < PPDA_ZONE]
        won = [p for p in passes if p.team == opp and p.kind in ("interception", "duel") and depth(opp, p.x1, to_right) < PPDA_ZONE]
        res["ppda"] = {
            "passes": len(opp_passes),
            "defensive_actions": len(won),
            "value": round(len(opp_passes) / len(won), 1) if won else None,
        }
        ls = [x for x in losses if x["team"] == tm and x["countable"]]
        fast = [x for x in ls if x["regained_s"] is not None and x["regained_s"] <= REGAIN_FAST_S]
        slow = [x for x in ls if x["regained_s"] is not None and x["regained_s"] <= REGAIN_SLOW_S]
        res["regains"] = {
            "losses": len(ls),
            "within_5s": len(fast),
            "within_10s": len(slow),
            "pct_5s": _pct(len(fast), len(ls)),
            "pct_10s": _pct(len(slow), len(ls)),
            "median_s": _med([x["regained_s"] for x in ls if x["regained_s"] is not None]),
            "lost_in_own_half": sum(x["half"] == "own" for x in losses if x["team"] == tm),
        }
        br = [x for x in breaks if x["against"] == tm]
        res["press_broken"] = {
            "pressed_possessions": pressed_n[tm],
            "broken": len(br),
            "broken_pct": _pct(len(br), pressed_n[tm]),
            "by_lane": {k: sum(x["lane"] == k for x in br) for k in ("left", "centre", "right")},
            "by_how": {k: sum(x["how"] == k for x in br) for k in ("pass", "carry")},
        }
        teams[str(tm)] = res
    for x in losses:
        x.pop("countable", None)
    return {"teams": teams, "losses": losses, "breaks": breaks}
