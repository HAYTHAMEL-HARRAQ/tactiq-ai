"""Opponent scouting: one team's habits across several analysed matches, in one report.

Each match is an analysis (`match.json`) and which side the team was (0 or 1). Positions are
turned so the scouted team always attacks left to right, then the measures are put side by
side per match and combined: totals for counts, the median of the matches for rates. The
habits are plain rules over those numbers, each with the numbers it rests on and the number
of matches behind it, so a coach can see how much to trust it. One match is a sample, not a
habit: the report says so.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ..vision.calibration import LENGTH, WIDTH

LANES = ("left", "centre", "right")


def _get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _num(v):
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def _median(vals):
    v = [x for x in vals if x is not None]
    return round(float(np.median(v)), 1) if v else None


def _turn(x, y, team: int):
    """Positions as if the scouted team attacked left to right (team 1 attacks right to left
    in an analysis)."""
    if x is None or y is None:
        return None, None
    return (round(LENGTH - x, 1), round(WIDTH - y, 1)) if team == 1 else (x, y)


# (key, label, path inside the team's numbers, unit, digits, higher is "more")
MEASURES = [
    ("possession", "Possession", ("possession_pct",), "%", 0),
    ("pass_completion", "Pass completion", ("passing", "completion_pct"), "%", 0),
    ("progressive_passes", "Progressive passes", ("passing", "progressive"), "", 0),
    ("players_per_possession", "Players per possession", ("_actions", "players_per_possession", "mean"), "", 1),
    ("dangerous_share", "Dangerous possessions", ("_actions", "dangerous_possessions", "share_pct"), "%", 0),
    ("line_height", "Back line without the ball (from own goal)", ("_press", "block", "line_height_m"), " m", 0),
    ("block_length", "Block length without the ball", ("_press", "block", "length_m"), " m", 0),
    ("gap_def_mid", "Gap defence to midfield", ("_press", "block", "gap_def_mid_m"), " m", 0),
    ("pressed_pct", "Opponent touches under pressure", ("_press", "pressure", "pressed_pct"), "%", 0),
    ("ppda", "PPDA (passes allowed per defensive action)", ("_press", "ppda", "value"), "", 1),
    ("regain_5s", "Ball won back within 5 s of losing it", ("_press", "regains", "pct_5s"), "%", 0),
    ("press_broken", "Pressed possessions that beat their press", ("_press", "press_broken", "broken_pct"), "%", 0),
    ("long_start", "Build-ups that start long", ("_build", "build_ups", "long_start_pct"), "%", 0),
    ("buildup_final", "Build-ups reaching the final third", ("_build", "build_ups", "reached_pct", "final_third"), "%", 0),
    ("carry_share", "Forward metres gained by carrying", ("_build", "progression", "carry_share_pct"), "%", 0),
    ("final_entries_10", "Final-third entries per 10 min", ("_rate", "final_third"), "", 1),
    ("box_entries_10", "Box entries per 10 min", ("_rate", "box"), "", 1),
    ("distance_per_min", "Distance per minute", ("m_per_min",), " m", 0),
]


def team_numbers(analysis: dict, team: int) -> dict:
    """The scouted team's numbers in one match, with the pressing, build-up and action measures
    folded in so MEASURES can reach them."""
    m = analysis.get("match") or {}
    k = str(team)
    base = dict((m.get("teams") or {}).get(k) or {})
    base["_actions"] = _get(m, "actions", "teams", k) or {}
    base["_press"] = _get(m, "pressing", "teams", k) or {}
    base["_build"] = _get(m, "buildup", "teams", k) or {}
    minutes = _num(m.get("minutes")) or 0.0
    rate = {}
    for kind in ("final_third", "box"):
        c = _get(base["_build"], f"{kind}_entries", "count")
        rate[kind] = round(c / minutes * 10, 1) if c is not None and minutes > 0 else None
    base["_rate"] = rate
    return base


def build(matches: list[dict], name: str) -> dict:
    """`matches`: [{"analysis", "team", "match_id", "title", "opponent"}]. Returns the report."""
    rows = []
    forms: Counter = Counter()
    lanes = {"final_third": Counter(), "box": Counter(), "press_broken_against": Counter(), "build_up_end": Counter()}
    how = {"final_third": Counter(), "press_broken_against": Counter()}
    points: dict[str, list] = {"losses": [], "regains": [], "breaks_against": [], "entries": [], "shots": []}
    totals = Counter()
    minutes = 0.0
    for e in matches:
        a, tm = e["analysis"], int(e["team"])
        m = a.get("match") or {}
        nums = team_numbers(a, tm)
        minutes += _num(m.get("minutes")) or 0.0
        row = {"match_id": e.get("match_id"), "title": e.get("title"), "opponent": e.get("opponent"),
               "minutes": m.get("minutes"), "formation": nums.get("formation"), "values": {}}  # fmt: skip
        for key, _, path, _, _ in MEASURES:
            row["values"][key] = _num(_get(nums, *path))
        score = _get(m, "actions", "score", "end")
        if isinstance(score, list) and len(score) == 2:
            row["score"] = f"{score[tm]}-{score[1 - tm]}"
        rows.append(row)
        if nums.get("formation"):
            forms[nums["formation"]] += 1
        b = nums["_build"]
        for kind in ("final_third", "box"):
            for ln, n in (_get(b, f"{kind}_entries", "by_lane") or {}).items():
                lanes[kind][ln] += n
        for hw, n in (_get(b, "final_third_entries", "by_how") or {}).items():
            how["final_third"][hw] += n
        pb = _get(nums["_press"], "press_broken") or {}
        for ln, n in (pb.get("by_lane") or {}).items():
            lanes["press_broken_against"][ln] += n
        for hw, n in (pb.get("by_how") or {}).items():
            how["press_broken_against"][hw] += n
        totals["pressed_possessions"] += pb.get("pressed_possessions") or 0
        totals["press_broken"] += pb.get("broken") or 0
        reg = _get(nums["_press"], "regains") or {}
        totals["losses"] += reg.get("losses") or 0
        totals["regained_5s"] += reg.get("within_5s") or 0
        totals["lost_in_own_half"] += reg.get("lost_in_own_half") or 0
        bu = _get(b, "build_ups") or {}
        totals["build_ups"] += bu.get("count") or 0
        for x in _get(m, "buildup", "build_ups") or []:
            if x.get("team") == tm and x.get("outcome") in ("final_third", "box", "shot"):
                lanes["build_up_end"][x.get("lane")] += 1
        for x in _get(m, "pressing", "losses") or []:
            if x.get("team") == tm:
                xx, yy = _turn(x.get("x"), x.get("y"), tm)
                points["losses"].append({"x": xx, "y": yy, "match_id": e.get("match_id"), "regained": x.get("regained_s") is not None and x["regained_s"] <= 5})
        for x in _get(m, "pressing", "breaks") or []:
            if x.get("against") == tm:
                x0, y0 = _turn(x.get("x0"), x.get("y0"), tm)
                x1, y1 = _turn(x.get("x1"), x.get("y1"), tm)
                points["breaks_against"].append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "match_id": e.get("match_id")})
        for x in _get(m, "buildup", "entries") or []:
            if x.get("team") == tm:
                xx, yy = _turn(x.get("x"), x.get("y"), tm)
                points["entries"].append({"x": xx, "y": yy, "kind": x.get("kind"), "lane": x.get("lane"), "match_id": e.get("match_id")})
        for x in _get(m, "actions", "shots") or []:
            if x.get("team") == tm:
                xx, yy = _turn(x.get("x"), x.get("y"), tm)
                points["shots"].append({"x": xx, "y": yy, "outcome": x.get("outcome"), "match_id": e.get("match_id")})
        for x in _get(m, "actions", "recoveries") or []:
            if x.get("team") == tm:
                xx, yy = _turn(x.get("x"), x.get("y"), tm)
                points["regains"].append({"x": xx, "y": yy, "advantageous": bool(x.get("advantageous")), "match_id": e.get("match_id")})

    combined = {key: _median([r["values"][key] for r in rows]) for key, *_ in MEASURES}
    habits = _habits(combined, lanes, how, totals, forms, points, len(rows))
    return {
        "team": name,
        "matches": rows,
        "n_matches": len(rows),
        "minutes": round(minutes, 1),
        "measures": [{"key": k, "label": lab, "unit": u, "digits": d, "value": combined[k]} for k, lab, _, u, d in MEASURES],
        "formations": [{"formation": f, "matches": n} for f, n in forms.most_common()],
        "lanes": {k: {ln: int(v.get(ln, 0)) for ln in LANES} for k, v in lanes.items()},
        "how": {k: dict(v) for k, v in how.items()},
        "totals": dict(totals),
        "points": points,
        "habits": habits["habits"],
        "advice": habits["advice"],
        "sample_note": (
            "Built from one match: treat these as what happened in that game, not habits."
            if len(rows) == 1
            else f"Built from {len(rows)} matches ({minutes:.0f} minutes analysed). A habit that holds in only some of them says so."
        ),
    }


def _share(c: Counter) -> tuple[str | None, float, int]:
    n = sum(c.values())
    if not n:
        return None, 0.0, 0
    k, v = c.most_common(1)[0]
    return k, 100.0 * v / n, n


def _habits(v: dict, lanes: dict, how: dict, totals: Counter, forms: Counter, points: dict, n: int) -> dict:
    """Plain rules over the combined numbers. Each habit carries the numbers behind it."""
    habits: list[dict] = []
    advice: list[str] = []

    def add(area: str, text: str, evidence: str):
        habits.append({"area": area, "text": text, "evidence": evidence})

    if forms:
        f, c = forms.most_common(1)[0]
        add("Shape", f"Usually lines up {f}.", f"{f} in {c} of {n} match{'es' if n != 1 else ''}")
    lh = v.get("line_height")
    if lh is not None:
        style = "a high block" if lh >= 40 else ("a mid block" if lh >= 25 else "a low block")
        add("Defending", f"Defends in {style}.", f"back line a median {lh:.0f} m from their own goal without the ball")
        if lh >= 40:
            advice.append("Their back line stands high: runs in behind and balls over the top have space.")
        elif lh < 25:
            advice.append("They sit deep: expect little space in behind; work the ball wide and arrive late in the box.")
    gap = v.get("gap_def_mid")
    if gap is not None and gap >= 15:
        add("Defending", "Leaves space between defence and midfield.", f"median gap of {gap:.0f} m without the ball")
        advice.append(f"Look for players receiving between their lines: the gap behind their midfield is about {gap:.0f} m.")
    pp = v.get("pressed_pct")
    ppda = v.get("ppda")
    if pp is not None:
        word = "presses the ball hard" if pp >= 35 else ("presses selectively" if pp >= 20 else "rarely presses the ball")
        ev = f"opponents under pressure on {pp:.0f}% of their touches"
        if ppda is not None:
            ev += f", PPDA {ppda:.1f}"
        add("Pressing", f"Team {word}.", ev)
    if totals["pressed_possessions"] >= 3:
        rate = 100.0 * totals["press_broken"] / totals["pressed_possessions"]
        ln, share, k = _share(lanes["press_broken_against"])
        text = f"Their press is beaten in {rate:.0f}% of pressed possessions."
        ev = f"{totals['press_broken']} of {totals['pressed_possessions']} pressed possessions got past it"
        if ln and k >= 2:
            text += f" Most often down the attacking team's {ln}."
            ev += f"; {share:.0f}% of those down the attackers' {ln}"
            side = "the middle" if ln == "centre" else f"your {ln} side"
            advice.append(f"Build through {side} against their press: opponents got past it there most ({share:.0f}%).")
        add("Pressing", text, ev)
    if totals["losses"] >= 3:
        r5 = 100.0 * totals["regained_5s"] / totals["losses"]
        add("Transitions", f"Wins the ball back within 5 s after {r5:.0f}% of losses.", f"{totals['regained_5s']} of {totals['losses']} losses")
        if r5 >= 35:
            advice.append("They counter-press quickly: after winning the ball, play the first pass away from the pressure.")
        own = 100.0 * totals["lost_in_own_half"] / totals["losses"]
        if own >= 40:
            add("Build-up", "Loses the ball often in its own half.", f"{totals['lost_in_own_half']} of {totals['losses']} losses in their own half ({own:.0f}%)")
            advice.append("Press their build-up: they lose the ball in their own half often.")
    ls = v.get("long_start")
    if ls is not None:
        word = "goes long from the back" if ls >= 50 else ("mixes short and long build-up" if ls >= 25 else "builds up short from the back")
        add("Build-up", f"Usually {word}.", f"{ls:.0f}% of build-ups start with a pass of 30 m or more")
        if ls >= 50:
            advice.append("Win the second balls: they often go long from the back.")
    ln, share, k = _share(lanes["final_third"])
    if ln and k >= 3:
        hw, hshare, _ = _share(how["final_third"])
        text = f"Attacks most often down the {ln}." if share >= 40 else "Spreads final-third entries across the pitch."
        ev = f"{share:.0f}% of {k} final-third entries through the {ln}" if share >= 40 else ", ".join(f"{lanes['final_third'][x]} {x}" for x in LANES)
        if hw:
            ev += f"; {hshare:.0f}% by {hw}"
        add("Attack", text, ev)
        if share >= 40:
            opp = {"left": "right", "right": "left", "centre": "centre"}[ln]
            advice.append(f"Protect your {opp} side: it faces their favourite lane, their {ln}.")
    cs = v.get("carry_share")
    if cs is not None and cs >= 55:
        add("Build-up", "Moves the ball forward by carrying more than by passing.", f"{cs:.0f}% of forward metres from carries")
        advice.append("Stop their carriers early: close down the player on the ball before they can run with it.")
    if not advice:
        advice.append("Not enough clear patterns yet: add more of their matches to the report.")
    return {"habits": habits, "advice": advice}
