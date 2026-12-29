"""The clip library: every moment a coach may want to watch again, as a stretch of video.

Each clip has a type (ball lost, shot, box entry, beat the press...), the team it is about,
where on the pitch it happened, and a start and end in seconds of the analysed video
(`annotated.mp4`). The video time of frame `f` is `(f - 1) / fps`, as frames count from 1.

Clips come from the analysis only. Tags, comments, clips you mark yourself and playlists are
kept by the API in the database, so re-running an analysis never loses them as long as the
clip ids stay the same: an id is the clip type, the team and the frame.
"""

from __future__ import annotations

from ..vision.calibration import LENGTH

# type: (label, group, seconds before, seconds after)
TYPES: dict[str, tuple[str, str, float, float]] = {
    "goal": ("Goal", "Attack", 8.0, 4.0),
    "shot": ("Shot", "Attack", 6.0, 3.0),
    "box_entry": ("Box entry", "Attack", 5.0, 3.0),
    "final_third_entry": ("Final-third entry", "Attack", 5.0, 3.0),
    "build_up": ("Build-up from the back", "Build-up", 1.0, 1.0),
    "progressive_pass": ("Progressive pass", "Build-up", 2.0, 3.0),
    "progressive_carry": ("Progressive carry", "Build-up", 1.0, 2.0),
    "drive": ("Drive past the line", "Build-up", 1.0, 2.0),
    "beat_press": ("Beat the press", "Build-up", 3.0, 3.0),
    "ball_lost": ("Ball lost", "Transitions", 4.0, 4.0),
    "regain_5s": ("Won back within 5 s", "Transitions", 3.0, 2.0),
    "recovery": ("Recovery", "Transitions", 3.0, 4.0),
    "counter": ("Counter-attack", "Transitions", 2.0, 6.0),
    "interception": ("Interception", "Defending", 3.0, 3.0),
    "high_intensity_run": ("High-intensity run", "Physical", 1.0, 1.0),
    "high_impact": ("High-impact action", "Attack", 1.0, 2.0),
}
GROUPS = ["Coded", "Attack", "Build-up", "Transitions", "Defending", "Physical", "Mine"]
MAX_CLIP_S = 30.0


def zone_of(x: float | None, team: int, attacks_right: bool) -> tuple[str | None, str | None]:
    """('own'/'opponent' half, 'defensive'/'middle'/'final' third) from the team's side."""
    if x is None:
        return None, None
    d = x if attacks_right else LENGTH - x
    half = "own" if d < LENGTH / 2 else "opponent"
    third = "defensive" if d < LENGTH / 3 else ("middle" if d < 2 * LENGTH / 3 else "final")
    return half, third


def build(match: dict, fps: float, first_frame: int, last_frame: int, attacks_right: dict[int, bool] | None = None) -> list[dict]:
    """Clips from one analysed match segment (`result["match"]`). Positions there are in the
    analysis's coordinates (team 0 attacks left to right), which `attacks_right` describes."""
    attacks_right = attacks_right or {0: True, 1: False}
    lo_s = (first_frame - 1) / fps
    hi_s = (last_frame - 1) / fps
    out: dict[str, dict] = {}

    def add(kind: str, frame, team, text: str, x=None, y=None, end_frame=None, players=(), **extra):
        if frame is None:
            return
        label, group, before, after = TYPES[kind]
        frame = int(frame)
        team = int(team) if team is not None else None
        t = (frame - 1) / fps
        start = max(lo_s, t - before)
        end_t = (int(end_frame) - 1) / fps if end_frame is not None else t
        end = min(hi_s, max(end_t, t) + after, start + MAX_CLIP_S)
        if end - start < 1.0:
            end = min(hi_s, start + 1.0)
        half, third = zone_of(x, team, attacks_right.get(team, True)) if team in (0, 1) else (None, None)
        cid = f"{kind}-{team if team is not None else 'x'}-{frame}"
        out.setdefault(
            cid,
            {
                "id": cid,
                "type": kind,
                "label": label,
                "group": group,
                "team": team,
                "frame": frame,
                "t": round(t, 2),
                "start": round(start, 2),
                "end": round(end, 2),
                "text": text,
                "x": round(float(x), 1) if x is not None else None,
                "y": round(float(y), 1) if y is not None else None,
                "half": half,
                "third": third,
                "players": [int(p) for p in players if p is not None],
                **extra,
            },
        )

    act = match.get("actions") or {}
    for g in act.get("goals", []):
        add("goal", g["frame"], g["team"], "Goal" + (" (own goal)" if g.get("own_goal") else ""), players=[g.get("track_id")])
    for s in act.get("shots", []):
        if s.get("outcome") == "goal":
            continue
        add("shot", s["frame"], s["team"], f"Shot by #{s['track_id']}, {s.get('outcome', '')}", s.get("x"), s.get("y"), players=[s.get("track_id")])
    for d in act.get("drives", []):
        add("drive", d["frame"], d["team"], f"#{d['track_id']} drives past {d['opponents_passed']} opponents",
            d.get("x0"), d.get("y0"), players=[d["track_id"]])  # fmt: skip
    for h in act.get("high_impact", []):
        add("high_impact", h["frame"], h["team"], f"#{h['track_id']} carries {h['carry_m']:.0f} m, then a shot", players=[h["track_id"]])
    for r in act.get("recoveries", []):
        add("recovery", r["frame"], r["team"], f"#{r['track_id']} wins the ball" + (", advantageous" if r.get("advantageous") else ""),
            r.get("x"), r.get("y"), players=[r["track_id"]], advantageous=bool(r.get("advantageous")))  # fmt: skip
    for run in act.get("high_intensity_runs", []):
        add("high_intensity_run", run["frame"], run["team"], f"#{run['track_id']} runs {run['distance_m']:.0f} m",
            end_frame=run.get("end_frame"), players=[run["track_id"]])  # fmt: skip
    for p in match.get("passes", []):
        if p.get("kind") == "interception":
            add("interception", p["end_frame"], 1 - int(p["team"]), f"#{p['to_id']} intercepts #{p['from_id']}'s pass",
                p.get("x1"), p.get("y1"), players=[p["to_id"]])  # fmt: skip
        elif p.get("kind") == "pass" and p.get("complete") and p.get("progressive"):
            add("progressive_pass", p["frame"], p["team"], f"#{p['from_id']} to #{p['to_id']}, {p['length_m']:.0f} m forward",
                p.get("x0"), p.get("y0"), end_frame=p.get("end_frame"), players=[p["from_id"], p["to_id"]])  # fmt: skip
    for tr in match.get("transitions", []):
        if tr.get("counter"):
            add("counter", tr.get("frame"), tr.get("to_team"), "Counter-attack after winning the ball", tr.get("x"), tr.get("y"))

    press = match.get("pressing") or {}
    for x in press.get("losses", []):
        where = "own half" if x.get("half") == "own" else "opponent's half"
        back = f", won back in {x['regained_s']:.0f} s" if x.get("regained_s") is not None else ""
        add("ball_lost", x["frame"], x["team"], f"Ball lost in the {where}{back}", x.get("x"), x.get("y"),
            regained_s=x.get("regained_s"))  # fmt: skip
        if x.get("regained_s") is not None and x["regained_s"] <= 5 and x.get("regain_frame") is not None:
            add("regain_5s", x["regain_frame"], x["team"], f"Ball won back {x['regained_s']:.1f} s after losing it",
                x.get("regain_x"), x.get("regain_y"))  # fmt: skip
    for br in press.get("breaks", []):
        add("beat_press", br["frame"], br["team"], f"Gets past the press with a {br['how']} through the {br['lane']}",
            br.get("x0"), br.get("y0"), lane=br.get("lane"))  # fmt: skip

    bu = match.get("buildup") or {}
    for e in bu.get("entries", []):
        kind = "box_entry" if e["kind"] == "box" else "final_third_entry"
        add(kind, e["frame"], e["team"], f"{'Into the box' if e['kind'] == 'box' else 'Into the final third'} by a {e['how']} down the {e['lane']}",
            e.get("x"), e.get("y"), lane=e.get("lane"))  # fmt: skip
    for b in bu.get("build_ups", []):
        words = {"own_third": "stayed in its own third", "middle_third": "reached the middle third", "final_third": "reached the final third",
                 "box": "reached the box", "shot": "ended in a shot"}  # fmt: skip
        add("build_up", b["frame"], b["team"], f"Build-up ({b['start']} start) {words.get(b['outcome'], b['outcome'])}",
            b.get("x0"), b.get("y0"), end_frame=b.get("end_frame"), outcome=b.get("outcome"))  # fmt: skip
    for c in bu.get("carries", []):
        add("progressive_carry", c["frame"], c["team"], f"#{c['track_id']} carries {c['gain_m']:.0f} m forward",
            c.get("x0"), c.get("y0"), end_frame=c.get("end_frame"), players=[c["track_id"]])  # fmt: skip
    return sorted(out.values(), key=lambda c: (c["start"], c["type"]))


def type_list(clips: list[dict]) -> list[dict]:
    """Clip types in display order, with how many of each. Events coded live are typed
    `code:<button>` and grouped as "Coded"; other clips you mark are "mine"."""
    counts: dict[str, int] = {}
    for c in clips:
        counts[c["type"]] = counts.get(c["type"], 0) + 1
    codes = sorted((k for k in counts if k.startswith("code:")), key=str.lower)
    order = codes + list(TYPES) + ["mine"]

    def describe(k: str) -> tuple[str, str]:
        if k in TYPES:
            return TYPES[k][0], TYPES[k][1]
        if k.startswith("code:"):
            return k[5:], "Coded"
        return "Marked by you", "Mine"

    return [{"type": k, "label": describe(k)[0], "group": describe(k)[1], "count": counts[k]} for k in order if k in counts]
