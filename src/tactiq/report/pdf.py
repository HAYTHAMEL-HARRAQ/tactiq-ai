"""The match report as a PDF (reportlab), built from `match.json`."""

from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import figures

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#6b7280")
RULE = colors.HexColor("#e5e7eb")


def _styles():
    s = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=s["Title"], fontSize=20, leading=24, alignment=0, textColor=INK),
        "h2": ParagraphStyle("h2", parent=s["Heading2"], fontSize=13, leading=16, textColor=INK, spaceBefore=8),
        "h3": ParagraphStyle("h3", parent=s["Heading3"], fontSize=10.5, leading=13, textColor=INK, spaceBefore=4),
        "body": ParagraphStyle("b", parent=s["BodyText"], fontSize=9.5, leading=13, textColor=INK),
        "small": ParagraphStyle("s", parent=s["BodyText"], fontSize=8, leading=10, textColor=MUTED),
        "bullet": ParagraphStyle("bl", parent=s["BodyText"], fontSize=9.5, leading=13, leftIndent=10, bulletIndent=0),
    }


def _img(png: bytes, width_mm: float) -> Image:
    img = Image(io.BytesIO(png))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=[w * mm for w in widths], hAlign="LEFT", repeatRows=1 if header else 0)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]
    if header:
        style += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK)]
    t.setStyle(TableStyle(style))
    return t


def _v(x, unit=""):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.1f}{unit}" if abs(x) < 10 else f"{x:.0f}{unit}"
    return f"{x}{unit}"


def build(m: dict, path: str | Path) -> Path:
    st = _styles()
    names = (m["teams"]["0"]["name"], m["teams"]["1"]["name"])
    rep = m.get("report", {})
    story = []
    P = lambda text, style="body": Paragraph(escape(str(text)), st[style])  # noqa: E731

    story.append(P("TACTIQ AI match report", "small"))
    story.append(P(rep.get("headline", f"{names[0]} v {names[1]}"), "title"))
    src = m["source"]
    story.append(
        P(
            f"{names[0]} v {names[1]} · {m['match']['minutes']:.1f} minutes analysed · detector: {src.get('detector') or 'n/a'}"
            + (f" · ball seen in {src['ball_seen_pct']:.0f}% of frames" if src.get("ball_seen_pct") is not None else "")
            + f" · written by {'Claude' if rep.get('writer') == 'llm' else 'the rule-based writer'}",
            "small",
        )
    )
    story.append(Spacer(1, 4 * mm))
    story.append(_img(figures.possession_bar(m), 170))
    story.append(Spacer(1, 2 * mm))
    story.append(P(rep.get("summary", "")))

    # key numbers
    story.append(P("Key numbers", "h2"))
    rows = [["", names[0], names[1]]]
    mt = m["match"]["teams"]
    for label, get, unit in [
        ("Formation (most common)", lambda d: d.get("formation"), ""),
        ("Possession", lambda d: d.get("possession_pct"), "%"),
        ("Passes completed / attempted", lambda d: f"{(d.get('passing') or {}).get('completed', '–')} / {(d.get('passing') or {}).get('attempts', '–')}", ""),
        ("Pass completion", lambda d: (d.get("passing") or {}).get("completion_pct"), "%"),
        ("Progressive passes", lambda d: (d.get("passing") or {}).get("progressive"), ""),
        ("Passes intercepted", lambda d: (d.get("passing") or {}).get("intercepted"), ""),
        ("Distance per player per minute", lambda d: d.get("m_per_min"), " m"),
        ("Sprints", lambda d: d.get("sprints"), ""),
        ("Pitch control (nearest player)", lambda d: d.get("pitch_control_pct"), "%"),
        ("Line height out of possession", lambda d: d.get("shape", {}).get("out_of_possession", {}).get("line_height_m"), " m"),
        ("Block length out of possession", lambda d: d.get("shape", {}).get("out_of_possession", {}).get("length_m"), " m"),
        ("Block width out of possession", lambda d: d.get("shape", {}).get("out_of_possession", {}).get("width_m"), " m"),
    ]:
        rows.append([label, _v(get(mt["0"]), unit), _v(get(mt["1"]), unit)])
    story.append(_table(rows, (80, 45, 45)))

    # strengths and weaknesses
    story.append(P("Strengths and weaknesses", "h2"))
    for sec in rep.get("teams", []):
        t = sec["team"]
        story.append(P(names[t], "h3"))
        for label, key in (("Strengths", "strengths"), ("Weaknesses", "weaknesses"), ("What to work on", "advice")):
            if sec.get(key):
                story.append(P(label, "small"))
                for line in sec[key]:
                    story.append(Paragraph(escape(line), st["bullet"], bulletText="•"))
        if not any(sec.get(k) for k in ("strengths", "weaknesses")):
            story.append(P("Nothing crossed the thresholds in this clip.", "small"))
    ev_rows = [["Team", "Finding", "Evidence"]]
    for i in m.get("insights", []):
        ev = "; ".join(f"{e['measure']}: {e['value']}{(' ' + e['unit']) if e['unit'] and e['unit'] != '%' else e['unit']}" + (f" ({e['context']})" if e["context"] else "") for e in i["evidence"])
        ev_rows.append([Paragraph(escape(names[i["team"]]), st["small"]), Paragraph(escape(i["title"]), st["small"]),
                        Paragraph(escape(ev), st["small"])])
    if len(ev_rows) > 1:
        story.append(P("The measurements behind each finding", "h3"))
        story.append(_table(ev_rows, (30, 50, 95)))

    story.append(PageBreak())
    story.append(P("Where the teams played", "h2"))
    story.append(_img(figures.heatmaps(m), 175))
    story.append(P("Passing networks", "h2"))
    story.append(P("Circles sit at each player's average touch position and grow with touches; lines thicken with "
                   "the passes between two players. Numbers are tracked players (1 to 99), not shirt numbers.", "small"))
    story.append(_img(figures.networks(m), 175))
    story.append(_img(figures.average_positions(m), 120))

    acts = m["match"].get("actions") or {}
    if acts.get("teams"):
        story.append(PageBreak())
        story.append(P("Possession and actions", "h2"))
        sc = acts.get("score") or {}
        shots = acts.get("shots", [])
        line = f"Ball in play {_v(acts.get('ball_in_play_pct'), '%')} of the clip. "
        if sc.get("end"):
            line += (f"Score {sc['start'][0]}-{sc['start'][1]} at the start, {sc['end'][0]}-{sc['end'][1]} at the end "
                     f"({'from the goals you entered' if sc.get('goals_from') == 'given' else 'goals detected from the ball'}). ")
        line += f"{len(shots)} shots detected."
        story.append(P(line))
        at = {t: acts["teams"][t] for t in ("0", "1")}

        def g(*keys):
            def f(d):
                for k in keys:
                    d = (d or {}).get(k)
                return d
            return f

        rows = [["", names[0], names[1]]]
        for label, get, unit in [
            ("Possessions", g("players_per_possession", "possessions"), ""),
            ("Players per possession (mean)", g("players_per_possession", "mean"), ""),
            ("Dangerous possessions", g("dangerous_possessions", "count"), ""),
            ("  share of possessions", g("dangerous_possessions", "share_pct"), "%"),
            ("Shots: unblocked on goal / all", lambda d: f"{d['dangerous_possessions']['shots_on_goal_unblocked']} / {d['dangerous_possessions']['shots']}", ""),
            ("Convex hull, all (median)", g("convex_hull_m2", "all"), " m²"),
            ("  in possession", g("convex_hull_m2", "in_possession"), " m²"),
            ("  out of possession", g("convex_hull_m2", "out_of_possession"), " m²"),
            ("High intensity actions (>28 km/h, 10 m+)", g("high_intensity", "count"), ""),
            ("  total distance", g("high_intensity", "distance_m"), " m"),
            ("  average per action", g("high_intensity", "avg_m"), " m"),
            ("  with / without the ball", lambda d: f"{d['high_intensity']['with_ball']['count']} / {d['high_intensity']['without_ball']['count']}", ""),
            ("Rivals overtaken by pass", g("rivals_overtaken", "total"), ""),
            ("  per completed forward pass", g("rivals_overtaken", "per_forward_pass"), ""),
            ("  nearest opponent at reception (median)", g("rivals_overtaken", "nearest_opponent_m"), " m"),
            ("Drives past the defensive line", g("drives_past_line", "count"), ""),
            ("High-impact actions", g("high_impact", "count"), ""),
            ("Distance in 5 s after losing the ball, team", g("distance_after_loss", "team_m_per_loss"), " m"),
            ("  per player", g("distance_after_loss", "player_m_per_loss"), " m"),
            ("Recoveries", g("recoveries", "count"), ""),
            ("  in advantageous positions", g("recoveries", "advantageous"), ""),
        ]:
            rows.append([label, _v(get(at["0"]), unit), _v(get(at["1"]), unit)])
        story.append(_table(rows, (90, 40, 40)))
        hs = [["Convex hull by game state (median)", names[0], names[1]]]
        for state in ("winning", "drawing", "losing"):
            vals = [(at[t]["convex_hull_m2"].get("by_state") or {}).get(state, {}).get("all") for t in ("0", "1")]
            if any(v is not None for v in vals):
                hs.append([f"  {state}", _v(vals[0], " m²"), _v(vals[1], " m²")])
        if len(hs) > 1:
            story.append(Spacer(1, 2 * mm))
            story.append(_table(hs, (90, 40, 40)))
        story.append(Spacer(1, 3 * mm))
        story.append(_img(figures.actions_map(m), 175))
        story.append(P(
            "Shots and goals come from the ball's path in 2D: a lob or a shot over the bar can be misread, and a shot "
            "the camera does not show is missed. Game state uses the goals you entered when you gave them. "
            "The README says how far each measure can be trusted from video.",
            "small",
        ))

    story += coach_pages(m, names, st)

    if m.get("comparison"):
        story.append(PageBreak())
        story.append(P("First half against second half", "h2"))
        story.append(P(rep.get("halves", "")))
        rows = [["Measure", f"{names[0]} 1st", "2nd", f"{names[1]} 1st", "2nd"]]
        by = {}
        for r in m["comparison"]:
            by.setdefault(r["measure"], {})[r["team"]] = r
        for measure, d in by.items():
            rows.append([measure, _v(d[0]["first"]), _v(d[0]["second"]), _v(d[1]["first"]), _v(d[1]["second"])])
        story.append(_table(rows, (70, 25, 25, 25, 25)))

    if rep.get("key_moments"):
        story.append(P("Key moments", "h2"))
        for line in rep["key_moments"]:
            story.append(Paragraph(escape(line), st["bullet"], bulletText="•"))

    story.append(Spacer(1, 6 * mm))
    story.append(P(
        "How to read this: everything here is measured from player and ball positions that the computer vision "
        "pipeline estimated from the video. Players off camera are missing, and the ball is not seen in every frame, "
        "so possession, passes, shots and goals are estimates.",
        "small",
    ))

    path = Path(path)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title="TACTIQ AI match report")
    doc.build(story)
    return path


def _g(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def coach_pages(m: dict, names, st) -> list:
    """Pressing and defensive block, then build-up patterns."""
    P = lambda text, style="body": Paragraph(escape(str(text)), st[style])  # noqa: E731
    story: list = []
    pr = (m["match"].get("pressing") or {}).get("teams")
    if pr:
        story.append(PageBreak())
        story.append(P("Pressing and defensive block", "h2"))
        story.append(P("Measured while the other team has the ball. The back line is the 4 deepest outfielders, "
                       "measured from the team's own goal line: 40 m or more is a high block, under 25 m a low one."))
        rows = [["", names[0], names[1]]]
        for label, keys, unit in [
            ("Block style (median back line)", ("block", "style"), ""),
            ("Back line from own goal", ("block", "line_height_m"), " m"),
            ("Front line from own goal", ("block", "front_m"), " m"),
            ("Block length", ("block", "length_m"), " m"),
            ("Block width", ("block", "width_m"), " m"),
            ("Gap defence to midfield", ("block", "gap_def_mid_m"), " m"),
            ("Gap midfield to attack", ("block", "gap_mid_att_m"), " m"),
            ("Opponent touches under pressure (defender within 5 m)", ("pressure", "pressed_pct"), "%"),
            ("  in the opponent's defensive third", ("pressure", "by_zone_pct", "high"), "%"),
            ("PPDA (opponent passes per defensive action)", ("ppda", "value"), ""),
            ("Balls lost in play", ("regains", "losses"), ""),
            ("  won back within 5 s", ("regains", "pct_5s"), "%"),
            ("  won back within 10 s", ("regains", "pct_10s"), "%"),
            ("  median time to win it back", ("regains", "median_s"), " s"),
            ("Pressed possessions faced", ("press_broken", "pressed_possessions"), ""),
            ("  that beat the press", ("press_broken", "broken_pct"), "%"),
        ]:
            rows.append([label, _v(_g(pr.get("0"), *keys), unit), _v(_g(pr.get("1"), *keys), unit)])
        story.append(_table(rows, (95, 37, 37)))
        story.append(Spacer(1, 3 * mm))
        story.append(_img(figures.pressing_map(m), 175))
        story.append(P("Pressure is distance from the ball to the nearest defender only; body shape and how fast the "
                       "defender closes in are not measured. With no ball height, a ball over the press looks like a pass "
                       "along the ground.", "small"))
    bu = (m["match"].get("buildup") or {}).get("teams")
    if bu:
        story.append(PageBreak())
        story.append(P("Build-up patterns", "h2"))
        story.append(P("How each team moves the ball from its own third to the box. Thirds are counted from the team's "
                       "own goal line; lanes are left, centre and right as the attacking team sees them."))
        rows = [["", names[0], names[1]]]
        for label, keys, unit in [
            ("Build-ups from own third", ("build_ups", "count"), ""),
            ("  reaching the middle third", ("build_ups", "reached_pct", "middle_third"), "%"),
            ("  reaching the final third", ("build_ups", "reached_pct", "final_third"), "%"),
            ("  reaching the box", ("build_ups", "reached_pct", "box"), "%"),
            ("  ending in a shot", ("build_ups", "reached_pct", "shot"), "%"),
            ("  starting with a long pass (30 m+)", ("build_ups", "long_start_pct"), "%"),
            ("Pass completion, own third", ("passes_by_phase", "build_up", "completion_pct"), "%"),
            ("Pass completion, middle third", ("passes_by_phase", "progression", "completion_pct"), "%"),
            ("Pass completion, final third", ("passes_by_phase", "final_third", "completion_pct"), "%"),
            ("Forward metres by carrying", ("progression", "carry_share_pct"), "%"),
            ("Progressive carries (10 m+)", ("progression", "progressive_carries"), ""),
            ("Final-third entries", ("final_third_entries", "count"), ""),
            ("  left / centre / right", None, ""),
            ("Box entries", ("box_entries", "count"), ""),
        ]:
            if keys is None:
                lane = lambda t: "/".join(str(_g(bu.get(t), "final_third_entries", "by_lane", k) or 0) for k in ("left", "centre", "right"))  # noqa: E731
                rows.append([label, lane("0"), lane("1")])
                continue
            rows.append([label, _v(_g(bu.get("0"), *keys), unit), _v(_g(bu.get("1"), *keys), unit)])
        story.append(_table(rows, (95, 37, 37)))
        story.append(Spacer(1, 3 * mm))
        story.append(_img(figures.buildup_map(m), 175))
        for t in ("0", "1"):
            story.append(P(f"{names[int(t)]}: passing network by phase", "h3"))
            story.append(_img(figures.phase_networks(m, t), 175))
    return story


def build_scouting(r: dict) -> bytes:
    """The opponent scouting report as PDF bytes."""
    st = _styles()
    P = lambda text, style="body": Paragraph(escape(str(text)), st[style])  # noqa: E731
    story = [P("TACTIQ AI scouting report", "small"), P(f"{r['team']}: how they play", "title"), P(r.get("sample_note", ""), "small"),
             Spacer(1, 3 * mm)]  # fmt: skip
    story.append(P("Habits", "h2"))
    for h in r.get("habits", []):
        story.append(Paragraph(f"<b>{escape(h['area'])}:</b> {escape(h['text'])} <font color='#6b7280'>({escape(h['evidence'])})</font>",
                               st["bullet"], bulletText="•"))  # fmt: skip
    story.append(P("How to play against them", "h2"))
    for a in r.get("advice", []):
        story.append(Paragraph(escape(a), st["bullet"], bulletText="•"))
    story.append(P("Numbers by match", "h2"))
    ms = r.get("matches", [])[:6]
    head = ["Measure"] + [f"v {(x.get('opponent') or '?')[:14]}" for x in ms] + ["Median"]
    rows = [head]
    for meas in r.get("measures", []):
        u = meas["unit"]
        rows.append([Paragraph(escape(meas["label"]), st["small"])] + [_v(x["values"].get(meas["key"]), u) for x in ms] + [_v(meas["value"], u)])
    rows.insert(1, ["Formation"] + [x.get("formation") or "–" for x in ms] + [(r.get("formations") or [{}])[0].get("formation", "–")])
    w_first = 62
    rest = (174 - w_first) / (len(ms) + 1)
    story.append(_table(rows, [w_first] + [rest] * (len(ms) + 1)))
    if len(r.get("matches", [])) > 6:
        story.append(P(f"The first 6 of {len(r['matches'])} matches are shown; the median uses all of them.", "small"))
    story.append(PageBreak())
    story.append(P("Where things happen (they attack left to right)", "h2"))
    story.append(_img(figures.scouting_map(r.get("points") or {}), 175))
    lanes = r.get("lanes") or {}
    rows = [["Lane (as they attack)", "Left", "Centre", "Right"]]
    for key, label in (("final_third", "Final-third entries"), ("box", "Box entries"), ("press_broken_against", "Press beaten against them"),
                       ("build_up_end", "Build-ups reaching the final third")):  # fmt: skip
        d = lanes.get(key) or {}
        rows.append([label, d.get("left", 0), d.get("centre", 0), d.get("right", 0)])
    story.append(_table(rows, (80, 30, 30, 30)))
    story.append(P("Lanes for 'press beaten' are seen from the team that beat it. Every number comes from tracked positions "
                   "in video, so passes, pressure and shots are estimates; the README says how far each can be trusted.", "small"))
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"TACTIQ AI scouting report: {r['team']}")  # fmt: skip
    doc.build(story)
    return buf.getvalue()
