"""Strengths, weaknesses and changes between halves, each tied to the measurement behind it.

Every insight carries its evidence (the measured values and the threshold that triggered it), so
a reader, the PDF and the LLM writer can all check the claim. Thresholds are deliberately plain
numbers in one place; they are rules of thumb from coaching practice, not fitted values.
"""

from __future__ import annotations

GAP_BETWEEN_LINES_M = 14.0  # space a midfielder can receive in between defence and midfield
STRETCHED_BLOCK_M = 45.0  # block length out of possession
NARROW_BLOCK_M = 32.0  # width out of possession
LOW_COMPLETION = 70.0
HIGH_COMPLETION = 85.0
OWN_THIRD_LOSSES = 3
COUNTERS_CONCEDED = 2
RELIANCE_SHARE = 0.30
POSSESSION_CONTROL = 58.0
HALF_COMPLETION_DROP = 10.0
HALF_WORK_RATE_DROP = 0.08
HALF_LINE_SHIFT_M = 5.0
HIGH_REGAINS = 3
DANGEROUS_MIN_POSSESSIONS = 10
DANGEROUS_SHARE_GAP = 8.0  # percentage points between the teams
RECOVERY_MIN = 5
GOOD_RECOVERY_SHARE = 40.0
DRIVES_MIN = 3
LOSS_REACTION_GAP_M = 15.0  # team metres in the 5 s after losing the ball


def poss(name: str) -> str:
    """Possessive: "Dark shirts'", "Ajax's"."""
    return name + ("'" if name.endswith("s") else "'s")


def _ev(measure: str, value, unit: str = "", context: str = "") -> dict:
    return {"measure": measure, "value": value, "unit": unit, "context": context}


def _add(out, team, kind, title, detail, evidence, severity):
    out.append(
        {"team": team, "kind": kind, "title": title, "detail": detail, "evidence": evidence, "severity": severity}
    )


def _actions(acts: dict, names: tuple[str, str], out: list) -> None:
    """Findings from the possession and action measures (tactics/actions.py)."""
    teams = acts.get("teams") or {}
    if len(teams) < 2:
        return
    for t in (0, 1):
        me, other = teams[str(t)], teams[str(1 - t)]
        name, opp = names[t], names[1 - t]
        dp, do = me["dangerous_possessions"], other["dangerous_possessions"]
        np_me = me["players_per_possession"]["possessions"]
        if (
            np_me >= DANGEROUS_MIN_POSSESSIONS
            and dp["share_pct"] is not None
            and do["share_pct"] is not None
            and dp["share_pct"] - do["share_pct"] >= DANGEROUS_SHARE_GAP
        ):
            _add(
                out, t, "strength",
                "More of their possessions end in a real chance",
                f"{dp['count']} of {poss(name)} {np_me} possessions end with an unblocked shot on goal or a goal, "
                f"against {do['count']} for {opp}.",
                [_ev("Dangerous possessions", dp["share_pct"], "%", f"{dp['count']} of {np_me}"),
                 _ev(f"Dangerous possessions, {opp}", do["share_pct"], "%",
                     f"a gap of {DANGEROUS_SHARE_GAP:.0f} points or more")],
                2,
            )
        rc = me["recoveries"]
        if rc["count"] >= RECOVERY_MIN and rc["share_pct"] is not None:
            if rc["share_pct"] >= GOOD_RECOVERY_SHARE:
                _add(
                    out, t, "strength",
                    "Wins the ball with numbers ahead of it",
                    f"In {rc['advantageous']} of {poss(name)} {rc['count']} recoveries, no more opponents stand "
                    f"between the ball and {poss(opp)} goal than {name} have players there.",
                    [_ev("Recoveries in advantageous positions", rc["share_pct"], "%",
                         f"{rc['advantageous']} of {rc['count']}; {GOOD_RECOVERY_SHARE:.0f}% or more")],
                    1,
                )
        dr = me["drives_past_line"]
        if dr["count"] >= DRIVES_MIN and dr["count"] >= 2 * other["drives_past_line"]["count"]:
            _add(
                out, t, "strength",
                "Carries the ball through the defensive line",
                f"{name} dribble or carry past {opp}'s defensive line {dr['count']} times, "
                f"against {other['drives_past_line']['count']} the other way.",
                [_ev("Drives past the defensive line", dr["count"]),
                 _ev(f"Drives past the defensive line, {opp}", other["drives_past_line"]["count"])],
                1,
            )
        la, lo = me["distance_after_loss"], other["distance_after_loss"]
        if (
            la["losses"] >= 5
            and lo["losses"] >= 5
            and la["team_m_per_loss"] is not None
            and lo["team_m_per_loss"] is not None
            and lo["team_m_per_loss"] - la["team_m_per_loss"] >= LOSS_REACTION_GAP_M
        ):
            _add(
                out, t, "weakness",
                "Slow to react when the ball is lost",
                f"In the 5 seconds after losing the ball, {poss(name)} players cover {la['team_m_per_loss']:.0f} m "
                f"between them, against {lo['team_m_per_loss']:.0f} m for {opp}.",
                [_ev("Team distance in the 5 s after a loss", la["team_m_per_loss"], "m", f"{la['losses']} losses"),
                 _ev(f"Team distance in the 5 s after a loss, {opp}", lo["team_m_per_loss"], "m",
                     f"{LOSS_REACTION_GAP_M:.0f} m more or above")],
                2,
            )


def find(match: dict, halves: list[dict], events: list[dict], names: tuple[str, str]) -> list[dict]:
    out: list[dict] = []
    teams = match["teams"]
    for t in (0, 1):
        me, other = teams[str(t)], teams[str(1 - t)]
        name, opp = names[t], names[1 - t]
        oop = me.get("shape", {}).get("out_of_possession", {})

        gap = oop.get("gap_def_mid_m")
        if gap is not None and gap > GAP_BETWEEN_LINES_M:
            _add(
                out, t, "weakness",
                "Space between defence and midfield",
                f"Without the ball, {poss(name)} back line sits {gap:.0f} m behind the midfield line, "
                f"room for {opp} to receive between the lines.",
                [_ev("Gap defence to midfield, out of possession (median)", gap, "m", f"above {GAP_BETWEEN_LINES_M:.0f} m")],
                3 if gap > GAP_BETWEEN_LINES_M + 4 else 2,
            )
        length = oop.get("length_m")
        if length is not None and length > STRETCHED_BLOCK_M:
            _add(
                out, t, "weakness",
                "Stretched out of possession",
                f"{poss(name)} block is {length:.0f} m long from the deepest to the highest outfield player when defending.",
                [_ev("Block length, out of possession (median)", length, "m", f"above {STRETCHED_BLOCK_M:.0f} m")],
                2,
            )
        width = oop.get("width_m")
        if width is not None and width < NARROW_BLOCK_M:
            _add(
                out, t, "weakness",
                "Narrow when defending",
                f"{name} defend {width:.0f} m wide, which leaves the flanks for {opp} to switch play into.",
                [_ev("Width, out of possession (median)", width, "m", f"below {NARROW_BLOCK_M:.0f} m")],
                1,
            )

        ps = me.get("passing") or {}
        comp = ps.get("completion_pct")
        if comp is not None and ps.get("attempts", 0) >= 10:
            if comp < LOW_COMPLETION:
                _add(
                    out, t, "weakness",
                    "Passes do not find a teammate",
                    f"{name} complete {comp:.0f}% of their passes ({ps['completed']} of {ps['attempts']}); "
                    f"{ps['intercepted']} were intercepted.",
                    [
                        _ev("Pass completion", comp, "%", f"below {LOW_COMPLETION:.0f}%"),
                        _ev("Passes intercepted", ps["intercepted"]),
                    ],
                    3 if comp < LOW_COMPLETION - 10 else 2,
                )
            elif comp > HIGH_COMPLETION:
                _add(
                    out, t, "strength",
                    "Secure in possession",
                    f"{name} complete {comp:.0f}% of their passes ({ps['completed']} of {ps['attempts']}).",
                    [_ev("Pass completion", comp, "%", f"above {HIGH_COMPLETION:.0f}%")],
                    2,
                )

        lost_own = [
            e for e in events
            if e["type"] in ("regain", "high_regain", "counter") and e["team"] == 1 - t and e.get("where") == "final"
        ]
        lost_all = [e for e in events if e["type"] in ("regain", "high_regain", "counter") and e["team"] == 1 - t]
        if len(lost_own) >= OWN_THIRD_LOSSES:
            _add(
                out, t, "weakness",
                "Loses the ball near their own goal",
                f"{name} lose the ball {len(lost_own)} times in their own third "
                f"({len(lost_own)} of {len(lost_all)} turnovers).",
                [_ev("Turnovers in own third", len(lost_own), "", f"{OWN_THIRD_LOSSES} or more"),
                 _ev("All turnovers", len(lost_all))],
                3,
            )
        counters_against = [e for e in events if e["type"] == "counter" and e["team"] == 1 - t]
        if len(counters_against) >= COUNTERS_CONCEDED:
            _add(
                out, t, "weakness",
                "Exposed to counter-attacks",
                f"After losing the ball, {name} let {opp} break forward 25 m or more within 10 s "
                f"{len(counters_against)} times.",
                [_ev("Counters conceded", len(counters_against), "", f"{COUNTERS_CONCEDED} or more"),
                 _ev("Times shown at", ", ".join(e["clock"] for e in counters_against[:6]))],
                3 if len(counters_against) >= COUNTERS_CONCEDED + 2 else 2,
            )
        high = [e for e in events if e["type"] in ("high_regain", "counter") and e["team"] == t and e.get("where") == "final"]
        if len(high) >= HIGH_REGAINS:
            _add(
                out, t, "strength",
                "Wins the ball high up the pitch",
                f"{name} win the ball back {len(high)} times in the final third.",
                [_ev("Regains in the final third", len(high), "", f"{HIGH_REGAINS} or more")],
                2,
            )

        pos_pct = me.get("possession_pct")
        if pos_pct is not None and pos_pct >= POSSESSION_CONTROL:
            _add(
                out, t, "strength",
                "Controls the ball",
                f"{name} have the ball {pos_pct:.0f}% of the time it is in play.",
                [_ev("Possession", pos_pct, "%", f"{POSSESSION_CONTROL:.0f}% or more")],
                1,
            )

        net = match.get("networks", {}).get(str(t), {})
        nodes = net.get("nodes", [])
        if nodes and net.get("passes", 0) >= 15:
            top = max(nodes, key=lambda n: n["share_of_passes"])
            if top["share_of_passes"] >= RELIANCE_SHARE:
                _add(
                    out, t, "weakness",
                    "Play runs through one player",
                    f"Track {top['id']} is involved in {top['share_of_passes'] * 100:.0f}% of {poss(name)} passes; "
                    f"{opp} could cut the supply by marking that player.",
                    [_ev("Share of team passes, one player", round(top["share_of_passes"] * 100, 1), "%",
                         f"{RELIANCE_SHARE * 100:.0f}% or more")],
                    1,
                )

    _actions(match.get("actions") or {}, names, out)

    if len(halves) == 2:
        a, b = halves
        for t in (0, 1):
            name = names[t]
            ta, tb = a["teams"][str(t)], b["teams"][str(t)]
            ca = (ta.get("passing") or {}).get("completion_pct")
            cb = (tb.get("passing") or {}).get("completion_pct")
            if ca is not None and cb is not None and ca - cb >= HALF_COMPLETION_DROP:
                _add(
                    out, t, "weakness",
                    "Passing falls away after the break",
                    f"{poss(name)} pass completion drops from {ca:.0f}% to {cb:.0f}% in the second half.",
                    [_ev("Pass completion, first half", ca, "%"), _ev("Pass completion, second half", cb, "%",
                     f"a drop of {HALF_COMPLETION_DROP:.0f} points or more")],
                    2,
                )
            ra, rb = ta.get("m_per_min"), tb.get("m_per_min")
            if ra and rb and (ra - rb) / ra >= HALF_WORK_RATE_DROP:
                _add(
                    out, t, "weakness",
                    "Running drops in the second half",
                    f"{name} cover {rb:.0f} m per player per minute after the break, against {ra:.0f} m before.",
                    [_ev("Distance per minute, first half", ra, "m"), _ev("Distance per minute, second half", rb, "m",
                     f"{HALF_WORK_RATE_DROP * 100:.0f}% lower or more")],
                    2,
                )
            la = ta.get("shape", {}).get("out_of_possession", {}).get("line_height_m")
            lb = tb.get("shape", {}).get("out_of_possession", {}).get("line_height_m")
            if la is not None and lb is not None and abs(lb - la) >= HALF_LINE_SHIFT_M:
                up = lb > la
                _add(
                    out, t, "change",
                    "Defends higher after the break" if up else "Drops deeper after the break",
                    f"{poss(name)} back line moves from {la:.0f} m to {lb:.0f} m from their own goal when defending.",
                    [_ev("Line height, first half", la, "m"), _ev("Line height, second half", lb, "m",
                     f"a change of {HALF_LINE_SHIFT_M:.0f} m or more")],
                    2,
                )
            fa, fb = ta.get("formation"), tb.get("formation")
            if fa and fb and fa != fb:
                _add(
                    out, t, "change",
                    f"Shape changes from {fa} to {fb}",
                    f"{name} line up mostly as {fa} in the first half and {fb} in the second.",
                    [_ev("Most common formation, first half", fa), _ev("Most common formation, second half", fb)],
                    1,
                )

    out.sort(key=lambda i: (-i["severity"], i["team"]))
    return out

