"""The match report in words.

Two writers produce the same structure:

- `rules`: plain sentences built from the measurements and insights. Always available, no key.
- `llm`: Claude rewrites the same facts as a coach would, through the Anthropic API. It is only
  given the measured facts and is told to use nothing else; if the key is missing, the call fails
  or the answer does not fit the structure, the rule-based report is used instead.

The key is read from the environment (`ANTHROPIC_API_KEY`) or from an `ant auth login` profile,
never from a file in this repo. `TACTIQ_LLM_MODEL` picks the model.
"""

from __future__ import annotations

import json
import os

DEFAULT_MODEL = "claude-opus-5-5"

SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "halves": {"type": "string"},
        "teams": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "team": {"type": "integer"},
                    "strengths": {"type": "array", "items": {"type": "string"}},
                    "weaknesses": {"type": "array", "items": {"type": "string"}},
                    "advice": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["team", "strengths", "weaknesses", "advice"],
                "additionalProperties": False,
            },
        },
        "key_moments": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "summary", "halves", "teams", "key_moments"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are a football performance analyst writing a short match report for a coach. "
    "You are given measurements taken automatically from match video. Use only these facts: "
    "do not invent goals, shots, scores, player names or events that are not in the data. "
    "Shots, goals and the score are detected from the ball's path (or given by the user when "
    "score.goals_from is 'given'); a detected shot can be missed or misread, so call them detected. "
    "Track numbers are tracker ids, not shirt numbers; call them 'track N'. "
    "Every strength and weakness must cite the number it rests on. "
    "Write plain English for a coach, short sentences, no jargon beyond normal football terms."
)


def _fmt(v, unit=""):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        v = f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"
    return f"{v}{unit}"


def facts(m: dict) -> dict:
    """The compact, checkable facts both writers work from."""
    names = {t: m["teams"][t]["name"] for t in ("0", "1")}
    teams = {}
    for t in ("0", "1"):
        mt = m["match"]["teams"][t]
        teams[names[t]] = {
            "team": int(t),
            "formation": mt.get("formation"),
            "possession_pct": mt.get("possession_pct"),
            "passing": mt.get("passing"),
            "m_per_min": mt.get("m_per_min"),
            "sprints": mt.get("sprints"),
            "pitch_control_pct": mt.get("pitch_control_pct"),
            "shape": mt.get("shape"),
        }
    acts = m["match"].get("actions") or {}
    for t in ("0", "1"):
        a = (acts.get("teams") or {}).get(t)
        if a:
            teams[names[t]]["actions"] = {
                k: {kk: vv for kk, vv in v.items() if kk not in ("distribution", "top_players")}
                for k, v in a.items()
            }
    return {
        "minutes_analysed": m["match"]["minutes"],
        "score": acts.get("score"),
        "shots": [
            {"t": s["t"], "team": names[str(s["team"])], "outcome": s["outcome"]} for s in acts.get("shots", [])
        ][:30],
        "teams": teams,
        "halves": m.get("comparison", []),
        "insights": [
            {k: i[k] for k in ("team", "kind", "title", "detail", "evidence")} for i in m.get("insights", [])
        ],
        "key_events": [
            {"clock": e["clock"], "team": names[str(e["team"])], "text": e["text"]}
            for e in m.get("events", [])
            if e.get("importance", 1) >= 2
        ][:30],
        "data_quality": {
            "ball_seen_pct": m["source"].get("ball_seen_pct"),
            "detector": m["source"].get("detector"),
        },
    }


def rules(m: dict) -> dict:
    names = {int(t): m["teams"][t]["name"] for t in ("0", "1")}
    mt = m["match"]["teams"]
    p0, p1 = mt["0"].get("possession_pct"), mt["1"].get("possession_pct")
    if p0 is not None and p1 is not None:
        lead = 0 if p0 >= p1 else 1
        headline = f"{names[lead]} have more of the ball ({_fmt(max(p0, p1))}%)"
    else:
        headline = f"{m['match']['minutes']:.0f} minutes analysed"
    parts = []
    for t in (0, 1):
        d = mt[str(t)]
        ps = d.get("passing") or {}
        s = f"{names[t]} play mostly in a {d.get('formation') or 'shape the tracker could not settle'}"
        if d.get("possession_pct") is not None:
            s += f", have {_fmt(d['possession_pct'], '%')} of possession"
        if ps.get("attempts"):
            s += f" and complete {ps['completed']} of {ps['attempts']} passes ({_fmt(ps.get('completion_pct'), '%')})"
        s += f". Players cover {_fmt(d.get('m_per_min'), ' m')} a minute on average."
        parts.append(s)
    summary = " ".join(parts)

    halves = "The clip is too short for a first and second half comparison."
    if m.get("comparison"):
        lines = []
        for r in m["comparison"]:
            if r["measure"] in ("Possession %", "Pass completion %", "Distance per minute (m)") and r["change"] is not None:
                if abs(r["change"]) >= 3:
                    word = "up" if r["change"] > 0 else "down"
                    lines.append(
                        f"{names[r['team']]}: {r['measure'].lower()} {word} from {_fmt(r['first'])} to {_fmt(r['second'])}"
                    )
        changes = [i["detail"] for i in m.get("insights", []) if i["kind"] == "change"]
        halves = "; ".join(lines) + ("." if lines else "") if lines else "The two halves look much alike in the numbers."
        if changes:
            halves += " " + " ".join(changes)

    team_sections = []
    for t in (0, 1):
        mine = [i for i in m.get("insights", []) if i["team"] == t]
        strengths = [f"{i['title']}: {i['detail']}" for i in mine if i["kind"] == "strength"]
        weaknesses = [f"{i['title']}: {i['detail']}" for i in mine if i["kind"] == "weakness"]
        advice = [ADVICE[i["title"]] for i in mine if i["kind"] == "weakness" and i["title"] in ADVICE]
        team_sections.append({"team": t, "strengths": strengths, "weaknesses": weaknesses, "advice": advice})

    moments = [
        f"{e['clock']}: {e['text']}" for e in m.get("events", []) if e.get("importance", 1) >= 2
    ][:12]
    return {
        "headline": headline,
        "summary": summary,
        "halves": halves,
        "teams": team_sections,
        "key_moments": moments,
    }


ADVICE = {
    "Space between defence and midfield": "Keep the back line and midfield closer together when the ball is lost, so nobody can turn between them.",
    "Stretched out of possession": "Push the back line up or drop the forwards in so the block stays compact.",
    "Narrow when defending": "Let the far-side winger and full back hold wider starting positions to cover switches.",
    "Passes do not find a teammate": "Offer the passer a short, safe option before the forward pass.",
    "Loses the ball near their own goal": "Build up with more players behind the ball, or play longer when pressed.",
    "Exposed to counter-attacks": "Keep two players and a full back behind the ball when attacking (rest defence).",
    "Play runs through one player": "Create a second route forward so the team is not predictable.",
    "Passing falls away after the break": "Check fatigue and substitutions around the hour.",
    "Running drops in the second half": "Plan substitutions earlier, or press less in the first half.",
}


def llm(m: dict, model: str | None = None, client=None) -> dict:
    """Claude writes the report from the facts. Raises on any problem; `write` falls back."""
    import anthropic

    client = client or anthropic.Anthropic()
    model = model or os.environ.get("TACTIQ_LLM_MODEL", DEFAULT_MODEL)
    response = client.beta.messages.create(
        model=model,
        max_tokens=8000,
        # if a safety classifier declines, the API retries on a fallback model in the same call
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": "Write the match report from these measurements. Team 0 attacks left to right.\n\n"
                + json.dumps(facts(m), default=str),
            }
        ],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"report writer stopped early: {response.stop_reason}")
    text = next(b.text for b in response.content if b.type == "text")
    report = json.loads(text)
    if {s["team"] for s in report.get("teams", [])} != {0, 1}:
        raise ValueError("report does not cover both teams")
    return report


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return bool(os.environ.get("ANTHROPIC_PROFILE"))


def write(m: dict, mode: str = "auto") -> dict:
    """The report, with which writer produced it. mode: 'rules', 'llm' or 'auto'."""
    base = rules(m)
    if mode == "rules" or (mode == "auto" and not has_credentials()):
        return {**base, "writer": "rules"}
    try:
        return {**llm(m), "writer": "llm", "model": os.environ.get("TACTIQ_LLM_MODEL", DEFAULT_MODEL)}
    except Exception as e:  # noqa: BLE001 - any failure falls back to the rule-based report
        return {**base, "writer": "rules", "llm_error": type(e).__name__}
