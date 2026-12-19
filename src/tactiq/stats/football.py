"""Scores-app views over the football-data.org cache: competitions, tables, fixtures and clubs.

Everything here reads ``footballdata.load(data_dir)`` (the cached API answers) and never calls the
API itself.
"""

from __future__ import annotations

from typing import Any

from .footballdata import season_label
from .store import norm

DONE = {"FINISHED", "AWARDED"}
LIVE = {"IN_PLAY", "PAUSED"}


def _team(t: dict | None) -> dict:
    t = t or {}
    return {"id": t.get("id"), "name": t.get("name") or "", "short": t.get("shortName") or t.get("name") or "",
            "tla": t.get("tla") or "", "crest": t.get("crest") or ""}


def _comp(c: dict) -> dict:
    info = c.get("competition") or {}
    season = c.get("season") or {}
    return {"code": c.get("code") or info.get("code"), "name": info.get("name", ""), "emblem": info.get("emblem", ""),
            "type": info.get("type", ""), "area": (c.get("area") or {}).get("name", ""),
            "season": season_label(season), "matchday": season.get("currentMatchday")}


def _match(m: dict, comp: dict | None = None) -> dict:
    score = m.get("score") or {}
    ft, ht = score.get("fullTime") or {}, score.get("halfTime") or {}
    out = {
        "id": m.get("id"), "date": m.get("utcDate"), "status": m.get("status") or "", "matchday": m.get("matchday"),
        "stage": m.get("stage") or "", "group": m.get("group") or "",
        "home": _team(m.get("homeTeam")), "away": _team(m.get("awayTeam")),
        "score": [ft.get("home"), ft.get("away")], "half_time": [ht.get("home"), ht.get("away")],
        "winner": score.get("winner"),
    }
    if comp:
        out["competition"] = {"code": comp["code"], "name": comp["name"], "emblem": comp["emblem"]}
    return out


def _table_row(r: dict) -> dict:
    return {
        "position": r.get("position"), "team": _team(r.get("team")), "played": r.get("playedGames"),
        "won": r.get("won"), "draw": r.get("draw"), "lost": r.get("lost"), "points": r.get("points"),
        "goals_for": r.get("goalsFor"), "goals_against": r.get("goalsAgainst"), "goal_difference": r.get("goalDifference"),
        "form": [f for f in (r.get("form") or "").split(",") if f],
    }


def _tables(c: dict) -> list[dict]:
    groups = [g for g in c.get("standings") or [] if g.get("type", "TOTAL") == "TOTAL"]
    return [{"group": (g.get("group") or "").replace("_", " ").title() if g.get("group") else "",
             "stage": g.get("stage") or "", "rows": [_table_row(r) for r in g.get("table", [])]} for g in groups]


def competitions(cache: dict | None) -> list[dict]:
    out = []
    for c in (cache or {}).get("competitions", []):
        info = _comp(c)
        info["teams"] = len(c.get("teams") or [])
        info["live"] = sum(1 for m in c.get("matches") or [] if m.get("status") in LIVE)
        out.append(info)
    return out


def competition(cache: dict | None, code: str) -> dict | None:
    for c in (cache or {}).get("competitions", []):
        if (c.get("code") or "").upper() == code.upper():
            info = _comp(c)
            matches = sorted((_match(m) for m in c.get("matches") or []), key=lambda m: m["date"] or "")
            rounds: dict[str, list[dict]] = {}
            for m in matches:
                rounds.setdefault(_round(m), []).append(m)
            current = _current_round(matches)
            return {**info, "tables": _tables(c), "rounds": [{"name": k, "matches": v} for k, v in rounds.items()],
                    "current_round": current, "not_in_plan": c.get("not_in_plan", [])}
    return None


def _round(m: dict) -> str:
    stage = m["stage"]
    if m["matchday"] and stage in ("REGULAR_SEASON", "GROUP_STAGE", "LEAGUE_STAGE", ""):
        return f"Matchday {m['matchday']}"
    return stage.replace("_", " ").title() or "Matches"


def _current_round(matches: list[dict]) -> str | None:
    """The first round with a match still to play, else the last round."""
    for m in matches:
        if m["status"] not in DONE and m["status"] != "CANCELLED":
            return _round(m)
    return _round(matches[-1]) if matches else None


def _all_teams(cache: dict | None) -> dict[Any, dict]:
    """Every club once, with the competitions it appears in (league first)."""
    teams: dict[Any, dict] = {}
    for c in (cache or {}).get("competitions", []):
        comp = _comp(c)
        for t in c.get("teams") or []:
            cur = teams.setdefault(t.get("id"), {"raw": t, "comps": []})
            cur["comps"].append(comp)
        for g in c.get("standings") or []:
            for r in g.get("table", []):
                tid = (r.get("team") or {}).get("id")
                if tid not in teams:
                    teams[tid] = {"raw": r.get("team") or {}, "comps": [comp]}
    for t in teams.values():
        t["comps"].sort(key=lambda c: (c["type"] != "LEAGUE", c["name"]))
    return teams


def search(cache: dict | None, q: str, limit: int = 12) -> dict:
    terms = norm(q).split()
    if not terms:
        return {"teams": [], "competitions": []}
    teams = []
    for tid, t in _all_teams(cache).items():
        raw = t["raw"]
        hay = norm(" ".join(str(raw.get(k) or "") for k in ("name", "shortName", "tla")))
        if all(x in hay for x in terms):
            exact = norm(raw.get("shortName") or "") == " ".join(terms) or norm(raw.get("tla") or "") == " ".join(terms)
            starts = any(w.startswith(terms[0]) for w in hay.split())
            league = t["comps"][0] if t["comps"] else {}
            teams.append(((not exact, not starts, raw.get("name", "")), {
                **_team(raw), "competition": {"code": league.get("code"), "name": league.get("name"), "emblem": league.get("emblem")},
            }))
    comps = [c for c in competitions(cache) if all(x in norm(f"{c['name']} {c['code']} {c['area']}") for x in terms)]
    return {"teams": [t for _, t in sorted(teams, key=lambda x: x[0])[:limit]], "competitions": comps[:6]}


def team(cache: dict | None, tid: int) -> dict | None:
    t = _all_teams(cache).get(tid)
    if t is None:
        return None
    raw = t["raw"]
    matches, standings = [], []
    for c in (cache or {}).get("competitions", []):
        comp = _comp(c)
        for m in c.get("matches") or []:
            if tid in ((m.get("homeTeam") or {}).get("id"), (m.get("awayTeam") or {}).get("id")):
                matches.append(_match(m, comp))
        for table in _tables(c):
            for i, r in enumerate(table["rows"]):
                if r["team"]["id"] == tid:
                    lo = max(0, min(i - 2, len(table["rows"]) - 5))
                    standings.append({"competition": comp, "group": table["group"], "row": r, "nearby": table["rows"][lo:lo + 5]})
    matches.sort(key=lambda m: m["date"] or "")
    played = [m for m in matches if m["status"] in DONE]
    upcoming = [m for m in matches if m["status"] not in DONE and m["status"] != "CANCELLED"]

    def outcome(m: dict) -> str:
        h, a = m["score"]
        if h is None or a is None:
            return ""
        us, them = (h, a) if m["home"]["id"] == tid else (a, h)
        return "W" if us > them else "L" if us < them else "D"

    for m in matches:
        m["result"] = outcome(m) if m["status"] in DONE else ""
    league = next((s for s in standings if s["competition"]["type"] == "LEAGUE"), standings[0] if standings else None)
    return {
        **_team(raw),
        "info": {k: v for k, v in {
            "venue": raw.get("venue"), "founded": raw.get("founded"), "colours": raw.get("clubColors"),
            "website": raw.get("website"), "country": (raw.get("area") or {}).get("name"),
            "coach": (raw.get("coach") or {}).get("name"),
        }.items() if v},
        "competitions": t["comps"],
        "league": league,
        "standings": standings,
        "form": [m["result"] for m in played[-5:]],
        "next": upcoming[0] if upcoming else None,
        "live": [m for m in matches if m["status"] in LIVE],
        "results": list(reversed(played)),
        "fixtures": upcoming,
        "squad": [{"name": p.get("name"), "position": p.get("position") or "", "nationality": p.get("nationality") or "",
                   "date_of_birth": str(p.get("dateOfBirth") or "")[:10]} for p in raw.get("squad") or []],
    }
