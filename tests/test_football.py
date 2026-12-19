"""Scores-app views over the football-data.org cache."""

import json

from fastapi.testclient import TestClient

from tactiq.stats import football

ARS = {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "tla": "ARS", "crest": "https://crests.example/57.png"}
CHE = {"id": 61, "name": "Chelsea FC", "shortName": "Chelsea", "tla": "CHE", "crest": "https://crests.example/61.png"}
CITY = {"id": 65, "name": "Manchester City FC", "shortName": "Man City", "tla": "MCI", "crest": "https://crests.example/65.png"}
PL = {"name": "Premier League", "code": "PL", "type": "LEAGUE", "emblem": "https://crests.example/PL.png"}
CL = {"name": "UEFA Champions League", "code": "CL", "type": "CUP", "emblem": "https://crests.example/CL.png"}
SEASON = {"startDate": "2025-08-15", "endDate": "2026-05-24", "currentMatchday": 17}


def m(mid, date, status, md, home, away, score=(None, None), stage="REGULAR_SEASON"):
    return {"id": mid, "utcDate": date, "status": status, "matchday": md, "stage": stage, "group": None,
            "homeTeam": home, "awayTeam": away, "score": {"fullTime": {"home": score[0], "away": score[1]}, "halfTime": {}}}


CACHE = {"fetched_at": "2026-12-19T02:00:00+00:00", "errors": [], "competitions": [
    {"code": "PL", "competition": PL, "season": SEASON, "area": {"name": "England"}, "not_in_plan": ["scorers"],
     "standings": [{"type": "TOTAL", "table": [
         {"position": 1, "team": ARS, "playedGames": 2, "won": 2, "draw": 0, "lost": 0, "points": 6, "goalsFor": 5, "goalsAgainst": 1, "goalDifference": 4, "form": "W,W"},
         {"position": 2, "team": CITY, "playedGames": 1, "won": 1, "draw": 0, "lost": 0, "points": 3, "goalsFor": 2, "goalsAgainst": 0, "goalDifference": 2, "form": "W"},
         {"position": 3, "team": CHE, "playedGames": 2, "won": 0, "draw": 0, "lost": 2, "points": 0, "goalsFor": 1, "goalsAgainst": 7, "goalDifference": -6, "form": "L,L"}]}],
     "teams": [{**ARS, "venue": "Emirates Stadium", "coach": {"name": "Mikel Arteta"}, "area": {"name": "England"}}, CHE, CITY],
     "matches": [
         m(1, "2025-12-06T15:00:00Z", "FINISHED", 15, ARS, CHE, (3, 0)),
         m(2, "2025-12-13T15:00:00Z", "FINISHED", 16, CHE, ARS, (1, 2)),
         m(3, "2025-12-13T17:30:00Z", "FINISHED", 16, CITY, CHE, (2, 0)),
         m(4, "2026-01-03T12:30:00Z", "TIMED", 17, CITY, ARS),
     ]},
    {"code": "CL", "competition": CL, "season": SEASON, "not_in_plan": [],
     "standings": [], "teams": [ARS],
     "matches": [m(9, "2026-01-21T20:00:00Z", "SCHEDULED", 7, ARS, {"id": 5, "name": "FC Bayern München", "shortName": "Bayern"}, stage="LEAGUE_STAGE")]},
]}


def test_competitions_and_search():
    comps = football.competitions(CACHE)
    assert [c["code"] for c in comps] == ["PL", "CL"] and comps[0]["area"] == "England" and comps[0]["season"] == "2025/26"
    hits = football.search(CACHE, "ars")
    assert hits["teams"][0]["name"] == "Arsenal FC" and hits["teams"][0]["competition"]["code"] == "PL"
    assert football.search(CACHE, "che")["teams"][0]["short"] == "Chelsea"
    assert [c["code"] for c in football.search(CACHE, "champions")["competitions"]] == ["CL"]
    assert football.search(CACHE, "") == {"teams": [], "competitions": []}


def test_competition_table_and_rounds():
    c = football.competition(CACHE, "pl")
    assert c["tables"][0]["rows"][0]["team"]["short"] == "Arsenal" and c["tables"][0]["rows"][0]["form"] == ["W", "W"]
    assert [r["name"] for r in c["rounds"]] == ["Matchday 15", "Matchday 16", "Matchday 17"]
    assert c["current_round"] == "Matchday 17" and c["not_in_plan"] == ["scorers"]
    assert football.competition(CACHE, "XX") is None
    cl = football.competition(CACHE, "CL")
    assert cl["rounds"][0]["name"] == "Matchday 7" and cl["tables"] == []


def test_team_page_data():
    t = football.team(CACHE, 57)
    assert t["short"] == "Arsenal" and t["info"]["coach"] == "Mikel Arteta"
    assert t["league"]["row"]["position"] == 1 and t["league"]["competition"]["code"] == "PL"
    assert t["form"] == ["W", "W"] and [r["result"] for r in t["results"]] == ["W", "W"]
    assert t["results"][0]["date"] > t["results"][1]["date"]
    assert t["next"]["away"]["short"] == "Arsenal" and t["next"]["competition"]["code"] == "PL"
    assert [f["competition"]["code"] for f in t["fixtures"]] == ["PL", "CL"]
    assert [c["code"] for c in t["competitions"]] == ["PL", "CL"]
    assert len(t["league"]["nearby"]) == 3 and t["squad"] == []
    assert football.team(CACHE, 999) is None


def test_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTIQ_DATA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("FOOTBALL_DATA_TOKEN", raising=False)
    (tmp_path / "footballdata").mkdir()
    (tmp_path / "footballdata" / "cache.json").write_text(json.dumps(CACHE))
    from tactiq.api import app as app_mod
    from tactiq.api import db

    db.reset()
    with TestClient(app_mod.app) as c:
        r = c.get("/api/football/competitions").json()
        assert len(r["competitions"]) == 2 and r["status"]["configured"] is False
        assert c.get("/api/football/competitions/PL").json()["name"] == "Premier League"
        assert c.get("/api/football/teams/57").json()["name"] == "Arsenal FC"
        assert c.get("/api/football/teams/1").status_code == 404
        assert c.get("/api/football/search", params={"q": "city"}).json()["teams"][0]["tla"] == "MCI"
    db.reset()
