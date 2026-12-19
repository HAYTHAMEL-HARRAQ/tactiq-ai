"""football-data.org: polite client, cache file, rows for the Players and Teams pages."""

import io
import json
import urllib.error

from tactiq.stats import footballdata
from tactiq.stats.store import StatsStore

SEASON = {"startDate": "2025-08-15", "endDate": "2026-05-24"}
COMP = {"name": "Premier League", "code": "PL"}
STANDINGS = {"competition": COMP, "season": SEASON, "standings": [{"type": "TOTAL", "table": [
    {"position": 1, "team": {"id": 57, "name": "Arsenal FC"}, "playedGames": 17, "won": 12, "draw": 3, "lost": 2,
     "points": 39, "goalsFor": 33, "goalsAgainst": 11, "goalDifference": 22, "form": "W,W,D"}]}]}
TEAMS = {"competition": COMP, "season": SEASON, "teams": [{
    "id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "crest": "https://crests.football-data.org/57.png",
    "venue": "Emirates Stadium", "founded": 1886, "area": {"name": "England"}, "coach": {"name": "Mikel Arteta"},
    "squad": [{"id": 7, "name": "Bukayo Saka", "position": "Right Winger", "nationality": "England", "dateOfBirth": "2001-09-05"},
              {"id": 8, "name": "David Raya", "position": "Goalkeeper", "nationality": "Spain", "dateOfBirth": "1995-09-15"}]}]}
MATCHES = {"competition": COMP, "season": SEASON, "matches": [
    {"utcDate": "2025-12-13T15:00:00Z", "status": "FINISHED", "matchday": 16, "stage": "REGULAR_SEASON",
     "homeTeam": {"id": 57, "name": "Arsenal FC"}, "awayTeam": {"id": 61, "name": "Chelsea FC"},
     "score": {"fullTime": {"home": 2, "away": 1}}},
    {"utcDate": "2026-01-03T15:00:00Z", "status": "TIMED", "matchday": 19, "stage": "REGULAR_SEASON",
     "homeTeam": {"id": 65, "name": "Manchester City FC"}, "awayTeam": {"id": 57, "name": "Arsenal FC"},
     "score": {"fullTime": {"home": None, "away": None}}}]}
SCORERS = {"competition": COMP, "season": SEASON, "scorers": [
    {"player": {"id": 7, "name": "Bukayo Saka"}, "team": {"name": "Arsenal FC"}, "playedMatches": 16, "goals": 8, "assists": 6, "penalties": 2}]}


class FakeClient:
    def __init__(self, free=False):
        self.paths = []
        self.free = free

    def get(self, path, **params):
        self.paths.append(path)
        key = path.rsplit("/", 1)[1]
        if "/WC/" in path:
            raise RuntimeError(f"{path}: HTTP 500")
        if self.free and key == "scorers":
            raise footballdata.NotInPlan(f"{path}: not in your football-data.org plan")
        if self.free and key == "teams":
            return {**TEAMS, "teams": [{k: v for k, v in TEAMS["teams"][0].items() if k != "squad"}]}
        return {"standings": STANDINGS, "teams": TEAMS, "matches": MATCHES, "scorers": SCORERS}[key]


def test_sync_writes_cache_and_rows_fill_the_store(tmp_path):
    c = FakeClient()
    res = footballdata.sync(tmp_path, competitions=["PL", "WC"], client=c)
    assert len(c.paths) == 8 and len(res["competitions"]) == 1 and len(res["errors"]) == 4
    assert footballdata.cache_path(tmp_path).exists()

    s = StatsStore(tmp_path / "imports", folders=[], data_dir=tmp_path)
    [saka] = s.player("bukayo-saka")["rows"]
    assert saka["season"] == "2025/26" and saka["stats"] == {"matches": 16, "goals": 8, "assists": 6, "penalty_goals": 2}
    assert saka["country"] == "England" and saka["born"] == 2001
    raya = s.player("david-raya")["rows"][0]
    assert raya["stats"] == {} and raya["position"] == "Goalkeeper"
    team = s.team("arsenal-fc")
    st = team["rows"][0]["stats"]
    assert (st["position"], st["points"], st["wins"], st["goals_for"]) == (1, 39, 12, 33)
    assert team["info"]["coach"] == "Mikel Arteta" and team["info"]["crest"].startswith("https://")
    assert {p["name"] for p in team["squad"]} == {"Bukayo Saka", "David Raya"}
    assert [c["source"] for c in team["credits"]] == ["football-data"]
    assert s.search("arsenal", "teams")[0]["name"] == "Arsenal FC"
    games = team["rows"][0]["matches"]
    assert [g["status"] for g in games] == ["FINISHED", "TIMED"] and games[0]["home_goals"] == 2
    assert "also returns squads and top scorers" in footballdata.status(tmp_path)["coverage"]


def test_free_plan_without_squads_or_scorers(tmp_path):
    footballdata.sync(tmp_path, competitions=["PL"], client=FakeClient(free=True))
    s = StatsStore(tmp_path / "imports", folders=[], data_dir=tmp_path)
    assert s.search("saka") == [] and s.team("arsenal-fc")["rows"][0]["stats"]["points"] == 39
    st = footballdata.status(tmp_path)
    assert st["competitions"][0]["not_in_plan"] == ["scorers"] and st["competitions"][0]["matches"] == 2
    assert "paid Deep Data plan" in st["coverage"]


def test_status_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("FOOTBALL_DATA_TOKEN", raising=False)
    st = footballdata.status(tmp_path)
    assert st["configured"] is False and st["token_env"] == "FOOTBALL_DATA_TOKEN" and "free plan" in st["coverage"]
    assert footballdata.start_background(tmp_path, on_done=lambda: None) is None


def test_client_waits_between_requests_and_out_a_429_without_leaking_the_token():
    sleeps, calls = [], []

    def opener(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"X-RequestCounter-Reset": "5"}, None)
        if len(calls) == 3:
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
        return io.BytesIO(json.dumps({"ok": True}).encode())

    c = footballdata.Client("secret-token", gap=6.5, opener=opener, sleep=sleeps.append)
    assert c.get("/competitions/PL/standings") == {"ok": True}
    assert calls[0].get_header("X-auth-token") == "secret-token"
    assert 6.0 in sleeps and any(s > 6 for s in sleeps[1:])
    try:
        c.get("/competitions/WC/standings")
    except RuntimeError as e:
        assert "not in your football-data.org plan" in str(e) and "secret-token" not in str(e)
        assert isinstance(e, footballdata.NotInPlan)
    else:
        raise AssertionError("expected an error")


def test_every_request_refused_points_at_the_token(tmp_path):
    class Refuses:
        def get(self, path, **params):
            raise footballdata.NotInPlan(path)

    res = footballdata.sync(tmp_path, competitions=["PL", "PD"], client=Refuses())
    assert res["competitions"] == [] and "check that FOOTBALL_DATA_TOKEN" in res["errors"][0]
