"""Player and team search over the FBref collector's files: import, local folder and the API."""

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from tactiq.stats.store import StatsStore, season_label, slug


STANDARD = """league,season,team,player,nation,pos,age,born,playing_time_mp,playing_time_starts,playing_time_min,performance_gls,performance_ast,expected_xg,expected_xag,source
ENG-Premier League,2526,Arsenal,Bukayo Saka,eng ENG,FW,24-100,2001,20,19,"1,650",9,7,7.1,6.2,fbref
"""
SHOOTING = """league,season,team,player,standard_sh,standard_sot,standard_dist
ENG-Premier League,2526,Arsenal,Bukayo Saka,61,24,16.8
"""
TEAMS = """league,season,team,playing_time_mp,performance_gls,expected_xg,poss
ENG-Premier League,2526,Arsenal,20,40,35.2,58.4
"""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTIQ_DATA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("TACTIQ_WORKER", "inline")
    from tactiq.api import app as app_mod
    from tactiq.api import db

    db.reset()
    with TestClient(app_mod.app) as c:
        yield c
    db.reset()


def test_fbref_import_search_and_profiles(client, tmp_path):
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("players/eng-premier-league/2526/shooting.csv", SHOOTING)
        f.writestr("teams/eng-premier-league/2526/standard.csv", TEAMS)
        f.writestr("../evil.txt", "nope")
    r = client.post("/api/stats/import", files=[
        ("files", ("standard.csv", STANDARD.encode(), "text/csv")),
        ("files", ("processed.zip", z.getvalue(), "application/zip")),
        ("files", ("notes.txt", b"x", "text/plain")),
    ]).json()
    assert len(r["saved"]) == 3 and any("notes.txt" in e for e in r["errors"])
    assert not (tmp_path / "evil.txt").exists()

    hit = client.get("/api/stats/search", params={"q": "saka"}).json()
    assert hit[0]["id"] == "bukayo-saka" and "fbref" in hit[0]["sources"]
    p = client.get("/api/stats/players/bukayo-saka").json()
    row = next(x for x in p["rows"] if x["source"] == "fbref")
    assert row["season"] == "2025/26" and row["stats"]["minutes"] == 1650 and row["stats"]["shots"] == 61
    assert row["extra"]["shooting"]["standard_dist"] == 16.8 and row["country"] == "ENG"
    assert [c["source"] for c in p["credits"]] == ["fbref"]

    t = client.get("/api/stats/teams/arsenal").json()
    fb = next(x for x in t["rows"] if x["source"] == "fbref")
    assert fb["stats"]["goals_for"] == 40 and fb["stats"]["possession"] == 58.4
    assert any(s["name"] == "Bukayo Saka" for s in t["squad"])
    src = client.get("/api/stats/sources").json()
    assert [s["source"] for s in src["sources"]] == ["fbref"]
    assert src["competitions"][0]["season"] == "2025/26" and src["players"] == 1
    assert client.get("/api/stats/players/nobody-at-all").status_code == 404
    assert client.get("/api/stats/search", params={"kind": "coaches"}).status_code == 400


def test_season_label_and_slug():
    assert season_label("2526") == "2025/26" and season_label("2025-2026") == "2025/26"
    assert season_label("2015/2016") == "2015/16" and season_label("2022") == "2022"
    assert slug("Ángel Di María") == "angel-di-maria"


def test_reads_the_collectors_own_folder(tmp_path):
    out = tmp_path / "processed" / "players" / "eng-premier-league" / "2526"
    out.mkdir(parents=True)
    (out / "standard.csv").write_text(STANDARD)
    (out / "shooting.csv").write_text(SHOOTING)
    (tmp_path / "processed" / "matches").mkdir()
    (tmp_path / "processed" / "matches" / "schedule.csv").write_text("league,season,date,home,away\nX,2526,2025-08-01,A,B\n")
    s = StatsStore(tmp_path / "imports", folders=[tmp_path / "processed"])
    [row] = s.player("bukayo-saka")["rows"]
    assert row["stats"]["goals"] == 9 and row["stats"]["shots_on_target"] == 24
    assert set(row["extra"]) == {"standard", "shooting"}
    assert not any("error" in f for f in s.imports)
    assert StatsStore(tmp_path / "empty", folders=[]).search("saka") == []
