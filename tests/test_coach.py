"""Coach tools: pressing, build-up, the clip library, scouting, drawings and playlist export."""

import json
import shutil
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tactiq import synthetic
from tactiq.analysis import clips, scouting
from tactiq.report import drawing, pdf, playlist_video


# --------------------------------------------------------------------------- pressing


def test_pressing_sees_the_designed_higher_block(analysis):
    """The simulation pushes team 1's block 8 m higher after the break."""
    h1, h2 = (h["pressing"]["teams"]["1"]["block"]["line_height_m"] for h in analysis["halves"])
    assert h2 - h1 > 5
    blk = analysis["match"]["pressing"]["teams"]["1"]["block"]
    assert blk["style"] in ("high", "mid", "low")
    assert abs(sum(blk["style_share_pct"].values()) - 100) < 0.5
    d = blk["draw"]
    assert 0 <= d["back_x"] <= 105 and d["y0"] < d["y1"]
    # team 1 defends the right-hand goal, so its back line sits right of its front line
    assert d["back_x"] > d["front_x"]


def test_pressing_numbers_hang_together(analysis):
    p = analysis["match"]["pressing"]
    for t in ("0", "1"):
        tm = p["teams"][t]
        r = tm["regains"]
        assert r["within_5s"] <= r["within_10s"] <= r["losses"]
        assert 0 <= tm["pressure"]["pressed_pct"] <= 100
        pb = tm["press_broken"]
        assert pb["broken"] <= pb["pressed_possessions"]
        assert sum(pb["by_lane"].values()) == pb["broken"] == sum(pb["by_how"].values())
        if tm["ppda"]["defensive_actions"]:
            assert tm["ppda"]["value"] == pytest.approx(tm["ppda"]["passes"] / tm["ppda"]["defensive_actions"], abs=0.06)
    for x in p["losses"]:
        assert x["half"] in ("own", "opponent")
        if x["regained_s"] is not None:
            assert x["regained_s"] >= 0 and x["regain_frame"] > x["frame"]
    for b in p["breaks"]:
        assert b["team"] != b["against"] and b["how"] in ("pass", "carry")


def test_lanes_are_seen_from_the_attacker():
    from tactiq.tactics.pressing import lane

    assert lane(5, True) == "left" and lane(63, True) == "right"
    assert lane(5, False) == "right" and lane(34, False) == "centre"


# --------------------------------------------------------------------------- build-up


def test_buildup_counts_hang_together(analysis):
    bu = analysis["match"]["buildup"]
    for t in ("0", "1"):
        tm = bu["teams"][t]
        ents = [e for e in bu["entries"] if e["team"] == int(t)]
        for kind in ("final_third", "box"):
            sel = [e for e in ents if e["kind"] == kind]
            assert tm[f"{kind}_entries"]["count"] == len(sel)
            assert sum(tm[f"{kind}_entries"]["by_lane"].values()) == len(sel)
        r = tm["build_ups"]["reached_pct"]
        if tm["build_ups"]["count"]:
            assert r["middle_third"] >= r["final_third"] >= r["box"] >= r["shot"]
        assert set(tm["networks"]) == {"build_up", "progression", "final_third"}
        total = sum(tm["passes_by_phase"][ph]["attempts"] for ph in tm["passes_by_phase"])
        assert total == analysis["match"]["teams"][t]["passing"]["attempts"]
    for e in bu["entries"]:
        d = e["x"] if e["team"] == 0 else 105 - e["x"]
        assert d >= 70 - 0.01


def test_box_entry_is_found_on_a_simple_path():
    import pandas as pd

    from tactiq.tactics import buildup
    from tactiq.tactics.actions import Possession

    frames = np.arange(1, 101)
    ball = pd.DataFrame({"frame": frames, "x": np.linspace(20, 100, 100), "y": np.full(100, 34.0)})
    poss = [Possession(0, 1, 100, 101, "start", "end", [7], 1, 20.0, 34.0, 100.0, 34.0)]
    out = buildup.analyse(ball, [], [], poss, 25.0, {0: True, 1: False})
    kinds = [e["kind"] for e in out["entries"]]
    assert kinds == ["final_third", "box"]
    assert out["build_ups"][0]["outcome"] == "box"
    assert out["entries"][0]["how"] == "carry" and out["entries"][0]["lane"] == "centre"


# --------------------------------------------------------------------------- clips


def test_clips_cover_the_moments(analysis):
    cl = analysis["clips"]
    assert cl, "no clips"
    ids = [c["id"] for c in cl]
    assert len(ids) == len(set(ids))
    fps = analysis["source"]["fps"]
    lo = analysis["live"]["first_frame"]
    hi = lo + analysis["live"]["seconds"] * fps
    for c in cl:
        assert c["type"] in clips.TYPES
        assert (lo - 1) / fps - 0.01 <= c["start"] < c["end"] <= (hi - 1) / fps + 0.01
        assert c["start"] <= c["t"] + 0.01
        assert c["end"] - c["start"] <= clips.MAX_CLIP_S + 0.01
    types = {c["type"] for c in cl}
    assert "ball_lost" in types
    lost = [c for c in cl if c["type"] == "ball_lost"]
    assert all(c["half"] in ("own", "opponent") for c in lost)
    listed = clips.type_list(cl)
    assert sum(x["count"] for x in listed) == len(cl)


# --------------------------------------------------------------------------- scouting


def test_scouting_report_combines_matches(analysis):
    entries = [
        {"analysis": analysis, "team": 0, "match_id": 1, "title": "A", "opponent": "X"},
        {"analysis": analysis, "team": 1, "match_id": 2, "title": "B", "opponent": "Y"},
    ]
    r = scouting.build(entries, "Scouted FC")
    assert r["n_matches"] == 2 and len(r["matches"]) == 2
    assert r["habits"] and all(h["evidence"] for h in r["habits"])
    assert r["advice"]
    keys = {m["key"] for m in r["measures"]}
    assert {"possession", "line_height", "ppda", "regain_5s", "long_start"} <= keys
    poss = [m for m in r["measures"] if m["key"] == "possession"][0]
    vals = [x["values"]["possession"] for x in r["matches"]]
    assert poss["value"] == pytest.approx(float(np.median(vals)), abs=0.06)
    # positions are turned so the team attacks left to right: team 1's entries end up on the right
    for e in r["points"]["entries"]:
        assert e["x"] >= 70 - 0.1
    data = pdf.build_scouting(r)
    assert data.startswith(b"%PDF") and len(data) > 20_000


def test_scouting_from_one_match_says_so(analysis):
    r = scouting.build([{"analysis": analysis, "team": 0, "match_id": 1, "title": "A", "opponent": "X"}], "One")
    assert "one match" in r["sample_note"]


def test_match_pdf_has_the_coach_pages(analysis, tmp_path):
    path = pdf.build(analysis, tmp_path / "report.pdf")
    assert path.stat().st_size > 80_000


# --------------------------------------------------------------------------- drawings


def test_drawing_shapes_are_cleaned_and_drawn():
    shapes = drawing.clean_shapes([
        {"kind": "arrow", "points": [[0.1, 0.1], [0.5, 0.5]], "color": "#ff0000"},
        {"kind": "rect", "points": [[0.6, 0.6], [0.9, 0.9]]},
        {"kind": "highlight", "points": [[0.3, 0.7]], "r": 0.05, "spot": True},
        {"kind": "text", "points": [[0.05, 0.95]], "text": "Press here"},
        {"kind": "text", "points": [[0.5, 0.5]], "text": "   "},  # empty: dropped
        {"kind": "laser", "points": [[0, 0], [1, 1]]},  # unknown: dropped
        {"kind": "line", "points": [[0.2, "x"]]},  # bad points: dropped
    ])  # fmt: skip
    assert [s["kind"] for s in shapes] == ["arrow", "rect", "highlight", "text"]
    frame = np.full((360, 640, 3), 90, np.uint8)
    img = drawing.render(frame, shapes, "Our press")
    assert img.shape == frame.shape and not np.array_equal(img, frame)
    assert img[int(0.3 * 360), int(0.3 * 640), 2] > 200  # the red arrow runs through here
    assert img[10, 630].mean() < 90  # outside the spotlight, darker


@pytest.fixture(scope="module")
def clip_video(tmp_path_factory):
    sim = synthetic.simulate(seconds=6, seed=3)
    return synthetic.render(sim, tmp_path_factory.mktemp("vid") / "annotated.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_playlist_export_joins_clips_and_drawings(clip_video, tmp_path):
    items = [
        {"match_id": 1, "clip_id": "a", "start": 0.5, "end": 2.0, "label": "Ball lost", "note": "watch the 6"},
        {"match_id": 1, "clip_id": "b", "start": 3.0, "end": 4.0, "label": "Shot"},
    ]
    draws = [{"t": 1.0, "title": "Close him down", "shapes": [{"kind": "arrow", "points": [[0.2, 0.2], [0.6, 0.6]]}]}]
    out = playlist_video.export(items, lambda m: clip_video, lambda m: draws, tmp_path / "out.mp4", title="Meeting")
    cap = cv2.VideoCapture(str(out))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    secs = n / fps
    # title 2 s + 2 cards 1.5 s + clips 2.5 s + one drawing still 4 s
    assert w == 1280
    assert 10.5 < secs < 12.5, secs


# --------------------------------------------------------------------------- the API


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTIQ_DATA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("TACTIQ_WORKER", "inline")
    from tactiq.api import app as app_mod
    from tactiq.api import db
    from tactiq.vision import pitch_model

    monkeypatch.setattr(pitch_model, "default_pitch_weights", lambda: None)
    db.reset()
    with TestClient(app_mod.app) as c:
        yield c
    db.reset()


def _done_match(sim_folder, analysis, clip_video, title="Reds v Blues", teams=("Reds", "Blues"), with_clips=True):
    from tactiq.api import db

    with db.session() as s, s.begin():
        m = db.Match(title=title, team0=teams[0], team1=teams[1], status="done", kind="video", video="clip.mp4",
                     summary={"coach_tools": 1})  # fmt: skip
        s.add(m)
        s.flush()
        mid = m.id
    run = db.data_dir() / "matches" / str(mid) / "run"
    shutil.copytree(sim_folder, run, dirs_exist_ok=True)
    a = dict(analysis)
    if not with_clips:
        a.pop("clips")
    (run / "match.json").write_text(json.dumps(a))
    shutil.copy(clip_video, run / "annotated.mp4")
    return mid


def test_clip_notes_custom_clips_and_tags(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video)
    r = client.get(f"/api/matches/{mid}/clips").json()
    assert r["complete"] and len(r["clips"]) == len(analysis["clips"])
    cid = r["clips"][0]["id"]
    n = client.put(f"/api/matches/{mid}/clips/{cid}", json={"tags": ["Press", "press", " build up "], "comment": "6 too deep"}).json()
    assert n["tags"] == ["Press", "build up"] and n["comment"] == "6 too deep"
    mine = client.post(f"/api/matches/{mid}/clips", json={"start": 1.0, "end": 4.0, "label": "Our shape", "tags": ["Shape"]})
    assert mine.status_code == 201 and mine.json()["id"].startswith("mine-")
    assert client.post(f"/api/matches/{mid}/clips", json={"start": 5.0, "end": 4.0}).status_code == 400
    r = client.get(f"/api/matches/{mid}/clips").json()
    got = {c["id"]: c for c in r["clips"]}
    assert got[cid]["tags"] == ["Press", "build up"]
    assert got[mine.json()["id"]]["type"] == "mine"
    assert set(r["tags"]) == {"Press", "build up", "Shape"}
    assert any(t["type"] == "mine" for t in r["types"])
    assert client.delete(f"/api/matches/{mid}/clips/{mine.json()['id']}").status_code == 204
    assert mine.json()["id"] not in {c["id"] for c in client.get(f"/api/matches/{mid}/clips").json()["clips"]}


def test_old_analyses_still_get_clips(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video, with_clips=False)
    r = client.get(f"/api/matches/{mid}/clips").json()
    assert not r["complete"] and r["clips"]


def test_playlists_and_csv(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video)
    c0, c1 = analysis["clips"][:2]
    item = lambda c: {"match_id": mid, "clip_id": c["id"], "start": c["start"], "end": c["end"], "label": c["label"]}  # noqa: E731
    p = client.post("/api/playlists", json={"name": "Monday meeting", "items": [item(c0)]}).json()
    assert p["name"] == "Monday meeting" and len(p["items"]) == 1 and p["items"][0]["match_title"] == "Reds v Blues"
    assert p["export"]["state"] == "none"
    p = client.patch(f"/api/playlists/{p['id']}", json={"items": [item(c1), item(c0)]}).json()
    assert [i["clip_id"] for i in p["items"]] == [c1["id"], c0["id"]]
    csv_text = client.get(f"/api/playlists/{p['id']}/export.csv").text
    assert "Reds v Blues" in csv_text and csv_text.count("\n") == 3
    assert [x["id"] for x in client.get("/api/playlists").json()] == [p["id"]]
    # deleting the match drops its clips from the playlist
    assert client.delete(f"/api/matches/{mid}").status_code == 204
    assert client.get(f"/api/playlists/{p['id']}").json()["items"] == []
    assert client.delete(f"/api/playlists/{p['id']}").status_code == 204


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_playlist_export_through_the_api(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video)
    p = client.post("/api/playlists", json={"name": "Clips", "items": [
        {"match_id": mid, "clip_id": "x", "start": 0.5, "end": 2.0, "label": "One"}]}).json()  # fmt: skip
    assert client.post(f"/api/playlists/{p['id']}/export").status_code == 202
    t0 = time.time()
    while time.time() - t0 < 90:
        state = client.get(f"/api/playlists/{p['id']}").json()["export"]
        if state["state"] in ("ready", "failed"):
            break
        time.sleep(0.3)
    assert state["state"] == "ready", state
    r = client.get(f"/api/playlists/{p['id']}/export.mp4")
    assert r.status_code == 200 and len(r.content) > 10_000
    # a new drawing inside the clip makes the export out of date
    client.post(f"/api/matches/{mid}/drawings", json={"t": 1.0, "shapes": [{"kind": "arrow", "points": [[0.1, 0.1], [0.4, 0.4]]}]})
    assert client.get(f"/api/playlists/{p['id']}").json()["export"]["state"] == "stale"


def test_drawings_api_and_picture(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video)
    assert client.post(f"/api/matches/{mid}/drawings", json={"t": 1.0, "shapes": []}).status_code == 400
    d = client.post(f"/api/matches/{mid}/drawings", json={"t": 1.5, "title": "Line too deep", "shapes": [
        {"kind": "line", "points": [[0.2, 0.3], [0.8, 0.3]], "color": "#22d37f", "dashed": True},
        {"kind": "ellipse", "points": [[0.4, 0.4], [0.6, 0.7]]}]}).json()  # fmt: skip
    assert d["id"] and len(d["shapes"]) == 2 and d["shapes"][0]["dashed"]
    assert [x["id"] for x in client.get(f"/api/matches/{mid}/drawings").json()] == [d["id"]]
    png = client.get(f"/api/matches/{mid}/drawings/{d['id']}.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    d2 = client.patch(f"/api/matches/{mid}/drawings/{d['id']}", json={"title": "Renamed"}).json()
    assert d2["title"] == "Renamed"
    assert client.delete(f"/api/matches/{mid}/drawings/{d['id']}").status_code == 204
    assert client.get(f"/api/matches/{mid}/drawings").json() == []


def test_scouting_endpoints(client, folder, analysis, clip_video):
    a = _done_match(folder, analysis, clip_video, "Reds v Blues", ("Reds", "Blues"))
    b = _done_match(folder, analysis, clip_video, "Greens v Reds", ("Greens", "reds "))
    teams = client.get("/api/scouting/teams").json()
    reds = next(t for t in teams if t["name"].lower() == "reds")
    assert {(x["match_id"], x["team"]) for x in reds["matches"]} == {(a, 0), (b, 1)}
    q = f"matches={a}:0,{b}:1"
    r = client.get(f"/api/scouting/report?{q}").json()
    assert r["team"] == "Reds" and r["n_matches"] == 2 and r["needs_update"] == []
    pdf_r = client.get(f"/api/scouting/report.pdf?{q}&name=Reds")
    assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF")
    assert client.get("/api/scouting/report?matches=bad").status_code == 400


def test_reanalyse_adds_the_coach_tools_to_an_old_match(client, folder, analysis, clip_video):
    mid = _done_match(folder, analysis, clip_video, with_clips=False)
    assert client.post(f"/api/matches/{mid}/reanalyse").status_code == 202
    t0 = time.time()
    while time.time() - t0 < 120:
        m = client.get(f"/api/matches/{mid}").json()
        if m["status"] in ("done", "failed") and m["job"] is None:
            break
        time.sleep(0.3)
    assert m["status"] == "done", m["error"]
    assert m["summary"]["coach_tools"] == 1
    assert client.get(f"/api/matches/{mid}/clips").json()["complete"]
