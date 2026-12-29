"""Live event coding, player and speed labels in the picture, and the per-player table."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tactiq import synthetic
from tactiq.analysis import clips, video_tracks
from tactiq.report import drawing


def _with_boxes(sim, src, dest, cal_error=0.3, shots=None):
    """The tracking folder plus `tracks.txt`: boxes where the fixed synthetic camera sees each
    player, feet at the bottom middle, 40 px tall."""
    shutil.copytree(src, dest, dirs_exist_ok=True)
    h = synthetic.camera(1280, 720)
    p = sim.positions
    feet = synthetic.to_image(h, p[["x", "y"]].to_numpy())
    mot = pd.DataFrame({"frame": p["frame"], "id": p["player_id"], "left": feet[:, 0] - 10, "top": feet[:, 1] - 40,
                        "w": 20.0, "h": 40.0, "conf": 0.9, "a": -1, "b": -1, "c": -1})  # fmt: skip
    mot.to_csv(dest / "tracks.txt", header=False, index=False)
    s = json.loads((dest / "summary.json").read_text())
    s["calibration"] = {"keyframes": 1, "mean_reprojection_error_m": cal_error}
    if shots is not None:
        s["shots"] = shots
    (dest / "summary.json").write_text(json.dumps(s))
    return dest


def test_players_in_the_picture_with_speeds(sim, folder, tmp_path):
    d = _with_boxes(sim, folder, tmp_path / "f")
    vt = video_tracks.build(d)
    assert vt["width"] == max(1, int(vt["width"])) and vt["frames"]
    assert vt["speed"]["shown"]
    row = vt["frames"][len(vt["frames"]) // 2]
    xs = row[2::5]
    assert all(0 <= x <= 1 for x in xs)
    speeds = [v for f in vt["frames"] for v in f[5::5] if v is not None]
    assert speeds and max(speeds) < 12 * 3.6
    # the truth's speed for one player at one moment, against the label
    truth = sim.positions.sort_values("frame")
    pid = vt["tracks"][row[1]]["id"]
    g = truth[truth["player_id"] == pid].set_index("frame")
    f = int(round(row[0] * sim.fps)) + 1
    if f + 5 in g.index and f - 5 in g.index and row[5] is not None:
        true = np.hypot(g.loc[f + 5, "x"] - g.loc[f - 5, "x"], g.loc[f + 5, "y"] - g.loc[f - 5, "y"]) / (10 / sim.fps) * 3.6
        assert abs(row[5] - true) < 6


def test_no_speed_when_the_mapping_is_loose(sim, folder, tmp_path):
    vt = video_tracks.build(_with_boxes(sim, folder, tmp_path / "f", cal_error=3.0))
    assert not vt["speed"]["shown"] and "too loose" in vt["speed"]["why"]
    assert all(v is None for f in vt["frames"] for v in f[5::5])


def test_no_speed_outside_wide_shots(sim, folder, tmp_path):
    n = int(sim.positions["frame"].max())
    shots = [{"start": 1, "end": n // 2, "kind": "wide"}, {"start": n // 2 + 1, "end": n, "kind": "close"}]
    vt = video_tracks.build(_with_boxes(sim, folder, tmp_path / "f", shots=shots))
    late = [v for f in vt["frames"] if f[0] * sim.fps + 1 > n // 2 + 1 for v in f[5::5]]
    early = [v for f in vt["frames"] if f[0] * sim.fps + 1 < n // 2 - 30 for v in f[5::5]]
    assert late and all(v is None for v in late)
    assert any(v is not None for v in early)


def test_player_table(analysis):
    rows = analysis["match"]["players"]
    assert rows and {r["team"] for r in rows} == {0, 1}
    passes = analysis["match"]["passes"]
    for r in rows:
        assert r["passes_completed"] <= r["passes"]
        assert r["minutes"] * 60 >= 20
    made = sum(r["passes"] for r in rows)
    assert made <= sum(p["kind"] in ("pass", "interception") for p in passes)


def test_coded_types_are_grouped():
    cl = [{"type": "code:Press"}, {"type": "code:Press"}, {"type": "shot"}, {"type": "mine"}]
    t = clips.type_list(cl)
    assert t[0] == {"type": "code:Press", "label": "Press", "group": "Coded", "count": 2}
    assert [x["type"] for x in t] == ["code:Press", "shot", "mine"]


def test_label_shapes_keep_their_player():
    s = drawing.clean_shapes([{"kind": "label", "points": [[0.5, 0.5]], "text": "#7", "track": "7", "speed": True},
                              {"kind": "highlight", "points": [[0.2, 0.2]], "track": "x"}])  # fmt: skip
    assert s[0]["track"] == 7 and s[0]["speed"] and "track" not in s[1]
    img = drawing.render(np.zeros((360, 640, 3), np.uint8), s)
    assert img.any()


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


def _match(sim, folder, analysis, title="Reds v Blues"):
    from tactiq.api import db

    with db.session() as s, s.begin():
        m = db.Match(title=title, team0="Reds", team1="Blues", status="done", kind="video", video="clip.mp4")
        s.add(m)
        s.flush()
        mid = m.id
    run = db.data_dir() / "matches" / str(mid) / "run"
    _with_boxes(sim, folder, run)
    (run / "match.json").write_text(json.dumps(analysis))
    return mid


def test_code_window_and_coded_events(client, sim, folder, analysis):
    mid = _match(sim, folder, analysis)
    codes = client.get("/api/code-window").json()["buttons"]
    assert any(b["code"] == "Shot" and b["key"] == "s" for b in codes)
    saved = client.put("/api/code-window", json={"buttons": [
        {"code": "Press", "key": "p", "before": 3, "after": 5},
        {"code": "press", "key": "q"},  # same name: dropped
        {"code": "High ball", "key": "1"},  # 1 is kept for the team: no key
        {"code": "Spell", "key": "a", "mode": "span"}]}).json()["buttons"]  # fmt: skip
    assert [b["code"] for b in saved] == ["Press", "High ball", "Spell"]
    assert saved[1]["key"] == "" and saved[2]["mode"] == "span"
    assert client.get("/api/code-window").json()["buttons"] == saved
    assert client.put("/api/code-window", json={"buttons": []}).status_code == 400

    ev = client.post(f"/api/matches/{mid}/clips", json={"start": 10, "end": 18, "label": "Press", "code": "Press", "team": 1}).json()
    assert ev["id"].startswith("code-") and ev["type"] == "code:Press" and ev["group"] == "Coded"
    ev2 = client.patch(f"/api/matches/{mid}/clips/{ev['id']}", json={"start": 9.5, "player": 7, "tags": ["trigger"], "comment": "6 jumps"}).json()
    assert ev2["start"] == 9.5 and ev2["player"] == 7 and ev2["players"] == [7] and ev2["tags"] == ["trigger"]
    assert client.patch(f"/api/matches/{mid}/clips/{ev['id']}", json={"end": 5}).status_code == 400
    auto = analysis["clips"][0]["id"]
    assert client.patch(f"/api/matches/{mid}/clips/{auto}", json={"start": 1}).status_code == 404
    r = client.get(f"/api/matches/{mid}/clips").json()
    assert {"type": "code:Press", "label": "Press", "group": "Coded", "count": 1} in r["types"]
    csv_text = client.get(f"/api/matches/{mid}/events.csv").text
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("start_s,end_s") and len(lines) == len(r["clips"]) + 1
    assert any("Press" in ln and "Blues" in ln and "6 jumps" in ln for ln in lines)


def test_video_tracks_route_and_moving_drawings(client, sim, folder, analysis):
    mid = _match(sim, folder, analysis)
    vt = client.get(f"/api/matches/{mid}/video-tracks").json()
    assert vt["frames"] and vt["speed"]["shown"]
    from tactiq.api import db

    assert (db.data_dir() / "matches" / str(mid) / "run" / "video_tracks.json").exists()
    d = client.post(f"/api/matches/{mid}/drawings", json={"t": 3.0, "hold_s": 5, "shapes": [
        {"kind": "label", "points": [[0.4, 0.6]], "text": "#7", "track": 7, "speed": True}]}).json()  # fmt: skip
    assert d["hold_s"] == 5 and d["shapes"][0]["track"] == 7
    d = client.patch(f"/api/matches/{mid}/drawings/{d['id']}", json={"hold_s": None}).json()
    assert d["hold_s"] is None


def test_an_older_database_gets_the_new_columns(tmp_path, monkeypatch):
    """A database made before coding existed (clip_notes without code and player) is upgraded."""
    import sqlalchemy as sa

    url = f"sqlite:///{tmp_path / 'old.db'}"
    eng = sa.create_engine(url)
    with eng.begin() as c:
        c.execute(sa.text("CREATE TABLE clip_notes (id INTEGER PRIMARY KEY, match_id INTEGER, clip_id VARCHAR(80), tags JSON, "
                          "comment TEXT, custom BOOLEAN, start FLOAT, \"end\" FLOAT, label VARCHAR(200), team INTEGER, "
                          "created_at DATETIME, updated_at DATETIME)"))  # fmt: skip
    eng.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    from tactiq.api import db

    db.reset()
    try:
        cols = {c["name"] for c in sa.inspect(db.engine()).get_columns("clip_notes")}
        assert {"code", "player"} <= cols
    finally:
        db.reset()


def test_no_labels_during_a_close_up(sim, folder, tmp_path):
    """A close-up in the middle: the tracker writes no boxes there. Every step still gets a
    moment, an empty one, so no label from before the cut stays on screen."""
    n = int(sim.positions["frame"].max())
    a, b = n // 3, 2 * n // 3
    shots = [{"start": 1, "end": a - 1, "kind": "wide"}, {"start": a, "end": b, "kind": "close"}, {"start": b + 1, "end": n, "kind": "wide"}]
    d = _with_boxes(sim, folder, tmp_path / "f", shots=shots)
    mot = pd.read_csv(d / "tracks.txt", header=None)
    mot[~mot[0].between(a, b)].to_csv(d / "tracks.txt", header=False, index=False)  # as the tracker: nothing in the close-up
    vt = video_tracks.build(d)
    times = np.array([f[0] for f in vt["frames"]])
    assert np.diff(times).max() <= 1 / vt["fps"] + 1e-6  # no gap anywhere: a moment every step
    fps = sim.fps
    inside = [f for f in vt["frames"] if a + 1 <= f[0] * fps + 1 <= b - 1]
    before = [f for f in vt["frames"] if a - 10 <= f[0] * fps + 1 < a]
    after = [f for f in vt["frames"] if b < f[0] * fps + 1 <= b + 10]
    assert inside and all(len(f) == 1 for f in inside)
    assert before and all(len(f) > 1 for f in before)
    assert after and all(len(f) > 1 for f in after)  # labels come back at the next wide shot
