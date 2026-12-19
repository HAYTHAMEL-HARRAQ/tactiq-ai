import io
import time

import pytest
from fastapi.testclient import TestClient

from tactiq import synthetic


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTIQ_DATA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("TACTIQ_WORKER", "inline")
    from tactiq.api import app as app_mod
    from tactiq.api import db
    from tactiq.vision import pitch_model

    # no pitch model unless a test installs one, so uploads wait instead of starting the analysis
    monkeypatch.setattr(pitch_model, "default_pitch_weights", lambda: None)
    db.reset()
    with TestClient(app_mod.app) as c:
        yield c
    db.reset()


def wait(c, mid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = c.get(f"/api/matches/{mid}").json()
        if m["status"] in ("done", "failed"):
            return m
        time.sleep(0.3)
    raise TimeoutError


def test_demo_is_gone_and_old_demo_matches_are_removed(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTIQ_DATA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("TACTIQ_WORKER", "external")
    from tactiq.api import app as app_mod
    from tactiq.api import db

    db.reset()
    with db.session() as s, s.begin():
        s.add(db.Match(title="Demo match (simulated)", kind="demo", status="done"))
        s.add(db.Match(title="Real match", kind="video", status="uploaded", video="a.mp4"))
    with TestClient(app_mod.app) as c:
        assert [m["title"] for m in c.get("/api/matches").json()] == ["Real match"]
        assert c.post("/api/demo").status_code in (404, 405)
    db.reset()

def test_upload_needs_calibration(client, tmp_path, monkeypatch):
    from tactiq.vision import pitch_model

    monkeypatch.setattr(pitch_model, "default_pitch_weights", lambda: None)  # no pitch model installed
    sim = synthetic.simulate(seconds=2, seed=1)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    r = client.post("/api/matches", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}, data={"team0": "Reds"})
    assert r.status_code == 201
    mid = r.json()["id"]
    assert r.json()["teams"][0] == "Reds" and r.json()["status"] == "uploaded"
    assert client.get(f"/api/matches/{mid}/frame.jpg").headers["content-type"] == "image/jpeg"
    assert client.post(f"/api/matches/{mid}/process").status_code == 400

    cal = synthetic.calibration_json(tmp_path / "cal.json")["keyframes"][0]["points"]
    assert client.put(f"/api/matches/{mid}/calibration", json={"image_size": [1280, 720], "points": dict(list(cal.items())[:3])}).status_code == 400
    bad = client.put(f"/api/matches/{mid}/calibration", json={"image_size": [1280, 720], "points": {"nowhere": [1, 2], **dict(list(cal.items())[:4])}})
    assert bad.status_code == 400
    ok = client.put(f"/api/matches/{mid}/calibration", json={"image_size": [1280, 720], "points": dict(list(cal.items())[:8])}).json()
    assert ok["mean_error_m"] < 0.1


def test_rejects_non_video(client):
    r = client.post("/api/matches", files={"video": ("notes.txt", io.BytesIO(b"hi"), "text/plain")})
    assert r.status_code == 400


def test_real_score_is_kept(client, tmp_path):
    from tactiq.api.worker import _score_args

    sim = synthetic.simulate(seconds=2, seed=1)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    mid = client.post("/api/matches", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}).json()["id"]
    assert client.patch(f"/api/matches/{mid}", json={"score": {"goals": [[10, 2]]}}).status_code == 422
    m = client.patch(f"/api/matches/{mid}", json={"score": {"start": [1, 0], "goals": [[300, 1], [12.5, 0]]}}).json()
    assert m["score"]["goals"][0] == [12.5, 0]
    assert _score_args(m["score"]) == {"goals": [(12.5, 0), (300.0, 1)], "score_start": (1, 0)}


def test_detect_preview_draws_boxes(client, tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("TACTIQ_DETECTOR", "blobs")
    sim = synthetic.simulate(seconds=2, seed=1)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    mid = client.post("/api/matches", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}).json()["id"]
    r = client.get(f"/api/matches/{mid}/detect.jpg?t=0.5")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    counts = json.loads(r.headers["x-detections"])
    assert counts.get("person", 0) >= 5



def test_upload_runs_with_the_pitch_model_and_no_clicks(client, tmp_path, monkeypatch):
    """With a pitch model installed, a video is analysed without a clicked calibration."""
    import json

    from test_pitch_model import FakePitchModel

    from tactiq.vision import pitch_model

    monkeypatch.setenv("TACTIQ_DETECTOR", "blobs")
    monkeypatch.setattr(pitch_model, "default_pitch_weights", lambda: "pitch.pt")
    monkeypatch.setattr(pitch_model, "PitchModel", lambda weights: FakePitchModel())
    sim = synthetic.simulate(seconds=12, seed=4)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    up = client.post("/api/matches", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}).json()
    mid = up["id"]
    assert up["status"] == "queued"  # analysis starts on upload, nothing to click
    assert client.get("/api/landmarks").json()["auto_pitch"] is True
    assert client.get("/api/health").json()["auto_pitch"] is True
    assert client.post(f"/api/matches/{mid}/process").status_code == 409
    m = wait(client, mid, timeout=300)
    assert m["status"] == "done", m["error"]
    cal = json.loads(next(tmp_path.rglob("calibration.json")).read_text())
    assert cal["source"] == "pitch-model" and cal["keyframes"]


def test_pitch_check_frame(client, tmp_path, monkeypatch):
    import json

    from test_pitch_model import FakePitchModel

    from tactiq.api import app as app_mod

    sim = synthetic.simulate(seconds=2, seed=1)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    mid = client.post("/api/matches", files={"video": ("clip.mp4", video.read_bytes(), "video/mp4")}).json()["id"]
    monkeypatch.setattr(app_mod, "_pitch_model", lambda: None)
    assert client.get(f"/api/matches/{mid}/pitch.jpg").status_code == 404
    monkeypatch.setattr(app_mod, "_pitch_model", lambda: FakePitchModel(noise=0))
    r = client.get(f"/api/matches/{mid}/pitch.jpg?t=0.5")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    info = json.loads(r.headers["X-Pitch"])
    assert info["keypoints"] >= 10 and info["mean_error_m"] < 0.1
