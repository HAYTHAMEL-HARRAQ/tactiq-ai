"""Automatic pitch mapping, with a stand-in for the keypoint model: the synthetic camera is
known, so the stand-in returns exactly where each keypoint sits in the picture, plus noise."""

import json

import numpy as np
import pytest

from tactiq import synthetic
from tactiq.vision import pitch_model
from tactiq.vision.calibration import LANDMARKS, CameraTrack, project
from tactiq.vision.pitch_model import KEYPOINTS, PITCH_XY, auto_calibration, select
from tactiq.vision.teams import TeamClassifier


class FakePitchModel:
    """What a trained model would say on the synthetic camera: the keypoints in view, a little off."""

    def __init__(self, width=1280, height=720, noise=1.0, seed=0, blind_every=0):
        self.h = synthetic.camera(width, height)
        self.size = (width, height)
        self.rng = np.random.default_rng(seed)
        self.noise, self.blind_every, self.calls = noise, blind_every, 0

    def __call__(self, frame):
        self.calls += 1
        if self.blind_every and self.calls % self.blind_every == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        img = synthetic.to_image(self.h, PITCH_XY) + self.rng.normal(0, self.noise, (len(PITCH_XY), 2))
        conf = np.full(len(img), 0.9)
        out = (img[:, 0] < 0) | (img[:, 1] < 0) | (img[:, 0] > self.size[0]) | (img[:, 1] > self.size[1])
        conf[out] = 0.1
        return select(img, conf, 0.5)


def test_keypoints_match_the_named_landmarks():
    assert len(KEYPOINTS) == 32
    assert len({n for n, _, _ in KEYPOINTS}) == 32
    shared = [(n, x, y) for n, x, y in KEYPOINTS if n in LANDMARKS]
    assert len(shared) >= 24
    for n, x, y in shared:
        assert LANDMARKS[n] == pytest.approx((x, y)), n
    # every line drawn joins two existing keypoints
    assert all(0 <= a < 32 and 0 <= b < 32 for a, b in pitch_model.LINES)


def test_select_drops_unsure_and_missing_points():
    xy = np.array([[100, 200], [0, 0], [300, 400], [50, 60]], float)
    conf = np.array([0.9, 0.9, 0.2, 0.7])
    img, pitch, c = select(xy, conf, 0.5)
    assert img.tolist() == [[100, 200], [50, 60]]
    assert pitch.tolist() == [PITCH_XY[0].tolist(), PITCH_XY[3].tolist()]
    assert c.tolist() == [0.9, 0.7]


def test_auto_calibration_recovers_the_camera(tmp_path):
    sim = synthetic.simulate(seconds=4, seed=2)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    fake = FakePitchModel(blind_every=3)
    cal = auto_calibration(video, fake, every_s=0.5)
    assert cal["source"] == "pitch-model"
    assert cal["image_size"] == [1280, 720]
    assert 4 <= len(cal["keyframes"]) < cal["frames_checked"]  # blind frames are skipped
    assert cal["keyframes"][0]["frame"] <= 6  # a little after the start of the shot
    assert [s["kind"] for s in cal["shots"]] == ["wide"]
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(cal))
    cam = CameraTrack.from_json(path)
    # a few spots on the pitch, seen through the true camera, land where they should
    spots = np.array([[30, 20], [52.5, 34], [80, 50]])
    pixels = synthetic.to_image(synthetic.camera(), spots)
    assert np.abs(project(cam.homography_at(7), pixels) - spots).max() < 0.5


def test_auto_calibration_says_when_nothing_is_found(tmp_path):
    sim = synthetic.simulate(seconds=2, seed=2)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    with pytest.raises(ValueError, match="no wide view of the pitch"):
        auto_calibration(video, lambda f: (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)))


def test_draw_puts_the_pitch_back_on_the_frame():
    fake = FakePitchModel(noise=0)
    frame = np.zeros((720, 1280, 3), np.uint8)
    img, pitch, _ = fake(frame)
    out = pitch_model.draw(frame, img, pitch)
    assert out.shape == frame.shape and out.any() and not frame.any()


def test_default_weights_follow_the_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TACTIQ_PITCH_WEIGHTS", raising=False)
    assert pitch_model.default_pitch_weights() is None
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "pitch.pt").write_bytes(b"x")
    assert pitch_model.default_pitch_weights() == "models/pitch.pt"
    monkeypatch.setenv("TACTIQ_PITCH_WEIGHTS", str(tmp_path / "missing.pt"))
    assert pitch_model.default_pitch_weights() is None
    monkeypatch.delenv("TACTIQ_PITCH_WEIGHTS")
    # Haitam's YOLO model stays first; the SoccerNet pair is used alone only without it
    (tmp_path / "models" / "nbjw").mkdir()
    (tmp_path / "models" / "nbjw" / "SV_kp").write_bytes(b"x")
    (tmp_path / "models" / "nbjw" / "SV_lines").write_bytes(b"x")
    assert pitch_model.default_pitch_weights() == "models/pitch.pt"
    (tmp_path / "models" / "pitch.pt").unlink()
    assert pitch_model.default_pitch_weights() == "models/nbjw"
    assert pitch_model.every_s_for("models/nbjw") == 2.0 and pitch_model.every_s_for("models/pitch.pt") == 1.0


def test_soccernet_camera_gives_matching_points():
    """The SoccerNet model's camera turned into points: they project back exactly, and the
    ground under the picture is used when too few keypoints are in view."""
    from tactiq.vision.calibration import fit_homography, project

    m = pitch_model.SoccerNetPitch.__new__(pitch_model.SoccerNetPitch)
    h_img = synthetic.camera()  # pitch metres -> pixels, like the real camera method returns
    m.camera = lambda frame: h_img
    img, pitch, conf = m(np.zeros((720, 1280, 3), np.uint8))
    assert len(img) >= 10 and conf.min() == 1
    h, _ = fit_homography(img, pitch)
    assert np.abs(project(h, img) - pitch).max() < 1e-6
    zoom = np.diag([20.0, 20.0, 1.0]) @ h_img  # a close-up: no keypoint lands in the picture
    m.camera = lambda frame: zoom
    img, pitch, _ = m(np.zeros((720, 1280, 3), np.uint8))
    assert len(img) == 12 and np.isfinite(pitch).all()
    m.camera = lambda frame: None
    assert len(m(np.zeros((720, 1280, 3), np.uint8))[0]) == 0


def test_two_clusters_when_the_model_labels_referees():
    rng = np.random.default_rng(0)
    light = rng.normal([80, 0, 0], 2, (40, 3))
    dark = rng.normal([25, 0, 0], 2, (40, 3))
    # two shades of one dark kit would be split by a third cluster; with two they stay one team
    dark[:20, 0] += 8
    teams = TeamClassifier(clusters=2).fit(np.r_[light, dark])
    assert set(teams.predict(light)) == {0} and set(teams.predict(dark)) == {1}


def test_live_view_data_follows_the_camera(tmp_path):
    """The synced view keeps positions as the camera sees them and puts the log on its clock."""
    from tactiq.analysis import match

    sim = synthetic.simulate(seconds=60, seed=5)
    synthetic.as_tracking_folder(sim, tmp_path / "run")
    live = match.analyse(tmp_path / "run", writer="rules")["live"]
    assert live["frames"] and live["tracks"] and live["log"]
    assert live["fps"] == pytest.approx(live["video_fps"] / live["step"], rel=1e-3)
    assert len(live["frames"]) == pytest.approx(live["seconds"] * live["fps"], abs=2)
    # one moment, decoded: positions are on the pitch, and the indices name real tracks
    row = live["frames"][len(live["frames"]) // 2]
    players = [row[i : i + 3] for i in range(2, len(row), 3)]
    assert players and all(0 <= k < len(live["tracks"]) for k, _, _ in players)
    assert all(-5 <= x <= 110 and -5 <= y <= 73 for _, x, y in players)
    assert [e["frame"] for e in live["log"]] == sorted(e["frame"] for e in live["log"])
    assert {e["kind"] for e in live["log"]} & {"Pass", "Pass lost"}


def test_pitch_panel_is_as_wide_as_the_video():
    from tactiq.vision.overlay import pitch_panel

    panel = pitch_panel(1280, np.array([[10.0, 10.0], [52.5, 34.0]]), np.array([0, 1]), ids=[3, 7], ball=np.array([50.0, 30.0]))
    assert panel.shape[1] == 1280 and 300 < panel.shape[0] < 720
    empty = pitch_panel(1280, np.empty((0, 2)), np.empty(0, int))
    assert empty.shape == panel.shape


def test_live_log_carries_the_nine_measures(tmp_path):
    from tactiq.analysis import match

    sim = synthetic.simulate(seconds=120, seed=6)
    synthetic.as_tracking_folder(sim, tmp_path / "run")
    r = match.analyse(tmp_path / "run", writer="rules")
    live, acts = r["live"], r["match"]["actions"]
    kinds = {e["kind"] for e in live["log"]}
    assert {"Possession", "Recovery", "High-intensity run", "After the loss"} <= kinds
    # the log adds up to the match totals
    for tm in (0, 1):
        mine = [e for e in live["log"] if e["team"] == tm]
        team = acts["teams"][str(tm)]
        assert sum(e["kind"] == "Possession" for e in mine) == team["players_per_possession"]["possessions"]
        assert sum(e["kind"] == "High-intensity run" for e in mine) == team["high_intensity"]["count"]
        assert sum(e.get("overtaken", 0) for e in mine if e["kind"] == "Pass") == team["rivals_overtaken"]["total"]
        assert sum(e["kind"] == "Drive past the line" for e in mine) == team["drives_past_line"]["count"]
        assert sum(bool(e.get("dangerous")) for e in mine if e["kind"] == "Possession") == team["dangerous_possessions"]["count"]
    assert live["hull"] and all(len(h) == 3 for h in live["hull"])


def test_fallback_reads_bad_frames_with_the_second_model():
    """Points that fit one pitch are kept; scattered ones send the frame to the fallback."""
    good = FakePitchModel(noise=0)
    frame = np.zeros((720, 1280, 3), np.uint8)
    img, pitch, _ = good(frame)
    rng = np.random.default_rng(0)

    class Scattered:
        def __call__(self, f):
            return rng.uniform(0, 1280, (8, 2)) * [1, 720 / 1280], pitch[:8], np.ones(8)

    fb = pitch_model.FallbackPitch(lambda f: (img, pitch, np.ones(len(img))), lambda: Scattered())
    assert len(fb(frame)[0]) == len(img) and fb.used["yolo"] == 1
    bad = pitch_model.FallbackPitch(Scattered(), lambda: good)
    assert len(bad(frame)[0]) == len(img) and bad.used == {"yolo": 0, "nbjw": 1, "none": 0}
