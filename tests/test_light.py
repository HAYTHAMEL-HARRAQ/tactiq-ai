"""Light mode for small CPU hosts: a shorter, lower-frame-rate copy with the calibration moved."""

import cv2
import numpy as np

from tactiq.api import worker


def _clip(path, frames=75, fps=25.0, size=(160, 96)):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :, 1] = i * 3  # each frame differs, so the kept ones can be told apart
        out.write(img)
    out.release()


def _count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


def test_light_copy_cuts_frames_and_length(tmp_path):
    src = tmp_path / "in.mp4"
    _clip(src)  # 3 s at 25 fps
    path, stride, fps, scale = worker.light_copy(src, tmp_path / "out.mp4", target_fps=12.5, max_seconds=2)
    assert stride == 2 and abs(fps - 12.5) < 0.01
    n, out_fps = _count(path)
    assert n == 25  # 2 s at 25 fps is 50 frames, every second one kept
    assert abs(out_fps - 12.5) < 0.1
    # a 10 fps target on 25 fps footage keeps every third frame (8.3 fps): never above the target
    assert worker.light_copy(src, tmp_path / "o2.mp4", target_fps=10, max_seconds=None)[1] == 3


def test_light_copy_leaves_short_clips_alone(tmp_path):
    src = tmp_path / "in.mp4"
    _clip(src, frames=20)
    path, stride, _, scale = worker.light_copy(src, tmp_path / "out.mp4", target_fps=None, max_seconds=60)
    assert path == src and stride == 1


def test_calibration_frames_follow_the_stride():
    cal = {"image_size": [1280, 720], "keyframes": [{"frame": 1, "points": {}}, {"frame": 51, "points": {}}]}
    moved = worker.light_calibration(cal, 2)
    assert [k["frame"] for k in moved["keyframes"]] == [1, 26]
    assert cal["keyframes"][1]["frame"] == 51  # the stored calibration is not changed
    assert worker.light_calibration(cal, 1) is cal


def test_clear_error_when_nobody_is_tracked(tmp_path, monkeypatch):
    import pytest
    from tactiq import pipeline

    monkeypatch.setattr(pipeline, "track", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no players were tracked"):
        pipeline.run("clip.mp4", tmp_path, calibration="cal.json", pdf=False)


def test_light_copy_narrows_and_moves_the_clicks(tmp_path):
    src = tmp_path / "in.mp4"
    _clip(src, 10, size=(320, 240))
    path, stride, _, scale = worker.light_copy(src, tmp_path / "out.mp4", None, None, max_width=160)
    cap = cv2.VideoCapture(str(path))
    assert stride == 1 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 160
    cal = {"image_size": [320, 240], "keyframes": [{"frame": 1, "points": {"centre_spot": [100.0, 50.0]}}]}
    moved = worker.light_calibration(cal, 1, scale)
    assert moved["image_size"] == [160, 120]
    assert moved["keyframes"][0]["points"]["centre_spot"] == [50.0, 25.0]
