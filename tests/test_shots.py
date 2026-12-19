"""Camera shots in broadcast footage: cuts, shot kinds, replays, and no camera outside wide shots."""

import numpy as np

from tactiq.vision import shots
from tactiq.vision.calibration import CameraTrack


def _frame(colour, pan=0, camera=0):
    """A textured picture in one colour; `pan` slides it sideways, `camera` is another viewpoint."""
    rng = np.random.default_rng(camera)
    tex = rng.integers(-40, 40, (90, 400, 1))
    tex = np.repeat(np.repeat(tex[:, ::8], 8, axis=1), 1, axis=0)[:, :400]
    f = np.clip(np.array(colour)[None, None, :] + tex[:, pan : pan + 160], 0, 255).astype(np.uint8)
    return f


GRASS, CROWD = (40, 140, 40), (60, 60, 160)


def test_cuts_kinds_and_replays():
    fps = 25.0
    frames = [_frame(GRASS, i) for i in range(50)]  # wide, a slow pan
    frames += [_frame(CROWD, 0, camera=1) for _ in range(25)]  # crowd
    frames += [_frame(GRASS, i, camera=2) for i in range(50)]  # same colours, another camera
    frames += [frames[i] for i in range(0, 40) for _ in (0, 1)]  # slow-motion replay of the start
    s = shots.scan(iter(frames), fps)
    found = shots.split(s)
    assert [(x.start, x.kind) for x in found] == [(1, "close"), (51, "other"), (76, "close"), (126, "close")]
    for x in found:
        if x.kind == "close":
            x.kind = "wide"  # what the pitch model would say
    shots.mark_replays(found, s)
    assert [x.kind for x in found] == ["wide", "other", "wide", "replay"]
    summ = shots.summary(found, fps)
    assert summ["cuts"] == 3 and summ["replays"] == 1


def test_no_camera_outside_wide_shots():
    cam = CameraTrack(image_size=(1280, 720))
    cam.shots = [shots.Shot(1, 50, "wide"), shots.Shot(51, 80, "close"), shots.Shot(81, 120, "wide"), shots.Shot(121, 200, "replay")]
    img = [[100, 100], [1100, 120], [1200, 650], [80, 640]]
    pitch = [[0, 0], [105, 0], [105, 68], [0, 68]]
    cam.add(10, img, pitch, shot=0)
    cam.add(90, img, pitch, shot=2)
    assert cam.homography_at(30) is not None and cam.tactical(30)
    assert cam.homography_at(60) is None and not cam.tactical(60)
    assert cam.to_pitch(150, [[600, 400]]) is None
    assert cam.homography_at(100) is not None
