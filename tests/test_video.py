"""The whole video path on a rendered synthetic match, against its ground truth.

The blob detector only works on these drawings; with a real video the same pipeline runs with
YOLO (`--detector yolo --weights models/best.pt`). What this checks is everything after
detection: tracking, the team split, the camera calibration and the analysis.
"""

import numpy as np
import pandas as pd
import pytest

from tactiq import pipeline, synthetic
from tactiq.vision.tracking import VisionConfig


@pytest.mark.slow
def test_synthetic_video_end_to_end(tmp_path):
    sim = synthetic.simulate(seconds=70, seed=3)
    video = synthetic.render(sim, tmp_path / "clip.mp4")
    cal = tmp_path / "cal.json"
    synthetic.calibration_json(cal)
    out = tmp_path / "run"
    r = pipeline.run(video, out, cal, VisionConfig(detector="blobs"), writer="rules")

    pos = pd.read_csv(out / "pitch.csv").merge(pd.read_csv(out / "teams.csv")[["track_id", "team"]], on="track_id")
    truth = sim.positions
    errs, same = [], []
    for f, g in pos.groupby("frame"):
        t = truth[truth["frame"] == f]
        if t.empty:
            continue
        d = np.linalg.norm(g[["x_m", "y_m"]].to_numpy()[:, None] - t[["x", "y"]].to_numpy()[None], axis=2)
        near = d.argmin(1)
        errs += list(d.min(1))
        tt = t["team"].to_numpy()[near]
        keep = (tt >= 0) & (d.min(1) < 3)
        same += list(g["team"].to_numpy()[keep] == tt[keep])
    assert np.median(errs) < 1.0  # metres
    assert np.mean(same) > 0.9  # team split
    truth_poss = sim.possession_pct()
    # goalkeepers now count for their team; the estimate (nearest player within 2 m) credits a keeper
    # with balls that roll past him, so it reads a few points high next to the simulated owner
    assert abs(r["match"]["teams"]["0"]["possession_pct"] - truth_poss[0]) < 12
    assert (out / "report.pdf").exists() and (out / "annotated.mp4").exists()
