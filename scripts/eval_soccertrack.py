"""Score TACTIQ AI's tracking and pitch mapping against ground truth (made for SoccerTrack v2).

    python scripts/eval_soccertrack.py --video clip.mp4 --gt clip_gt.csv --out runs/eval [--max-frames 1500]

`--gt` is a CSV with one row per person per frame (frames counted from 0 at the clip's first frame):
`frame,track_id,left,top,width,height,x_m,y_m,team,role`, boxes in pixels of the clip, positions on
our pitch (x 0-105 m, y 0-68 m from the far touchline; empty when unknown), team 0 or 1 (-1 for
referees). notebooks/soccertrack_eval.ipynb makes it from SoccerTrack v2's game state files.

It runs the same steps as the server (pitch model, then detection, tracking and teams), then
matches our boxes to the true ones frame by frame (IoU >= 0.5) and reports:
  * detection: recall and precision of people on the pitch;
  * identity: ID switches and IDF1 (one true person -> one of our tracks over the clip);
  * pitch mapping: how far our position is from the true one, in metres (median, 90th percentile);
  * teams: share of matched players put in the right team (after naming our teams to fit best).
Pass --run to score a folder already made (tracks.txt, pitch.csv, teams.csv) without running again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def run_tactiq(video: Path, out: Path, max_frames: int | None) -> None:
    from tactiq.api.worker import auto_pitch, vision_config
    from tactiq.vision.pitch_model import default_pitch_weights
    from tactiq.vision.tracking import track

    out.mkdir(parents=True, exist_ok=True)
    weights = default_pitch_weights()
    if not weights:
        raise SystemExit("no pitch model: run scripts/fetch_nbjw.py models/nbjw first")
    cal = auto_pitch(video, weights, max_frames, lambda stage, f: None)
    (out / "calibration.json").write_text(json.dumps(cal))
    track(video, out, vision_config(), max_frames=max_frames, video=False, homography=out / "calibration.json")


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of boxes (n, 4) and (m, 4) as left, top, width, height."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:4].prod(1)[:, None] + b[:, 2:4].prod(1)[None] - inter + 1e-9)


def score(run: Path, gt_csv: Path, min_iou: float = 0.5) -> dict:
    from scipy.optimize import linear_sum_assignment

    gt = pd.read_csv(gt_csv)
    pred = pd.read_csv(run / "tracks.txt", header=None, names=["frame", "track_id", "left", "top", "width", "height", "conf", "a", "b", "c"])
    pred["frame"] -= 1  # ours count from 1
    pos = pd.read_csv(run / "pitch.csv").rename(columns={"x_m": "x", "y_m": "y"}) if (run / "pitch.csv").exists() else pd.DataFrame(columns=["frame", "track_id", "x", "y"])
    pos["frame"] -= 1
    teams = pd.read_csv(run / "teams.csv").set_index("track_id")["team"].to_dict() if (run / "teams.csv").exists() else {}
    where = {(int(f), int(t)): (x, y) for f, t, x, y in pos[["frame", "track_id", "x", "y"]].itertuples(index=False)}
    frames = sorted(set(pred["frame"]) & set(gt["frame"]))
    if not frames:
        raise SystemExit("no frame in common: check that --gt counts frames from 0 at the clip's first frame")
    gt = gt[gt["frame"].isin(frames)]
    pred = pred[pred["frame"].isin(frames)]
    pg, pp = gt.groupby("frame"), pred.groupby("frame")
    matches, errs, last = [], [], {}
    idsw = 0
    for f in frames:
        g, p = pg.get_group(f), pp.get_group(f)
        m = iou(g[["left", "top", "width", "height"]].to_numpy(float), p[["left", "top", "width", "height"]].to_numpy(float))
        r, c = linear_sum_assignment(-m)
        for i, j in zip(r, c):
            if m[i, j] < min_iou:
                continue
            gid, pid = int(g["track_id"].iloc[i]), int(p["track_id"].iloc[j])
            matches.append((f, gid, pid, int(g["team"].iloc[i])))
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = pid
            xm, ym = g["x_m"].iloc[i], g["y_m"].iloc[i]
            if (f, pid) in where and np.isfinite(xm) and np.isfinite(ym):
                x, y = where[(f, pid)]
                errs.append(float(np.hypot(x - xm, y - ym)))
    mt = pd.DataFrame(matches, columns=["frame", "gt", "pred", "team"])
    # IDF1: the best one-to-one pairing of true people and our tracks over the whole clip
    pairs = mt.groupby(["gt", "pred"]).size().unstack(fill_value=0)
    r, c = linear_sum_assignment(-pairs.to_numpy()) if len(pairs) else ([], [])
    idtp = int(pairs.to_numpy()[r, c].sum()) if len(pairs) else 0
    idf1 = 2 * idtp / max(len(gt) + len(pred), 1)
    # teams: name our teams 0/1 the way that fits the truth best
    tm = mt[mt["team"].isin([0, 1])].copy()
    tm["ours"] = tm["pred"].map(lambda t: teams.get(t, -1))
    tm = tm[tm["ours"].isin([0, 1])]
    same = float((tm["ours"] == tm["team"]).mean()) if len(tm) else float("nan")
    team_acc = max(same, 1 - same) if len(tm) else None
    e = np.array(errs)
    return {
        "frames_scored": len(frames),
        "true_boxes": int(len(gt)),
        "our_boxes": int(len(pred)),
        "recall_pct": round(100 * len(mt) / max(len(gt), 1), 1),
        "precision_pct": round(100 * len(mt) / max(len(pred), 1), 1),
        "id_switches": idsw,
        "idf1_pct": round(100 * idf1, 1),
        "true_people": int(gt["track_id"].nunique()),
        "our_tracks": int(pred["track_id"].nunique()),
        "position_error_m": {
            "positions_compared": int(len(e)),
            "median": round(float(np.median(e)), 2) if len(e) else None,
            "p90": round(float(np.percentile(e, 90)), 2) if len(e) else None,
            "within_1m_pct": round(100 * float((e <= 1).mean()), 1) if len(e) else None,
            "within_3m_pct": round(100 * float((e <= 3).mean()), 1) if len(e) else None,
        },
        "team_accuracy_pct": round(100 * team_acc, 1) if team_acc is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    ap.add_argument("--run", type=Path, help="score this finished run folder instead of running")
    ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    run = a.run or a.out
    if a.run is None:
        if a.video is None:
            ap.error("--video is needed unless --run is given")
        run_tactiq(a.video, a.out, a.max_frames)
    res = score(run, a.gt)
    (run / "eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
