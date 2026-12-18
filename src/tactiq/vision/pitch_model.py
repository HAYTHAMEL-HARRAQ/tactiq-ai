"""Automatic pitch mapping: a keypoint model finds the pitch markings, so nobody has to click.

The model is a YOLO pose model with one class ("pitch") and 32 keypoints, trained on the
Roboflow Universe dataset `roboflow-jvuqo/football-field-detection-f07vi` (CC BY 4.0) with
`notebooks/train_pitch_keypoints.ipynb`. Its keypoints follow the order of Roboflow's
`sports` package (MIT): `KEYPOINTS` below lists them, with their position on our 105 x 68 m
pitch. The notebook checks that order on the dataset's own labels before training, by fitting
a homography from each labelled image to these positions.

For a run, the model reads one frame a second (by default). Each frame where it finds at least
four keypoints that fit a homography within `max_error` metres becomes a keyframe of a
`calibration.CameraTrack`, the same object a clicked calibration makes. Frames in between are
interpolated, so a panning broadcast camera is followed. A clicked calibration, when there is
one, is used instead.

Two models can do it:

* `SoccerNetPitch`: the ready-made keypoint and line models from "No Bells, Just Whistles",
  trained on SoccerNet-Calibration (code in `tactiq.vision.nbjw`, GPL-2.0). It needs no training:
  the Docker build downloads its two weight files into `models/nbjw/`. It returns a full camera
  (lens, position, angles); the pitch plane gives the homography. About 6 s a frame on 4 CPU
  cores, so it reads one frame every 2 s by default.
* `YoloPitch`: a YOLO pose model with our 32 keypoints, trained with the notebook. Kept for
  when you train your own.

The weights come from $TACTIQ_PITCH_WEIGHTS (a .pt/.onnx file, or a folder holding SV_kp and
SV_lines), else `models/nbjw/`, else `models/pitch.pt` or `models/pitch.onnx`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .calibration import LENGTH, WIDTH, CameraTrack

PITCH_WEIGHTS_ENV = "TACTIQ_PITCH_WEIGHTS"
OWN_PITCH_WEIGHTS = ("models/nbjw", "models/pitch.pt", "models/pitch.onnx")
NBJW_FILES = ("SV_kp", "SV_lines")

_CY = WIDTH / 2
_BOX_D, _BOX_W, _SIX_D, _SIX_W, _SPOT, _R = 16.5, 40.32, 5.5, 18.32, 11.0, 9.15
_BT, _BB = _CY - _BOX_W / 2, _CY + _BOX_W / 2  # penalty box top and bottom (y)
_ST, _SB = _CY - _SIX_W / 2, _CY + _SIX_W / 2  # six-yard box top and bottom (y)

# The model's 32 keypoints, in its own order: (name, x, y) on the pitch in metres. Points 11,
# 12, 19 and 20 are where the six-yard box lines, carried on, cross the penalty box front.
KEYPOINTS: list[tuple[str, float, float]] = [
    ("corner_top_left", 0, 0),
    ("left_box_top_back", 0, _BT),
    ("left_six_top_back", 0, _ST),
    ("left_six_bottom_back", 0, _SB),
    ("left_box_bottom_back", 0, _BB),
    ("corner_bottom_left", 0, WIDTH),
    ("left_six_top_front", _SIX_D, _ST),
    ("left_six_bottom_front", _SIX_D, _SB),
    ("left_penalty_spot", _SPOT, _CY),
    ("left_box_top_front", _BOX_D, _BT),
    ("left_box_front_six_top", _BOX_D, _ST),
    ("left_box_front_six_bottom", _BOX_D, _SB),
    ("left_box_bottom_front", _BOX_D, _BB),
    ("halfway_top", LENGTH / 2, 0),
    ("circle_top", LENGTH / 2, _CY - _R),
    ("circle_bottom", LENGTH / 2, _CY + _R),
    ("halfway_bottom", LENGTH / 2, WIDTH),
    ("right_box_top_front", LENGTH - _BOX_D, _BT),
    ("right_box_front_six_top", LENGTH - _BOX_D, _ST),
    ("right_box_front_six_bottom", LENGTH - _BOX_D, _SB),
    ("right_box_bottom_front", LENGTH - _BOX_D, _BB),
    ("right_penalty_spot", LENGTH - _SPOT, _CY),
    ("right_six_top_front", LENGTH - _SIX_D, _ST),
    ("right_six_bottom_front", LENGTH - _SIX_D, _SB),
    ("corner_top_right", LENGTH, 0),
    ("right_box_top_back", LENGTH, _BT),
    ("right_six_top_back", LENGTH, _ST),
    ("right_six_bottom_back", LENGTH, _SB),
    ("right_box_bottom_back", LENGTH, _BB),
    ("corner_bottom_right", LENGTH, WIDTH),
    ("circle_left", LENGTH / 2 - _R, _CY),
    ("circle_right", LENGTH / 2 + _R, _CY),
]
PITCH_XY = np.array([(x, y) for _, x, y in KEYPOINTS], float)

# the markings, as pairs of keypoint indices, for drawing the fitted pitch on a frame
LINES = [
    (0, 5), (24, 29), (0, 24), (5, 29), (13, 16),
    (1, 9), (9, 12), (12, 4), (6, 2), (6, 7), (7, 3),
    (25, 17), (17, 20), (20, 28), (22, 26), (22, 23), (23, 27),
]  # fmt: skip


def _usable(w: str) -> bool:
    p = Path(w)
    return all((p / f).is_file() for f in NBJW_FILES) if p.is_dir() else p.is_file()


def default_pitch_weights() -> str | None:
    """$TACTIQ_PITCH_WEIGHTS, else models/nbjw (SoccerNet-trained), models/pitch.pt or
    models/pitch.onnx, whichever is there first; None when there is none."""
    env = os.environ.get(PITCH_WEIGHTS_ENV, "").strip()
    if env:
        return env if _usable(env) else None
    return next((w for w in OWN_PITCH_WEIGHTS if _usable(w)), None)


def every_s_for(weights: str) -> float:
    """How often to read a frame: the SoccerNet models are slow on a CPU, so every 2 s."""
    return 2.0 if Path(weights).is_dir() else 1.0


def PitchModel(weights: str, **kw):  # noqa: N802 - kept as the name callers and tests use
    """The pitch model for these weights: a folder is the SoccerNet pair, a file a YOLO pose model."""
    return SoccerNetPitch(weights, **kw) if Path(weights).is_dir() else YoloPitch(weights, **kw)


class SoccerNetPitch:
    """The "No Bells, Just Whistles" keypoint and line models (HRNet, trained on SoccerNet).

    Each frame gives a camera; our 32 pitch keypoints are projected through it, and those that
    land inside the picture are returned as matched image and pitch points, so the rest of the
    pipeline (keyframes, interpolation) is the same as for any other source of points. A frame
    whose camera fits the detected markings worse than `max_rep_px` pixels gives no points."""

    def __init__(self, folder: str, device: str = "cpu", max_rep_px: float = 20.0, kp_threshold: float = 0.1486,
                 line_threshold: float = 0.3880):
        import torch
        import yaml

        from .nbjw.cls_hrnet import get_cls_net
        from .nbjw.cls_hrnet_l import get_cls_net as get_cls_net_l

        here = Path(__file__).parent / "nbjw"
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.torch, self.device = torch, device
        self.kp_threshold, self.line_threshold, self.max_rep_px = kp_threshold, line_threshold, max_rep_px
        self.kp = get_cls_net(yaml.safe_load((here / "hrnetv2_w48.yaml").read_text()))
        self.kp.load_state_dict(torch.load(Path(folder) / "SV_kp", map_location=device))
        self.lines = get_cls_net_l(yaml.safe_load((here / "hrnetv2_w48_l.yaml").read_text()))
        self.lines.load_state_dict(torch.load(Path(folder) / "SV_lines", map_location=device))
        self.kp.to(device).eval()
        self.lines.to(device).eval()
        self._cam = None
        self._size: tuple[int, int] | None = None

    def camera(self, frame: np.ndarray) -> np.ndarray | None:
        """The 3 x 3 homography from pitch metres (our frame: x 0-105, y 0-68 from the far
        touchline) to image pixels, or None when this frame gives no reliable camera."""
        import cv2

        from .nbjw.utils_calib import FramebyFrameCalib
        from .nbjw.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        torch = self.torch
        h0, w0 = frame.shape[:2]
        if self._size != (w0, h0):
            self._cam = FramebyFrameCalib(iwidth=w0, iheight=h0, denormalize=True)
            self._size = (w0, h0)
        rgb = cv2.cvtColor(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            hk = self.kp(x)
            hl = self.lines(x)
        kp = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool(hk[:, :-1, :, :]), threshold=self.kp_threshold)
        ln = coords_to_dict(get_keypoints_from_heatmap_batch_maxpool_l(hl[:, :-1, :, :]), threshold=self.line_threshold)
        found = complete_keypoints(kp, ln, w=960, h=540, normalize=True)
        self._cam.update(found[0])
        res = self._cam.heuristic_voting()
        if not res or res.get("rep_err", np.inf) > self.max_rep_px:
            return None
        c = res["cam_params"]
        q = np.array([[c["x_focal_length"], 0, c["principal_point"][0]], [0, c["y_focal_length"], c["principal_point"][1]], [0, 0, 1]])
        it = np.eye(4)[:-1]
        it[:, -1] = -np.asarray(c["position_meters"], float)
        p = q @ (np.asarray(c["rotation_matrix"], float) @ it)
        # their pitch is centred on the centre spot; z = 0 is the ground
        return p[:, [0, 1, 3]] @ np.array([[1, 0, -LENGTH / 2], [0, 1, -WIDTH / 2], [0, 0, 1]])

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.camera(frame)
        if h is None:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        q = np.c_[PITCH_XY, np.ones(len(PITCH_XY))] @ h.T
        with np.errstate(divide="ignore", invalid="ignore"):
            img = q[:, :2] / q[:, 2:3]
        hgt, wid = frame.shape[:2]
        inside = (q[:, 2] > 0) & np.isfinite(img).all(axis=1)
        inside &= (img[:, 0] >= -0.1 * wid) & (img[:, 0] <= 1.1 * wid) & (img[:, 1] >= -0.1 * hgt) & (img[:, 1] <= 1.1 * hgt)
        idx = np.flatnonzero(inside)
        if len(idx) < 4:  # the view shows too little of the pitch for our keypoints: use a grid on the ground
            u, v = np.meshgrid(np.linspace(0.1, 0.9, 4) * wid, np.linspace(0.45, 0.95, 3) * hgt)
            pix = np.c_[u.ravel(), v.ravel()]
            back = np.c_[pix, np.ones(len(pix))] @ np.linalg.inv(h).T
            pitch = back[:, :2] / back[:, 2:3]
            return pix, pitch, np.ones(len(pix))
        return img[idx], PITCH_XY[idx], np.ones(len(idx))


class YoloPitch:
    """A YOLO pose model with 32 pitch keypoints (Ultralytics, .pt or .onnx)."""

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.5, device: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="pose")
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Image points (n, 2), their pitch positions in metres (n, 2) and confidences (n,), for
        the keypoints found with at least `conf` on the best pitch detection."""
        res = self.model.predict(frame, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        kp = getattr(res, "keypoints", None)
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        best = int(np.argmax(res.boxes.conf.cpu().numpy())) if res.boxes is not None and len(res.boxes) else 0
        xy = kp.xy[best].cpu().numpy()
        c = kp.conf[best].cpu().numpy() if kp.conf is not None else np.ones(len(xy))
        return select(xy, c, self.conf)


def select(xy: np.ndarray, conf: np.ndarray, min_conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep keypoints with enough confidence that sit inside the image (Ultralytics puts missing
    keypoints at 0, 0)."""
    xy = np.asarray(xy, float).reshape(-1, 2)[: len(KEYPOINTS)]
    conf = np.asarray(conf, float).reshape(-1)[: len(xy)]
    keep = (conf >= min_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1)
    idx = np.flatnonzero(keep)
    return xy[idx], PITCH_XY[idx], conf[idx]


def auto_calibration(
    source: str | Path,
    model: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    every_s: float = 1.0,
    max_frames: int | None = None,
    max_error: float = 1.5,
    min_points: int = 4,
    progress: Callable[[float], None] | None = None,
) -> dict:
    """A calibration (the JSON a clicked one makes, with `image`/`pitch` keyframes) from the
    pitch model run on one frame every `every_s` seconds. Frame numbers start at 1, as in
    `tracking.track`. Raises ValueError when no frame gives a usable camera."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    step = max(1, round(fps * every_s))
    size: tuple[int, int] | None = None
    cam = CameraTrack()
    keyframes, tried, n = [], 0, 0
    try:
        while True:
            n += 1
            if total and n > total:
                break
            if (n - 1) % step:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            size = size or (frame.shape[1], frame.shape[0])
            tried += 1
            img, pitch, _ = model(frame)
            if len(img) >= min_points:
                try:
                    kf = cam.add(n, img, pitch, min_inliers=min_points, max_error=max_error)
                except (ValueError, np.linalg.LinAlgError):
                    kf = None
                if kf is not None:
                    keyframes.append({"frame": n, "image": img.round(1).tolist(), "pitch": pitch.tolist()})
            if progress and total:
                progress(min(0.99, n / total))
    finally:
        cap.release()
    if not keyframes:
        raise ValueError(
            f"the pitch model found no usable pitch markings in {tried} frames: try a wide broadcast "
            "view, or click the landmarks yourself on the calibration page"
        )
    return {
        "image_size": list(size or (1920, 1080)),
        "source": "pitch-model",
        "frames_checked": tried,
        "keyframes": keyframes,
        "fit": cam.summary(),
    }


def draw(frame: np.ndarray, img: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """The found keypoints and, when four or more fit, the whole pitch drawn back onto the frame
    through the fitted camera: a quick way to see whether the mapping is right."""
    import cv2

    from .calibration import fit_homography, project

    out = frame.copy()
    thick = max(2, out.shape[1] // 640)
    if len(img) >= 4:
        h, _ = fit_homography(img, pitch)
        back = project(np.linalg.inv(h), PITCH_XY)
        for a, b in LINES:
            pa, pb = back[a], back[b]
            if np.all(np.isfinite([*pa, *pb])):
                cv2.line(out, tuple(int(v) for v in pa), tuple(int(v) for v in pb), (74, 207, 244), thick, cv2.LINE_AA)
    names = {(x, y): name for name, x, y in KEYPOINTS}
    for (u, v), (x, y) in zip(img, pitch, strict=True):
        cv2.circle(out, (int(u), int(v)), 3 * thick, (255, 180, 95), -1, cv2.LINE_AA)
        label = names.get((x, y), "").replace("_", " ")
        cv2.putText(out, label, (int(u) + 4 * thick, int(v) - 2 * thick), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 * thick, (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    return out

