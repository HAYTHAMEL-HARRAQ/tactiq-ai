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
* `YoloPitch`: a YOLO pose model with our 32 keypoints. `models/pitch.pt` is Haitam's own
  YOLO11n-pose, trained on Kaggle on 640 x 640 images stretched from 16:9, so frames are
  stretched the same way before it reads them. Fast (about 0.06 s a frame on a CPU).

The weights come from $TACTIQ_PITCH_WEIGHTS (a .pt/.onnx file, or a folder holding SV_kp and
SV_lines), else `models/pitch.pt`, `models/pitch.onnx`, else `models/nbjw/`. When the weights are
a YOLO file and `models/nbjw/` is there too, `PitchModel` gives a `FallbackPitch`: the YOLO model
reads every frame first, and a frame whose keypoints don't fit one pitch (too few RANSAC inliers,
a large reprojection error, or a homography that puts the bottom of the picture off the pitch)
is read again by the SoccerNet model.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .calibration import LENGTH, WIDTH, CameraTrack

PITCH_WEIGHTS_ENV = "TACTIQ_PITCH_WEIGHTS"
OWN_PITCH_WEIGHTS = ("models/pitch.pt", "models/pitch.onnx", "models/nbjw")
NBJW_DIR = "models/nbjw"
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
    """$TACTIQ_PITCH_WEIGHTS, else models/pitch.pt (Haitam's YOLO), models/pitch.onnx or
    models/nbjw (SoccerNet), whichever is there first; None when there is none."""
    env = os.environ.get(PITCH_WEIGHTS_ENV, "").strip()
    if env:
        return env if _usable(env) else None
    return next((w for w in OWN_PITCH_WEIGHTS if _usable(w)), None)


def every_s_for(weights: str) -> float:
    """How often to read a frame: the SoccerNet models are slow on a CPU (about 4 s a frame), so
    every 2 s whenever they may run, alone or as the YOLO model's fallback; optical flow follows
    the camera in between. A YOLO model alone is fast: every second."""
    if Path(weights).is_dir() or _usable(NBJW_DIR):
        return 2.0
    return 1.0


def PitchModel(weights: str, fallback: str | None = NBJW_DIR, **kw):  # noqa: N802 - kept as the name callers and tests use
    """The pitch model for these weights: a folder is the SoccerNet pair, a file a YOLO pose model.
    A YOLO model gets the SoccerNet pair as its per-frame fallback when that folder is there."""
    if Path(weights).is_dir():
        return SoccerNetPitch(weights, **kw)
    yolo = YoloPitch(weights, **kw)
    if fallback and Path(fallback).resolve() != Path(weights).resolve() and _usable(fallback) and Path(fallback).is_dir():
        return FallbackPitch(yolo, lambda: SoccerNetPitch(fallback))
    return yolo


def fit_quality(img: np.ndarray, pitch: np.ndarray, size: tuple[int, int]) -> tuple[int, float, bool]:
    """RANSAC inliers, their median reprojection error in pixels, and whether the homography could
    come from a real camera: most points agree with it, it does not mirror the pitch (a camera
    above a plane never does), and the bottom middle of the picture lands on or near the pitch."""
    import cv2

    img, pitch = np.asarray(img, float), np.asarray(pitch, float)
    if len(img) < 4:
        return 0, np.inf, False
    h, mask = cv2.findHomography(pitch.astype(np.float32), img.astype(np.float32), cv2.RANSAC, 0.008 * size[0])
    if h is None or mask is None:
        return 0, np.inf, False
    keep = mask.ravel().astype(bool)
    n = int(keep.sum())

    def to_img(p):
        q = np.c_[p, np.ones(len(p))] @ h.T
        return q[:, :2] / q[:, 2:3]

    err = float(np.median(np.linalg.norm(to_img(pitch[keep]) - img[keep], axis=1)))
    c = pitch[keep].mean(axis=0)
    a, b, o = to_img(np.array([c + [5, 0], c + [0, 5], c]))
    (ux, uy), (vx, vy) = a - o, b - o
    upright = ux * vy - uy * vx > 0  # pitch x right, y down -> picture x right, y down
    try:
        bm = np.linalg.inv(h) @ np.array([size[0] / 2, size[1] * 0.95, 1.0])
        bx, by = bm[:2] / bm[2]
        on_pitch = bool(-10 <= bx <= LENGTH + 10 and -10 <= by <= WIDTH + 10)
    except np.linalg.LinAlgError:
        on_pitch = False
    return n, err, bool(upright and on_pitch and n >= 0.6 * len(img))


class FallbackPitch:
    """The YOLO model first; the SoccerNet model (loaded on first need) for a frame whose YOLO
    keypoints don't fit one pitch. `used` counts which model gave each frame's points."""

    def __init__(self, primary, make_fallback: Callable[[], Callable], min_inliers: int = 6, max_err_frac: float = 0.006):
        self.primary, self._make, self._fallback = primary, make_fallback, None
        self.min_inliers, self.max_err_frac = min_inliers, max_err_frac
        self.used = {"yolo": 0, "nbjw": 0, "none": 0}

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hgt, wid = frame.shape[:2]
        img, pitch, conf = self.primary(frame)
        n, err, ok = fit_quality(img, pitch, (wid, hgt))
        if n >= self.min_inliers and err <= self.max_err_frac * wid and ok:
            self.used["yolo"] += 1
            return img, pitch, conf
        if self._fallback is None:
            self._fallback = self._make()
        out = self._fallback(frame)
        self.used["nbjw" if len(out[0]) else "none"] += 1
        return out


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
        # channels-last memory layout: the same networks, about a third faster on a CPU
        self.kp.to(device).eval().to(memory_format=torch.channels_last)
        self.lines.to(device).eval().to(memory_format=torch.channels_last)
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
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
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

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.5, device: str | None = None,
                 stretch: bool = True, box_conf: float = 0.05):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="pose")
        self.imgsz, self.conf, self.device, self.stretch, self.box_conf = imgsz, conf, device, stretch, box_conf

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Image points (n, 2), their pitch positions in metres (n, 2) and confidences (n,), for
        the keypoints found with at least `conf` on the best pitch detection."""
        import cv2

        hgt, wid = frame.shape[:2]
        img = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA) if self.stretch else frame
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.box_conf, device=self.device, verbose=False)[0]
        kp = getattr(res, "keypoints", None)
        if kp is None or kp.xy is None or len(kp.xy) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        best = int(np.argmax(res.boxes.conf.cpu().numpy())) if res.boxes is not None and len(res.boxes) else 0
        xy = kp.xy[best].cpu().numpy()
        if self.stretch:
            xy = xy * [wid / self.imgsz, hgt / self.imgsz]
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


def _remember(shot, scan, seen: list, hstep: int, min_found: float) -> None:
    if getattr(shot, "_remembered", False) or shot.kind != "close" or not shot.checked or shot.found / shot.checked < min_found:
        return
    shot._remembered = True
    seen.extend((shot.start + k * hstep, h) for k, h in enumerate(scan.dhash[shot.start - 1 : shot.end : hstep]))


def _repeats(shot, scan, seen: list, fps: float) -> bool:
    """Whether a shot shows pictures already seen in an earlier wide shot (see `shots.mark_replays`)."""
    from . import shots as shots_mod

    if not seen:
        return False
    hstep = max(1, int(fps // 5))
    hashes = scan.dhash[shot.start - 1 : shot.end : hstep]
    look = int(shots_mod.REPLAY_LOOKBACK_S * fps)
    recent = np.array([h for f, h in seen if shot.start - f <= look], dtype=np.uint64)
    if not len(recent) or not len(hashes):
        return False
    hits = sum(int(min(bin(int(v)).count("1") for v in np.bitwise_xor(recent, np.uint64(h))) <= shots_mod.REPLAY_MATCH_BITS)
               for h in hashes)
    return hits / len(hashes) >= shots_mod.REPLAY_SHARE


def auto_calibration(
    source: str | Path,
    model: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    every_s: float = 1.0,
    max_frames: int | None = None,
    max_error: float = 1.5,
    min_points: int = 4,
    progress: Callable[[float], None] | None = None,
    min_found: float = 0.4,
) -> dict:
    """The camera of a broadcast, shot by shot.

    First the video is split at its camera cuts (`shots.py`). Then the pitch model runs on the
    first moments of every shot with grass in view and on one frame every `every_s` seconds
    after that, so the camera is found again at each cut and followed through pans and zooms.
    A shot is ``wide`` when the model places the camera on at least `min_found` of its frames;
    only wide shots keep keyframes, and wide shots that repeat earlier pictures become replays.
    Frame numbers start at 1, as in `tracking.track`. Raises ValueError when no shot is wide."""
    import cv2

    from . import shots as shots_mod

    scan = shots_mod.scan_file(source, max_frames, progress=(lambda f: progress(0.3 * f)) if progress else None)
    shots = shots_mod.split(scan)
    fps = scan.fps
    step = max(1, round(fps * every_s))
    want: dict[int, int] = {}  # frame -> shot index
    for i, sh in enumerate(shots):
        if sh.kind != "close":
            continue
        first = min(sh.end, sh.start + max(1, int(0.2 * fps)))
        frames = list(range(first, sh.end + 1, step))
        end = max(first, sh.end - int(0.2 * fps))
        if end - frames[-1] > step // 2:  # the shot's last moments, unless a read is already close to them
            frames.append(end)
        for f in frames:
            want[f] = i
    # a shot that repeats the pictures of an earlier wide shot is a replay: known before the model
    # runs on it, so its frames are not read at all
    seen_hash: list[tuple[int, int]] = []
    hstep = max(1, int(fps // 5))
    cap = cv2.VideoCapture(str(source))
    size: tuple[int, int] | None = None
    cam = CameraTrack()
    found: dict[int, list] = {}
    last = max(want) if want else 0
    try:
        n = 0
        while n < last:
            n += 1
            if n not in want:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            size = size or (frame.shape[1], frame.shape[0])
            i = want[n]
            if shots[i].kind == "replay":
                continue
            if shots[i].checked == 0:
                for j in range(i):  # earlier shots are finished: the wide ones are what replays repeat
                    _remember(shots[j], scan, seen_hash, hstep, min_found)
                if _repeats(shots[i], scan, seen_hash, fps):
                    shots[i].kind, shots[i].note = "replay", "repeats earlier pictures"
                    continue
            shots[i].checked += 1
            img, pitch, _ = model(frame)
            kf = None
            if len(img) >= min_points:
                try:
                    kf = cam.add(n, img, pitch, min_inliers=min_points, max_error=max_error, shot=i)
                except (ValueError, np.linalg.LinAlgError):
                    kf = None
            if kf is not None:
                shots[i].found += 1
                found.setdefault(i, []).append({"frame": n, "shot": i, "image": img.round(1).tolist(), "pitch": pitch.tolist()})
            if progress:
                progress(0.3 + 0.7 * min(0.99, n / last))
    finally:
        cap.release()
    keyframes = []
    for i, sh in enumerate(shots):
        if sh.kind == "replay":
            continue
        if sh.kind == "close" and sh.checked and sh.found / sh.checked >= min_found:
            sh.kind = "wide"
            keyframes += found.get(i, [])
        elif sh.kind == "close":
            sh.note = "the camera could not be placed: close-up or unusual angle"
    shots_mod.mark_replays(shots, scan)
    keyframes = [k for k in keyframes if shots[k["shot"]].kind == "wide"]
    if size is None:
        cap = cv2.VideoCapture(str(source))
        ok, frame = cap.read()
        cap.release()
        size = (frame.shape[1], frame.shape[0]) if ok else (1920, 1080)
    if not keyframes:
        raise ValueError(
            f"no wide view of the pitch in this video: {len(shots)} camera shots, none where the pitch "
            "lines could be found. The analysis needs the main broadcast camera or a tactical camera."
        )
    fitted = CameraTrack()
    for k in keyframes:
        fitted.add(k["frame"], k["image"], k["pitch"], shot=k["shot"])
    return {
        "image_size": list(size),
        "source": "pitch-model",
        "frame_rate": fps,
        "frames_checked": sum(sh.checked for sh in shots),
        "shots": shots_mod.to_json(shots),
        "shot_summary": shots_mod.summary(shots, fps),
        "keyframes": keyframes,
        "fit": fitted.summary(),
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

