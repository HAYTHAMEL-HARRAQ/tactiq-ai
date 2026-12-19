"""Camera calibration: image pixels to pitch metres, for fixed and panning cameras.

A homography maps the ground plane in the image to the pitch. It needs four or more image
points whose pitch position is known: line intersections, the penalty spots, points on the
centre circle. Named landmarks make the calibration file readable:

    {"keyframes": [
        {"frame": 1,   "points": {"centre_spot": [960, 610], "halfway_top": [948, 222], ...}},
        {"frame": 250, "points": {"left_box_top_front": [400, 380], ...}}
    ]}

A fixed camera needs one keyframe. A panning broadcast camera needs one every second or so:
between keyframes the camera is interpolated, and `CameraTrack.homography_at` gives the
homography for any frame. The fit is plain numpy (normalised DLT with RANSAC), so this runs
without OpenCV.

Pitch frame: x from 0 to 105 m along the length (left goal line to right goal line), y from 0
to 68 m across, origin at the top-left corner flag as seen from the main camera.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LENGTH = 105.0
WIDTH = 68.0
_BOX_D, _BOX_W = 16.5, 40.32
_SIX_D, _SIX_W = 5.5, 18.32
_SPOT = 11.0
_R = 9.15


def _landmarks() -> dict[str, tuple[float, float]]:
    """Points on the pitch markings a person (or a keypoint model) can pick out on a frame."""
    cy = WIDTH / 2
    pts: dict[str, tuple[float, float]] = {
        "corner_top_left": (0, 0),
        "corner_bottom_left": (0, WIDTH),
        "corner_top_right": (LENGTH, 0),
        "corner_bottom_right": (LENGTH, WIDTH),
        "halfway_top": (LENGTH / 2, 0),
        "halfway_bottom": (LENGTH / 2, WIDTH),
        "centre_spot": (LENGTH / 2, cy),
        "circle_top": (LENGTH / 2, cy - _R),
        "circle_bottom": (LENGTH / 2, cy + _R),
        "circle_left": (LENGTH / 2 - _R, cy),
        "circle_right": (LENGTH / 2 + _R, cy),
    }
    # the D: where the penalty arc (radius 9.15 around the spot) meets the box line
    dy = float(np.sqrt(_R**2 - (_BOX_D - _SPOT) ** 2))
    for side, x0, sgn in (("left", 0.0, 1), ("right", LENGTH, -1)):
        pts[f"{side}_box_top_back"] = (x0, cy - _BOX_W / 2)
        pts[f"{side}_box_bottom_back"] = (x0, cy + _BOX_W / 2)
        pts[f"{side}_box_top_front"] = (x0 + sgn * _BOX_D, cy - _BOX_W / 2)
        pts[f"{side}_box_bottom_front"] = (x0 + sgn * _BOX_D, cy + _BOX_W / 2)
        pts[f"{side}_six_top_back"] = (x0, cy - _SIX_W / 2)
        pts[f"{side}_six_bottom_back"] = (x0, cy + _SIX_W / 2)
        pts[f"{side}_six_top_front"] = (x0 + sgn * _SIX_D, cy - _SIX_W / 2)
        pts[f"{side}_six_bottom_front"] = (x0 + sgn * _SIX_D, cy + _SIX_W / 2)
        pts[f"{side}_penalty_spot"] = (x0 + sgn * _SPOT, cy)
        pts[f"{side}_arc_top"] = (x0 + sgn * _BOX_D, cy - dy)
        pts[f"{side}_arc_bottom"] = (x0 + sgn * _BOX_D, cy + dy)
    return {k: (float(x), float(y)) for k, (x, y) in pts.items()}


LANDMARKS = _landmarks()


# --------------------------------------------------------------------------- homography


def _normalise(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre the points, mean distance sqrt(2)."""
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (np.c_[p, np.ones(len(p))] @ t.T)[:, :2], t


def _dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    a, ta = _normalise(src)
    b, tb = _normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    h = np.linalg.inv(tb) @ h @ ta
    return h / h[2, 2]


def project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a homography to (n, 2) points."""
    q = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[q, np.ones(len(q))] @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):  # points on the horizon go to infinity
        return p[:, :2] / p[:, 2:3]


def fit_homography(
    image_pts, pitch_pts, ransac: bool = True, threshold: float = 0.5, iters: int = 300, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Homography from image pixels to pitch metres, and the inlier mask.

    With RANSAC, a point counts as an inlier when it lands within `threshold` metres of its
    known pitch position; one mislabelled landmark then does not spoil the fit.
    """
    src = np.asarray(image_pts, float).reshape(-1, 2)
    dst = np.asarray(pitch_pts, float).reshape(-1, 2)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("need at least four matching image and pitch points")
    if not ransac or len(src) < 6:
        return _dlt(src, dst), np.ones(len(src), bool)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(src), bool)
    needed, i = iters, 0
    while i < min(needed, iters):
        i += 1
        idx = rng.choice(len(src), 4, replace=False)
        try:
            h = _dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.linalg.norm(project(h, src) - dst, axis=1) < threshold
        if inl.sum() > best.sum():
            best = inl
            # stop once a clean sample has been drawn with 99.9% probability
            w = best.mean()
            needed = 0 if w >= 1 else int(np.ceil(np.log(1e-3) / np.log(1 - w**4)))
    if best.sum() < 4:
        best = np.ones(len(src), bool)
    return _dlt(src[best], dst[best]), best


def reprojection_error(h: np.ndarray, image_pts, pitch_pts) -> float:
    """Mean distance in metres between projected image points and their pitch positions."""
    return float(np.linalg.norm(project(h, image_pts) - np.asarray(pitch_pts, float), axis=1).mean())


# --------------------------------------------------------------------------- camera over time


@dataclass
class Keyframe:
    frame: int
    h: np.ndarray  # image -> pitch
    n_points: int
    error_m: float
    shot: int = -1  # index into CameraTrack.shots, -1 when the video has no shot list


@dataclass
class CameraTrack:
    """Homographies at keyframes; frames in between are interpolated.

    With `shots` (a broadcast split at its camera cuts, see `shots.py`), interpolation stays
    inside one shot, and frames outside the wide tactical shots have no camera at all:
    `homography_at` returns None there, so nothing is projected from a close-up or a replay."""

    keyframes: list[Keyframe] = field(default_factory=list)
    image_size: tuple[int, int] = (1920, 1080)
    shots: list = field(default_factory=list)  # shots.Shot
    flow: dict = field(default_factory=dict, repr=False, compare=False)  # frame -> homography from optical flow
    _by_shot: dict | None = field(default=None, repr=False, compare=False)

    def _shot_keyframes(self, i: int) -> list[Keyframe]:
        if self._by_shot is None:
            self._by_shot = {}
            for k in self.keyframes:
                self._by_shot.setdefault(k.shot, []).append(k)
        return self._by_shot.get(i, [])

    def shot_index(self, frame: int) -> int:
        """Index of the shot holding `frame`, or -1."""
        lo, hi = 0, len(self.shots) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            sh = self.shots[mid]
            if frame < sh.start:
                hi = mid - 1
            elif frame > sh.end:
                lo = mid + 1
            else:
                return mid
        return -1

    def tactical(self, frame: int) -> bool:
        """Whether `frame` is in a wide shot that can be mapped (always true without a shot list)."""
        if not self.shots:
            return True
        i = self.shot_index(frame)
        return i >= 0 and self.shots[i].tactical and bool(self._shot_keyframes(i))

    def add(
        self, frame: int, image_pts, pitch_pts, min_inliers: int = 4, max_error: float | None = None, shot: int = -1, **fit_kw
    ) -> Keyframe | None:
        """Fit one keyframe. It is kept only with at least `min_inliers` landmarks and, when
        given, a mean reprojection error under `max_error` metres; a rejected keyframe is
        bridged by interpolation like a frame with no landmarks."""
        h, inl = fit_homography(image_pts, pitch_pts, **fit_kw)
        img = np.asarray(image_pts, float)[inl]
        kf = Keyframe(
            int(frame), h, int(inl.sum()), reprojection_error(h, img, np.asarray(pitch_pts, float)[inl]), int(shot)
        )
        if kf.n_points < min_inliers or (max_error is not None and kf.error_m > max_error):
            return None
        self.keyframes.append(kf)
        self.keyframes.sort(key=lambda k: k.frame)
        self._by_shot = None
        return kf

    def _grid(self) -> np.ndarray:
        w, hgt = self.image_size
        # a grid inside the frame (corners near the horizon can sit far off the pitch)
        return np.array(
            [[x, y] for x in (0.1 * w, 0.5 * w, 0.9 * w) for y in (0.35 * hgt, 0.65 * hgt, 0.95 * hgt)]
        )

    def homography_at(self, frame: int) -> np.ndarray | None:
        """The camera at any frame. Between two keyframes, the pitch positions of a grid of
        image points move in a straight line from one homography to the next, and the
        homography is refitted on them; this follows a pan or a zoom. None for a frame outside
        the wide shots of a video with a shot list. Where optical flow followed the camera
        (`flow.CameraFlow`), its homography is used instead."""
        if frame in self.flow:
            return self.flow[frame]
        return self.homography_at_interp(frame)

    def homography_at_interp(self, frame: int) -> np.ndarray | None:
        """The keyframe interpolation alone (see `homography_at`)."""
        ks = self.keyframes
        if not ks:
            raise ValueError("no keyframes")
        if self.shots:
            i = self.shot_index(frame)
            if i < 0 or not self.shots[i].tactical:
                return None
            ks = self._shot_keyframes(i)
            if not ks:
                return None
        if frame <= ks[0].frame:
            return ks[0].h
        if frame >= ks[-1].frame:
            return ks[-1].h
        i = int(np.searchsorted([k.frame for k in ks], frame))
        a, b = ks[i - 1], ks[i]
        if frame == b.frame:
            return b.h
        t = (frame - a.frame) / (b.frame - a.frame)
        grid = self._grid()
        pa, pb = project(a.h, grid), project(b.h, grid)
        # straight lines work better than a spline through the neighbours here: a spline
        # passes each keyframe's landmark noise on to the frames around it (tried on Metrica)
        return _dlt(grid, (1 - t) * pa + t * pb)

    def to_pitch(self, frame: int, points) -> np.ndarray | None:
        h = self.homography_at(frame)
        return None if h is None else project(h, points)

    @classmethod
    def from_json(cls, path: str | Path) -> CameraTrack:
        d = json.loads(Path(path).read_text())
        cam = cls(image_size=tuple(d.get("image_size", (1920, 1080))))
        if d.get("shots"):
            from .shots import from_json as shots_from_json

            cam.shots = shots_from_json(d["shots"])
        if "keyframes" not in d:  # the older single-frame format: {"image": [...], "pitch": [...]}
            cam.add(1, d["image"], d["pitch"])
            return cam
        for k in d["keyframes"]:
            if "points" in k:
                names = [n for n in k["points"] if n in LANDMARKS]
                unknown = set(k["points"]) - set(names)
                if unknown:
                    raise ValueError(f"unknown landmarks: {sorted(unknown)}; see calibration.LANDMARKS")
                cam.add(k["frame"], [k["points"][n] for n in names], [LANDMARKS[n] for n in names])
            else:
                cam.add(k["frame"], k["image"], k["pitch"], shot=k.get("shot", -1))
        return cam

    def summary(self) -> dict:
        errs = [k.error_m for k in self.keyframes]
        return {
            "keyframes": len(self.keyframes),
            "points_per_keyframe": round(float(np.mean([k.n_points for k in self.keyframes])), 1),
            "mean_reprojection_error_m": round(float(np.mean(errs)), 3) if errs else None,
        }
