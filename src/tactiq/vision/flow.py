"""Optical flow between pitch readings: follow pans and zooms frame by frame.

The pitch model reads the markings about once a second (a keyframe). Between keyframes the
camera keeps moving, and a straight-line blend of two keyframes misses the shape of a quick pan
or zoom. `CameraFlow` measures how the picture moved from the last frame (Lucas-Kanade on
corners of the grass and its markings, players masked out), chains that onto the last keyframe,
and blends it with the keyframe interpolation as the next keyframe comes closer, so the camera
is exact at both keyframes and follows the real motion in between.
"""

from __future__ import annotations

import numpy as np

from .calibration import CameraTrack, _dlt, project

SMALL_W = 640


def _grass_mask(small: np.ndarray) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (30, 35, 30), (90, 255, 255))
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


class CameraFlow:
    def __init__(self, cam: CameraTrack, min_points: int = 25):
        self.cam, self.min_points = cam, min_points
        self.prev_gray = None
        self.prev_mask = None
        self.chain: np.ndarray | None = None  # image -> pitch for the last frame, from flow
        self.chain_from: int | None = None  # keyframe the chain started at
        self.ok = self.failed = 0

    def reset(self) -> None:
        self.prev_gray, self.chain, self.chain_from = None, None, None

    def _motion(self, gray, mask) -> np.ndarray | None:
        """Homography from the last small frame to this one, or None."""
        import cv2

        if self.prev_gray is None:
            return None
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=400, qualityLevel=0.01, minDistance=7, mask=self.prev_mask)
        if p0 is None or len(p0) < self.min_points:
            return None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
        good = st.ravel() == 1
        if good.sum() < self.min_points:
            return None
        f, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
        if f is None or inl is None or inl.sum() < self.min_points:
            return None
        return f

    def step(self, frame: np.ndarray, n: int, people_xyxy=None) -> np.ndarray | None:
        """Image -> pitch homography for frame `n`, or None (then the plain interpolation is used).
        Sets it on the camera track, so `cam.to_pitch(n, ...)` uses it."""
        import cv2

        h0, w0 = frame.shape[:2]
        k = SMALL_W / w0
        small = cv2.resize(frame, (SMALL_W, int(round(h0 * k))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = _grass_mask(small)
        if people_xyxy is not None:
            for x1, y1, x2, y2 in np.asarray(people_xyxy, float).reshape(-1, 4) * k:
                mask[max(0, int(y1) - 2): int(y2) + 3, max(0, int(x1) - 2): int(x2) + 3] = 0
        f_small = self._motion(gray, mask)
        self.prev_gray, self.prev_mask = gray, mask
        cam = self.cam
        if not cam.keyframes or (cam.shots and not cam.tactical(n)):
            self.chain = None
            return None
        ks = cam.keyframes
        if cam.shots:
            ks = cam._shot_keyframes(cam.shot_index(n))
        frames = [kf.frame for kf in ks]
        if n in frames:  # a keyframe: exact, and the chain starts again from here
            h = ks[frames.index(n)].h
            self.chain, self.chain_from = h, n
            return None
        if self.chain is None or f_small is None:
            self.chain = None
            self.failed += int(f_small is None)
            return None
        s = np.diag([k, k, 1.0])
        f = np.linalg.inv(s) @ f_small @ s  # previous image -> this image, full size
        chained = self.chain @ np.linalg.inv(f)
        chained = chained / chained[2, 2]
        self.chain = chained
        interp = cam.homography_at_interp(n)
        if interp is None:
            return None
        i = int(np.searchsorted(frames, n))
        nxt = frames[i] if i < len(frames) else None
        a = self.chain_from if self.chain_from is not None else n
        if nxt is None or nxt <= a or nxt - a > 4 * 25:
            return None  # no keyframe ahead to pull the chain back: flow alone would drift
        t = (n - a) / (nxt - a)
        grid = cam._grid()
        pc, pi = project(chained, grid), project(interp, grid)
        if not np.all(np.isfinite(pc)) or np.median(np.hypot(*(pc - pi).T)) > 4.0:
            self.chain = None  # the flow went astray (a cut it missed, a fast blur): drop it
            self.failed += 1
            return None
        h = _dlt(grid, (1 - t) * pc + t * pi)
        cam.flow[n] = h
        self.ok += 1
        return h

    def summary(self) -> dict:
        return {"flow_frames": self.ok, "flow_failed": self.failed}
