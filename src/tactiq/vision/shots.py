"""Camera shots in broadcast footage: where the picture cuts, and what each shot shows.

A broadcast is not one camera. The director cuts between the wide tactical camera, close-ups of
players, the bench and the crowd, and replays of what just happened. Only the wide camera shows
enough of the pitch to put players on a 2D map, and a replay shows play that already happened.

This module splits a video into shots at every hard cut and gives each one a kind:

* ``wide``: the main camera, with enough pitch lines for the pitch model to find the camera;
* ``close``: grass fills the picture but the camera can't be placed (players up close);
* ``other``: crowd, bench, studio graphics, or a transition too short to be a shot;
* ``replay``: a wide shot that repeats frames seen shortly before.

Only ``wide`` shots are mapped and counted. The kind of a shot comes in two steps: ``scan`` and
``split`` here look at colours only (fast, every frame), and the pitch model then decides
``wide`` against ``close`` on a few frames of each shot (see ``pitch_model.auto_calibration``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

CUT = 0.32  # Bhattacharyya distance between colour histograms of neighbouring frames
SOFT_CUT = 0.18  # a smaller jump still counts when it stands far above the shot's usual change
PIXEL_CUT = 12.0  # mean grey change (0-255) at 64 x 36 for a cut between same-coloured cameras
HASH_CUT = 22  # of 64 hash bits that flip at such a cut
MIN_SHOT_S = 0.6  # shorter pieces are transitions (logo wipes, flashes)
GRASS_MIN = 0.22  # share of the picture that is grass, below which the pitch model isn't tried
REPLAY_LOOKBACK_S = 180.0
REPLAY_MATCH_BITS = 8  # perceptual hashes this close count as the same picture
REPLAY_SHARE = 0.5


@dataclass
class Shot:
    start: int  # first frame, counted from 1 like the tracker
    end: int  # last frame, inclusive
    kind: str = "other"
    grass: float = 0.0  # median share of grass
    checked: int = 0  # frames the pitch model looked at
    found: int = 0  # of those, frames where it placed the camera
    note: str = ""

    @property
    def frames(self) -> int:
        return self.end - self.start + 1

    @property
    def tactical(self) -> bool:
        return self.kind == "wide"


@dataclass
class Scan:
    fps: float
    hist: list[np.ndarray] = field(default_factory=list)
    grass: list[float] = field(default_factory=list)
    dhash: list[int] = field(default_factory=list)
    diff: list[float] = field(default_factory=list)  # mean grey change from the previous frame


def _hist(small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return h


def grass_share(frame: np.ndarray) -> float:
    """Share of the picture that looks like a grass pitch (green, saturated, not dark)."""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA) if frame.shape[1] > 160 else frame
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)
    return float(mask.mean())


def dhash(frame: np.ndarray) -> int:
    """64-bit difference hash: the same picture (or a slowed-down copy of it) gives nearly the same bits."""
    g = cv2.cvtColor(cv2.resize(frame, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def scan(frames, fps: float, max_frames: int | None = None, progress=None, total: int | None = None) -> Scan:
    """Colour histogram, grass share and perceptual hash of every frame (at 160 x 90)."""
    s = Scan(fps=fps)
    prev = None
    for n, frame in enumerate(frames, start=1):
        if max_frames and n > max_frames:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(cv2.resize(small, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            s.diff.append(float(np.abs(grey - prev).mean()))
        prev = grey
        s.hist.append(_hist(small))
        s.grass.append(grass_share(small))
        s.dhash.append(dhash(small))
        if progress is not None and n % 50 == 0:
            progress(min(0.99, n / total) if total else 0.5)
    return s


def scan_file(source: str | Path, max_frames: int | None = None, progress=None) -> Scan:
    from .tracking import open_source

    frames, fps, total = open_source(source)
    return scan(frames, fps, max_frames, progress, total)


def cut_points(s: Scan) -> list[int]:
    """Frames (counted from 1) that start a new shot."""
    if len(s.hist) < 2:
        return []
    d = np.array([cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) for a, b in zip(s.hist, s.hist[1:])])
    px = np.array(s.diff) if len(s.diff) == len(d) else np.zeros(len(d))
    bits = np.array([bin(a ^ b).count("1") for a, b in zip(s.dhash, s.dhash[1:])]) if len(s.dhash) > 1 else np.zeros(len(d))
    cuts = []
    win = max(5, int(s.fps))
    for i, v in enumerate(d):
        lo, hi = max(0, i - win), i + 1 + win
        if v >= CUT:
            cuts.append(i + 2)
            continue
        if v >= SOFT_CUT:
            around = np.r_[d[lo:i], d[i + 1 : hi]]
            if len(around) and v > 4 * (np.median(around) + 0.02):
                cuts.append(i + 2)
                continue
        # two cameras with the same colours (main camera to a high camera, or into a replay):
        # the picture itself jumps, in grey levels and in structure, far more than in a pan
        around = np.r_[px[lo:i], px[i + 1 : hi]]
        if len(around) and px[i] > max(PIXEL_CUT, 5 * np.median(around)) and bits[i] >= HASH_CUT:
            cuts.append(i + 2)
    return [c for j, c in enumerate(cuts) if j == 0 or c - cuts[j - 1] > 2]


def split(s: Scan) -> list[Shot]:
    """Shots between cuts, with a first kind from colour alone: ``other`` for little grass or a
    piece too short to be a shot, ``close`` until the pitch model says ``wide``."""
    n = len(s.hist)
    if n == 0:
        return []
    starts = [1, *cut_points(s)]
    shots = []
    for a, b in zip(starts, [*starts[1:], n + 1]):
        shot = Shot(a, b - 1, grass=round(float(np.median(s.grass[a - 1 : b - 1])), 3))
        if shot.frames < MIN_SHOT_S * s.fps:
            shot.kind, shot.note = "other", "transition"
        elif shot.grass < GRASS_MIN:
            shot.kind, shot.note = "other", "little grass in view"
        else:
            shot.kind = "close"
        shots.append(shot)
    return shots


def mark_replays(shots: list[Shot], s: Scan) -> None:
    """A wide shot whose pictures were already shown in an earlier wide shot (within a few
    minutes) is a replay, slowed down or not. Replays are kept off the map and out of the stats."""
    seen: list[tuple[int, int]] = []  # (frame, hash) of wide shots so far
    look = int(REPLAY_LOOKBACK_S * s.fps)
    for shot in shots:
        if shot.kind != "wide":
            continue
        hashes = s.dhash[shot.start - 1 : shot.end : max(1, int(s.fps // 5))]
        recent = np.array([h for f, h in seen if shot.start - f <= look], dtype=np.uint64)
        if len(recent) and len(hashes):
            hits = 0
            for h in hashes:
                x = np.bitwise_xor(recent, np.uint64(h))
                dist = np.array([bin(int(v)).count("1") for v in x])
                hits += int(dist.min() <= REPLAY_MATCH_BITS)
            if hits / len(hashes) >= REPLAY_SHARE:
                shot.kind, shot.note = "replay", "repeats earlier pictures"
                continue
        seen.extend((shot.start + i * max(1, int(s.fps // 5)), h) for i, h in enumerate(hashes))


def shot_at(shots: list[Shot], frame: int) -> Shot | None:
    lo, hi = 0, len(shots) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        sh = shots[mid]
        if frame < sh.start:
            hi = mid - 1
        elif frame > sh.end:
            lo = mid + 1
        else:
            return sh
    return None


def to_json(shots: list[Shot]) -> list[dict]:
    return [asdict(s) for s in shots]


def from_json(rows: list[dict]) -> list[Shot]:
    return [Shot(**{k: v for k, v in r.items() if k in Shot.__dataclass_fields__}) for r in rows]


def summary(shots: list[Shot], fps: float) -> dict:
    total = sum(s.frames for s in shots) or 1
    by: dict[str, float] = {}
    for s in shots:
        by[s.kind] = by.get(s.kind, 0) + s.frames
    return {
        "shots": len(shots),
        "cuts": max(0, len(shots) - 1),
        "replays": sum(1 for s in shots if s.kind == "replay"),
        "seconds": {k: round(v / fps, 1) for k, v in by.items()},
        "tactical_share_pct": round(100 * by.get("wide", 0) / total, 1),
    }
