"""One match ball, even with spare balls in the picture.

A broadcast often shows more than one ball: spare balls by the touchline and behind the goals,
ready for when the match ball goes out. The detector finds them all. `BallPicker` keeps one:

1. Off the pitch: with the camera known, a ball whose position lands more than `margin` metres
   outside the 105 x 68 m lines is dropped (spare balls sit by the boards, not on the grass).
2. One track: the match ball moves smoothly, so each frame the candidate nearest to where the
   ball should be (last position plus velocity) is taken, inside a gate that widens while the
   ball is unseen. A ball far from that prediction is not taken while the track is still fresh.
3. Starting again: once the ball has been lost for `lost_s` seconds (or at a camera cut), the
   picker takes the candidate that looks most like the match ball: detected with confidence,
   close to players, and moving.

It works in metres when the camera is known and in pixels otherwise (`scale` = metres a pixel
stands for, roughly; 1 in metre mode).
"""

from __future__ import annotations

import numpy as np

LENGTH, WIDTH = 105.0, 68.0


def on_pitch(xy: np.ndarray, margin: float = 1.0) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    return (xy[:, 0] >= -margin) & (xy[:, 0] <= LENGTH + margin) & (xy[:, 1] >= -margin) & (xy[:, 1] <= WIDTH + margin)


class BallPicker:
    def __init__(self, fps: float, lost_s: float = 0.6, gate: float = 3.0, max_speed: float = 35.0,
                 near_player: float = 3.0, scale: float = 1.0):
        self.fps = max(float(fps), 1.0)
        self.lost_frames = max(1, int(round(lost_s * self.fps)))
        self.gate, self.max_speed, self.near_player, self.scale = gate, max_speed, near_player, scale
        self.reset()

    def reset(self) -> None:
        self.pos: np.ndarray | None = None
        self.vel = np.zeros(2)
        self.unseen = 10**9  # frames since the match ball was last taken
        self.prev: np.ndarray = np.empty((0, 2))  # every candidate of the last frame
        self.switches = 0

    def pick(self, cands, conf=None, players=None) -> int | None:
        """The index of the match ball among this frame's candidates (positions in metres, or in
        pixels with `scale`), or None when none of them is it."""
        c = np.asarray(cands, float).reshape(-1, 2)
        conf = np.ones(len(c)) if conf is None else np.asarray(conf, float).reshape(-1)
        prev, self.prev = self.prev, c
        self.unseen += 1
        if not len(c):
            return None
        s = self.scale
        if self.pos is not None and self.unseen <= self.lost_frames:
            pred = self.pos + self.vel * self.unseen
            reach = (self.gate + self.max_speed / self.fps * self.unseen) / s
            d = np.hypot(*(c - pred).T)
            ok = np.flatnonzero(d <= reach)
            if not len(ok):
                return None  # the match ball is hidden for a moment: don't jump to a spare one
            i = int(ok[np.argmin(d[ok] - 0.5 * conf[ok] * self.gate / s)])
            self._take(c[i])
            return i
        # (re)start: confidence, players close by, and movement since the last frame
        score = conf.copy()
        if players is not None and len(players):
            p = np.asarray(players, float).reshape(-1, 2)
            near = np.min(np.hypot(c[:, None, 0] - p[None, :, 0], c[:, None, 1] - p[None, :, 1]), axis=1)
            score += 0.6 * (near * s <= self.near_player) + 0.2 * (near * s <= 2 * self.near_player)
        if len(prev):
            moved = np.min(np.hypot(c[:, None, 0] - prev[None, :, 0], c[:, None, 1] - prev[None, :, 1]), axis=1)
            score += 0.3 * ((moved * s > 0.15) & (moved * s < self.max_speed / self.fps * 2))
        i = int(np.argmax(score))
        if self.pos is not None:
            self.switches += 1
        self.pos, self.vel, self.unseen = c[i].copy(), np.zeros(2), 0
        return i

    def _take(self, p: np.ndarray) -> None:
        v = (p - self.pos) / max(self.unseen, 1)
        lim = self.max_speed / self.fps / self.scale
        sp = float(np.hypot(*v))
        if sp > lim:
            v = v * (lim / sp)
        self.vel = 0.6 * self.vel + 0.4 * v
        self.pos, self.unseen = p.copy(), 0
