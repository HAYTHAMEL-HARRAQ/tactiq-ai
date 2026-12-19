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
   close to players, and moving. A ball that is both still and far from every player never
   starts a track, even when it is the only one seen: that is a spare ball whose position the
   camera estimate has pulled onto the pitch.
4. Letting go: a tracked ball that has not moved for `still_s` seconds with nobody near it is
   dropped, so a track that latched onto a spare ball does not stay there.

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
                 near_player: float = 3.0, scale: float = 1.0, lonely: float = 10.0, still_s: float = 3.0):
        self.fps = max(float(fps), 1.0)
        self.lonely, self.still_frames = lonely, max(2, int(round(still_s * self.fps)))
        self.lost_frames = max(1, int(round(lost_s * self.fps)))
        self.gate, self.max_speed, self.near_player, self.scale = gate, max_speed, near_player, scale
        self.reset()

    def reset(self) -> None:
        self.pos: np.ndarray | None = None
        self.vel = np.zeros(2)
        self.unseen = 10**9  # frames since the match ball was last taken
        self.prev: np.ndarray = np.empty((0, 2))  # every candidate of the last frame
        self.history: list = []  # positions of the tracked ball, one per frame while tracked
        self.switches = 0
        self.dropped_still = 0

    def pick(self, cands, conf=None, players=None) -> int | None:
        """The index of the match ball among this frame's candidates (positions in metres, or in
        pixels with `scale`), or None when none of them is it."""
        c = np.asarray(cands, float).reshape(-1, 2)
        conf = np.ones(len(c)) if conf is None else np.asarray(conf, float).reshape(-1)
        p = np.asarray(players, float).reshape(-1, 2) if players is not None and len(players) else np.empty((0, 2))
        prev, self.prev = self.prev, c
        self.unseen += 1
        if not len(c):
            return None
        s = self.scale
        if self.pos is not None and self.unseen <= self.lost_frames and self._still_and_alone(p):
            self.dropped_still += 1
            self.pos, self.unseen, self.history = None, 10**9, []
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
        near = np.full(len(c), np.inf)
        if len(p):
            near = np.min(np.hypot(c[:, None, 0] - p[None, :, 0], c[:, None, 1] - p[None, :, 1]), axis=1)
            score += 0.6 * (near * s <= self.near_player) + 0.2 * (near * s <= 2 * self.near_player)
        moving = np.zeros(len(c), bool)
        if len(prev):
            moved = np.min(np.hypot(c[:, None, 0] - prev[None, :, 0], c[:, None, 1] - prev[None, :, 1]), axis=1)
            moving = (moved * s > 0.15) & (moved * s < self.max_speed / self.fps * 2)
            score += 0.3 * moving
        ok = moving | (near * s <= self.lonely) if len(p) else np.ones(len(c), bool)
        if not ok.any():
            return None  # only still balls far from play: spare balls, not the match ball
        score[~ok] = -np.inf
        i = int(np.argmax(score))
        if self.pos is not None:
            self.switches += 1
        self.pos, self.vel, self.unseen = c[i].copy(), np.zeros(2), 0
        self.history = [c[i].copy()]
        return i

    def _still_and_alone(self, players: np.ndarray) -> bool:
        if len(self.history) < self.still_frames or not len(players):
            return False
        h = np.array(self.history[-self.still_frames:])
        if np.max(np.hypot(*(h - h.mean(axis=0)).T)) * self.scale > 0.5:
            return False
        near = float(np.min(np.hypot(players[:, 0] - self.pos[0], players[:, 1] - self.pos[1]))) * self.scale
        return near > 6.0

    def _take(self, p: np.ndarray) -> None:
        v = (p - self.pos) / max(self.unseen, 1)
        lim = self.max_speed / self.fps / self.scale
        sp = float(np.hypot(*v))
        if sp > lim:
            v = v * (lim / sp)
        self.vel = 0.6 * self.vel + 0.4 * v
        self.pos, self.unseen = p.copy(), 0
        self.history.append(p.copy())
        if len(self.history) > 4 * self.still_frames:
            del self.history[: len(self.history) - 2 * self.still_frames]
