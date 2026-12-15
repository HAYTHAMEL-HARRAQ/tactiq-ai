"""Synthetic matches: a test bench for the whole pipeline when no real video is at hand.

Three pieces:

* `simulate` plays a simple 11 v 11 match on a 105 x 68 m pitch: two formations that shift
  with the ball, a ball passed between team-mates, interceptions and turnovers. It returns the
  ground truth (positions every frame, the ball, every pass), so the analysis can be scored
  against what really happened.
* `render` draws that match as a broadcast-style video from one fixed wide camera, and
  `calibration_json` writes the matching calibration file (named pitch landmarks), so the
  video goes through exactly the same path as a real clip.
* `BlobDetector` finds the players and the ball on those rendered frames by colour (anything
  that is not grass). It only works on synthetic video. It lets the tracking, team split,
  homography and tactics run end to end without a trained model; real footage needs YOLO.

Nothing here claims to be football realism. The movement model is crude on purpose: it is
there to check that the pipeline measures what was put in.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .vision.calibration import LANDMARKS, LENGTH, WIDTH

FPS = 25
# shapes as (depth from own goal line, y across), for a team attacking to the right
SHAPES = {
    "4-4-2": [(5, 34)]
    + [(22, 10), (20, 26), (20, 42), (22, 58)]
    + [(38, 10), (36, 27), (36, 41), (38, 58)]
    + [(52, 26), (52, 42)],
    "4-3-3": [(5, 34)]
    + [(22, 10), (20, 26), (20, 42), (22, 58)]
    + [(36, 20), (34, 34), (36, 48)]
    + [(52, 12), (54, 34), (52, 56)],
}
# kit colours, BGR, as a camera would see them
KITS = {
    0: {"shirt": (235, 235, 235), "shorts": (60, 30, 20), "keeper": (0, 150, 255)},
    1: {"shirt": (40, 40, 190), "shorts": (35, 35, 35), "keeper": (150, 60, 140)},
}
REFEREE = {"shirt": (20, 20, 20), "shorts": (20, 20, 20)}


@dataclass
class Pass:
    start_frame: int
    end_frame: int
    team: int
    from_player: int
    to_player: int  # intended receiver
    complete: bool
    receiver: int  # who actually got the ball (an opponent when intercepted)
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class SimShot:
    frame: int  # the ball leaves the shooter
    team: int
    shooter: int
    on_target: bool
    blocked: bool
    outcome: str  # blocked, saved, goal, wide
    y_goal: float


@dataclass
class SimGoal:
    frame: int  # the ball crosses the line
    team: int
    scorer: int


@dataclass
class SimMatch:
    fps: int
    positions: pd.DataFrame  # frame, player_id, team (0, 1, -1 referee), role, x, y
    ball: pd.DataFrame  # frame, x, y, owner (player id, -1 in flight or dead), in_play
    passes: list[Pass] = field(default_factory=list)
    formations: dict[int, str] = field(default_factory=dict)
    half_time_frame: int = 0
    shots: list[SimShot] = field(default_factory=list)
    goals: list[SimGoal] = field(default_factory=list)
    drives: list[tuple[int, int, int]] = field(default_factory=list)  # (first frame, last frame, player)
    runs: list[tuple[int, int, int]] = field(default_factory=list)  # fast runs: (first, last frame, player)

    def possession_pct(self) -> dict[int, float]:
        owner = self.ball["owner"]
        team = owner.map(self.team_of).dropna()
        return {t: round(float((team == t).mean() * 100), 1) for t in (0, 1)}

    @property
    def team_of(self) -> dict[int, int]:
        p = self.positions.drop_duplicates("player_id")
        return dict(zip(p["player_id"], p["team"], strict=True))


def _base(team: int, shape: str) -> np.ndarray:
    """Base positions in pitch metres; team 0 attacks right, team 1 left."""
    pts = np.array(SHAPES[shape], float)
    if team == 1:
        pts[:, 0] = LENGTH - pts[:, 0]
        pts[:, 1] = WIDTH - pts[:, 1]
    return pts


def simulate(
    seconds: float = 120,
    fps: int = FPS,
    seed: int = 7,
    shapes: tuple[str, str] = ("4-4-2", "4-3-3"),
    second_half: dict | None = None,
) -> SimMatch:
    """Play a match. `second_half` changes behaviour after half time, for example
    `{"push": {1: 8.0}, "fail": {0: 0.3}}`: team 1's block moves 8 m higher and team 0's passes
    fail 30% of the time. The default makes the second half visibly different.

    Besides passes and interceptions, players shoot from within about 32 m of goal (shots are
    blocked, saved, scored or go wide; a goal or a wide shot stops play for two seconds, then a
    kick-off or goal kick restarts it), carry the ball forward at about 23 km/h, and make
    runs at about 31 km/h, so the possession and action measures have something to find."""
    rng = np.random.default_rng(seed)
    n_frames = int(seconds * fps)
    half = n_frames // 2
    second_half = second_half if second_half is not None else {"push": {1: 8.0}, "fail": {0: 0.32}}
    base = {t: _base(t, shapes[t]) for t in (0, 1)}
    pos = np.vstack([base[0], base[1]]) + rng.normal(0, 1, (22, 2))
    team = np.array([0] * 11 + [1] * 11)
    role = ["goalkeeper" if i in (0, 11) else "player" for i in range(22)]
    keeper = {0: 0, 1: 11}
    ref = np.array([LENGTH / 2, WIDTH / 2 - 8])
    direction = {0: 1.0, 1: -1.0}
    goal_x = {0: LENGTH, 1: 0.0}  # the goal each team attacks

    holder = 5  # a team 0 midfielder starts with the ball
    ball = pos[holder].copy()
    flight: dict | None = None
    hold_left = int(1.2 * fps)
    drive_end = -1
    dead = 0
    restart: tuple[str, int] | None = None
    live = True
    bursts: dict[int, dict] = {}
    passes: list[Pass] = []
    shots: list[SimShot] = []
    goals: list[SimGoal] = []
    drives: list[tuple[int, int, int]] = []
    runs: list[tuple[int, int, int]] = []
    pos_rows, ball_rows = [], []

    def push(t: int, f: int) -> float:
        return second_half.get("push", {}).get(t, 0.0) if f >= half else 0.0

    def fail_p(t: int, f: int) -> float:
        base_p = 0.16
        return second_half.get("fail", {}).get(t, base_p) if f >= half else base_p

    def depth(t: int, x: float) -> float:
        return x if t == 0 else LENGTH - x

    for f in range(n_frames):
        owner_team = team[holder] if flight is None else flight["team"]
        vmax = np.full(22, 7.5)
        # --- targets: the block shifts toward the ball, higher when in possession
        target = np.zeros_like(pos)
        for t in (0, 1):
            idx = team == t
            b = base[t].copy()
            shift_x = (ball[0] - LENGTH / 2) * 0.55
            attack = 6.0 if owner_team == t else -4.0
            b[:, 0] += shift_x + direction[t] * (attack + push(t, f))
            b[1:, 1] += (np.clip(ball[1], 0, WIDTH) - WIDTH / 2) * 0.35  # outfield players slide toward the ball
            if owner_team != t:  # defending: narrower
                b[1:, 1] = WIDTH / 2 + (b[1:, 1] - WIDTH / 2) * 0.8
            b[0] = base[t][0] + [direction[t] * (np.clip(ball[0], 0, LENGTH) - (0 if t == 0 else LENGTH)) * 0.06, 0]
            target[idx] = b
        if flight is None and not dead:
            if f < drive_end:
                target[holder] = pos[holder] + [direction[team[holder]] * 12.0, 0]
                vmax[holder] = 6.4
            else:
                target[holder] = pos[holder] + [direction[team[holder]] * 1.5, 0]  # carry forward
        # nearest defender presses the ball, but keeps a stride away
        opp = np.flatnonzero(team != owner_team)
        presser = opp[np.argmin(np.linalg.norm(pos[opp] - ball, axis=1))]
        if team[presser] != owner_team and role[presser] != "goalkeeper" and not dead:
            gap = pos[presser] - ball
            d = np.linalg.norm(gap)
            target[presser] = ball + gap / max(d, 1e-6) * max(2.4, 0.3 * d)
        if flight is not None and flight.get("save") is not None:
            target[flight["save"]] = flight["dest"]
            vmax[flight["save"]] = 9.0
        # --- runs above 28 km/h
        if not dead and rng.random() < 1 / (3.0 * fps):
            cands = [i for i in range(22) if i % 11 > 4 and i not in (holder, presser) and i not in bursts]  # midfield and attack
            i = int(rng.choice(cands))
            t = int(team[i])
            sign = direction[t] * (1 if t == owner_team else -1)
            dist = rng.uniform(26, 34)
            tx = float(np.clip(pos[i, 0] + sign * dist, 2, LENGTH - 2))
            if abs(tx - pos[i, 0]) < 20:
                tx = float(np.clip(pos[i, 0] - sign * dist, 2, LENGTH - 2))
            ty = float(np.clip(pos[i, 1] + rng.uniform(-6, 6), 2, WIDTH - 2))
            bursts[i] = {"target": np.array([tx, ty]), "until": f + int(6 * fps), "start": f}
        for i, bu in list(bursts.items()):
            if np.linalg.norm(bu["target"] - pos[i]) < 1.5 or f > bu["until"] or i == holder:
                runs.append((bu["start"] + 1, f + 1, i + 1))
                del bursts[i]
                continue
            target[i] = bu["target"]
            vmax[i] = 8.6
        target[:, 0] = np.clip(target[:, 0], 1, LENGTH - 1)
        target[:, 1] = np.clip(target[:, 1], 1, WIDTH - 1)
        # --- move: at most 7.5 m/s (8.6 m/s on a run), a little noise
        step = target - pos
        dist = np.linalg.norm(step, axis=1, keepdims=True)
        speed = np.minimum(dist * 0.9, vmax[:, None]) / fps
        pos = pos + np.where(dist > 1e-6, step / np.maximum(dist, 1e-6) * speed, 0) + rng.normal(0, 0.02, pos.shape)
        ref = ref + (np.array([np.clip(ball[0], 0, LENGTH), np.clip(ball[1] - 10, 5, WIDTH - 5)]) - ref) * 0.02

        # --- dead ball, then the restart
        if dead:
            dead -= 1
            if dead == 0 and restart is not None:
                kind, t = restart
                if kind == "kickoff":
                    outs = [i for i in range(22) if team[i] == t and role[i] != "goalkeeper"]
                    holder = int(min(outs, key=lambda i: np.linalg.norm(pos[i] - [LENGTH / 2, WIDTH / 2])))
                else:
                    holder = keeper[t]
                hold_left = int(1.5 * fps)
                drive_end = -1
                restart = None
                live = True
        # --- ball
        elif flight is None:
            ball = pos[holder] + [direction[team[holder]] * 1.3, 0.9]  # a stride ahead of the feet
            hold_left -= 1
            if hold_left <= 0:
                t = int(team[holder])
                d_goal = depth(t, pos[holder, 0])
                if (
                    role[holder] != "goalkeeper"
                    and d_goal > LENGTH - 32
                    and abs(pos[holder, 1] - WIDTH / 2) < 22
                    and rng.random() < 0.45
                ):
                    # --- a shot
                    gx = goal_x[t]
                    aim = np.array([gx, WIDTH / 2 + rng.normal(0, 4.0)])
                    on_target = bool(abs(aim[1] - WIDTH / 2) <= 3.66)
                    p0 = ball.copy()
                    seg = aim - p0
                    seg_len = float(np.linalg.norm(seg))
                    blocker = None
                    for i in np.flatnonzero((team != t) & (np.arange(22) != keeper[1 - t])):
                        u = float(np.dot(pos[i] - p0, seg) / seg_len**2)
                        if 0.05 < u < 0.85 and np.linalg.norm(p0 + u * seg - pos[i]) < 1.2:
                            blocker = int(i)
                            break
                    rec = {"team": t, "from": holder, "start": f, "p0": p0, "shot": True, "aim": aim,
                           "on_target": on_target, "save": None, "receiver": None}
                    if blocker is not None and rng.random() < 0.7:
                        rec.update(outcome="blocked", receiver=blocker)
                    elif on_target and rng.random() < 0.65:
                        k = keeper[1 - t]
                        u = (pos[k, 0] - p0[0]) / seg[0] if seg[0] else 1.0
                        rec.update(outcome="saved", receiver=k, save=k, dest=p0 + np.clip(u, 0.2, 0.98) * seg)
                    elif on_target:
                        rec.update(outcome="goal", dest=np.array([gx + direction[t] * 1.5, aim[1]]))
                    else:
                        rec.update(outcome="wide", dest=np.array([gx + direction[t] * 2.0, aim[1]]))
                    end_pt = pos[rec["receiver"]] if rec["outcome"] == "blocked" else rec["dest"]
                    rec["dur"] = max(int(np.linalg.norm(end_pt - p0) / 24.0 * fps), 3)
                    shots.append(SimShot(f, t, int(holder), on_target, rec["outcome"] == "blocked", rec["outcome"], round(float(aim[1]), 2)))
                    flight = rec
                else:
                    mates = np.flatnonzero((team == t) & (np.arange(22) != holder))
                    d = pos[mates] - pos[holder]
                    fwd = d[:, 0] * direction[t]
                    length = np.linalg.norm(d, axis=1)
                    w = np.exp(-((length - 16) ** 2) / 200) * (1.0 + 0.6 * (fwd > 0)) + 1e-6
                    to = int(mates[rng.choice(len(mates), p=w / w.sum())])
                    fails = rng.random() < fail_p(t, f)
                    end = pos[to].copy()
                    receiver = to
                    if fails:
                        opp = np.flatnonzero(team != t)
                        mid = (pos[holder] + end) / 2
                        receiver = int(opp[np.argmin(np.linalg.norm(pos[opp] - mid, axis=1))])
                        end = pos[receiver].copy()
                    dur = max(int(np.linalg.norm(end - ball) / 15.0 * fps), 4)
                    flight = {
                        "team": t,
                        "from": holder,
                        "to": to,
                        "receiver": receiver,
                        "start": f,
                        "dur": dur,
                        "p0": ball.copy(),
                        "complete": not fails,
                    }
        if flight is not None and not dead:
            k = (f - flight["start"] + 1) / flight["dur"]
            if flight.get("shot") and flight["outcome"] != "blocked":
                dest = flight["dest"]
            else:
                dest = pos[flight["receiver"]]
            ball = flight["p0"] + (dest - flight["p0"]) * min(k, 1.0)
            if live and (ball[0] < 0 or ball[0] > LENGTH):
                live = False
                if flight.get("outcome") == "goal":
                    goals.append(SimGoal(f, flight["team"], int(flight["from"])))
            if k >= 1.0:
                p0 = flight["p0"]
                if flight.get("shot"):
                    if flight["outcome"] in ("goal", "wide"):
                        dead = int(2 * fps)
                        conceding = 1 - flight["team"]
                        restart = ("kickoff", conceding) if flight["outcome"] == "goal" else ("goal_kick", conceding)
                    else:
                        holder = int(flight["receiver"])
                        hold_left = int(rng.uniform(1.0, 2.0) * fps)
                    drive_end = -1
                else:
                    passes.append(
                        Pass(
                            flight["start"],
                            f,
                            int(flight["team"]),
                            int(flight["from"]),
                            int(flight["to"]),
                            bool(flight["complete"]),
                            int(flight["receiver"]),
                            round(float(p0[0]), 2),
                            round(float(p0[1]), 2),
                            round(float(ball[0]), 2),
                            round(float(ball[1]), 2),
                        )
                    )
                    holder = flight["receiver"]
                    hold_left = int(rng.uniform(0.5, 1.6) * fps)
                    drive_end = -1
                    if flight["complete"] and holder % 11 > 4 and rng.random() < 0.3:  # midfielders and forwards drive
                        n = int(rng.uniform(3.2, 4.8) * fps)
                        drive_end = f + n
                        hold_left = n
                        drives.append((f + 1, f + n, int(holder)))
                flight = None
        for i in range(22):
            pos_rows.append((f + 1, i + 1, int(team[i]), role[i], float(pos[i, 0]), float(pos[i, 1])))
        pos_rows.append((f + 1, 99, -1, "referee", float(ref[0]), float(ref[1])))
        own = -1 if (flight is not None or dead) else holder + 1
        ball_rows.append((f + 1, float(ball[0]), float(ball[1]), own, live))

    positions = pd.DataFrame(pos_rows, columns=["frame", "player_id", "team", "role", "x", "y"])
    balls = pd.DataFrame(ball_rows, columns=["frame", "x", "y", "owner", "in_play"])
    for p in passes:  # player ids and frames are 1-based in the tables
        p.from_player += 1
        p.to_player += 1
        p.receiver += 1
        p.start_frame += 1
        p.end_frame += 1
    for s in shots:
        s.frame += 1
        s.shooter += 1
    for g in goals:
        g.frame += 1
        g.scorer += 1
    drives = [(a + 1, b + 1, p + 1) for a, b, p in drives]
    return SimMatch(
        fps, positions, balls, passes, {0: shapes[0], 1: shapes[1]}, half + 1, shots, goals, drives, runs
    )


# --------------------------------------------------------------------------- camera and video


def camera(width: int = 1280, height: int = 720) -> np.ndarray:
    """Pitch metres -> image pixels for a fixed, raised camera on the near touchline."""
    import cv2

    pitch = np.float32([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]])
    w, h = width, height
    image = np.float32([[0.16 * w, 0.2 * h], [0.84 * w, 0.2 * h], [0.99 * w, 0.95 * h], [0.01 * w, 0.95 * h]])
    return cv2.getPerspectiveTransform(pitch, image)


def to_image(h: np.ndarray, pts) -> np.ndarray:
    p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.asarray(pts).reshape(-1, 2)))] @ h.T
    return p[:, :2] / p[:, 2:3]


def calibration_json(path: str | Path, width: int = 1280, height: int = 720) -> dict:
    """The calibration file for `camera`: the named landmarks as they appear in the picture."""
    h = camera(width, height)
    pts = {name: [round(float(v), 1) for v in to_image(h, [xy])[0]] for name, xy in LANDMARKS.items()}
    d = {"image_size": [width, height], "keyframes": [{"frame": 1, "points": pts}]}
    Path(path).write_text(json.dumps(d, indent=1))
    return d


def _pitch_lines() -> list[np.ndarray]:
    L, W, cy = LENGTH, WIDTH, WIDTH / 2
    segs = [np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]]), np.array([[L / 2, 0], [L / 2, W]])]
    for x0, s in ((0, 1), (L, -1)):
        segs.append(np.array([[x0, cy - 20.16], [x0 + s * 16.5, cy - 20.16], [x0 + s * 16.5, cy + 20.16], [x0, cy + 20.16]]))
        segs.append(np.array([[x0, cy - 9.16], [x0 + s * 5.5, cy - 9.16], [x0 + s * 5.5, cy + 9.16], [x0, cy + 9.16]]))
    a = np.linspace(0, 2 * np.pi, 60)
    segs.append(np.c_[L / 2 + 9.15 * np.cos(a), cy + 9.15 * np.sin(a)])
    return segs


def background(width: int = 1280, height: int = 720) -> np.ndarray:
    import cv2

    h = camera(width, height)
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = (70, 70, 60)  # stand
    for i in range(14):  # mowing stripes
        x0, x1 = i * LENGTH / 14, (i + 1) * LENGTH / 14
        poly = to_image(h, [[x0, -3], [x1, -3], [x1, WIDTH + 3], [x0, WIDTH + 3]]).astype(np.int32)
        cv2.fillPoly(img, [poly], (50, 150, 55) if i % 2 else (45, 135, 48))
    for seg in _pitch_lines():
        cv2.polylines(img, [to_image(h, seg).astype(np.int32)], False, (225, 225, 225), 2, cv2.LINE_AA)
    return img


def _scale(h: np.ndarray, x: float, y: float) -> float:
    a, b = to_image(h, [[x, y], [x + 1, y]])
    return float(np.linalg.norm(b - a))


def render_frame(bg: np.ndarray, h: np.ndarray, people: pd.DataFrame, ball_xy, rng=None) -> tuple[np.ndarray, list]:
    """One frame and its true boxes: (kind, x1, y1, x2, y2), kind in player/goalkeeper/referee/ball."""
    import cv2

    img = bg.copy()
    boxes = []
    order = people.sort_values("y")  # far players first, so near ones are drawn on top
    for _, p in order.iterrows():
        u, v = to_image(h, [[p.x, p.y]])[0]
        s = _scale(h, p.x, p.y)
        ht, wd = 1.85 * s * 1.5, 0.75 * s * 1.5  # drawn 1.5x life size so small far players stay readable
        x1, x2 = int(round(u - wd / 2)), int(round(u + wd / 2))
        y1, y2 = int(round(v - ht)), int(round(v))
        if p.team >= 0:
            kit = KITS[int(p.team)]
            shirt = kit["keeper"] if p.role == "goalkeeper" else kit["shirt"]
            shorts = kit["shorts"]
        else:
            shirt, shorts = REFEREE["shirt"], REFEREE["shorts"]
        head = max(2, int(ht * 0.13))
        cv2.circle(img, (int(u), y1 + head), head, (120, 160, 200), -1)
        cv2.rectangle(img, (x1, y1 + 2 * head), (x2, int(y1 + ht * 0.55)), shirt, -1)
        cv2.rectangle(img, (x1, int(y1 + ht * 0.55)), (x2, int(y1 + ht * 0.75)), shorts, -1)
        cv2.rectangle(img, (x1 + 1, int(y1 + ht * 0.75)), (x2 - 1, y2), (30, 30, 30), -1)
        kind = "referee" if p.team < 0 else p.role
        boxes.append((kind, x1, y1, x2, y2))
    if ball_xy is not None:
        u, v = to_image(h, [ball_xy])[0]
        r = max(3, int(round(0.45 * _scale(h, *ball_xy))))
        cv2.circle(img, (int(u), int(v) - r), r, (250, 250, 250), -1, cv2.LINE_AA)
        boxes.append(("ball", int(u) - r, int(v) - 2 * r, int(u) + r, int(v)))
    if rng is not None:
        img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    return img, boxes


def render(
    match: SimMatch,
    path: str | Path,
    width: int = 1280,
    height: int = 720,
    seed: int = 0,
    max_frames: int | None = None,
) -> Path:
    """Write the match as an mp4 seen from the fixed camera."""
    import cv2

    path = Path(path)
    h = camera(width, height)
    bg = background(width, height)
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), match.fps, (width, height))
    by_frame = dict(tuple(match.positions.groupby("frame")))
    balls = match.ball.set_index("frame")
    for f in sorted(by_frame)[: max_frames or None]:
        img, _ = render_frame(bg, h, by_frame[f], balls.loc[f, ["x", "y"]].to_numpy(float), rng)
        writer.write(img)
    writer.release()
    return path


# --------------------------------------------------------------------------- detector


class BlobDetector:
    """Players and ball on synthetic frames, found by colour (anything that is not grass).

    Lines are removed by a morphological opening; a small round bright blob is the ball and
    anything taller than wide is a person. It knows nothing about goalkeepers or referees, so
    they come out as players, like a COCO person detector. Use it only on `render` output.
    """

    name = "blobs"

    def __init__(self, min_area: int = 40):
        self.min_area = min_area
        self.names = {0: "person", 1: "ball"}
        self.kinds = {0: 0, 1: 3}
        self.labels_seen: Counter = Counter()
        self.dropped: Counter = Counter()
        self._static: Counter = Counter()  # ball-like blobs that never move are pitch markings

    def __call__(self, frame: np.ndarray):
        import cv2

        from .vision import detectors

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 70)
        stand = np.zeros_like(grass)
        mask = (~grass & ~stand).astype(np.uint8) * 255
        # the stand above the far touchline is one huge blob; the area filter drops it
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # lines are 2-3 px wide, people 8+
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        xyxy, conf, cls = [], [], []
        H = frame.shape[0]
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area > 0.02 * frame.shape[0] * frame.shape[1] or y + h <= int(0.19 * H):
                continue  # the stand, or something above the pitch
            if area < 120 and 0.6 <= w / max(h, 1) <= 1.6 and area >= 12:
                patch = frame[y : y + h, x : x + w]
                cell = (int(x + w / 2) // 4, int(y + h / 2) // 4)
                self._static[cell] += 1
                if patch.mean() > 170 and self._static[cell] <= 25:
                    xyxy.append([x, y, x + w, y + h])
                    conf.append(0.8 / (1 + (self._static[cell] - 1) / 3))  # seen here before: less sure
                    cls.append(1)
                continue
            if area >= self.min_area and h > w * 1.2:
                xyxy.append([x, y, x + w, y + h])
                conf.append(0.9)
                cls.append(0)
        return detectors.boxes_from_arrays(
            np.array(xyxy, float).reshape(-1, 4), np.array(conf, float), np.array(cls, int), self
        )


# --------------------------------------------------------------------------- dataset


YOLO12 = ["Arbitre", "Ballon", "Football", "Gardien", "Joueur", "Player", "ball", "big", "person", "player", "refere", "score"]


def yolo_dataset(match: SimMatch, out: str | Path, every: int = 10, val_share: float = 0.2, seed: int = 0) -> Path:
    """Frames and true boxes in YOLO format, with the 12 class names of the football dataset.

    Labels rotate through the synonyms (Joueur / Player / player / person, ball / Ballon /
    Football, Arbitre / refere) like the real dataset does, so a model trained on it has the
    same messy class list. Used to build a stand-in `best.pt` for tests.
    """
    import cv2

    out = Path(out)
    rng = np.random.default_rng(seed)
    h = camera()
    bg = background()
    by_frame = dict(tuple(match.positions.groupby("frame")))
    balls = match.ball.set_index("frame")
    names = {
        "player": ["Joueur", "Player", "player", "person"],
        "goalkeeper": ["Gardien"],
        "referee": ["Arbitre", "refere"],
        "ball": ["ball", "Ballon", "Football"],
    }
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    frames = sorted(by_frame)[::every]
    for i, f in enumerate(frames):
        img, boxes = render_frame(bg, h, by_frame[f], balls.loc[f, ["x", "y"]].to_numpy(float), rng)
        split = "val" if rng.random() < val_share else "train"
        H, W = img.shape[:2]
        lines = []
        for j, (kind, x1, y1, x2, y2) in enumerate(boxes):
            label = names[kind][(i + j) % len(names[kind])]
            c = YOLO12.index(label)
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        cv2.imwrite(str(out / "images" / split / f"f{f:06d}.jpg"), img)
        (out / "labels" / split / f"f{f:06d}.txt").write_text("\n".join(lines) + "\n")
    yaml = "path: " + str(out.resolve()) + "\ntrain: images/train\nval: images/val\nnames:\n"
    yaml += "".join(f"  {i}: {n}\n" for i, n in enumerate(YOLO12))
    (out / "data.yaml").write_text(yaml)
    return out / "data.yaml"


# --------------------------------------------------------------------------- tracking-style tables


def as_tracking_folder(match: SimMatch, folder: str | Path, kit_colours: bool = True) -> Path:
    """Write the ground truth as if the video pipeline had produced it (pitch.csv, teams.csv,
    ball.csv, summary.json), so the analysis can run on it without any video."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = match.positions
    p[["frame", "player_id", "x", "y"]].rename(columns={"player_id": "track_id", "x": "x_m", "y": "y_m"}).round(
        2
    ).to_csv(folder / "pitch.csv", index=False)
    t = p.drop_duplicates("player_id")
    teams = pd.DataFrame(
        {
            "track_id": t["player_id"],
            "team": t["team"].where(t["team"] >= 0, 2),
            "frames": p.groupby("player_id").size().reindex(t["player_id"]).to_numpy(),
            "role": t["role"].where(t["role"] != "referee", "player"),
        }
    )
    # goalkeepers keep their true team here; the video path assigns them by position
    teams.to_csv(folder / "teams.csv", index=False)
    b = match.ball[["frame", "x", "y"]].rename(columns={"x": "x_m", "y": "y_m"}).round(2)
    b.to_csv(folder / "ball.csv", index=False)
    summary = {
        "source": "synthetic match (ground truth positions, no video)",
        "frames": int(p["frame"].nunique()),
        "frame_rate": float(match.fps),
        "detector": "none",
        "kit_colours": {
            str(k): "#{2:02x}{1:02x}{0:02x}".format(*KITS[k]["shirt"]) for k in (0, 1)
        }
        if kit_colours
        else {},
        "ball_detected_in_frames_pct": 100.0,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return folder


def truth_events(match: SimMatch) -> dict:
    """The simulation's own record in the form `tactics.actions.analyse` takes: who had the
    ball and when (touch spells), ball in play, shots, goals and passes. Running the measures
    on these and on what the analysis infers from positions alone shows what the inference costs."""
    from .tactics.actions import Goal, Shot
    from .tactics.passing import PassEvent, Spell

    team_of = match.team_of
    b = match.ball
    spells = []
    own = b["owner"].to_numpy()
    frames = b["frame"].to_numpy()
    start = None
    for i in range(len(own) + 1):
        cur = own[i] if i < len(own) else -1
        prev = own[i - 1] if i > 0 else -1
        if start is not None and cur != prev:
            seg = b.iloc[start:i]
            spells.append(
                Spell(int(prev), int(team_of[int(prev)]), int(frames[start]), int(frames[i - 1]),
                      float(seg["x"].mean()), float(seg["y"].mean()))
            )
            start = None
        if cur > 0 and start is None:
            start = i
    in_play = pd.Series(b["in_play"].to_numpy(bool), index=frames, name="in_play")
    goals = [Goal(g.frame, g.team, g.scorer, False) for g in match.goals]
    by_frame = b.set_index("frame")
    shots = []
    for s in match.shots:
        x, y = by_frame.loc[s.frame - 1, ["x", "y"]] if s.frame - 1 in by_frame.index else by_frame.loc[s.frame, ["x", "y"]]
        off = abs(s.y_goal - WIDTH / 2)
        shots.append(Shot(s.frame - 1, s.frame, s.team, s.shooter, round(float(x), 1), round(float(y), 1), s.y_goal,
                          s.on_target, 3.66 < off <= 3.96, s.blocked, s.outcome))
    passes = []
    for p in match.passes:
        length = float(np.hypot(p.x1 - p.x0, p.y1 - p.y0))
        gain = (p.x1 - p.x0) if p.team == 0 else (p.x0 - p.x1)
        passes.append(
            PassEvent(p.start_frame, p.end_frame, p.team, p.from_player, p.receiver, p.complete, p.x0, p.y0,
                      p.x1, p.y1, round(length, 1), bool(p.complete and gain >= 10), "pass" if p.complete else "interception")
        )
    return {"spells": spells, "in_play": in_play, "goals": goals, "shots": shots, "passes": passes}
