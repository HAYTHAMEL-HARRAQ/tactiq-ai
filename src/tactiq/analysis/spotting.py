"""Ball action spotting from tracking data (positions in metres), trained on SoccerTrack v2.

SoccerTrack v2 (Scott et al., 2025, arXiv:2508.01802; data CC BY 4.0, code MIT) has ten full
matches with every player's pitch position per frame and 12 ball actions with timestamps. A
video model trained on its fixed panoramic camera would not transfer to broadcast footage, so
this model never sees pixels: it reads the same things TACTIQ AI already makes from any video,
the players' positions in metres (with teams) and the ball, ten times a second, and marks the
moments of each action. Training (notebooks/soccertrack_ball_actions.ipynb) hides parts of the
pitch, drops the ball for stretches and adds position noise, to look like broadcast tracking.

The feature code below is shared by the training notebook and the server, so both build exactly
the same inputs. Coordinates: our pitch, x 0-105 m, y 0-68 m from the far touchline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = (
    "Pass", "Drive", "Header", "High Pass", "Out", "Cross", "Throw In", "Shot",
    "Ball Player Block", "Player Successful Tackle", "Free Kick", "Goal",
)  # fmt: skip
FPS = 10.0  # the model's clock
L, W = 105.0, 68.0
NEAR = 3  # nearest players per team described around the ball
MODEL_PATH = "models/ball_actions.pt"
# the classes the first model (Dec 19, trained on 6 matches) spots well enough to show: on unseen
# matches with broadcast-like tracking, mAP@5s Pass 0.42, Drive 0.39, Throw In 0.31, Cross 0.22,
# Shot 0.22. Headers, blocks, tackles and free kicks scored under 0.1 and goals had 3 test events,
# so they stay off until there is more data ($TACTIQ_ALL_BALL_ACTIONS=1 turns them on). Goals
# come from the rule: the ball crossing the goal line between the posts.
SHOWN = ("Pass", "Drive", "Throw In", "Cross", "Shot")
N_FEATURES = 13 + 2 * (2 + 3 * NEAR + 4)


def resample(pos: pd.DataFrame, ball: pd.DataFrame | None, fps: float) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Frames at FPS: the source frame of each step, the players at it (rows of x, y, team) and
    the ball (x, y, or NaN), with the ball filled across gaps of up to a second."""
    lo, hi = int(pos["frame"].min()), int(pos["frame"].max())
    step = fps / FPS
    frames = np.round(np.arange(lo, hi + 1, step)).astype(int)
    p = pos[pos["team"].isin([0, 1])]
    by = {f: g[["x", "y", "team"]].to_numpy(float) for f, g in p.groupby("frame")}
    keys = np.array(sorted(by))
    players = []
    for f in frames:
        if f in by:
            players.append(by[f])
            continue
        j = np.searchsorted(keys, f) if len(keys) else 0
        near = [keys[k] for k in (j - 1, j) if 0 <= k < len(keys)]
        best = min(near, key=lambda k: abs(k - f)) if near else None
        players.append(by[best] if best is not None and abs(best - f) <= step else np.empty((0, 3)))
    b = np.full((len(frames), 2), np.nan)
    if ball is not None and len(ball):
        s = ball.drop_duplicates("frame").set_index("frame")[["x", "y"]].astype(float).sort_index()
        full = s.reindex(range(lo, hi + 1)).interpolate(limit=int(round(fps)), limit_area="inside")
        b = full.reindex(frames).to_numpy(float)
    return frames, players, b


def features(players: list[np.ndarray], ball: np.ndarray) -> np.ndarray:
    """(T, N_FEATURES): the ball (where, how fast, near which line) and, for the team of the
    player nearest the ball and for the other team, the nearest players around it, how many are
    close, and where the team stands. Team-agnostic, so it does not matter which side is 0."""
    t_len = len(players)
    out = np.zeros((t_len, N_FEATURES), np.float32)
    have = np.isfinite(ball).all(axis=1)
    vel = np.zeros_like(ball)
    vel[1:] = (ball[1:] - ball[:-1]) * FPS
    vel[~np.isfinite(vel)] = 0.0
    acc = np.zeros(t_len)
    sp = np.hypot(vel[:, 0], vel[:, 1])
    acc[1:] = np.abs(sp[1:] - sp[:-1]) * FPS
    for t in range(t_len):
        f = out[t]
        bx, by_ = ball[t] if have[t] else (np.nan, np.nan)
        pl = players[t]
        f[0] = float(have[t])
        f[1] = min(len(pl), 22) / 22.0
        if not have[t]:
            if len(pl):  # no ball: describe the players around their centre
                c = pl[:, :2].mean(axis=0)
                f[2], f[3] = c[0] / L, c[1] / W
            continue
        f[2], f[3] = bx / L, by_ / W
        f[4], f[5] = np.clip(vel[t] / 30.0, -2, 2)
        f[6] = min(sp[t] / 30.0, 2.0)
        f[7] = min(acc[t] / 100.0, 2.0)
        f[8] = min(bx, L - bx) / (L / 2)  # to the nearest goal line
        f[9] = min(by_, W - by_) / (W / 2)  # to the nearest touchline
        f[10] = float(0 <= bx <= L and 0 <= by_ <= W)
        gx = 0.0 if bx < L / 2 else L
        f[11] = np.hypot(bx - gx, by_ - W / 2) / 50.0  # to the nearest goal
        if not len(pl):
            continue
        d = np.hypot(pl[:, 0] - bx, pl[:, 1] - by_)
        own = int(pl[int(np.argmin(d)), 2])
        f[12] = min(float(d.min()) / 30.0, 2.0)
        k = 13
        for team in (own, 1 - own):
            m = pl[:, 2] == team
            q, dq = pl[m, :2], d[m]
            o = np.argsort(dq)[:NEAR]
            f[k] = float(m.sum()) / 11.0
            f[k + 1] = (dq < 5).sum() / 5.0
            k += 2
            for i in range(NEAR):
                if i < len(o):
                    f[k], f[k + 1], f[k + 2] = (q[o[i], 0] - bx) / 30.0, (q[o[i], 1] - by_) / 30.0, min(dq[o[i]] / 30.0, 2.0)
                else:
                    f[k + 2] = 2.0
                k += 3
            if len(q):
                c = q.mean(axis=0)
                f[k], f[k + 1] = (c[0] - bx) / 50.0, (c[1] - by_) / 50.0
                f[k + 2], f[k + 3] = q[:, 0].std() / 30.0, q[:, 1].std() / 30.0
            k += 4
    return np.clip(out, -3, 3)


def build_model(n_in: int = N_FEATURES, n_out: int = len(LABELS), width: int = 96):
    """A small temporal network: dilated 1D convolutions, then a bidirectional GRU, giving each
    moment a score per action. About 0.2 M weights; runs on a CPU in a blink."""
    import torch
    from torch import nn

    class Spotter(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], n_in
            for dil in (1, 2, 4, 8):
                layers += [nn.Conv1d(c, width, 3, padding=dil, dilation=dil), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(0.1)]
                c = width
            self.conv = nn.Sequential(*layers)
            self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
            self.head = nn.Linear(width, n_out)

        def forward(self, x):  # (B, T, F) -> (B, T, n_out) logits
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            h, _ = self.gru(h)
            return self.head(h)

    return Spotter()


def peaks(scores: np.ndarray, thresholds, nms_s: float = 1.0) -> list[tuple[int, int, float]]:
    """(step, class, score) for each local maximum above its class threshold, at least nms_s apart."""
    win = max(1, int(round(nms_s * FPS)))
    out = []
    for c in range(scores.shape[1]):
        s = scores[:, c].copy()
        th = float(thresholds[c]) if np.ndim(thresholds) else float(thresholds)
        while True:
            i = int(np.argmax(s))
            if s[i] < th:
                break
            out.append((i, c, float(s[i])))
            s[max(0, i - win): i + win + 1] = -1
    return sorted(out)


@dataclass
class ActionModel:
    net: object
    thresholds: list[float]
    meta: dict

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> ActionModel | None:
        import torch

        p = Path(path)
        if not p.is_file():
            return None
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = build_model(ck.get("n_in", N_FEATURES), len(LABELS), ck.get("width", 96))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        return cls(net, list(ck.get("thresholds", [0.5] * len(LABELS))), ck.get("meta", {}))

    def scores(self, x: np.ndarray, window: int = 600, hop: int = 300) -> np.ndarray:
        import torch

        t = len(x)
        acc = np.zeros((t, len(LABELS)))
        cnt = np.zeros((t, 1))
        with torch.no_grad():
            for s in range(0, max(1, t - window + hop), hop):
                seg = x[s: s + window]
                y = torch.sigmoid(self.net(torch.from_numpy(seg[None]).float()))[0].numpy()
                acc[s: s + len(seg)] += y
                cnt[s: s + len(seg)] += 1
        return acc / np.maximum(cnt, 1)

    def spot(self, pos: pd.DataFrame, ball: pd.DataFrame | None, fps: float) -> list[dict]:
        """Actions in a clip: frame (of the video), label, score, and the team of the player
        nearest the ball at that moment (None when no player is near)."""
        if pos.empty:
            return []
        frames, players, b = resample(pos, ball, fps)
        sc = self.scores(features(players, b))
        import os

        shown = set(LABELS) if os.environ.get("TACTIQ_ALL_BALL_ACTIONS") == "1" else set(SHOWN)
        out = []
        for i, c, s in peaks(sc, self.thresholds):
            if LABELS[c] not in shown:
                continue
            team = None
            if np.isfinite(b[i]).all() and len(players[i]):
                d = np.hypot(players[i][:, 0] - b[i, 0], players[i][:, 1] - b[i, 1])
                if d.min() < 6:
                    team = int(players[i][int(np.argmin(d)), 2])
            out.append({"frame": int(frames[i]), "label": LABELS[c], "score": round(s, 3), "team": team})
        return out


def save(net, path: str | Path, thresholds, meta: dict, width: int = 96) -> None:
    import torch

    torch.save({"state_dict": net.state_dict(), "thresholds": [float(t) for t in thresholds], "meta": meta,
                "n_in": N_FEATURES, "width": width, "labels": list(LABELS), "fps": FPS}, path)
    Path(str(path) + ".json").write_text(json.dumps({"thresholds": [float(t) for t in thresholds], **meta}, indent=1))
