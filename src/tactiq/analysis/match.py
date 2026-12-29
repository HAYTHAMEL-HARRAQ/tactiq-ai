"""Match analysis: from a tracking folder (pitch.csv, teams.csv, ball.csv, summary.json) to one
`match.json` that the dashboard, the PDF and the report writers all read.

Coordinates are normalised per half so that team 0 always attacks left to right. Teams swap
ends at half time; without this a whole-match heatmap or passing network would mix the two
halves on top of each other.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..tactics import actions, buildup, metrics, passing, players, pressing, shape
from ..vision.calibration import LENGTH, WIDTH
from ..vision import overlay
from . import clips as clips_mod
from . import numbers as numbers_mod
from . import events as events_mod
from . import insights as insights_mod

MIN_HALF_S = 30.0  # shorter clips are analysed as one piece, with no half-time comparison


# --------------------------------------------------------------------------- loading


def load_folder(folder: str | Path) -> dict:
    """Positions with teams (goalkeepers included), the ball, and the run's summary."""
    from ..vision.tracking import with_goalkeepers

    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    fps = float(summary.get("frame_rate", 25.0))
    pos = pd.read_csv(folder / "pitch.csv").rename(columns={"x_m": "x", "y_m": "y"})
    teams = pd.read_csv(folder / "teams.csv")
    pos = pos.merge(teams[["track_id", "team"]], on="track_id", how="left")
    pos["team"] = pos["team"].where(pos["team"].isin([0, 1]), -1).astype(int)
    pos = pos[metrics.in_bounds(pos["x"].to_numpy(), pos["y"].to_numpy())]
    pos = with_goalkeepers(pos, teams)
    ball = None
    if (folder / "ball.csv").exists():
        ball = pd.read_csv(folder / "ball.csv").rename(columns={"x_m": "x", "y_m": "y"})
        if ball.empty:
            ball = None
    return {"pos": pos, "ball": ball, "teams": teams, "summary": summary, "fps": fps}


def normalise(pos: pd.DataFrame, ball: pd.DataFrame | None, split: int | None):
    """Flip each half so that team 0 attacks to the right. Returns (pos, ball, flipped halves)."""
    pos = pos.copy()
    ball = ball.copy() if ball is not None else None
    lo, hi = int(pos["frame"].min()), int(pos["frame"].max())
    bounds = [(lo, split - 1), (split, hi)] if split else [(lo, hi)]
    flipped = []
    for a, b in bounds:
        sel = pos["frame"].between(a, b)
        seg = pos[sel & (pos["team"] >= 0)]
        flip = bool(len(seg)) and not metrics.attacking_right(seg, 0)
        flipped.append(flip)
        if flip:
            pos.loc[sel, "x"] = LENGTH - pos.loc[sel, "x"]
            pos.loc[sel, "y"] = WIDTH - pos.loc[sel, "y"]
            if ball is not None:
                bs = ball["frame"].between(a, b)
                ball.loc[bs, "x"] = LENGTH - ball.loc[bs, "x"]
                ball.loc[bs, "y"] = WIDTH - ball.loc[bs, "y"]
    return pos, ball, flipped


# --------------------------------------------------------------------------- one stretch of play


def snapshot_formation(kin: pd.DataFrame, team: int, to_right: bool, min_frames: int = 50) -> dict | None:
    """Formation without player identities.

    Tracks break when players cross or overlap, so one player can be five track ids and the
    per-player averages behind `metrics.formations` fall apart. This uses only frames where the
    whole team is in view: the outfielders are sorted by depth in each frame and the k-th
    deepest is averaged over frames. The line structure survives that, and no identity is needed.
    """
    rows = []
    for _, g in kin[kin["team"] == team].groupby("frame"):
        d = np.sort(g["x"].to_numpy() if to_right else LENGTH - g["x"].to_numpy())
        if len(d) == 11:
            d = d[1:]  # the goalkeeper
        elif len(d) != 10 or d[1] - d[0] > 12:  # someone missing, or a keeper with an outfielder hidden
            continue
        rows.append(d)
    if len(rows) < min_frames:
        return None
    depth = np.mean(rows, axis=0)
    pts = np.c_[depth if to_right else LENGTH - depth, np.zeros(10)]
    f = metrics.formation(pts, to_right)
    if f:
        f["frames"] = len(rows)
    return f


def segment(
    pos: pd.DataFrame,
    ball: pd.DataFrame | None,
    fps: float,
    keepers=(),
    goals: list | None = None,
    score_start: tuple[int, int] = (0, 0),
    origin: int | None = None,
    spotted: list[dict] | None = None,
) -> dict:
    """Every measure for one stretch of play (the match, or one half). Team 0 attacks right.
    `spotted` are ball actions from the action model (`spotting.ActionModel`); its shots join
    the detected ones.

    `keepers` are goalkeeper track ids; `goals` (actions.Goal) replace goal detection;
    `origin` is the frame that times are counted from."""
    to_right = {0: True, 1: False}
    kin = metrics.kinematics(pos, fps)
    play = kin[kin["team"] >= 0]
    phys = metrics.physical(play, fps)
    forms = metrics.formations(kin, fps)
    seconds = pos["frame"].nunique() / fps
    out: dict = {"seconds": round(seconds, 1), "minutes": round(seconds / 60, 2)}

    teams = {}
    for t in (0, 1):
        p = phys[phys["team"] == t] if len(phys) else phys
        f = forms[(forms["team"] == t)] if len(forms) else forms
        f = f[f["formation"].notna()] if len(f) and "formation" in f else f
        secs = p["seconds"].sum() if len(p) else 0
        tracked = f[f["players"] == 10] if len(f) and "players" in f else f.iloc[0:0]
        snap = snapshot_formation(kin, t, to_right[t])
        if len(tracked) >= max(1, 0.5 * len(f)) or snap is None:
            g = tracked if len(tracked) else f
            form = g["formation"].mode().iat[0] if len(g) else None
            share = round(float((g["formation"] == form).mean()), 2) if len(g) else None
            method = "player averages"
        else:  # tracks too broken up for per-player averages
            form, share, method = snap["formation"], None, "depth order (identity-free)"
        teams[str(t)] = {
            "formation": form,
            "formation_share": share,
            "formation_method": method,
            "distance_m": round(float(p["distance_m"].sum()), 1) if len(p) else 0.0,
            "m_per_min": round(float(p["distance_m"].sum() / secs * 60), 1) if secs else None,
            "hsr_m": round(float(p["hsr_m"].sum()), 1) if len(p) else 0.0,
            "sprints": int(p["sprints"].sum()) if len(p) else 0,
            "top_speed_kmh": float(p["top_speed_kmh"].max()) if len(p) else None,
        }
    out["teams"] = teams
    out["physical"] = phys.to_dict(orient="records")
    out["formations"] = forms.to_dict(orient="records")

    owner = None
    out["passes"], out["transitions"] = [], []
    if ball is not None and len(ball):
        b = passing.fill_ball(ball, fps)
        owner = metrics.possession(kin, b, fps)
        known = owner[owner >= 0]
        for t in (0, 1):
            teams[str(t)]["possession_pct"] = round(float((known == t).mean() * 100), 1) if len(known) else None
        tr = metrics.transitions(owner, b, kin, fps)
        out["transitions"] = [t.__dict__ for t in tr]
        spells = passing.control(pos, b, fps)
        ps = passing.passes_from_spells(spells, b, fps, to_right)
        out["passes"] = [asdict(p) for p in ps]
        out["networks"] = {str(t): passing.network(ps, spells, t) for t in (0, 1)}
        for t in (0, 1):
            teams[str(t)]["passing"] = passing.summary(ps, t)
        out["_spells"] = spells
        out["_ball"] = b
        back = {}
        for t in (0, 1):
            f = teams[str(t)].get("formation")
            back[t] = int(str(f).split("-")[0]) if f else 4
        act = actions.analyse(
            kin, b, spells, ps, fps, to_right, keepers, back, goals, score_start,
            origin if origin is not None else int(pos["frame"].min()),
            spotted=[e for e in spotted or [] if int(pos["frame"].min()) <= e["frame"] <= int(pos["frame"].max())],
        )
        out["actions"] = {k: v for k, v in act.items() if not k.startswith("_")}
        out["_actions"] = act
        t0 = origin if origin is not None else int(pos["frame"].min())
        out["pressing"] = pressing.analyse(kin, b, spells, ps, act["_poss"], act["_owner"], fps, to_right, t0)
        out["buildup"] = buildup.analyse(b, spells, ps, act["_poss"], fps, to_right, t0, act["_shots"])
        out["players"] = players.table(phys, spells, ps, out["actions"], keepers)
    out["shape"] = shape.shape_by_phase(kin, owner, to_right, fps)
    for t in (0, 1):
        teams[str(t)]["shape"] = out["shape"][str(t)]
    pc = overlay.pitch_control(pos, fps)
    out["pitch_control"] = pc
    if pc.get("team0_share_pct") is not None:
        teams["0"]["pitch_control_pct"] = pc["team0_share_pct"]
        teams["1"]["pitch_control_pct"] = round(100 - pc["team0_share_pct"], 1)
    out["_owner"] = owner
    out["_kin"] = kin
    return out


def _public(seg: dict) -> dict:
    return {k: v for k, v in seg.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- the match


_ACTION_MODEL: dict = {}


def spot_actions(pos: pd.DataFrame, ball: pd.DataFrame | None, fps: float) -> list[dict]:
    """Ball actions from the tracking-based action model, when models/ball_actions.pt is there."""
    from . import spotting

    path = spotting.MODEL_PATH
    if path not in _ACTION_MODEL:
        try:
            _ACTION_MODEL[path] = spotting.ActionModel.load(path)
        except Exception as e:  # a broken file must not stop the analysis
            import logging

            logging.getLogger(__name__).warning("action model not loaded: %s", e)
            _ACTION_MODEL[path] = None
    model = _ACTION_MODEL[path]
    return model.spot(pos, ball, fps) if model is not None else []


def analyse(
    folder: str | Path,
    names: tuple[str, str] | None = None,
    half_time_s: float | None = None,
    writer: str = "auto",
    out: str | Path | None = None,
    goals: list[tuple[float, int]] | None = None,
    score_start: tuple[int, int] = (0, 0),
) -> dict:
    """Analyse a tracking folder and write `match.json` next to it (or to `out`).

    `half_time_s` is where the second half starts in the video; by default the clip is split
    in the middle. `writer` is "rules", "llm" or "auto" (the LLM writer when a key is set).
    `goals` lists the goals as (seconds into the video, team 0 or 1), for when the camera does
    not show them; `score_start` is the score when the clip starts. Both set the game state
    (winning, drawing, losing) that the convex hull is split by."""
    from . import writer as writer_mod

    folder = Path(folder)
    d = load_folder(folder)
    pos, ball, fps, summary = d["pos"], d["ball"], d["fps"], d["summary"]
    if pos.empty:
        raise ValueError("no player positions on the pitch: check the calibration")
    lo, hi = int(pos["frame"].min()), int(pos["frame"].max())
    seconds = (hi - lo + 1) / fps
    split = None
    if half_time_s is not None:
        split = lo + int(round(half_time_s * fps))
    elif seconds >= 2 * MIN_HALF_S:
        split = lo + (hi - lo + 1) // 2
    if split is not None and not (lo + MIN_HALF_S * fps <= split <= hi - MIN_HALF_S * fps):
        split = None
    raw_pos, raw_ball = pos, ball  # as the camera sees it, for the synced match view
    pos, ball, flipped = normalise(pos, ball, split)

    teams_df = d["teams"]
    keepers = teams_df.loc[teams_df["role"] == "goalkeeper", "track_id"].tolist() if "role" in teams_df else []
    given = None
    if goals is not None:
        given = [actions.Goal(lo + int(round(s * fps)), int(t)) for s, t in goals]
    spotted = spot_actions(raw_pos, raw_ball, fps)
    whole = segment(pos, ball, fps, keepers, given, tuple(score_start), lo, spotted)
    match_goals = whole.get("_actions", {}).get("_goals", given)
    halves = []
    if split is not None:
        for a, b in ((lo, split - 1), (split, hi)):
            p = pos[pos["frame"].between(a, b)]
            bl = ball[ball["frame"].between(a, b)] if ball is not None else None
            halves.append(segment(p, bl, fps, keepers, match_goals, tuple(score_start), lo, spotted))

    kit = summary.get("kit_colours", {})
    names = names or _default_names(kit)
    evs = events_mod.detect(whole, fps, names)
    ins = insights_mod.find(whole, halves, evs, names)

    result = {
        "version": 1,
        "source": {
            "folder": folder.name,
            "detector": summary.get("detector"),
            "weights": summary.get("weights"),
            "frames": int(pos["frame"].nunique()),
            "fps": fps,
            "ball_seen_pct": summary.get("ball_detected_in_frames_pct"),
            "calibration": summary.get("calibration"),
            "shots": summary.get("shot_summary"),
            "note": summary.get("source"),
        },
        "teams": {
            str(t): {"name": names[t], "kit": kit.get(str(t)), "attacks": "left to right" if t == 0 else "right to left"}
            for t in (0, 1)
        },
        "half_time": {
            "split_frame": split,
            "split_s": round((split - lo) / fps, 1) if split is not None else None,
            "flipped": flipped,
        },
        "match": _public(whole),
        "halves": [_public(h) for h in halves],
        "comparison": halves_table(halves) if halves else [],
        "events": evs,
        "insights": ins,
        "heatmaps": overlay.heatmaps(pos),
        "average_positions": average_positions(pos),
        "replay": overlay.replay_json(pos, ball, fps, names=names),
        "live": overlay.live_json(raw_pos, raw_ball, fps, passes=whole.get("passes"), events=evs, actions=whole.get("actions"), shots=summary.get("shots"), spotted=spotted,
                                  keepers=teams_df.loc[teams_df["role"] == "goalkeeper", "track_id"].tolist() if "role" in teams_df else []),
        "pitch_m": [LENGTH, WIDTH],
    }
    result["clips"] = clips_mod.build(result["match"], fps, lo, hi)
    result["report"] = writer_mod.write(result, mode=writer)
    # players are shown as numbers 1 to 99 (numbers.py); texts written with tracker ids say the numbers
    nums = numbers_mod.for_folder(folder)
    result = numbers_mod.relabel(result, nums["numbers"])
    result["numbers"] = nums
    result["numbers_applied"] = True
    result = clean(result)
    path = Path(out) if out else folder / "match.json"
    path.write_text(json.dumps(result, indent=1, default=_json_default, allow_nan=False))
    return result


def clean(o):
    """Plain JSON: NaN and infinity become null, numpy scalars become Python numbers."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _default_names(kit: dict) -> tuple[str, str]:
    return ("Light shirts", "Dark shirts")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def average_positions(pos: pd.DataFrame, min_share: float = 0.2) -> dict:
    """Mean position of each track that was on the pitch for a fair share of the clip."""
    out = {}
    n = pos["frame"].nunique()
    for t in (0, 1):
        g = pos[pos["team"] == t].groupby("track_id").agg(x=("x", "mean"), y=("y", "mean"), frames=("frame", "size"))
        g = g[g["frames"] >= min_share * n].sort_values("frames", ascending=False).head(11)
        out[str(t)] = [
            {"id": int(i), "x": round(float(r.x), 1), "y": round(float(r.y), 1), "frames": int(r.frames)}
            for i, r in g.iterrows()
        ]
    return out


COMPARE = [
    ("Possession %", ("possession_pct",), 1),
    ("Passes completed", ("passing", "completed"), 1),
    ("Pass completion %", ("passing", "completion_pct"), 1),
    ("Progressive passes", ("passing", "progressive"), 1),
    ("Distance per minute (m)", ("m_per_min",), 1),
    ("Sprints", ("sprints",), 1),
    ("Pitch control %", ("pitch_control_pct",), 1),
    ("Defensive line height (m)", ("shape", "out_of_possession", "line_height_m"), 0),
    ("Block length out of possession (m)", ("shape", "out_of_possession", "length_m"), 0),
    ("Width out of possession (m)", ("shape", "out_of_possession", "width_m"), 0),
    ("Gap defence to midfield (m)", ("shape", "out_of_possession", "gap_def_mid_m"), 0),
]


def _get(d: dict, path: tuple):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def halves_table(halves: list[dict]) -> list[dict]:
    """First half against second half, per team, for the measures above."""
    rows = []
    for label, path, _ in COMPARE:
        for t in ("0", "1"):
            a = _get(halves[0]["teams"][t], path)
            b = _get(halves[1]["teams"][t], path)
            change = round(b - a, 1) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
            rows.append({"measure": label, "team": int(t), "first": a, "second": b, "change": change})
    for t in ("0", "1"):
        rows.append(
            {
                "measure": "Formation",
                "team": int(t),
                "first": halves[0]["teams"][t]["formation"],
                "second": halves[1]["teams"][t]["formation"],
                "change": None,
            }
        )
    return rows
