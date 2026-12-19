"""Broadcast video: detect, track and split players into teams (vision extra).

Vendored from BALDCRO (`baldcro.vision`) and extended for TACTIQ AI: your own YOLO weights
as a detector, kit colours and a goalkeeper role per track, and a `ball_px.csv` so the ball
is kept even without a calibration file.

Built on Roboflow's open-source stack: Ultralytics YOLO finds people and the ball,
`trackers` (Roboflow's ByteTrack, which replaced `sv.ByteTrack`) links them across
frames, and Supervision draws the result. Teams are split without labels by clustering
shirt colours (k-means on the torso, pitch-green pixels masked out).

Output per clip:

* `tracks.txt` in MOT format (`frame, id, left, top, width, height, conf, -1, -1, -1`),
  the format SoccerNet tracking and SportsMOT use, so it can be scored against their
  ground truth with `tactiq.vision.tracking.evaluate`;
* `teams.csv` (track id, team, frames seen);
* `annotated.mp4` with ellipses coloured by team, track ids and a marker on the ball;
* with a calibration file (see `calibration.CameraTrack`: named pitch landmarks at one
  keyframe for a fixed camera, or every second or so for a panning one), `pitch.csv` and
  `ball.csv` with positions in metres, and `tactics.json` from `video_tactics.analyse`:
  distance, speed and sprints per track, formations, team shape, possession and transitions.

The detector is any Ultralytics model (YOLO by default, RT-DETR when the weights name says
so, `rtdetr-l.pt`) or a Roboflow hosted model through the `inference` package
(`--detector roboflow`, see `detectors.py`). The football model labels goalkeepers and
referees: referees are left out of the tracks, and goalkeepers are tracked but left out of
the shirt-colour team split.

It runs on CPU (about 5 to 8 frames a second with yolo11n at 1280 px on 4 cores), so it
is an offline module, not part of the Vercel site.
"""

from __future__ import annotations

import configparser
import json
import logging
import os
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import detectors
from .ball import BallPicker
from .ball import on_pitch as ball_on_pitch
from .teams import TeamClassifier, on_pitch, overlapping, torso_colour

log = logging.getLogger(__name__)

LENGTH_M = 105.0
REF_MIN_CROPS, REF_MIN_GAP = 15, 22.0  # a referee: seen for 15+ shirt crops, far from both kits
TEAM_COLOURS = ("#3f9be8", "#ee7333", "#a3a3a3")  # team 0, team 1, unassigned


@dataclass
class VisionConfig:
    weights: str | None = None  # Ultralytics weights; None = $TACTIQ_WEIGHTS, models/best.pt or yolo11n.pt
    imgsz: int = 1280  # players are small in a wide shot, so keep the full width
    conf: float = 0.1  # ByteTrack uses the low-confidence boxes in its second pass
    track_thresh: float = 0.3  # confidence needed to start a new track (lower ones still extend tracks)
    device: str = "cpu"
    warmup_frames: int = 10  # frames of shirt colours collected before fitting the team model
    stacked: bool = True  # the exported video gets the 2D pitch under the broadcast (else a small map in the corner)
    min_grass: float = 0.3  # share of grass under a person's feet; 0 keeps everyone (stewards, bench)
    detector: str = "hybrid"  # "hybrid" (stock YOLO11s people + your weights for roles and the ball), "yolo" (weights above), "roboflow" or "blobs" (synthetic)
    roboflow_model: str = detectors.ROBOFLOW_MODEL


# --------------------------------------------------------------------------- frames


def open_source(source: str | Path) -> tuple[Iterator[np.ndarray], float, int]:
    """Frames, frame rate and frame count for a video file or a MOT image folder.

    A MOT/SoccerNet/SportsMOT sequence folder (with `img1/` and `seqinfo.ini`) or any
    folder of images is read in name order.
    """
    import cv2

    source = Path(source)
    if source.is_dir():
        folder = source / "img1" if (source / "img1").is_dir() else source
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        fps = 25.0
        ini = source / "seqinfo.ini"
        if ini.exists():
            cp = configparser.ConfigParser()
            cp.read(ini)
            fps = float(cp["Sequence"].get("frameRate", fps))
        return (cv2.imread(str(p)) for p in files), fps, len(files)

    import supervision as sv

    info = sv.VideoInfo.from_video_path(str(source))
    return sv.get_video_frames_generator(str(source)), float(info.fps), int(info.total_frames or 0)


# --------------------------------------------------------------------------- pitch


def PitchHomography(image_pts, pitch_pts):  # noqa: N802 - kept for older calibration files and code
    """A fixed camera: one keyframe of a `calibration.CameraTrack`."""
    from .calibration import CameraTrack

    cam = CameraTrack()
    cam.add(0, image_pts, pitch_pts, ransac=False)
    return _FixedCamera(cam)


class _FixedCamera:
    def __init__(self, cam):
        self.cam = cam

    def to_pitch(self, points: np.ndarray) -> np.ndarray:
        return self.cam.to_pitch(0, points)


# --------------------------------------------------------------------------- tracking


PITCH_MARGIN = 1.5  # metres outside the lines where a person still counts as on the pitch


def _write_plain(frame, out: Path, fps: float, sink, stacked_sink, stack: bool, note: str):
    """A frame with no tactical view: written to the videos as it is, with the 2D pitch dimmed
    under it and the reason on it. Opens the sinks on the first frame, like `track` does."""
    import supervision as sv

    from .overlay import pitch_panel

    h, w = frame.shape[:2]
    if sink is None:
        if stack:
            ph = pitch_panel(w, np.empty((0, 2)), np.empty(0, int)).shape[0]
            stacked_sink = sv.VideoSink(str(out / "match-view.mp4"), sv.VideoInfo(width=w, height=h + ph, fps=fps), codec="mp4v")
            stacked_sink.__enter__()
        sink = sv.VideoSink(str(out / "annotated.mp4"), sv.VideoInfo(width=w, height=h, fps=fps), codec="mp4v")
        sink.__enter__()
    if stacked_sink is not None:
        stacked_sink.write_frame(np.vstack([frame, pitch_panel(w, np.empty((0, 2)), np.empty(0, int), note=note)]))
    sink.write_frame(frame)
    return sink, stacked_sink


def _render_videos(source, out: Path, fps: float, draws: dict, final: dict, keepers: set, referees: set, votes, last: int,
                   minimap: bool, stack: bool) -> int:
    """Write annotated.mp4 (and match-view.mp4 with the 2D pitch under it) from a second read of
    the clip, with each track in its final team: a goalkeeper in the team whose goal he guards,
    grey only for a referee or a track never read as either kit. Returns the player boxes drawn and how many were grey."""
    import supervision as sv

    from .overlay import draw_minimap, pitch_panel

    palette = sv.ColorPalette.from_hex(list(TEAM_COLOURS))
    ellipse = sv.EllipseAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, thickness=2)
    label = sv.LabelAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, text_scale=0.35,
                              text_padding=3, text_position=sv.Position.BOTTOM_CENTER)
    triangle = sv.TriangleAnnotator(color=sv.Color.from_hex("#facc15"), base=16, height=14)
    frames, _, _ = open_source(source)
    sink = stacked_sink = None
    boxes = grey = 0
    try:
        for n, frame in enumerate(frames, start=1):
            if n > last:
                break
            d = draws.get(n)
            if d is None or isinstance(d, str):
                sink, stacked_sink = _write_plain(frame, out, fps, sink, stacked_sink, stack, d or "")
                continue
            xyxy, tids, now, feet_m, ball_box, ball_m, trail = d
            team = np.array([final.get(int(t), 2) for t in tids], dtype=int)
            # a track the final vote never saw (all its shirts covered) keeps the kit read in the frame
            no_vote = np.array([final.get(int(t), 2) == 2 and int(t) not in keepers | referees and not votes.get(int(t))
                                for t in tids], dtype=bool)
            team[no_vote] = now[no_vote] if len(now) else team[no_vote]
            boxes += len(tids)
            grey += int(((team == 2) & ~np.isin(tids, list(keepers | referees))).sum())
            if sink is None:
                h, w = frame.shape[:2]
                if stack:
                    ph = pitch_panel(w, np.empty((0, 2)), np.empty(0, int)).shape[0]
                    stacked_sink = sv.VideoSink(str(out / "match-view.mp4"), sv.VideoInfo(width=w, height=h + ph, fps=fps), codec="mp4v")
                    stacked_sink.__enter__()
                sink = sv.VideoSink(str(out / "annotated.mp4"), sv.VideoInfo(width=w, height=h, fps=fps), codec="mp4v")
                sink.__enter__()
            shown = sv.Detections(xyxy=xyxy.reshape(-1, 4), class_id=team, tracker_id=tids)
            canvas = ellipse.annotate(frame.copy(), shown)
            canvas = label.annotate(canvas, shown, labels=[("GK " if int(t) in keepers else "REF " if int(t) in referees else "#") + str(int(t) % 100000) for t in tids])
            if ball_box is not None:
                canvas = triangle.annotate(canvas, sv.Detections(xyxy=ball_box.reshape(1, 4), class_id=np.zeros(1, int)))
            on_pitch = team if len(feet_m) else np.empty(0, int)
            if stack:
                panel = pitch_panel(canvas.shape[1], feet_m, on_pitch,
                                    ids=[int(t) % 100000 for t in tids] if len(feet_m) else [], ball=ball_m, trail=trail)
                stacked_sink.write_frame(np.vstack([canvas, panel]))
            elif minimap:
                canvas = draw_minimap(canvas, feet_m, on_pitch, ball_m)
            sink.write_frame(canvas)
    finally:
        for s in (sink, stacked_sink):
            if s is not None:
                s.__exit__(None, None, None)
    return boxes, grey


def write_mot(rows: list[tuple], path: Path) -> None:
    with open(path, "w") as f:
        for frame, tid, x1, y1, x2, y2, conf in rows:
            f.write(f"{frame},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1\n")


def track(
    source: str | Path,
    out: str | Path,
    cfg: VisionConfig | None = None,
    max_frames: int | None = None,
    video: bool = True,
    homography: str | Path | None = None,
    labels=None,
    minimap: bool = False,
    progress=None,
) -> dict:
    """Detect, track and split teams on one clip; write MOT tracks, teams and a video.

    `labels` (a `match_video.DraftLabels`) saves every Nth frame and its boxes as draft
    labels. `minimap` draws player positions on a small pitch in the video (needs `homography`).
    """
    import time

    import supervision as sv
    from trackers import ByteTrackTracker

    from .calibration import CameraTrack

    cfg = cfg or VisionConfig()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames, fps, total = open_source(source)
    detector = detectors.make(
        cfg.detector, cfg.weights, cfg.imgsz, cfg.conf, cfg.device, model_id=cfg.roboflow_model
    )
    tracker = ByteTrackTracker(frame_rate=fps, track_activation_threshold=cfg.track_thresh)
    pitch = CameraTrack.from_json(homography) if homography else None
    # a broadcast cuts between cameras: tracks start afresh in every shot (a player in the next
    # shot is a new track), and close-ups, crowd shots and replays are not tracked at all
    shot_list = pitch.shots if pitch is not None else []
    shot_starts = {sh.start: i for i, sh in enumerate(shot_list)}
    id_base = 0
    notes = {"close": "No tactical view: close-up", "other": "No tactical view: other camera",
             "replay": "Replay: not counted", "wide": "No tactical view: pitch not found"}
    ball_rows: list[tuple] = []
    ball_px: list[tuple] = []
    flow = None
    if pitch is not None and os.environ.get("TACTIQ_FLOW", "1") != "0":
        from .flow import CameraFlow

        flow = CameraFlow(pitch)
    picker = BallPicker(fps)  # in metres, when the camera is known
    picker_px = None  # in pixels, when it isn't
    spare_balls = 0

    # a model with its own referee and goalkeeper classes keeps them out of the split: 2 clusters
    has_roles = {detectors.REFEREE, detectors.GOALKEEPER} <= set(getattr(detector, "kinds", {}).values())
    teams = TeamClassifier(clusters=2 if has_roles else 3)
    warm: list[np.ndarray] = []
    votes: dict[int, Counter] = defaultdict(Counter)
    track_colours: dict[int, list] = defaultdict(list)
    colour_seen: Counter = Counter()
    sample_rng = np.random.default_rng(0)
    refit_at = 20
    # a track whose shirt colour turns to the other team for a second or more has swapped
    # identity with another player (two tracks crossing): from there it continues under a new id
    out_id: dict[int, int] = {}
    next_split = 0
    recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(5, int(round(fps)))))
    splits = 0
    grey_count = [0, 0]
    grey_why: Counter = Counter()
    split_on = os.environ.get("TACTIQ_ID_SPLIT", "1") != "0"
    keeper_votes: Counter = Counter()
    referee_votes: Counter = Counter()
    seen: Counter = Counter()
    rows: list[tuple] = []
    positions: list[tuple] = []
    ball_frames = 0
    referee_boxes = 0
    trail: deque = deque(maxlen=max(2, int(round(fps))))  # the ball over the last second

    draws: dict = {}  # per frame: what to draw, or the note for a frame with no tactical view
    started = time.perf_counter()
    n = 0
    for n, frame in enumerate(frames, start=1):
        if max_frames and n > max_frames:
            n -= 1
            break
        if progress is not None and n % 25 == 0:
            progress(n, min(total, max_frames) if max_frames and total else total)
        if n in shot_starts and n > 1:
            tracker = ByteTrackTracker(frame_rate=fps, track_activation_threshold=cfg.track_thresh)
            id_base = 100000 * shot_starts[n]
            trail.clear()
            picker.reset()
            if picker_px is not None:
                picker_px.reset()
            if flow is not None:
                flow.reset()
        if pitch is not None and shot_list and not pitch.tactical(n):
            if flow is not None:
                flow.reset()
            if video:
                si = pitch.shot_index(n)
                draws[n] = notes.get(shot_list[si].kind if si >= 0 else "other", notes["other"])
            continue
        boxes = detector(frame)
        if labels is not None:
            labels.add(n, frame, boxes)
        referee_boxes += int((boxes.kind == detectors.REFEREE).sum())
        on = boxes[np.isin(boxes.kind, [detectors.PLAYER, detectors.GOALKEEPER, detectors.REFEREE])]
        if flow is not None:  # follow the pan or zoom since the last frame, people masked out
            flow.step(frame, n, on.xyxy)
        # referees are tracked too, so a referee the role model misses in some frames is still
        # known as one by his track, and drawn grey rather than in a team's colour
        on = boxes[np.isin(boxes.kind, [detectors.PLAYER, detectors.GOALKEEPER, detectors.REFEREE])]
        people = sv.Detections(xyxy=on.xyxy.reshape(-1, 4), confidence=on.confidence, class_id=on.kind)
        keep = on_pitch(frame, people.xyxy, cfg.min_grass)
        if pitch is not None and len(people):
            # with the camera known, people whose feet land off the pitch (crowd, stewards, the
            # bench) are dropped before tracking, so they never reach the team split
            feet_px = np.c_[(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]]
            on = pitch.to_pitch(n, feet_px)
            if on is not None:
                on = np.asarray(on, float).reshape(-1, 2)
                keep &= (on[:, 0] > -PITCH_MARGIN) & (on[:, 0] < 105 + PITCH_MARGIN) & (on[:, 1] > -PITCH_MARGIN) & (on[:, 1] < 68 + PITCH_MARGIN)
        people = tracker.update(people[keep])
        b = boxes[boxes.kind == detectors.BALL]
        balls = sv.Detections(xyxy=b.xyxy.reshape(-1, 4), confidence=b.confidence, class_id=b.kind)
        people = people[people.tracker_id >= 0] if people.tracker_id is not None else people
        if id_base and people.tracker_id is not None and len(people):
            people.tracker_id = people.tracker_id + id_base
        if people.tracker_id is not None and len(people):
            people.tracker_id = np.array([out_id.get(int(t), int(t)) for t in people.tracker_id])

        # goalkeepers wear their own colours, so they stay out of the team split
        keeper = (
            people.class_id == detectors.GOALKEEPER
            if people.class_id is not None
            else np.zeros(len(people), bool)
        )
        covered = overlapping(people.xyxy)
        colours = [None if k or c else torso_colour(frame, bb) for bb, k, c in zip(people.xyxy, keeper, covered, strict=True)]
        # a sample of each track's shirt colours over its whole life (not only its first frames),
        # so the final vote sees all of it
        for c, tid in zip(colours, people.tracker_id, strict=True):
            if c is None:
                continue
            tc = track_colours[int(tid)]
            colour_seen[int(tid)] += 1
            if len(tc) < 200:
                tc.append(c)
            else:
                j = int(sample_rng.integers(colour_seen[int(tid)]))
                if j < 200:
                    tc[j] = c
        if len(warm) < 6000:
            warm.extend(c for c in colours if c is not None)
        # fit the shirt colours early for the video, then again as more players are seen: a fit
        # on the first second alone can mistake a goalkeeper and a referee for a team
        if (teams.model is None and n >= cfg.warmup_frames and len(warm) >= 20) or (teams.model is not None and len(warm) >= 2 * refit_at and len(warm) < 6000):
            teams.fit(np.array(warm))
            refit_at = len(warm)
            # a new fit can number the clusters differently: every track votes again with all its colours
            votes = defaultdict(Counter)
            for tid, cols in track_colours.items():
                votes[tid].update(int(t) for t in teams.predict(np.array(cols)))
        elif teams.model is not None:
            ok = [i for i, c in enumerate(colours) if c is not None]
            if ok:
                for i, t in zip(ok, teams.predict(np.array([colours[i] for i in ok])), strict=True):
                    tid, t = int(people.tracker_id[i]), int(t)
                    v, r = votes[tid], recent[tid]
                    r.append(t)
                    mine = max(v, key=v.get) if v else None
                    if (split_on and mine in (0, 1) and t in (0, 1) and t != mine and v[mine] >= 2 * r.maxlen and len(r) == r.maxlen
                            and sum(x == t for x in r) >= 0.8 * len(r)):
                        # a swap: the rest of this track is someone else
                        next_split += 1
                        new = 10_000_000 + next_split
                        src = [k for k, val in out_id.items() if val == tid]
                        for k in src or [tid]:
                            out_id[k] = new
                        people.tracker_id[i] = new
                        votes[new] = Counter(r)
                        recent[new] = deque(r, maxlen=r.maxlen)
                        track_colours[new] = []  # only colours seen after the swap
                        splits += 1
                        continue
                    v[t] += 1

        team_now = np.array([_team_of(votes.get(int(t))) for t in people.tracker_id], dtype=int)
        if teams.model is not None:
            # a track with no vote yet (new, or every crop so far covered by someone) still gets the
            # nearer kit from this frame's shirt, read even if partly covered; only for the picture,
            # it does not vote
            for j in np.flatnonzero((team_now == 2) & ~keeper):
                if votes.get(int(people.tracker_id[j])):
                    continue  # a real third-colour track (referee or other): stays grey
                c = colours[j] if colours[j] is not None else torso_colour(frame, people.xyxy[j])
                if c is not None:
                    team_now[j] = int(teams.nearest_team(c)[0])
        for tn, k in zip(team_now, keeper, strict=True):  # grey (no team) share, goalkeepers aside
            if not k:
                grey_count[0] += int(tn not in (0, 1))
                grey_count[1] += 1
                why = "no_vote" if tn == 2 and teams.model is not None else "other"
                grey_why[why] += int(tn not in (0, 1))
        for box, tid, conf, k in zip(people.xyxy, people.tracker_id, people.confidence, keeper, strict=True):
            rows.append((n, int(tid), *map(float, box), float(conf)))
            seen[int(tid)] += 1
            keeper_votes[int(tid)] += int(k)
        if people.class_id is not None:
            for tid, cid in zip(people.tracker_id, people.class_id, strict=True):
                referee_votes[int(tid)] += int(cid == detectors.REFEREE)
        feet_m = np.empty((0, 2))
        ball_m = None
        if pitch is not None and len(people):
            feet = np.c_[(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]]
            got = pitch.to_pitch(n, feet)
            feet_m = np.asarray(got, float).reshape(-1, 2) if got is not None else np.empty((0, 2))
            for tid, (x, y) in zip(people.tracker_id if got is not None else [], feet_m, strict=True):
                positions.append((n, int(tid), float(x), float(y)))
        # one match ball: spare balls off the pitch are dropped, and the ball is followed by its motion
        bi = None
        if len(balls):
            bpx = np.c_[(balls.xyxy[:, 0] + balls.xyxy[:, 2]) / 2, balls.xyxy[:, 3]]
            got = pitch.to_pitch(n, bpx) if pitch is not None else None
            if got is not None:
                bm = np.asarray(got, float).reshape(-1, 2)
                inside = np.flatnonzero(ball_on_pitch(bm))
                spare_balls += len(balls) - len(inside)
                j = picker.pick(bm[inside], balls.confidence[inside], feet_m) if len(inside) else picker.pick([])
                if j is not None:
                    bi = int(inside[j])
                    ball_m = bm[bi]
                    ball_rows.append((n, float(ball_m[0]), float(ball_m[1])))
            else:
                if picker_px is None:
                    picker_px = BallPicker(fps, scale=LENGTH_M / max(frame.shape[1], 1) * 1.5)
                fpx = np.c_[(people.xyxy[:, 0] + people.xyxy[:, 2]) / 2, people.xyxy[:, 3]] if len(people) else None
                bi = picker_px.pick(bpx, balls.confidence, fpx)
            if bi is not None:
                ball_px.append((n, float(bpx[bi, 0]), float(bpx[bi, 1]), float(balls.confidence[bi])))
        else:
            picker.pick([])
            if picker_px is not None:
                picker_px.pick([])
        ball_frames += int(bi is not None)

        if pitch is not None:
            trail.append(ball_m)
        if video:
            # drawn after the final team vote, so every player shows his final kit, from frame one
            draws[n] = (people.xyxy.copy(), np.array(people.tracker_id, int), team_now.copy(), feet_m.copy(),
                        balls.xyxy[bi].copy() if bi is not None else None, ball_m, list(trail))
    elapsed = time.perf_counter() - started

    if len(warm) >= 20:
        # the final split uses every shirt seen, then each track votes with all its own colours
        teams.fit(np.array(warm))
        votes = defaultdict(Counter)
        for tid, cols in track_colours.items():
            votes[tid].update(int(t) for t in teams.predict(np.array(cols)))
    # how often a frame's shirt colour disagrees with its track's team: wrong-team frames, or ID swaps
    tot = sum(sum(v.values()) for v in votes.values())
    off = sum(sum(v.values()) - max(v.values()) for v in votes.values() if v)
    team_disagreement = round(100 * off / tot, 1) if tot else None
    write_mot(rows, out / "tracks.txt")
    team_rows = [(tid, _team_of(votes.get(tid)), seen[tid]) for tid in sorted(seen)]
    role = {tid: "goalkeeper" if keeper_votes[tid] > seen[tid] / 2 else "player" for tid in seen}
    # a referee: the role model calls him one often enough AND his shirt is not one of the kits (the
    # model also calls yellow-shirted players referees, so its word alone would grey out a team)
    for tid in seen:
        v = votes.get(tid) or Counter()
        top_kit = max(v.get(0, 0), v.get(1, 0))
        if referee_votes[tid] >= 0.3 * seen[tid] and top_kit < 0.6 * max(sum(v.values()), 1):
            role[tid] = "referee"
    # referees wear a colour apart from both teams: a track whose shirt stays far from both kits over
    # its whole life is a referee (or, standing in a penalty area, a goalkeeper: see below). At most
    # three per camera shot (referee and linesmen), the furthest first
    by_tid: dict = defaultdict(list)
    for _, tid, x, y in positions:
        by_tid[tid].append((x, y))

    def in_box(tid) -> bool:
        xy = np.array(by_tid.get(tid, []), float).reshape(-1, 2)
        if len(xy) < 5:
            return False
        box = ((xy[:, 0] < 16.5) | (xy[:, 0] > 105 - 16.5)) & (np.abs(xy[:, 1] - 34) < 20.16)
        return bool(box.mean() > 0.6)

    kit_gaps: dict = {}
    if teams.model is not None:
        gap = {tid: teams.kit_gap(np.array(cols)) for tid, cols in track_colours.items()
               if len(cols) >= REF_MIN_CROPS and role.get(tid) == "player"}
        if len(gap) >= 6:
            g = np.array(list(gap.values()))
            med = float(np.median(g))
            cut = max(REF_MIN_GAP, med + 4 * float(np.median(np.abs(g - med))))
            per_shot: Counter = Counter()
            for tid, d in sorted(gap.items(), key=lambda kv: -kv[1]):
                if d < cut:
                    break
                kit_gaps[tid] = round(d, 1)
                if in_box(tid):
                    role[tid] = "goalkeeper"
                elif per_shot[tid // 100000] < 3:
                    role[tid] = "referee"
                    per_shot[tid // 100000] += 1
    # referees are in no team; a keeper found by his colour gets the team whose goal he guards
    team_rows = [(tid, 2 if role[tid] == "referee" or tid in kit_gaps else tm, c) for tid, tm, c in team_rows]
    # a track in neither kit that stands in a penalty area is the goalkeeper the detector didn't
    # label (keepers wear their own colours): marked so, the analysis gives it the team whose
    # goal it guards, and it is not shown grey
    for tid, tm, _ in team_rows:
        if tm == 2 and role.get(tid) == "player" and in_box(tid):
            role[tid] = "goalkeeper"
    if video:
        final = {tid: tm for tid, tm, _ in team_rows}
        keepers = [t for t, r in role.items() if r == "goalkeeper"]
        if keepers and positions:
            import pandas as pd

            from .teams import assign_goalkeepers

            pos = pd.DataFrame(positions, columns=["frame", "track_id", "x", "y"])
            pos["team"] = pos["track_id"].map(final).fillna(2).astype(int)
            final.update(assign_goalkeepers(pos, keepers))
        keeper_set = set(keepers)
        n_vid, grey_final = _render_videos(source, out, fps, draws, final, keeper_set,
                                           {t for t, r in role.items() if r == "referee"}, votes, n, minimap and pitch is not None,
                               minimap and pitch is not None and cfg.stacked)
        grey_final_pct = round(100 * grey_final / max(n_vid, 1), 1)
    else:
        grey_final_pct = None
    with open(out / "teams.csv", "w") as f:
        f.write("track_id,team,frames,role\n")
        f.writelines(f"{t},{tm},{c},{role[t]}\n" for t, tm, c in team_rows)
    with open(out / "ball_px.csv", "w") as f:
        f.write("frame,x_px,y_px,conf\n")
        f.writelines(f"{a},{x:.1f},{y:.1f},{c:.3f}\n" for a, x, y, c in ball_px)
    if positions:
        with open(out / "pitch.csv", "w") as f:
            f.write("frame,track_id,x_m,y_m\n")
            f.writelines(f"{a},{b},{x:.2f},{y:.2f}\n" for a, b, x, y in positions)
        with open(out / "ball.csv", "w") as f:
            f.write("frame,x_m,y_m\n")
            f.writelines(f"{a},{x:.2f},{y:.2f}\n" for a, x, y in ball_rows)

    long_tracks = [r for r in team_rows if r[2] >= fps]  # seen for at least a second
    summary = {
        "source": str(source),
        "frames": n,
        "frame_rate": fps,
        "seconds_per_frame": round(elapsed / max(n, 1), 3),
        "tracks": len(seen),
        "tracks_over_1s": len(long_tracks),
        "players_per_team": dict(Counter(_team_name(t) for _, t, _ in long_tracks)),
        "ball_detected_in_frames_pct": round(100 * ball_frames / max(n, 1), 1),
        "referee_labelled_boxes": referee_boxes,
        "spare_balls_left_out": spare_balls,
        "team_disagreement_pct": team_disagreement,
        "tracks_split_after_id_swap": splits,
        "grey_player_frames_pct": round(100 * grey_count[0] / max(grey_count[1], 1), 1),
        "grey_final_frames_pct": grey_final_pct,
        "ball_track_restarts": picker.switches,
        "still_balls_dropped": picker.dropped_still,
        **(flow.summary() if flow is not None else {}),
        "kit_colours": {str(k): v for k, v in teams.kit_hex().items()},
        "goalkeeper_tracks": sorted(t for t, r in role.items() if r == "goalkeeper"),
        "referee_tracks": sorted(t for t, r in role.items() if r == "referee"),
        "apart_from_both_kits": {str(k): v for k, v in kit_gaps.items()},
        **detectors.summary(detector),
        "config": asdict(cfg),
    }
    if shot_list:
        from .shots import summary as shot_summary
        from .shots import to_json as shots_json

        summary["shots"] = shots_json(shot_list)
        summary["shot_summary"] = shot_summary(shot_list, fps)
    if positions:
        summary["calibration"] = pitch.summary()
        summary["tactics"] = tactics_from_folder(out, fps)["summary"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def tactics_from_folder(folder: str | Path, fps: float | None = None) -> dict:
    """Run `video_tactics.analyse` on a folder written by `track` (pitch.csv, teams.csv,
    ball.csv) and save `tactics.json`. Unassigned tracks (referees, staff) are left out of
    team metrics."""
    import pandas as pd

    from ..tactics import metrics as video_tactics

    folder = Path(folder)
    if fps is None:
        fps = json.loads((folder / "summary.json").read_text()).get("frame_rate", 25.0)
    pos = pd.read_csv(folder / "pitch.csv").rename(columns={"x_m": "x", "y_m": "y"})
    teams = pd.read_csv(folder / "teams.csv")
    pos = pos.merge(teams[["track_id", "team"]], on="track_id", how="left")
    pos["team"] = pos["team"].where(pos["team"].isin([0, 1]), -1).astype(int)
    pos = pos[video_tactics.in_bounds(pos["x"].to_numpy(), pos["y"].to_numpy())]
    pos = with_goalkeepers(pos, teams)
    ball = None
    if (folder / "ball.csv").exists():
        ball = pd.read_csv(folder / "ball.csv").rename(columns={"x_m": "x", "y_m": "y"})
        frames = pd.DataFrame({"frame": range(int(pos["frame"].min()), int(pos["frame"].max()) + 1)})
        ball = frames.merge(ball, on="frame", how="left")
    res = video_tactics.analyse(pos, fps, ball)
    res["summary"] = {
        k: res[k]
        for k in ("seconds", "team0_formation", "team1_formation", "possession_pct", "counters")
        if k in res
    }
    (folder / "tactics.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def with_goalkeepers(pos, teams):
    """Give goalkeeper tracks (left out of the colour split) the team whose end they guard."""
    from .teams import assign_goalkeepers

    if "role" not in teams:
        return pos
    keepers = teams.loc[teams["role"] == "goalkeeper", "track_id"].tolist()
    mapping = assign_goalkeepers(pos, keepers)
    if mapping:
        pos = pos.copy()
        hit = pos["track_id"].isin(list(mapping))
        pos.loc[hit, "team"] = pos.loc[hit, "track_id"].map(mapping).astype(int)
    return pos


def _majority(c: Counter | None) -> int:
    return c.most_common(1)[0][0] if c else 2


def _team_of(c: Counter | None) -> int:
    """A track's team from its shirt votes: the bigger of the two kits whenever they hold at least
    30% of its votes, so a player whose shirt is sometimes read as the third colour (shade, a
    crowded crop) is not left grey; "unassigned" (2) only for a track that is mostly the third
    colour (a referee or staff) or has no vote at all."""
    if not c:
        return 2
    n01 = c.get(0, 0) + c.get(1, 0)
    if n01 >= 0.3 * sum(c.values()):
        return 0 if c.get(0, 0) >= c.get(1, 0) else 1
    return 2


def _team_name(t: int) -> str:
    return {0: "team_light", 1: "team_dark"}.get(t, "unassigned")


# --------------------------------------------------------------------------- evaluation


def evaluate(gt: str | Path, pred: str | Path) -> dict:
    """CLEAR (MOTA), Identity (IDF1) and HOTA against MOT ground truth.

    Uses Roboflow `trackers`' TrackEval-compatible scorer. SoccerNet tracking and
    SportsMOT ground truth are both in this format.
    """
    from trackers.eval import evaluate_mot_sequence

    r = evaluate_mot_sequence(gt, pred, metrics=["CLEAR", "HOTA", "Identity"])
    return {
        "sequence": r.sequence,
        "MOTA": round(float(r.CLEAR.MOTA) * 100, 1),
        "IDF1": round(float(r.Identity.IDF1) * 100, 1),
        "HOTA": round(float(r.HOTA.HOTA) * 100, 1),
        "IDSW": int(r.CLEAR.IDSW),
    }
