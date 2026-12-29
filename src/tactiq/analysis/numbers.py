"""Display numbers for tracked players: 1 to 99, never shared by two players at the same time.

The tracker's ids grow without limit: it starts again after every camera cut (100000 x the shot
number is added) and an id swap starts a new track (10,000,000 is added). Those ids stay the
keys everywhere (saved drawings, tags, links), and only what is shown changes: each track gets a
number from 1 to 99 for the whole time it is tracked.

How numbers are given out: tracks in the order they appear. A track takes the number that has
been free longest, and only one that has been free for at least 2 seconds, so two players in
view never share a number and a number is not handed to a new player the moment another one
leaves. The first 99 tracks get 1 to 99; after that numbers are reused, at different moments.
A number is a track, not a shirt: the same player after a cut is a new track with its own
number, because the tracker cannot tell it is the same player.

Saved analyses get their numbers from the tracking files when the dashboard opens them; texts
written with the old ids ("#100007 to #100012") are rewritten to the numbers on the way out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_NUMBER = 99
GAP_S = 2.0
VERSION = 1


def assign(spans: dict[int, tuple[int, int]], fps: float, skip: set[int] | None = None) -> dict[int, int]:
    """Track id -> number from 1 to 99. `spans` are each track's first and last frame."""
    skip = skip or set()
    gap = GAP_S * fps
    last_end = [-np.inf] * (MAX_NUMBER + 1)  # index 0 unused
    out: dict[int, int] = {}
    for tid, (a, b) in sorted(spans.items(), key=lambda kv: (kv[1][0], kv[0])):
        if tid in skip:
            continue
        free = [n for n in range(1, MAX_NUMBER + 1) if last_end[n] + gap < a]
        if not free:  # over 99 tracks within 2 s of each other: drop the 2 s rule
            free = [n for n in range(1, MAX_NUMBER + 1) if last_end[n] < a]
        if not free:  # more than 99 at once: cannot happen with 22 players and staff
            free = list(range(1, MAX_NUMBER + 1))
        n = min(free, key=lambda k: (last_end[k], k))
        out[int(tid)] = n
        last_end[n] = max(last_end[n], b)
    return out


def spans_of(folder: Path) -> tuple[dict[int, tuple[int, int]], float]:
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    fps = float(summary.get("frame_rate", 25.0))
    if (folder / "tracks.txt").exists():
        df = pd.read_csv(folder / "tracks.txt", header=None, usecols=[0, 1], names=["frame", "track_id"])
    elif (folder / "pitch.csv").exists():
        df = pd.read_csv(folder / "pitch.csv", usecols=["frame", "track_id"])
    else:
        return {}, fps
    g = df.groupby("track_id")["frame"].agg(["min", "max"])
    return {int(t): (int(r["min"]), int(r["max"])) for t, r in g.iterrows()}, fps


def for_folder(folder: str | Path) -> dict:
    """{"numbers": {track id: number}, "spans": {track id: [first s, last s]}, "reused": [...]},
    saved as `numbers.json` and rebuilt when the tracking is newer."""
    folder = Path(folder)
    path = folder / "numbers.json"
    src = [folder / n for n in ("tracks.txt", "pitch.csv", "teams.csv") if (folder / n).exists()]
    newest = max((p.stat().st_mtime for p in src), default=0)
    if path.exists() and path.stat().st_mtime >= newest:
        try:
            data = json.loads(path.read_text())
            if data.get("version") == VERSION:
                return data
        except ValueError:
            pass
    spans, fps = spans_of(folder)
    referees: set[int] = set()
    if (folder / "teams.csv").exists():
        t = pd.read_csv(folder / "teams.csv")
        if "role" in t:
            referees = {int(x) for x in t.loc[t["role"] == "referee", "track_id"]}
    nums = assign(spans, fps, referees)
    count: dict[int, int] = {}
    for n in nums.values():
        count[n] = count.get(n, 0) + 1
    data = {
        "version": VERSION,
        "numbers": {str(k): v for k, v in nums.items()},
        "spans": {str(k): [round((a - 1) / fps, 1), round((b - 1) / fps, 1)] for k, (a, b) in spans.items() if k in nums},
        "reused": sorted(n for n, c in count.items() if c > 1),
        "referees": sorted(referees),
    }
    try:
        path.write_text(json.dumps(data, separators=(",", ":")))
    except OSError:
        pass
    return data


_HASH = re.compile(r"#(\d+)")
_TRACK = re.compile(r"\b([Tt])racks? (\d+)(?: and (\d+))?")
_KEEP_KEYS = {"id", "clip_id", "type", "kind", "label", "group", "source", "folder", "weights", "detector"}


def relabel(obj, numbers: dict, _key: str | None = None):
    """Texts with tracker ids ("#100012", "track 100012") rewritten with display numbers. Only
    ids the numbering knows change; ids, keys and numbers are left alone."""
    nums = {int(k): int(v) for k, v in numbers.items()}

    def text(s: str) -> str:
        s = _HASH.sub(lambda m: f"#{nums[int(m.group(1))]}" if int(m.group(1)) in nums else m.group(0), s)

        def track(m):
            a, b = int(m.group(2)), m.group(3)
            if a not in nums or (b is not None and int(b) not in nums):
                return m.group(0)
            word = "Player" if m.group(1) == "T" else "player"
            return f"{word}s #{nums[a]} and #{nums[int(b)]}" if b is not None else f"{word} #{nums[a]}"

        return _TRACK.sub(track, s)

    def walk(o, key=None):
        if isinstance(o, str):
            return o if key in _KEEP_KEYS else text(o)
        if isinstance(o, dict):
            return {k: walk(v, k) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, key) for v in o]
        return o

    return walk(obj, _key)


def display(numbers: dict | None, tid) -> str:
    """The number to show for a track id (the id itself when there is no numbering)."""
    if tid is None:
        return ""
    if numbers:
        n = (numbers.get("numbers") or numbers).get(str(int(tid)))
        if n is not None:
            return str(n)
    return str(int(tid) % 100)
