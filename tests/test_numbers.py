"""Display numbers 1 to 99 for tracked players, whatever the tracker's ids."""

import json

import pandas as pd

from tactiq.analysis import numbers

from test_tagging import _match, client  # noqa: F401  (fixture)


def _many_shots(shots=20, per_shot=22, length=200):
    """Each shot starts the tracker again: ids 1..22 plus 100000 x the shot number, as the
    real tracker writes them. 20 shots of 22 players is 440 tracks."""
    spans = {}
    for s in range(shots):
        a = 1 + s * length
        for p in range(1, per_shot + 1):
            # players come and go a little inside the shot
            spans[p + 100000 * s] = (a + (p % 5) * 3, a + length - 1 - (p % 3) * 4)
    return spans


def _overlap(x, y):
    return x[0] <= y[1] and y[0] <= x[1]


def test_numbers_stay_under_100_and_are_never_shared_at_once():
    spans = _many_shots()
    fps = 25.0
    nums = numbers.assign(spans, fps)
    assert len(nums) == len(spans) > 99
    assert set(nums.values()) <= set(range(1, 100))
    by_n = {}
    for t, n in nums.items():
        by_n.setdefault(n, []).append(t)
    for n, ts in by_n.items():
        ts.sort(key=lambda t: spans[t][0])
        for a, b in zip(ts, ts[1:]):
            assert not _overlap(spans[a], spans[b]), f"#{n} shared at once"
            assert spans[b][0] - spans[a][1] > 2.0 * fps, f"#{n} handed on within 2 s"
    # the first 99 tracks to appear get 99 different numbers
    first = sorted(spans, key=lambda t: (spans[t][0], t))[:99]
    assert len({nums[t] for t in first}) == 99


def test_without_the_2s_room_numbers_are_still_unique_at_once():
    """99 players at once, then 99 new ones straight after: the 2 s rule cannot hold, the
    no-two-at-once rule still does."""
    spans = {i: (1, 50) for i in range(1, 100)}
    spans.update({1000 + i: (51, 100) for i in range(1, 100)})
    nums = numbers.assign(spans, 25.0)
    assert sorted(nums[i] for i in range(1, 100)) == list(range(1, 100))
    assert sorted(nums[1000 + i] for i in range(1, 100)) == list(range(1, 100))


def test_referees_get_no_number():
    nums = numbers.assign({1: (1, 10), 2: (1, 10), 3: (1, 10)}, 25.0, skip={2})
    assert 2 not in nums and sorted(nums.values()) == [1, 2]


def test_texts_are_rewritten_ids_are_not():
    nums = {"100007": 4, "100012": 9}
    obj = {
        "id": "pass-100007",
        "label": "#100007",
        "text": "#100007 to #100012, then track 100012 and track 5",
        "note": "Tracks 100007 and 100012 swapped",
        "clips": [{"title": "Shot by #100012", "players": [100012]}],
        "count": 100007,
    }
    out = numbers.relabel(obj, nums)
    assert out["id"] == "pass-100007" and out["label"] == "#100007"
    assert out["text"] == "#4 to #9, then player #9 and track 5"
    assert out["note"] == "Players #4 and #9 swapped"
    assert out["clips"][0]["title"] == "Shot by #9" and out["clips"][0]["players"] == [100012]
    assert out["count"] == 100007
    assert numbers.display({"numbers": nums}, 100012) == "9"
    assert numbers.display(None, 100012) == "12"


def _shift_ids_per_shot(run, length=300):
    """Rewrite tracks.txt as the tracker does across camera cuts: ids get 100000 x the shot."""
    mot = pd.read_csv(run / "tracks.txt", header=None)
    mot[1] = mot[1] + 100000 * ((mot[0] - 1) // length)
    mot.to_csv(run / "tracks.txt", header=False, index=False)
    return mot


def test_a_saved_match_gets_numbers_without_a_new_analysis(client, sim, folder, analysis):  # noqa: F811
    from tactiq.api import db

    old = {k: v for k, v in analysis.items() if k not in ("numbers", "numbers_applied")}
    mid = _match(sim, folder, old)
    run = db.data_dir() / "matches" / str(mid) / "run"
    mot = _shift_ids_per_shot(run)
    ids = sorted(mot[1].unique())
    assert len(ids) > 99 and max(ids) > 100000
    big = int(ids[-1])
    saved = json.loads((run / "match.json").read_text())
    saved["note_for_test"] = f"Long pass by #{big}"
    (run / "match.json").write_text(json.dumps(saved))

    a = client.get(f"/api/matches/{mid}/analysis").json()
    shown = a["numbers"]["numbers"]
    assert len(shown) == len(ids) and set(shown.values()) <= set(range(1, 100))
    assert a["numbers"]["reused"]  # over 99 tracks: some numbers are used again, at other moments
    assert a["note_for_test"] == f"Long pass by #{shown[str(big)]}"
    assert (run / "numbers.json").exists()

    vt = client.get(f"/api/matches/{mid}/video-tracks").json()
    ns = {t["id"]: t["n"] for t in vt["tracks"]}
    assert ns and all(ns[t] == shown[str(t)] for t in ns if str(t) in shown)
    assert all(1 <= n <= 99 for n in ns.values() if n is not None)
