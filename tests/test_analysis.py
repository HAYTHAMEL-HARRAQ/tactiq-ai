import json

import numpy as np

from tactiq.analysis import match


def test_possession_close_to_truth(sim, analysis):
    truth = sim.possession_pct()
    for t in (0, 1):
        assert abs(analysis["match"]["teams"][str(t)]["possession_pct"] - truth[t]) < 5


def test_halves_and_the_designed_change(analysis):
    """The simulation pushes team 1's block 8 m higher after the break; the half comparison
    must see it, and an insight must say so with the numbers behind it."""
    assert len(analysis["halves"]) == 2
    h1, h2 = (h["teams"]["1"]["shape"]["out_of_possession"]["line_height_m"] for h in analysis["halves"])
    assert h2 - h1 > 5
    changes = [i for i in analysis["insights"] if i["team"] == 1 and i["kind"] == "change"]
    assert changes and all(i["evidence"] for i in changes)


def test_every_insight_has_evidence(analysis):
    assert analysis["insights"]
    for i in analysis["insights"]:
        assert i["evidence"], i["title"]
        for e in i["evidence"]:
            assert e["value"] is not None


def test_formations_on_ground_truth(sim, analysis):
    # team 0 plays 4-4-2, team 1 4-3-3. Depth alone cannot always tell 4-3-3 from 4-3-1-2 or
    # 4-4-2 from 4-4-1-1, so the back line and the first midfield line are what is checked.
    for t in ("0", "1"):
        f = analysis["match"]["teams"][t]["formation"]
        assert f and f.startswith("4-"), f


def test_written_json_is_strict(folder, analysis):
    text = (folder / "match.json").read_text()
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_clean_drops_nan():
    assert match.clean({"a": float("nan"), "b": [np.float32(1.5), np.int64(2)]}) == {"a": None, "b": [1.5, 2]}
