import numpy as np

from tactiq.analysis import match, spotting


def test_features_shape_and_team_symmetry(folder):
    d = match.load_folder(folder)
    frames, players, ball = spotting.resample(d["pos"], d["ball"], d["fps"])
    x = spotting.features(players, ball)
    assert x.shape == (len(frames), spotting.N_FEATURES) and np.isfinite(x).all()
    swapped = [np.c_[p[:, :2], 1 - p[:, 2]] if len(p) else p for p in players]
    assert np.allclose(spotting.features(swapped, ball), x)  # which team is 0 does not matter


def test_a_saved_model_spots_and_feeds_the_analysis(folder, tmp_path, monkeypatch):
    net = spotting.build_model()
    path = tmp_path / "ball_actions.pt"
    spotting.save(net, path, [0.0] * len(spotting.LABELS), {"note": "untrained"})
    model = spotting.ActionModel.load(path)
    d = match.load_folder(folder)
    found = model.spot(d["pos"], d["ball"], d["fps"])
    assert found and {"frame", "label", "score", "team"} <= set(found[0])
    # a spotted shot joins the shots and the event log
    f = int(d["pos"]["frame"].quantile(0.3))
    fake = [{"frame": f, "label": "Shot", "score": 0.9, "team": 0}, {"frame": f + 50, "label": "Cross", "score": 0.8, "team": 1}]
    monkeypatch.setattr(match, "spot_actions", lambda *a: fake)
    res = match.analyse(folder, writer="rules", out=tmp_path / "m.json")
    shots = res["match"]["actions"]["shots"]
    assert any(abs(s["frame"] - f) <= 2 for s in shots) or any(abs(s["frame"] - f) <= 40 for s in shots)
    assert any(e["kind"] == "Cross" and e.get("source") == "model" for e in res["live"]["log"])
