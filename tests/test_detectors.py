from tactiq.vision import detectors as d

CUSTOM = ["Arbitre", "Ballon", "Football", "Gardien", "Joueur", "Player", "ball", "big", "person", "player", "refere", "score"]


def test_custom_12_classes_map_by_name():
    m = d.class_map(CUSTOM)
    kinds = {CUSTOM[i]: d.KINDS[k] for i, k in m.items()}
    assert kinds["Arbitre"] == kinds["refere"] == "referee"
    assert kinds["Ballon"] == kinds["Football"] == kinds["ball"] == "ball"
    assert kinds["Gardien"] == "goalkeeper"
    assert kinds["Joueur"] == kinds["Player"] == kinds["player"] == kinds["person"] == "player"
    # a scoreboard and the unexplained "big" class are not people or the ball
    assert "score" not in kinds and "big" not in kinds


def test_coco_names():
    m = d.class_map({0: "person", 32: "sports ball", 2: "car"})
    assert m == {0: d.PLAYER, 32: d.BALL}


def test_default_weights_prefers_your_own(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(d.DEFAULT_WEIGHTS_ENV, raising=False)
    assert d.default_weights() == "yolo11n.pt"
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best.pt").write_bytes(b"x")
    assert d.default_weights() == "models/best.pt"
    (tmp_path / "models" / "FOOTBALLai.pt").write_bytes(b"x")
    assert d.default_weights() == "models/FOOTBALLai.pt"
    (tmp_path / "models" / "bestfootball.pt").write_bytes(b"x")
    assert d.default_weights() == "models/bestfootball.pt"
    monkeypatch.setenv(d.DEFAULT_WEIGHTS_ENV, "elsewhere.pt")
    assert d.default_weights() == "elsewhere.pt"
