import numpy as np
import pandas as pd

from tactiq.vision.teams import TeamClassifier, assign_goalkeepers


def test_two_kits_and_a_referee():
    rng = np.random.default_rng(0)
    white = rng.normal([235, 128, 128], 4, (40, 3))  # OpenCV Lab
    red = rng.normal([120, 175, 150], 4, (40, 3))
    ref = rng.normal([40, 128, 128], 4, (6, 3))
    clf = TeamClassifier().fit(np.vstack([white, red, ref]))
    assert set(clf.predict(white)) == {0}  # the lighter kit is team 0
    assert set(clf.predict(red)) == {1}
    assert set(clf.predict(ref)) == {2}


def test_goalkeepers_join_the_team_at_their_end():
    pos = pd.DataFrame(
        {"track_id": [1, 2, 3, 4, 90, 91], "team": [0, 0, 1, 1, 2, 2], "x": [30, 35, 70, 75, 3, 102]}
    )
    assert assign_goalkeepers(pos, [90, 91]) == {90: 0, 91: 1}
