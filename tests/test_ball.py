import numpy as np

from tactiq.vision.ball import BallPicker, on_pitch


def test_spare_balls_off_the_pitch_are_dropped():
    xy = np.array([[50, 30], [-4, 20], [60, 71], [104.5, 67.5]])
    assert on_pitch(xy).tolist() == [True, False, False, True]


def test_the_match_ball_is_followed_not_a_spare_one():
    pk = BallPicker(fps=25)
    players = np.array([[40.0, 30.0], [42, 31]])
    spare = [80.0, 5.0]  # a still ball on the pitch, far from play
    # start: the ball by the players wins over the spare one
    assert pk.pick([spare, [40.5, 30.2]], [0.9, 0.6], players) == 1
    # the match ball moves 0.5 m a frame; the spare one stays
    for i in range(1, 20):
        assert pk.pick([[40.5 + 0.5 * i, 30.2], spare], [0.5, 0.95], players) == 0
    # hidden for a few frames: the spare one is not taken meanwhile
    for _ in range(5):
        assert pk.pick([spare], [0.99], players) is None
    assert pk.pick([[40.5 + 0.5 * 25, 30.2], spare], [0.5, 0.9]) == 0
    assert pk.switches == 0


def test_a_lone_still_ball_never_starts_or_keeps_the_track():
    pk = BallPicker(fps=25)
    players = np.array([[30.0, 30.0], [35, 40]])
    spare = [100.0, 60.0]  # mapped onto the pitch by a poor camera estimate, far from play, not moving
    for _ in range(10):
        assert pk.pick([spare], [0.95], players) is None
    # the match ball shows up near the players: taken
    assert pk.pick([spare, [31.0, 30.5]], [0.95, 0.5], players) == 1
    # a track that latched on a still ball far from everyone is let go after 3 s
    pk2 = BallPicker(fps=25)
    pk2.pick([[50.0, 30.0]], [0.9], np.array([[49.0, 30.0]]))  # starts near a player
    far = np.array([[10.0, 10.0]])
    got = [pk2.pick([[50.0, 30.0]], [0.9], far) for _ in range(120)]
    assert got[0] == 0 and got[-1] is None and pk2.dropped_still == 1
