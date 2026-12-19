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
