"""The nine possession and action measures, checked two ways.

On a simulated match the simulator knows the truth (who had the ball, when it was dead, every
shot and goal, every fast run), so the inferred events are compared with it, and the measures
are computed twice, from inferred and from true events, to show what the inference costs.
Small hand-built cases pin each definition's thresholds.
"""

import numpy as np
import pandas as pd
import pytest

from tactiq import synthetic
from tactiq.analysis import match
from tactiq.tactics import actions as A
from tactiq.tactics import metrics, passing
from tactiq.tactics.passing import Spell

FPS = 25.0
TO_RIGHT = {0: True, 1: False}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    m = synthetic.simulate(seconds=300, seed=11)
    d = match.load_folder(synthetic.as_tracking_folder(m, tmp_path_factory.mktemp("actions")))
    kin = metrics.kinematics(d["pos"], d["fps"])
    ball = passing.fill_ball(d["ball"], d["fps"])
    spells = passing.control(d["pos"], ball, d["fps"])
    passes = passing.passes_from_spells(spells, ball, d["fps"], TO_RIGHT)
    keepers = [1, 12]
    found = A.analyse(kin, ball, spells, passes, d["fps"], TO_RIGHT, keepers)
    truth = synthetic.truth_events(m)
    known = A.analyse(
        kin, ball, truth["spells"], truth["passes"], d["fps"], TO_RIGHT, keepers,
        goals=truth["goals"], in_play=truth["in_play"], shots=truth["shots"],
    )
    return m, found, known


def test_every_measure_for_both_teams(run):
    _, found, _ = run
    keys = {
        "players_per_possession", "dangerous_possessions", "convex_hull_m2", "high_intensity",
        "rivals_overtaken", "drives_past_line", "high_impact", "distance_after_loss", "recoveries",
    }
    for t in ("0", "1"):
        assert keys <= set(found["teams"][t])


def test_ball_in_play_and_goals(run):
    m, found, _ = run
    truth = m.ball["in_play"].to_numpy(bool)
    agree = (found["_in_play"].reindex(m.ball["frame"]).to_numpy(bool) == truth).mean()
    assert agree > 0.97
    assert len(found["goals"]) == len(m.goals)
    for g, s in zip(found["goals"], m.goals, strict=True):
        assert g["team"] == s.team and abs(g["frame"] - s.frame) <= 3


def test_shots_found_with_their_outcome(run):
    m, found, _ = run
    true = [(s.frame, s.outcome) for s in m.shots]
    got = [(s["frame"], s["outcome"]) for s in found["shots"]]
    matched = [(f, o) for f, o in got if any(abs(f - tf) <= 5 and o == to for tf, to in true)]
    assert len(matched) >= 0.75 * len(true)  # recall, with the right outcome
    assert len(matched) >= 0.9 * len(got)  # precision


def test_high_intensity_runs_match_the_simulated_sprints(run):
    m, found, _ = run
    n = sum(found["teams"][t]["high_intensity"]["count"] for t in "01")
    assert abs(n - len(m.runs)) <= 0.15 * len(m.runs)
    for r in found["high_intensity_runs"]:
        assert r["distance_m"] >= A.HIA_MIN_M and r["top_speed_kmh"] > 28


def test_inferred_measures_close_to_the_true_ones(run):
    _, found, known = run
    for t in ("0", "1"):
        a, b = found["teams"][t], known["teams"][t]
        assert abs(a["players_per_possession"]["mean"] - b["players_per_possession"]["mean"]) < 0.6
        assert abs(a["dangerous_possessions"]["count"] - b["dangerous_possessions"]["count"]) <= 1
        assert a["convex_hull_m2"]["all"] == pytest.approx(b["convex_hull_m2"]["all"], rel=0.05)
        assert abs(a["high_intensity"]["count"] - b["high_intensity"]["count"]) <= 2
        assert abs(a["rivals_overtaken"]["per_forward_pass"] - b["rivals_overtaken"]["per_forward_pass"]) < 0.4
        assert abs(a["drives_past_line"]["count"] - b["drives_past_line"]["count"]) <= 1
        assert a["distance_after_loss"]["team_m_per_loss"] == pytest.approx(
            b["distance_after_loss"]["team_m_per_loss"], rel=0.15
        )


def test_hull_bigger_in_possession(run):
    _, found, _ = run
    for t in ("0", "1"):
        h = found["teams"][t]["convex_hull_m2"]
        assert h["in_possession"] > h["out_of_possession"]
        assert h["by_state"]  # the game state changes in this match, so at least one state is filled


# --------------------------------------------------------------------------- the definitions


def _kin(rows):
    k = pd.DataFrame(rows, columns=["frame", "track_id", "team", "x", "y", "speed"])
    return k.assign(segment=0)


def test_high_intensity_threshold_and_dead_ball():
    def runner(seconds, speed=8.0, start=1):
        n = int(seconds * FPS)
        return [(start + i, 7, 0, 30 + speed * i / FPS, 30.0, speed) for i in range(n)]

    play = pd.Series(True, index=np.arange(1, 400))
    owner = pd.Series(0, index=play.index)
    # 8 m/s (28.8 km/h): 1.3 s covers 10.4 m and counts, 1.1 s covers 8.8 m and does not
    assert len(A.high_intensity_runs(_kin(runner(1.3)), play, owner, FPS)) == 1
    assert len(A.high_intensity_runs(_kin(runner(1.1)), play, owner, FPS)) == 0
    # 7.7 m/s is 27.7 km/h, under the threshold however long it lasts
    assert len(A.high_intensity_runs(_kin(runner(3.0, speed=7.7)), play, owner, FPS)) == 0
    # the same run with the ball dead does not count
    dead = pd.Series(False, index=play.index)
    assert len(A.high_intensity_runs(_kin(runner(1.3)), dead, owner, FPS)) == 0
    # phase follows the team on the ball
    r = A.high_intensity_runs(_kin(runner(2.0)), play, pd.Series(1, index=play.index), FPS)
    assert r[0]["phase"] == "without_ball"


def _shot(frame, team, on_target, blocked, outcome):
    return A.Shot(frame, frame + 10, team, 3, 90.0, 34.0, 34.0, on_target, False, blocked, outcome)


def test_dangerous_possession_rules():
    play = pd.Series(True, index=np.arange(1, 1000))
    spells = [Spell(3, 0, 10, 40, 60, 34), Spell(9, 1, 100, 140, 40, 34), Spell(4, 0, 200, 240, 60, 34),
              Spell(5, 0, 300, 340, 60, 34)]
    # an unblocked shot on goal makes the possession dangerous, scored or not
    p = A.possessions(spells, play, [], [_shot(30, 0, True, False, "saved")])
    assert p[0].dangerous and not p[1].dangerous
    # a blocked shot or one off target does not
    p = A.possessions(spells, play, [], [_shot(30, 0, False, True, "blocked"), _shot(230, 0, False, False, "wide")])
    assert not any(x.dangerous for x in p)
    # an own goal in a team's favour makes its possession dangerous
    p = A.possessions(spells, play, [A.Goal(150, 0, 9, True)], [])
    assert p[0].dangerous and p[0].own_goal
    # a possession ends when the ball goes dead, even if the same team restarts
    gap = play.copy()
    gap.loc[260:290] = False
    p = A.possessions(spells, gap, [], [])
    assert [x.end_reason for x in p] == ["lost", "lost", "out", "end"]
    assert [x.start_reason for x in p] == ["start", "recovery", "recovery", "restart"]


def test_players_per_possession_counts_each_player_once():
    play = pd.Series(True, index=np.arange(1, 500))
    spells = [Spell(3, 0, 10, 20, 60, 34), Spell(4, 0, 40, 50, 60, 34), Spell(3, 0, 70, 80, 60, 34),
              Spell(9, 1, 100, 110, 40, 34)]
    p = A.possessions(spells, play, [], [])
    assert p[0].players == [3, 4] and p[0].touches == 3
    assert p[1].players == [9]  # the player who wins the ball starts the next possession


def _drive_case(carrier_x0, carrier_x1, opponents, seconds=2.0, speed=None):
    """Team 0 carries from x0 to x1 (attacking right); opponents stand still."""
    n = int(seconds * FPS)
    v = speed if speed is not None else abs(carrier_x1 - carrier_x0) / seconds
    rows = []
    for i in range(n):
        x = carrier_x0 + (carrier_x1 - carrier_x0) * i / (n - 1)
        rows.append((i + 1, 7, 0, x, 34.0, v))
        for j, ox in enumerate(opponents):
            rows.append((i + 1, 20 + j, 1, ox, 30.0 + j, 0.5))
    kin = _kin(rows)
    snap = A.Snap(kin, [], TO_RIGHT)
    ball = kin[kin["track_id"] == 7][["frame", "x", "y"]].set_index("frame")
    return A.drive(snap, ball, Spell(7, 0, 1, n, carrier_x0, 34.0), FPS, {1: 4})


def test_drive_past_the_line_rules():
    # in midfield one opponent passed is not enough; two, with a defender among them, is
    assert _drive_case(50, 72, [60]) is None
    d = _drive_case(50, 72, [60, 62])
    assert d and d["opponents_passed"] == 2 and d["defenders_passed"] >= 1
    # from the defensive third one opponent is enough when that opponent is a defender
    d = _drive_case(20, 42, [30])
    assert d and d["from_defensive_third"]
    # ... but not when the opponent passed is not in the back line (four deeper players are)
    assert _drive_case(20, 42, [30, 90, 91, 92, 93]) is None
    # speed: average above 15 km/h or peak above 21 km/h; 14 km/h throughout fails
    assert _drive_case(50, 72, [60, 62], speed=14 / 3.6) is None


def test_game_state_from_goals():
    frames = np.arange(1, 11)
    s = A.game_state(frames, [A.Goal(3, 1, 9, False), A.Goal(6, 0, 4, False), A.Goal(8, 0, 5, False)])
    assert list(s[0][[0, 4, 6, 9]]) == ["drawing", "losing", "drawing", "winning"]
    assert list(s[1][[4, 9]]) == ["winning", "losing"]


def test_hull_leaves_out_the_keeper():
    # ten outfielders on a grid, x 30 to 45 and y 10 to 40, and a keeper far behind them
    rows = [(1, 10 + j, 0, 30 + (j % 4) * 5, 10 + (j // 4) * 15, 1.0) for j in range(10)]
    rows.append((1, 1, 0, 2.0, 34.0, 1.0))
    snap = A.Snap(_kin(rows), [1], TO_RIGHT)
    out = snap.outfield(1, 0)
    assert 1 not in out["track_id"].to_numpy() and len(out) == 10
    assert A._hull(out[["x", "y"]].to_numpy()) == pytest.approx(375.0)
    # with no keeper named, the deepest player far behind the rest is taken as the keeper
    assert 1 not in A.Snap(_kin(rows), [], TO_RIGHT).outfield(1, 0)["track_id"].to_numpy()
