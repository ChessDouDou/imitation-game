import chess.engine
import pytest

from imitation.metric.implied_elo import per_position
from imitation.metric.winprob import (
    centipawn_losses,
    move_losses,
    score_to_cp,
    win_percent,
)


def test_win_percent_hand_checked() -> None:
    assert win_percent(0) == pytest.approx(50.0)
    assert win_percent(100) == pytest.approx(59.1026, abs=1e-4)
    assert win_percent(300) == pytest.approx(75.1126, abs=1e-4)
    assert win_percent(1000) == pytest.approx(97.5447, abs=1e-4)


def test_win_percent_symmetric_and_monotone() -> None:
    for cp in (50, 100, 300, 1000):
        assert win_percent(-cp) == pytest.approx(100 - win_percent(cp))
    values = [win_percent(cp) for cp in range(-1000, 1001, 50)]
    assert values == sorted(values)


def test_score_to_cp_caps_and_mates() -> None:
    assert score_to_cp(chess.engine.Cp(250)) == 250
    assert score_to_cp(chess.engine.Cp(4000)) == 1000
    assert score_to_cp(chess.engine.Cp(-4000)) == -1000
    assert score_to_cp(chess.engine.Mate(3)) == 1000
    assert score_to_cp(chess.engine.Mate(-2)) == -1000


def test_move_losses_relative_to_best_move() -> None:
    losses = move_losses({"e2e4": 50, "f2f3": 20, "g2g4": -300})
    assert losses["e2e4"] == 0.0
    assert losses["f2f3"] == pytest.approx(2.7494, abs=1e-4)
    assert losses["g2g4"] == pytest.approx(29.7022, abs=1e-4)
    assert all(loss >= 0 for loss in losses.values())


def test_blunder_threshold() -> None:
    losses = move_losses({"e2e4": 50, "f2f3": 20, "g2g4": -300})
    flags = per_position([losses["f2f3"], losses["g2g4"], 20.0, 19.99], "blunder_rate")
    assert flags.tolist() == [0.0, 1.0, 1.0, 0.0]


def test_centipawn_losses() -> None:
    assert centipawn_losses({"e2e4": 50, "f2f3": 20, "g2g4": -300}) == {
        "e2e4": 0,
        "f2f3": 30,
        "g2g4": 350,
    }
