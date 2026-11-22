import itertools
import random

import chess
import pytest

from imitation.decoding import DecodingConfig
from imitation.eval.roundrobin import Bot, bootstrap_intervals, bradley_terry, play_games, round_robin_pairings


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))


def test_bradley_terry_recovers_known_gaps() -> None:
    true = {"a": 0.0, "b": 200.0, "c": 450.0}
    games = []
    for x, y in itertools.permutations(true, 2):
        games += [{"white": x, "black": y, "result": expected_score(true[x], true[y])}] * 10
    ratings = bradley_terry(games, anchor_mean=1000.0)
    assert sum(ratings.values()) / 3 == pytest.approx(1000.0)
    assert ratings["b"] - ratings["a"] == pytest.approx(200.0, abs=0.5)
    assert ratings["c"] - ratings["b"] == pytest.approx(250.0, abs=0.5)


def test_bradley_terry_even_results_give_equal_ratings() -> None:
    games = [{"white": "a", "black": "b", "result": 1.0}, {"white": "b", "black": "a", "result": 1.0}]
    games += [{"white": "a", "black": "b", "result": 0.5}] * 3
    ratings = bradley_terry(games)
    assert ratings["a"] == pytest.approx(ratings["b"], abs=1e-6)


def test_bootstrap_intervals_cover_the_estimate_and_shrink_with_games() -> None:
    true = {"a": 0.0, "b": 200.0, "c": 450.0}
    rng = random.Random(0)

    def games(n: int) -> list[dict]:
        out = []
        for x, y in itertools.permutations(true, 2):
            p = expected_score(true[x], true[y])
            out += [{"white": x, "black": y, "result": float(rng.random() < p)} for _ in range(n)]
        return out

    few, many = games(20), games(400)
    point = bradley_terry(few, anchor_mean=1000.0)
    small, large = bootstrap_intervals(few, 1000.0, n_boot=100), bootstrap_intervals(many, 1000.0, n_boot=100)
    for name in true:
        assert small[name][0] <= point[name] <= small[name][1]
        assert large[name][1] - large[name][0] < 0.5 * (small[name][1] - small[name][0])
    assert large["a"][1] < large["b"][0] and large["b"][1] < large["c"][0]


def make_bots(model) -> list[Bot]:
    return [
        Bot("low-greedy", model, 1100, DecodingConfig("greedy")),
        Bot("high-sample", model, 2300, DecodingConfig("temperature", temperature=1.0)),
    ]


def test_games_are_legal_finished_and_color_swapped(tiny_allie) -> None:
    pairings = round_robin_pairings(make_bots(tiny_allie), ["e2e4 e7e5", "d2d4"])
    assert [(w.name, b.name) for w, b, _ in pairings] == [
        ("low-greedy", "high-sample"),
        ("high-sample", "low-greedy"),
    ] * 2
    games = play_games(pairings, max_plies=40, seed=0)
    for game, (_, _, opening) in zip(games, pairings):
        assert game["moves_uci"].startswith(opening)
        board = chess.Board()
        for move in game["moves_uci"].split():
            assert chess.Move.from_uci(move) in board.legal_moves
            board.push_uci(move)
        assert game["plies"] == len(game["moves_uci"].split()) <= 40
        assert game["result"] in (0.0, 0.5, 1.0)
        if not board.is_game_over(claim_draw=True):
            assert game["plies"] == 40 and game["result"] == 0.5


def test_games_do_not_depend_on_batch_size(tiny_allie) -> None:
    pairings = round_robin_pairings(make_bots(tiny_allie), ["e2e4", "g1f3", "c2c4"])
    one = play_games(pairings, batch_size=1, max_plies=30, seed=5)
    many = play_games(pairings, batch_size=64, max_plies=30, seed=5)
    assert one == many


def test_interval_ends_drop_the_same_number_of_draws() -> None:
    from imitation.eval.roundrobin import _quantiles

    assert _quantiles([float(v) for v in range(200)]) == (5.0, 194.0)
