import itertools

import chess
import pytest

from imitation.decoding import DecodingConfig
from imitation.eval.roundrobin import Bot, bradley_terry, play_games, round_robin_pairings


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
