import random

import chess

from imitation.data.calib_positions import (
    MIN_CLOCK_S,
    MIN_PLY,
    bin_center,
    clock_before,
    sample_game_positions,
    split_of,
)

MOVES = "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 c2c3 d7d6 e1g1 e8g8 a2a4 a7a6 b2b4 c5a7"


def make_game(white_elo: int, black_elo: int, seconds: list[int], tc: str = "180+2") -> dict:
    return {
        "game-id": "https://lichess.org/abcd1234",
        "moves-uci": MOVES,
        "moves-seconds": seconds,
        "white-elo": white_elo,
        "black-elo": black_elo,
        "time-control": tc,
    }


def test_bin_center_edges() -> None:
    assert bin_center(999) is None
    assert bin_center(1000) == 1100
    assert bin_center(1199) == 1100
    assert bin_center(1200) == 1300
    assert bin_center(2599) == 2500
    assert bin_center(2600) is None


def test_clock_before_counts_increment_and_side() -> None:
    game = make_game(1500, 1500, [10, 20, 30, 40] + [1] * 12)
    assert clock_before(game, 0) == 180
    assert clock_before(game, 1) == 180
    assert clock_before(game, 2) == 180 + 2 - 10
    assert clock_before(game, 3) == 180 + 2 - 20
    assert clock_before(game, 4) == 180 + 4 - 40


def test_split_is_deterministic() -> None:
    assert split_of("abcd1234") == split_of("abcd1234")
    assert {split_of(f"g{i}") for i in range(50)} == {"dev", "test"}


def test_sampled_positions_respect_filters_and_replay() -> None:
    game = make_game(1450, 2700, [1] * 16)
    for seed in range(20):
        positions = list(sample_game_positions(game, random.Random(seed)))
        assert len(positions) == 1
        pos = positions[0]
        assert pos["target_elo"] == 1500
        assert pos["ply"] >= MIN_PLY and pos["ply"] % 2 == 0
        board = chess.Board()
        for m in pos["moves_uci"].split():
            board.push_uci(m)
        assert chess.Move.from_uci(pos["human_move"]) in board.legal_moves


def test_per_player_samples_distinct_plies_of_one_side() -> None:
    game = make_game(1450, 2700, [1] * 16)
    for seed in range(20):
        positions = list(sample_game_positions(game, random.Random(seed), per_player=3))
        plies = [p["ply"] for p in positions]
        assert len(plies) == 3 and plies == sorted(set(plies))
        assert all(p % 2 == 0 and p >= MIN_PLY for p in plies)
    assert len(list(sample_game_positions(game, random.Random(0), per_player=10))) == 3


def test_low_clock_positions_skipped() -> None:
    game = make_game(1500, 1500, [1] * 10 + [160, 1, 1, 1, 1, 1], tc="180+0")
    assert clock_before(game, 10) == 175
    assert clock_before(game, 12) == 15
    for seed in range(20):
        white = next(sample_game_positions(game, random.Random(seed)))
        assert white["ply"] == 10
        assert white["clock_s"] >= MIN_CLOCK_S
