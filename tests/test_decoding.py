import chess
import pytest
import torch

from imitation.decoding import (
    DecodingConfig,
    generate_moves,
    position_to_game,
    select_move_from_logits,
    timed_generate_moves,
)


def test_decoding_config_validation() -> None:
    with pytest.raises(ValueError):
        DecodingConfig(strategy="beam")
    with pytest.raises(ValueError):
        DecodingConfig(strategy="temperature", temperature=0.0)
    with pytest.raises(ValueError):
        DecodingConfig(strategy="top_p", top_p=0.0)
    with pytest.raises(ValueError):
        DecodingConfig(strategy="top_p", top_p=1.5)


def test_position_to_game_sets_both_ratings_and_clamps() -> None:
    game = position_to_game({"moves_uci": "e2e4 e7e5", "target_elo": 2500}, elo_shift=700)
    assert game.white_elo == 3000
    assert game.black_elo == 3000
    assert game.moves == ["e2e4", "e7e5"]

    low = position_to_game({"moves_uci": "d2d4", "target_elo": 700}, elo_shift=-400)
    assert low.white_elo == 500
    assert low.black_elo == 500


def test_select_move_greedy_and_top_p() -> None:
    moves = ["e2e4", "d2d4", "c2c4", "g1f3"]
    logits = torch.tensor([2.0, 1.0, 0.0, -5.0])

    assert select_move_from_logits(logits, moves, DecodingConfig("greedy")) == "e2e4"

    gen = torch.Generator().manual_seed(123)
    # softmax([2, 1, 0, -5]) puts ~0.644 on e2e4, so top_p=0.5 keeps only e2e4.
    cfg = DecodingConfig(strategy="top_p", temperature=1.0, top_p=0.5)
    for _ in range(10):
        assert select_move_from_logits(logits, moves, cfg, generator=gen) == "e2e4"

    low_temp = DecodingConfig(strategy="temperature", temperature=0.05)
    for _ in range(10):
        assert select_move_from_logits(logits, moves, low_temp, generator=gen) == "e2e4"


def test_generate_moves_legal_and_batch_equivalent(tiny_allie) -> None:
    positions = [
        {"moves_uci": "", "target_elo": 1100},
        {"moves_uci": "e2e4", "target_elo": 1500},
        {"moves_uci": "e2e4 e7e5 g1f3 b8c6", "target_elo": 2500},
    ]

    batched = generate_moves(tiny_allie, DecodingConfig("greedy"), positions, batch_size=3)
    unbatched = generate_moves(tiny_allie, DecodingConfig("greedy"), positions, batch_size=1)
    assert batched == unbatched

    for pos, move in zip(positions, batched):
        board = chess.Board()
        for prev in pos["moves_uci"].split():
            board.push_uci(prev)
        assert chess.Move.from_uci(move) in board.legal_moves


def test_timed_generate_moves_sampling_and_timing(tiny_allie) -> None:
    positions = [
        {"moves_uci": "e2e4", "target_elo": 1300},
        {"moves_uci": "d2d4 d7d5", "target_elo": 1900},
    ]
    cfg = DecodingConfig(strategy="top_p", temperature=1.0, top_p=0.9)

    moves_a, ms_per_move = timed_generate_moves(tiny_allie, cfg, positions, seed=42)
    moves_b = generate_moves(tiny_allie, cfg, positions, seed=42)
    assert moves_a == moves_b
    assert len(moves_a) == len(positions)
    assert ms_per_move > 0.0
