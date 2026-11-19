import os
from pathlib import Path

import chess
import pytest
import torch
from maia2 import inference

from imitation.decoding import DecodingConfig, generate_moves

WEIGHTS = Path(os.environ.get("DATA_DIR", "/nonexistent")) / "models/maia2"
pytestmark = pytest.mark.skipif(not (WEIGHTS / "blitz_model.pt").exists(), reason="Maia-2 weights not in DATA_DIR")

POSITIONS = [
    {"moves_uci": "", "target_elo": 1100},
    {"moves_uci": "e2e4", "target_elo": 1500},
    {"moves_uci": "e2e4 e7e5 g1f3 b8c6 f1b5", "target_elo": 1900},
    {"moves_uci": "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5", "target_elo": 2500},
]


@pytest.fixture(scope="module")
def maia():
    from imitation.decoding.maia import load_maia2

    return load_maia2(WEIGHTS)


def test_probabilities_match_maia2_inference_each(maia) -> None:
    prepared = inference.prepare()
    with torch.inference_mode():
        outputs = maia.legal_logits(POSITIONS)
    for pos, (legal, logits) in zip(POSITIONS, outputs):
        board = chess.Board()
        for m in pos["moves_uci"].split():
            board.push_uci(m)
        assert sorted(legal) == sorted(m.uci() for m in board.legal_moves)
        ref, _ = inference.inference_each(maia.model, prepared, board.fen(), pos["target_elo"], pos["target_elo"])
        ours = dict(zip(legal, torch.softmax(logits, dim=0).tolist()))
        for move, p in ref.items():
            assert ours[move] == pytest.approx(p, abs=1e-4)


def test_generate_moves_works_for_maia(maia) -> None:
    moves = generate_moves(maia, DecodingConfig("greedy"), POSITIONS, batch_size=2)
    assert moves[0] in {"e2e4", "d2d4", "c2c4", "g1f3"}
    assert len(moves) == len(POSITIONS)
