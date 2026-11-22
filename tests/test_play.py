import importlib.util
import sys
from pathlib import Path

import chess
import pytest
import torch

from imitation.decoding import DecodingConfig
from imitation.eval.roundrobin import Bot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("play", ROOT / "scripts/play.py")
play = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play)


class FirstMoveModel:
    """Prefers the first legal move in sorted UCI order and records the positions it sees."""

    def __init__(self) -> None:
        self.seen = []

    def legal_logits(self, positions, elo_shift=0):
        self.seen += [(p, elo_shift) for p in positions]
        out = []
        for p in positions:
            board = chess.Board()
            for m in p["moves_uci"].split():
                board.push_uci(m)
            legal = sorted(m.uci() for m in board.legal_moves)
            out.append((legal, torch.linspace(1, 0, len(legal))))
        return out


def test_parse_move_accepts_san_and_uci_and_rejects_illegal() -> None:
    board = chess.Board()
    assert play.parse_move(board, "e4") == chess.Move.from_uci("e2e4")
    assert play.parse_move(board, "g1f3") == chess.Move.from_uci("g1f3")
    assert play.parse_move(board, "e5") is None
    assert play.parse_move(board, "hello") is None


def test_bot_spec_matches_round_robin_methods(monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    assert play.bot_spec("allie-small", None, "greedy", 1500)["temperature"] == 0
    assert play.bot_spec("allie-small", None, "sampling", 1500)["temperature"] == 1.0
    assert play.bot_spec("allie-small", None, "schedule", 1500)["schedule"] == "results/rq2_test_allie-small.csv"
    grpo = play.bot_spec(None, "configs/grpo_medium.yaml", "schedule", 2500)
    assert grpo["grpo_config"] == "configs/grpo_medium.yaml"
    assert grpo["schedule"] == "results/rq2_test_grpo-allie-medium.csv"
    with pytest.raises(SystemExit):
        play.bot_spec("allie-small", None, "schedule", 1600)
    with pytest.raises(SystemExit):
        play.bot_spec(None, "configs/grpo_small_seed1.yaml", "schedule", 1500)


def test_play_conditions_bot_on_k_and_handles_bad_input_and_resign() -> None:
    model = FirstMoveModel()
    bot = Bot("bot", model, 1300, DecodingConfig("greedy", elo_shift=200))
    moves = iter(["e5", "e4", "resign"])
    out = []
    result = play.play(bot, chess.WHITE, read=lambda _: next(moves), write=out.append)
    assert result == "0-1"
    assert "not a legal move: e5" in out
    assert "bot plays a5" in out
    assert model.seen == [({"moves_uci": "e2e4", "target_elo": 1300}, 200)]


class ScriptedModel:
    """Plays the given UCI moves in order, one per call."""

    def __init__(self, moves) -> None:
        self.moves = iter(moves)

    def legal_logits(self, positions, elo_shift=0):
        return [([next(self.moves)], torch.zeros(1)) for _ in positions]


def test_play_runs_to_checkmate_as_black() -> None:
    bot = Bot("bot", ScriptedModel(["f2f3", "g2g4"]), 1500, DecodingConfig("greedy"))
    human = iter(["e5", "Qh4#"])
    out = []
    assert play.play(bot, chess.BLACK, read=lambda _: next(human), write=out.append) == "0-1"
    assert out[-1] == "game over: 0-1 (checkmate)"


def test_render_labels_ranks_and_files_from_each_side() -> None:
    board = chess.Board()
    white = play.render(board, chess.WHITE).splitlines()
    black = play.render(board, chess.BLACK).splitlines()
    assert white[0].startswith("8 ") and white[-1] == "  a b c d e f g h"
    assert black[0].startswith("1 ") and black[-1] == "  h g f e d c b a"


def test_describe_names_the_decoding() -> None:
    assert play.describe(Bot("b", None, 1100, DecodingConfig("greedy", elo_shift=-200))) == "k = 1100, greedy, rating input shifted -200"
    assert play.describe(Bot("b", None, 2500, DecodingConfig("temperature", temperature=0.5))) == "k = 2500, temperature 0.5"


def test_play_ends_on_threefold_repetition() -> None:
    bot = Bot("bot", ScriptedModel(["g8f6", "f6g8"] * 2), 1500, DecodingConfig("greedy"))
    human = iter(["Nf3", "Ng1"] * 2)
    out = []
    assert play.play(bot, chess.WHITE, read=lambda _: next(human), write=out.append) == "1/2-1/2"
    assert out[-1] == "game over: 1/2-1/2 (threefold_repetition)"
