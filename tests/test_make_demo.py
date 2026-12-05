import importlib.util
import json
import sys
from pathlib import Path

import chess
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_demo", ROOT / "scripts/make_demo.py")
make_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_demo)

OPENING = "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"
RATING_COLUMNS = ["bot", "k", "method", "temperature", "shift", "rating", "ci_lo", "ci_hi", "n_games"]


def game(white: str, black: str, result: float, moves: str = OPENING) -> dict:
    return {"white": white, "black": black, "opening": OPENING, "result": result, "plies": len(moves.split()), "moves_uci": moves}


def test_head_to_head_counts_both_colors_from_each_side() -> None:
    games = pd.DataFrame([game("a", "b", 1.0), game("b", "a", 1.0), game("a", "b", 0.5), game("b", "a", 0.0)])
    out = make_demo.head_to_head(games).set_index(["a", "b"])
    a = out.loc[("a", "b")]
    assert (a["wins"], a["draws"], a["losses"], a["points"]) == (2, 1, 1, 2.5)
    b = out.loc[("b", "a")]
    assert (b["wins"], b["draws"], b["losses"], b["points"]) == (1, 1, 2, 1.5)


def test_expected_score() -> None:
    assert make_demo.expected_score(0) == 0.5
    assert make_demo.expected_score(400) == pytest.approx(10 / 11)


def test_final_placement_handles_castling_en_passant_and_promotion() -> None:
    moves = "e2e4 g8f6 e4e5 d7d5 e5d6 e7d6 g1f3 f8e7 f1e2 e8g8 e1g1 b7b5 a2a4 c8b7 a4b5 a7a6 b5a6 c7c6 a6a7 d8c8 a7b8q"
    board = chess.Board()
    for move in moves.split():
        board.push_uci(move)
    assert make_demo.final_placement(moves) == board.board_fen() == "rQq2rk1/1b2bppp/2pp1n2/8/8/5N2/1PPPBPPP/RNBQ1RK1"
    assert board.piece_at(chess.B8) == chess.Piece(chess.QUEEN, chess.WHITE)
    assert board.piece_at(chess.G1).piece_type == chess.KING and board.piece_at(chess.F1).piece_type == chess.ROOK
    assert board.piece_at(chess.G8).piece_type == chess.KING and board.piece_at(chess.F8).piece_type == chess.ROOK
    assert board.piece_at(chess.D5) is None


def test_main_writes_json_indexing_valid_bots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results = tmp_path / "results"
    results.mkdir()
    bots = ["greedy-1100", "greedy-2300", "t1-1100"]
    ratings = pd.DataFrame(
        [[name, int(name.split("-")[1]), "greedy" if name.startswith("greedy") else "temperature", 0.0, 0, 1500.0, 1450.0, 1550.0, 4]
         for name in bots],
        columns=RATING_COLUMNS,
    )
    games = pd.DataFrame([game("greedy-1100", "greedy-2300", 0.0), game("greedy-2300", "t1-1100", 0.5),
                          game("t1-1100", "greedy-1100", 1.0, OPENING + " e1g1")])
    games.to_csv(results / "roundrobin-methods-small_games.csv", index=False)
    ratings.to_csv(results / "roundrobin-methods-small_ratings.csv", index=False)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["make_demo.py", "--results", str(results), "--out_dir", str(out_dir)])
    make_demo.main()

    assert (out_dir / "index.html").exists()
    assert not (out_dir / "games-medium.json").exists()
    data = json.loads((out_dir / "games-small.json").read_text())
    assert data["opening_plies"] == 6
    assert [b["name"] for b in data["bots"]] == bots
    assert len(data["games"]) == len(games)
    for (white, black, result, moves, placement), row in zip(data["games"], games.itertuples()):
        assert data["bots"][white]["name"] == row.white
        assert data["bots"][black]["name"] == row.black
        assert result == row.result
        assert placement == make_demo.final_placement(moves)
