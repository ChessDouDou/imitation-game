import shutil

import chess
import pytest

from imitation.metric.stockfish import evaluate_position, open_engine

pytestmark = pytest.mark.skipif(shutil.which("stockfish") is None, reason="stockfish not installed")


@pytest.fixture(scope="module")
def engine():
    eng = open_engine()
    yield eng
    eng.quit()


def test_every_legal_move_scored_with_best_at_zero_loss(engine) -> None:
    rows = evaluate_position(engine, "e2e4 e7e5", nodes=2000)
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert {r["move_uci"] for r in rows} == {m.uci() for m in board.legal_moves}
    assert min(r["loss"] for r in rows) == 0.0
    assert all(r["loss"] >= 0 and r["cpl"] >= 0 and -1000 <= r["cp"] <= 1000 for r in rows)


def test_mate_in_one_scored_from_movers_side(engine) -> None:
    rows = {r["move_uci"]: r for r in evaluate_position(engine, "f2f3 e7e5 g2g4", nodes=2000)}
    assert rows["d8h4"]["cp"] == 1000
    assert rows["d8h4"]["loss"] == 0.0
    assert rows["a7a6"]["loss"] > 0.0


@pytest.mark.parametrize("multipv", [False, True])
def test_hanging_queen_is_a_blunder(engine, multipv: bool) -> None:
    nodes = 200_000 if multipv else 5000
    rows = {r["move_uci"]: r for r in evaluate_position(engine, "e2e4 e7e5 d1h5 b8c6", nodes, multipv)}
    assert rows["h5f7"]["loss"] >= 20.0
    assert rows["h5e5"]["loss"] >= 20.0


def test_multipv_scores_every_move_like_per_move(engine) -> None:
    for moves in ("e2e4 e7e5", "f2f3 e7e5 g2g4"):
        multi = {r["move_uci"]: r for r in evaluate_position(engine, moves, 200_000, multipv=True)}
        single = {r["move_uci"]: r for r in evaluate_position(engine, moves, 20_000)}
        assert multi.keys() == single.keys()
        assert min(r["loss"] for r in multi.values()) == 0.0
    assert multi["d8h4"]["cp"] == 1000 and multi["d8h4"]["loss"] == 0.0
