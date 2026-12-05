import importlib.util
import json
import math
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import chess
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("play_web", ROOT / "scripts/play_web.py")
play_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play_web)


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


class PreferenceModel(FirstMoveModel):
    """Puts a large logit on the given moves whenever they are legal, otherwise behaves like FirstMoveModel."""

    def __init__(self, preferred) -> None:
        super().__init__()
        self.preferred = preferred

    def legal_logits(self, positions, elo_shift=0):
        out = []
        for legal, logits in super().legal_logits(positions, elo_shift):
            logits = logits.clone()
            for i, m in enumerate(legal):
                if m in self.preferred:
                    logits[i] = 20.0
            out.append((legal, logits))
        return out


@pytest.fixture(autouse=True)
def repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def session(model=None, method="greedy", k=1500, color="white"):
    s = play_web.Session(model or FirstMoveModel(), "allie-small", seed=0)
    return s, s.new_game(method, k, color)


def test_new_game_as_white_waits_for_the_human() -> None:
    _, state = session()
    assert state["fen"] == chess.STARTING_FEN
    assert len(state["legal_moves"]) == 20
    assert state["bot_move_san"] is None and state["last_move"] is None and state["top_moves"] == []
    assert state["human_color"] == "white" and state["turn"] == "white"
    assert state["result"] is None and state["error"] is None
    json.dumps(state)


def test_new_game_as_black_lets_the_bot_move_first() -> None:
    _, state = session(color="black")
    assert state["bot_move_san"] == "a3" and state["last_move"] == "a2a3"
    assert state["turn"] == "black" and len(state["legal_moves"]) == 20


def test_human_move_gets_a_bot_reply() -> None:
    model = FirstMoveModel()
    s, _ = session(model, k=1300)
    state = s.human_move("e2e4")
    assert state["bot_move_san"] == "a5"
    assert state["last_move"] == "a7a5"
    assert "d2d4" in state["legal_moves"] and "e2e4" not in state["legal_moves"]
    assert model.seen[-1] == ({"moves_uci": "e2e4", "target_elo": 1300}, 0)


@pytest.mark.parametrize("text", ["e2e5", "hello", "", "e7e8q"])
def test_bad_moves_leave_the_board_unchanged(text) -> None:
    s, before = session()
    state = s.human_move(text)
    assert state["error"]
    assert state["fen"] == before["fen"] and state["legal_moves"] == before["legal_moves"]


def test_greedy_top_moves_mark_the_argmax() -> None:
    s, _ = session()
    top = s.human_move("e2e4")["top_moves"]
    assert len(top) == 5
    assert top[0]["chosen"] and top[0]["uci"] == "a7a5" and top[0]["san"] == "a5"
    assert sum(m["chosen"] for m in top) == 1
    assert all(0 <= m["prob"] <= 1 for m in top)
    assert sum(m["prob"] for m in top) <= 1 + 1e-6
    assert [m["prob"] for m in top] == sorted((m["prob"] for m in top), reverse=True)


def test_sampling_reports_the_move_it_played() -> None:
    s, _ = session(method="sampling")
    assert s.bot.decoding.strategy == "temperature" and s.bot.decoding.temperature == 1.0
    for move in ["e2e4", "d2d4", "g1f3"]:
        state = s.human_move(move)
        chosen = [m for m in state["top_moves"] if m["chosen"]]
        assert len(chosen) == 1 and chosen[0]["uci"] == state["last_move"]
        assert 5 <= len(state["top_moves"]) <= 6


def test_schedule_uses_the_rq2_csv_and_temperature_scales_the_probabilities() -> None:
    model = FirstMoveModel()
    s, state = session(model, method="schedule", k=1500)
    assert state["bot"]["temperature"] == 0.7 and state["bot"]["shift"] == -500
    assert state["bot"]["description"] == "k = 1500, temperature 0.7, rating input shifted -500"
    top = s.human_move("e2e4")["top_moves"]
    assert model.seen[-1][1] == -500
    legal, logits = model.legal_logits([{"moves_uci": "e2e4", "target_elo": 1500}])[0]
    expected = torch.softmax(logits / 0.7, dim=-1)
    for m in top:
        assert math.isclose(m["prob"], float(expected[legal.index(m["uci"])]), rel_tol=1e-5)


def test_checkmate_ends_the_game() -> None:
    s, _ = session(PreferenceModel({"e7e5", "d8h4"}))
    s.human_move("f2f3")
    state = s.human_move("g2g4")
    assert state["bot_move_san"] == "Qh4#"
    assert state["result"] == "0-1" and state["termination"] == "checkmate"
    assert state["legal_moves"] == []
    assert s.human_move("a2a3")["error"]


def test_human_can_promote() -> None:
    s, _ = session()
    s.board = chess.Board("8/4P3/8/8/8/k7/8/K7 w - - 0 1")
    assert {"e7e8q", "e7e8n"} <= set(s.state()["legal_moves"])
    state = s.human_move("e7e8n")
    assert chess.Board(state["fen"]).piece_at(chess.E8) == chess.Piece(chess.KNIGHT, chess.WHITE)


def test_new_games_reuse_the_loaded_model(monkeypatch) -> None:
    def no_loading(*args, **kwargs):
        raise AssertionError("a model was loaded")

    monkeypatch.setattr(play_web, "build_bots", no_loading)
    model = FirstMoveModel()
    s, _ = session(model)
    for method, k in [("schedule", 1100), ("sampling", 2500), ("greedy", 1900), ("schedule", 2500)]:
        state = s.new_game(method, k, "black")
        assert s.bot.model is model and state["bot"]["k"] == k and state["bot"]["method"] == method
    assert s.bot.decoding.strategy == "greedy" and s.bot.decoding.elo_shift == 500


def test_new_game_rejects_bad_settings() -> None:
    s, _ = session()
    for args in [("beam", 1500, "white"), ("greedy", 1600, "white"), ("greedy", 1500, "red")]:
        with pytest.raises(ValueError):
            s.new_game(*args)


def test_http_api() -> None:
    server = play_web.make_server(play_web.Session(FirstMoveModel(), "allie-small", seed=0), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        with urllib.request.urlopen(base + "/") as res:
            assert res.status == 200 and b"<!doctype html>" in res.read()
        with urllib.request.urlopen(base + "/games-small.json") as res:
            data = json.loads(res.read())
            assert data["bots"] and len(data["games"][0]) == 5
        status, state = post("/api/new", json.dumps({"method": "schedule", "k": 1300, "color": "white"}).encode())
        assert status == 200 and state["bot"]["k"] == 1300
        status, state = post("/api/move", json.dumps({"uci": "e2e4"}).encode())
        assert status == 200 and state["bot_move_san"] and state["turn"] == "white"
        with urllib.request.urlopen(base + "/api/state") as res:
            assert json.loads(res.read())["fen"] == state["fen"]
        status, state = post("/api/move", json.dumps({"uci": "e4e6"}).encode())
        assert status == 400 and state["error"]
        for body in [b"not json", b"[1]", json.dumps({"method": "greedy", "k": "x", "color": "white"}).encode()]:
            status, data = post("/api/new", body)
            assert status == 400 and data["error"]
    finally:
        server.shutdown()
        server.server_close()
