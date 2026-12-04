import argparse
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import chess
import pandas as pd
import torch
import torch.nn.functional as F

from imitation.decoding import DecodingConfig
from imitation.decoding.generate import select_move_from_logits
from imitation.eval.roundrobin import Bot
from make_demo import MODELS, demo_json, load_games
from play import bot_spec, describe, parse_move
from run_roundrobin import build_bots

PAGE = Path(__file__).resolve().parent / "demo/index.html"
RESULTS = PAGE.parents[2] / "results"
HEAD = b'<!doctype html>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
METHODS = ("greedy", "sampling", "schedule")
RATINGS = tuple(range(1100, 2600, 200))


def make_bot(model: Any, model_name: str, method: str, k: int) -> Bot:
    """Same decoding as play.bot_spec + run_roundrobin.build_bots, reusing an already loaded model."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if k not in RATINGS:
        raise ValueError(f"target rating must be one of {', '.join(map(str, RATINGS))}")
    try:
        spec = bot_spec(model_name, None, method, k)
    except SystemExit as e:
        raise ValueError(str(e)) from None
    if "schedule" in spec:
        row = pd.read_csv(spec["schedule"]).set_index("k").loc[k]
        tau, shift = float(row["tau"]), int(row["shift"])
    else:
        tau, shift = float(spec["temperature"]), 0
    decoding = DecodingConfig("greedy", elo_shift=shift) if tau == 0 else DecodingConfig("temperature", temperature=tau, elo_shift=shift)
    return Bot("bot", model, k, decoding)


def top_moves(board: chess.Board, legal: list[str], logits: torch.Tensor, decoding: DecodingConfig, chosen: str, n: int = 5) -> list[dict]:
    scaled = logits.float() if decoding.strategy == "greedy" else logits.float() / decoding.temperature
    probs = F.softmax(scaled, dim=-1).tolist()
    order = sorted(range(len(legal)), key=lambda i: -probs[i])
    shown = order[:n] + [i for i in order[n:] if legal[i] == chosen]
    return [
        {"san": board.san(chess.Move.from_uci(legal[i])), "uci": legal[i], "prob": probs[i], "chosen": legal[i] == chosen}
        for i in shown
    ]


class Session:
    def __init__(self, model: Any, model_name: str, seed: int | None = None) -> None:
        self.model, self.model_name = model, model_name
        self.generator = torch.Generator().manual_seed(seed if seed is not None else random.randrange(2**31))
        self.new_game("greedy", 1500, "white")

    def new_game(self, method: str, k: int, color: str) -> dict:
        if color not in ("white", "black"):
            raise ValueError("color must be white or black")
        self.bot = make_bot(self.model, self.model_name, method, k)
        self.method = method
        self.board = chess.Board()
        self.human = chess.WHITE if color == "white" else chess.BLACK
        self.bot_move_san: str | None = None
        self.top_moves: list[dict] = []
        if self.board.turn != self.human:
            self._bot_reply()
        return self.state()

    def human_move(self, uci: str) -> dict:
        if self.board.is_game_over(claim_draw=True):
            return self.state("the game is over")
        if self.board.turn != self.human:
            return self.state("it is not your turn")
        move = parse_move(self.board, uci)
        if move is None:
            return self.state(f"not a legal move: {uci}")
        self.board.push(move)
        if not self.board.is_game_over(claim_draw=True):
            self._bot_reply()
        return self.state()

    def _bot_reply(self) -> None:
        position = {"moves_uci": " ".join(m.uci() for m in self.board.move_stack), "target_elo": self.bot.k}
        with torch.inference_mode():
            legal, logits = self.bot.model.legal_logits([position], self.bot.decoding.elo_shift)[0]
        chosen = select_move_from_logits(logits, legal, self.bot.decoding, generator=self.generator)
        self.top_moves = top_moves(self.board, legal, logits, self.bot.decoding, chosen)
        move = chess.Move.from_uci(chosen)
        self.bot_move_san = self.board.san(move)
        self.board.push(move)

    def state(self, error: str | None = None) -> dict:
        over = self.board.is_game_over(claim_draw=True)
        outcome = self.board.outcome(claim_draw=True) if over else None
        d = self.bot.decoding
        return {
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": "white" if self.human == chess.WHITE else "black",
            "legal_moves": [] if over or self.board.turn != self.human else [m.uci() for m in self.board.legal_moves],
            "last_move": self.board.peek().uci() if self.board.move_stack else None,
            "bot_move_san": self.bot_move_san,
            "bot": {
                "k": self.bot.k,
                "method": self.method,
                "description": describe(self.bot),
                "temperature": 0.0 if d.strategy == "greedy" else d.temperature,
                "shift": d.elo_shift,
            },
            "top_moves": self.top_moves,
            "result": outcome.result() if outcome else None,
            "termination": outcome.termination.name.lower().replace("_", " ") if outcome else None,
            "error": error,
        }


def make_server(session: Session, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()
    games: dict[str, bytes] = {}

    def games_json(model: str) -> bytes:
        if model not in games:
            games[model] = json.dumps(demo_json(*load_games(RESULTS, model)), separators=(",", ":")).encode()
        return games[model]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, HEAD + PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path in [f"/games-{m}.json" for m in MODELS]:
                with lock:
                    body = games_json(self.path[len("/games-"):-len(".json")])
                self._send(200, body, "application/json")
            elif self.path == "/api/state":
                with lock:
                    self._json(200, session.state())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")
                with lock:
                    if self.path == "/api/new":
                        state = session.new_game(str(body.get("method")), int(body.get("k")), str(body.get("color")))
                    elif self.path == "/api/move":
                        state = session.human_move(str(body.get("uci", "")))
                    else:
                        return self._json(404, {"error": "not found"})
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": str(e) or "bad request"})
            self._json(400 if state["error"] else 200, state)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play against a rating-conditioned bot in the browser.")
    parser.add_argument("--model", default="allie-small", choices=["allie-small", "allie-medium", "maia2-blitz"])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(os.environ["DATA_DIR"]).resolve()
    os.chdir(PAGE.parents[2])
    spec = bot_spec(args.model, None, "greedy", 1500)
    model = build_bots([spec], data_dir, args.device)[0].model
    server = make_server(Session(model, args.model, args.seed), args.port)
    print(f"open http://127.0.0.1:{server.server_address[1]}/ (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()


if __name__ == "__main__":
    main()
