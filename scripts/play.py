import argparse
import os
import random
from pathlib import Path

import chess
import pandas as pd
import torch

from imitation.decoding.generate import select_move_from_logits
from imitation.decoding.models import read_yaml
from imitation.eval.roundrobin import Bot
from run_roundrobin import build_bots


def bot_spec(model: str | None, grpo_config: str | None, method: str, k: int) -> dict:
    spec = {"name": "bot", "k": k}
    if grpo_config:
        spec["grpo_config"] = grpo_config
        name = read_yaml(grpo_config)["name"]
    else:
        spec["model"] = model
        name = model
    if method == "schedule":
        schedule = Path(f"results/rq2_test_{name}.csv")
        if not schedule.exists():
            raise SystemExit(f"no tuned schedule for {name} ({schedule} is missing)")
        ks = pd.read_csv(schedule)["k"].tolist()
        if k not in ks:
            raise SystemExit(f"the schedule has k in {ks}")
        spec["schedule"] = str(schedule)
    else:
        spec["temperature"] = 0 if method == "greedy" else 1.0
    return spec


def render(board: chess.Board, side: chess.Color) -> str:
    rows = board.unicode(orientation=side, empty_square=".").splitlines()
    ranks = "87654321" if side == chess.WHITE else "12345678"
    files = "a b c d e f g h" if side == chess.WHITE else "h g f e d c b a"
    return "\n".join(f"{r} {row}" for r, row in zip(ranks, rows)) + f"\n  {files}"


def describe(bot: Bot) -> str:
    d = bot.decoding
    play_style = "greedy" if d.strategy == "greedy" else f"temperature {d.temperature:g}"
    shift = f", rating input shifted {d.elo_shift:+d}" if d.elo_shift else ""
    return f"k = {bot.k}, {play_style}{shift}"


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    for parse in (board.parse_san, board.parse_uci):
        try:
            return parse(text)
        except ValueError:
            pass
    return None


def bot_move(bot: Bot, board: chess.Board, generator: torch.Generator) -> chess.Move:
    position = {"moves_uci": " ".join(m.uci() for m in board.move_stack), "target_elo": bot.k}
    with torch.inference_mode():
        legal, logits = bot.model.legal_logits([position], bot.decoding.elo_shift)[0]
    return chess.Move.from_uci(select_move_from_logits(logits, legal, bot.decoding, generator=generator))


def play(bot: Bot, human: chess.Color, read=input, write=print, seed: int = 0) -> str:
    """Plays one game in the terminal; returns the result ("1-0", "0-1", "1/2-1/2")."""
    board, generator = chess.Board(), torch.Generator().manual_seed(seed)
    while not board.is_game_over(claim_draw=True):
        if board.turn == human:
            write(render(board, human))
            text = read("your move (e4, Nf3, e2e4; 'resign' to stop): ").strip()
            if text == "resign":
                return "0-1" if human == chess.WHITE else "1-0"
            move = parse_move(board, text)
            if move is None:
                write(f"not a legal move: {text}")
                continue
        else:
            move = bot_move(bot, board, generator)
            write(f"bot plays {board.san(move)}")
        board.push(move)
    write(render(board, human))
    outcome = board.outcome(claim_draw=True)
    write(f"game over: {outcome.result()} ({outcome.termination.name.lower()})")
    return outcome.result()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a game against a rating-conditioned bot in the terminal.")
    parser.add_argument("--model", default="allie-small", choices=["allie-small", "allie-medium", "maia2-blitz"])
    parser.add_argument("--grpo_config", default=None, help="use a GRPO checkpoint instead, e.g. configs/grpo_medium.yaml")
    parser.add_argument("--method", default="schedule", choices=["greedy", "sampling", "schedule"])
    parser.add_argument("--k", type=int, default=1500, help="target rating (schedule: 1100, 1300, ..., 2500)")
    parser.add_argument("--color", default="white", choices=["white", "black", "random"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    spec = bot_spec(args.model, args.grpo_config, args.method, args.k)
    bot = build_bots([spec], Path(os.environ["DATA_DIR"]), args.device)[0]
    color = args.color if args.color != "random" else random.choice(["white", "black"])
    print(f"you are {color}; bot: {spec.get('grpo_config') or spec['model']}, {describe(bot)}")
    play(bot, chess.WHITE if color == "white" else chess.BLACK, seed=args.seed if args.seed is not None else random.randrange(2**31))


if __name__ == "__main__":
    main()
