import itertools
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import chess
import torch

from imitation.decoding.generate import DecodingConfig, select_move_from_logits

MAX_PLIES = 300


@dataclass(frozen=True)
class Bot:
    name: str
    model: Any
    k: int
    decoding: DecodingConfig


def play_games(
    pairings: Sequence[tuple[Bot, Bot, str]],
    *,
    batch_size: int = 64,
    seed: int = 0,
    max_plies: int = MAX_PLIES,
) -> list[dict[str, Any]]:
    """Plays every (white, black, opening) game to the end, batching each bot's moves across boards.
    A game is a draw if it reaches max_plies."""
    generator = torch.Generator().manual_seed(seed)
    boards = []
    for _, _, opening in pairings:
        board = chess.Board()
        for move in opening.split():
            board.push_uci(move)
        boards.append(board)

    with torch.inference_mode():
        while True:
            active = [i for i, b in enumerate(boards) if not _finished(b, max_plies)]
            if not active:
                break
            by_bot: dict[str, list[int]] = defaultdict(list)
            bots: dict[str, Bot] = {}
            for i in active:
                white, black, _ = pairings[i]
                bot = white if boards[i].turn == chess.WHITE else black
                by_bot[bot.name].append(i)
                bots[bot.name] = bot
            for name, idx in by_bot.items():
                bot = bots[name]
                for start in range(0, len(idx), batch_size):
                    chunk = idx[start : start + batch_size]
                    positions = [{"moves_uci": " ".join(m.uci() for m in boards[i].move_stack), "target_elo": bot.k} for i in chunk]
                    for i, (legal, logits) in zip(chunk, bot.model.legal_logits(positions, bot.decoding.elo_shift)):
                        boards[i].push_uci(select_move_from_logits(logits, legal, bot.decoding, generator=generator))

    games = []
    for (white, black, opening), board in zip(pairings, boards):
        games.append(
            {
                "white": white.name,
                "black": black.name,
                "opening": opening,
                "result": _result(board),
                "plies": board.ply(),
                "moves_uci": " ".join(m.uci() for m in board.move_stack),
            }
        )
    return games


def _finished(board: chess.Board, max_plies: int) -> bool:
    return board.is_game_over(claim_draw=True) or board.ply() >= max_plies


def _result(board: chess.Board) -> float:
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def round_robin_pairings(bots: Sequence[Bot], openings: Sequence[str]) -> list[tuple[Bot, Bot, str]]:
    pairings = []
    for a, b in itertools.combinations(bots, 2):
        for opening in openings:
            pairings += [(a, b, opening), (b, a, opening)]
    return pairings


def bradley_terry(games: Sequence[dict[str, Any]], anchor_mean: float = 0.0, iters: int = 1000) -> dict[str, float]:
    """Elo-scale Bradley-Terry ratings by minorization-maximization (Hunter 2004), draws counted as
    half a win for each side. Ratings are shifted so their mean equals anchor_mean."""
    names = sorted({g["white"] for g in games} | {g["black"] for g in games})
    wins = defaultdict(float)
    n_games = defaultdict(float)
    for g in games:
        wins[g["white"]] += g["result"]
        wins[g["black"]] += 1.0 - g["result"]
        n_games[frozenset((g["white"], g["black"]))] += 1.0
    strength = {n: 1.0 for n in names}
    for _ in range(iters):
        new = {}
        for i in names:
            denom = sum(
                n_games[frozenset((i, j))] / (strength[i] + strength[j]) for j in names if j != i and n_games[frozenset((i, j))]
            )
            new[i] = max(wins[i], 1e-3) / denom
        scale = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        strength = {n: v / scale for n, v in new.items()}
    ratings = {n: 400.0 * math.log10(s) for n, s in strength.items()}
    shift = anchor_mean - sum(ratings.values()) / len(ratings)
    return {n: r + shift for n, r in ratings.items()}


def bootstrap_intervals(
    games: Sequence[dict[str, Any]], anchor_mean: float = 0.0, n_boot: int = 200, seed: int = 0, iters: int = 200
) -> dict[str, tuple[float, float]]:
    """95% intervals for each rating, resampling whole games with replacement."""
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        sample = rng.choices(games, k=len(games))
        for name, rating in bradley_terry(sample, anchor_mean, iters).items():
            draws[name].append(rating)
    return {name: _quantiles(values) for name, values in draws.items()}


def _quantiles(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * (len(values) - 1))], values[int(round(0.975 * (len(values) - 1)))]
