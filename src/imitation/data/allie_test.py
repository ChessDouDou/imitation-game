import json
from pathlib import Path

from modeling.data import Game, json_to_game


def load_allie_test(path: str | Path, n_games: int | None = None) -> list[Game]:
    games = []
    with open(path) as f:
        for line in f:
            games.append(json_to_game(json.loads(line)))
            if n_games is not None and len(games) == n_games:
                break
    return games


def mover_elo(game: Game, ply: int) -> int:
    return game.white_elo if ply % 2 == 0 else game.black_elo
