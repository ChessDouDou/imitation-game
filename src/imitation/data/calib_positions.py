import hashlib
import random
from typing import Any, Iterator, Mapping

BIN_LO = 1000
BIN_HI = 2600
BIN_WIDTH = 200
MIN_PLY = 10
MIN_CLOCK_S = 30


def bin_center(elo: int) -> int | None:
    if not BIN_LO <= elo < BIN_HI:
        return None
    return BIN_LO + (elo - BIN_LO) // BIN_WIDTH * BIN_WIDTH + BIN_WIDTH // 2


def clock_before(game: Mapping[str, Any], ply: int) -> int:
    base, inc = map(int, game["time-control"].split("+"))
    spent = game["moves-seconds"][ply % 2 : ply : 2]
    return base + inc * len(spent) - sum(spent)


def split_of(game_id: str) -> str:
    return "test" if int(hashlib.md5(game_id.encode()).hexdigest(), 16) % 2 else "dev"


def sample_game_positions(
    game: Mapping[str, Any], rng: random.Random, per_player: int = 1
) -> Iterator[dict[str, Any]]:
    moves = game["moves-uci"].split()
    game_id = game["game-id"].rsplit("/", 1)[-1]
    for side, elo_key in ((0, "white-elo"), (1, "black-elo")):
        k = bin_center(int(game[elo_key]))
        if k is None:
            continue
        plies = [
            p
            for p in range(MIN_PLY + side, len(moves), 2)
            if clock_before(game, p) >= MIN_CLOCK_S
        ]
        for ply in sorted(rng.sample(plies, min(per_player, len(plies)))):
            yield {
                "position_id": f"{game_id}-{ply}",
                "game_id": game_id,
                "split": split_of(game_id),
                "ply": ply,
                "moves_uci": " ".join(moves[:ply]),
                "human_move": moves[ply],
                "target_elo": k,
                "mover_elo": int(game[elo_key]),
                "opponent_elo": int(game["black-elo" if side == 0 else "white-elo"]),
                "time_control": game["time-control"],
                "clock_s": clock_before(game, ply),
            }
