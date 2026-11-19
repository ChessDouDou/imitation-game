import math
from typing import Mapping

import chess.engine

CP_CAP = 1000
BLUNDER_LOSS = 20.0


def score_to_cp(score: chess.engine.Score) -> int:
    cp = score.score(mate_score=100_000)
    return max(-CP_CAP, min(CP_CAP, cp))


def win_percent(cp: int) -> float:
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def move_losses(cp_after: Mapping[str, int]) -> dict[str, float]:
    win = {move: win_percent(cp) for move, cp in cp_after.items()}
    best = max(win.values())
    return {move: best - w for move, w in win.items()}


def centipawn_losses(cp_after: Mapping[str, int]) -> dict[str, int]:
    best = max(cp_after.values())
    return {move: best - cp for move, cp in cp_after.items()}


def is_blunder(loss: float) -> bool:
    return loss >= BLUNDER_LOSS
