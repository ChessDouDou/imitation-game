from collections import defaultdict
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from imitation.metric.winprob import BLUNDER_LOSS

Stat = Literal["mean_loss", "blunder_rate"]


def lookup_losses(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
) -> np.ndarray:
    index = cache.set_index(["position_id", "move_uci"])["loss"]
    keys = list(zip((p["position_id"] for p in positions), moves))
    return index.loc[keys].to_numpy()


def bin_stats(positions: Sequence[Mapping[str, Any]], losses: np.ndarray, stat: Stat) -> dict[int, float]:
    by_bin: dict[int, list[float]] = defaultdict(list)
    for pos, loss in zip(positions, losses):
        by_bin[int(pos["target_elo"])].append(loss)
    out = {}
    for k in sorted(by_bin):
        arr = np.asarray(by_bin[k])
        out[k] = float(arr.mean()) if stat == "mean_loss" else float((arr >= BLUNDER_LOSS).mean())
    return out


def fit_elo_map(human: Mapping[int, float]) -> tuple[np.ndarray, np.ndarray]:
    blocks: list[list[float]] = []
    for k in sorted(human):
        blocks.append([human[k], float(k), 1.0])
        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][2] >= blocks[-2][0] / blocks[-2][2]:
            s, e, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += e
            blocks[-1][2] += n
    if len(blocks) < 2:
        raise ValueError("human statistic does not decrease with rating")
    stat = np.array([b[0] / b[2] for b in blocks])[::-1]
    elo = np.array([b[1] / b[2] for b in blocks])[::-1]
    return stat, elo


def stat_to_elo(x: float, stat: np.ndarray, elo: np.ndarray) -> float:
    if stat[0] <= x <= stat[-1]:
        return float(np.interp(x, stat, elo))
    i = 0 if x < stat[0] else len(stat) - 2
    slope = (elo[i + 1] - elo[i]) / (stat[i + 1] - stat[i])
    return float(elo[i] + slope * (x - stat[i]))


def implied_elo(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
    stat: Stat = "mean_loss",
) -> dict[int, float]:
    human_losses = lookup_losses(positions, [p["human_move"] for p in positions], cache)
    curve = fit_elo_map(bin_stats(positions, human_losses, stat))
    model = bin_stats(positions, lookup_losses(positions, moves, cache), stat)
    return {k: stat_to_elo(v, *curve) for k, v in model.items()}
