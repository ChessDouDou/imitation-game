from collections import defaultdict
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from imitation.metric.winprob import BLUNDER_LOSS

Stat = Literal["mean_loss", "blunder_rate"]
MAX_ABS_CP = 300


def balanced_positions(
    positions: Sequence[Mapping[str, Any]], cache: pd.DataFrame, max_abs_cp: int = MAX_ABS_CP
) -> np.ndarray:
    best = cache.groupby("position_id")["cp"].max()
    return np.array([abs(best[p["position_id"]]) <= max_abs_cp for p in positions])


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


def fit_elo_map(human: Mapping[int, float]) -> tuple[float, float]:
    elos = np.array(sorted(human), dtype=float)
    stats = np.array([human[k] for k in sorted(human)])
    dx = stats - stats.mean()
    if not np.any(dx):
        raise ValueError("human statistic is identical across bins")
    slope = float(dx @ (elos - elos.mean()) / (dx @ dx))
    if slope >= 0:
        raise ValueError("human statistic does not decrease with rating")
    return slope, float(elos.mean() - slope * stats.mean())


def human_line(positions: Sequence[Mapping[str, Any]], cache: pd.DataFrame, stat: Stat = "mean_loss") -> tuple[float, float]:
    keep = balanced_positions(positions, cache)
    kept = [p for p, k in zip(positions, keep) if k]
    losses = lookup_losses(kept, [p["human_move"] for p in kept], cache)
    return fit_elo_map(bin_stats(kept, losses, stat))


def implied_elo(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
    stat: Stat = "mean_loss",
) -> dict[int, float]:
    slope, intercept = human_line(positions, cache, stat)
    keep = balanced_positions(positions, cache)
    positions = [p for p, k in zip(positions, keep) if k]
    moves = [m for m, k in zip(moves, keep) if k]
    model = bin_stats(positions, lookup_losses(positions, moves, cache), stat)
    return {k: intercept + slope * v for k, v in model.items()}
