from collections import defaultdict
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from imitation.metric.winprob import BLUNDER_LOSS

Stat = Literal["mean_loss", "blunder_rate"]
MAX_ABS_CP = 300
MAX_FAILED_DRAWS = 0.025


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


def per_position(losses: np.ndarray, stat: Stat) -> np.ndarray:
    losses = np.asarray(losses, dtype=float)
    return losses if stat == "mean_loss" else (losses >= BLUNDER_LOSS).astype(float)


def bin_stats(positions: Sequence[Mapping[str, Any]], losses: np.ndarray, stat: Stat) -> dict[int, float]:
    by_bin: dict[int, list[float]] = defaultdict(list)
    for pos, value in zip(positions, per_position(losses, stat)):
        by_bin[int(pos["target_elo"])].append(value)
    return {k: float(np.mean(by_bin[k])) for k in sorted(by_bin)}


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


def implied_elo_quantile(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
    q: float,
    stat: Stat = "mean_loss",
    n_boot: int = 200,
    seed: int = 0,
) -> dict[int, float]:
    """Bootstrap quantile of implied Elo per bin. Positions are resampled within each bin, with the
    human and model moves on a position kept together, and the human line is refit on every draw.
    A fixed seed makes calls with different q use the same draws."""
    keep = balanced_positions(positions, cache)
    kept = [p for p, k in zip(positions, keep) if k]
    model_moves = [m for m, k in zip(moves, keep) if k]
    human = per_position(lookup_losses(kept, [p["human_move"] for p in kept], cache), stat)
    model = per_position(lookup_losses(kept, model_moves, cache), stat)
    bins = np.array([int(p["target_elo"]) for p in kept])
    groups = {k: np.flatnonzero(bins == k) for k in sorted(set(bins))}

    rng = np.random.default_rng(seed)
    draws: dict[int, list[float]] = {k: [] for k in groups}
    failed = 0
    for _ in range(n_boot):
        idx = {k: rng.choice(g, len(g)) for k, g in groups.items()}
        try:
            slope, intercept = fit_elo_map({k: human[i].mean() for k, i in idx.items()})
        except ValueError:
            failed += 1
            continue
        for k, i in idx.items():
            draws[k].append(intercept + slope * model[i].mean())
    # A draw whose human line does not decrease has no implied Elo, so the interval is unbounded
    # unless such draws are rarer than the tail being estimated.
    if failed > MAX_FAILED_DRAWS * n_boot:
        return {k: float("nan") for k in groups}
    return {k: float(np.quantile(v, q)) for k, v in draws.items()}
