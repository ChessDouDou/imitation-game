from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from imitation.metric.implied_elo import lookup_losses
from imitation.metric.winprob import BLUNDER_LOSS

# Lower edges of the Win% loss buckets. The last bucket is open-ended.
LOSS_EDGES = (0.0, 1.0, 2.0, 5.0, 10.0, BLUNDER_LOSS, 40.0)
N_BUCKETS = len(LOSS_EDGES)
UNIFORM_MIX = 0.01


def loss_buckets(losses: Sequence[float]) -> np.ndarray:
    return np.digitize(losses, LOSS_EDGES[1:])


def smoothed_histogram(mass: np.ndarray, total: float) -> np.ndarray:
    # Mixing with uniform keeps log p and log q finite for empty buckets. The weight does not
    # depend on the sample count, so p and q are smoothed alike and equal data gives zero reward.
    return (1 - UNIFORM_MIX) * mass / total + UNIFORM_MIX / N_BUCKETS


def human_histograms(positions: Sequence[Mapping[str, Any]], cache: pd.DataFrame) -> dict[int, np.ndarray]:
    losses = lookup_losses(positions, [p["human_move"] for p in positions], cache)
    by_bin: dict[int, list[int]] = defaultdict(list)
    for pos, bucket in zip(positions, loss_buckets(losses)):
        by_bin[int(pos["target_elo"])].append(bucket)
    return {
        k: smoothed_histogram(np.bincount(b, minlength=N_BUCKETS).astype(float), len(b))
        for k, b in sorted(by_bin.items())
    }


def density_ratio_reward(p: np.ndarray, q: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(np.log(p) - np.log(q), -clip, clip)


def kl_divergence(q: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(q * (np.log(q) - np.log(p))))
