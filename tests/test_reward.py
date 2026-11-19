import numpy as np
import pandas as pd
import pytest

from imitation.train.reward import (
    N_BUCKETS,
    UNIFORM_MIX,
    density_ratio_reward,
    human_histograms,
    kl_divergence,
    loss_buckets,
    smoothed_histogram,
)


def test_loss_buckets_edges() -> None:
    losses = [0.0, 0.99, 1.0, 4.9, 5.0, 19.9, 20.0, 39.9, 40.0, 100.0]
    assert loss_buckets(losses).tolist() == [0, 0, 1, 2, 3, 4, 5, 5, 6, 6]


def test_smoothed_histogram_sums_to_one_and_has_no_zeros() -> None:
    mass = np.array([3.0, 0, 0, 0, 0, 1.0, 0])
    hist = smoothed_histogram(mass, 4)
    assert hist.sum() == pytest.approx(1.0)
    floor = UNIFORM_MIX / N_BUCKETS
    assert hist[0] == pytest.approx(0.99 * 0.75 + floor)
    assert hist[1] == pytest.approx(floor)
    assert np.allclose(hist, smoothed_histogram(10 * mass, 40))


def test_human_histograms_per_bin() -> None:
    losses = {"best": 0.0, "ok": 3.0, "bad": 30.0}
    human = {1100: ["best", "best", "bad"], 1500: ["ok"]}
    positions, rows = [], []
    for k, moves in human.items():
        for i, move in enumerate(moves):
            pid = f"{k}-{i}"
            positions.append({"position_id": pid, "target_elo": k, "human_move": move})
            rows += [{"position_id": pid, "move_uci": m, "loss": loss} for m, loss in losses.items()]
    hists = human_histograms(positions, pd.DataFrame(rows))
    floor = UNIFORM_MIX / N_BUCKETS
    assert hists[1100][0] == pytest.approx(0.99 * 2 / 3 + floor)
    assert hists[1100][5] == pytest.approx(0.99 * 1 / 3 + floor)
    assert hists[1500][2] == pytest.approx(0.99 + floor)


def test_reward_sign_clip_and_kl() -> None:
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.98, 0.0199, 0.0001])
    reward = density_ratio_reward(p, q, clip=5.0)
    assert reward[0] == pytest.approx(np.log(0.7 / 0.98))
    assert reward[0] < 0 < reward[1]
    assert reward[2] == 5.0
    assert kl_divergence(p, p) == pytest.approx(0.0)
    # Expected reward under q is -KL(q || p) when nothing is clipped.
    unclipped = density_ratio_reward(p, q, clip=100.0)
    assert float(q @ unclipped) == pytest.approx(-kl_divergence(q, p))
