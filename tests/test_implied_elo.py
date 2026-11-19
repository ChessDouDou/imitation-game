import numpy as np
import pandas as pd
import pytest

from imitation.metric.implied_elo import (
    balanced_positions,
    bin_stats,
    fit_elo_map,
    implied_elo,
    implied_elo_quantile,
    lookup_losses,
)

LOSSES = {"best": 0.0, "ok": 4.0, "bad": 30.0}
CPS = {"best": 50, "ok": -20, "bad": -400}
HUMAN = {
    1100: ["bad", "ok", "best", "best", "best"],
    1300: ["ok", "ok", "ok", "ok", "ok"],
    1500: ["ok", "ok", "ok", "best", "best"],
}


def make_data() -> tuple[list[dict], pd.DataFrame]:
    positions, rows = [], []
    for k, human_moves in HUMAN.items():
        for i, move in enumerate(human_moves):
            pid = f"{k}-{i}"
            positions.append({"position_id": pid, "target_elo": k, "human_move": move})
            rows += [{"position_id": pid, "move_uci": m, "loss": LOSSES[m], "cp": CPS[m]} for m in LOSSES]
    return positions, pd.DataFrame(rows)


def test_decided_positions_are_dropped() -> None:
    positions, cache = make_data()
    decided = {"position_id": "decided", "target_elo": 1100, "human_move": "best"}
    cache = pd.concat([cache, pd.DataFrame([{"position_id": "decided", "move_uci": "best", "loss": 0.0, "cp": 900}])])
    keep = balanced_positions([*positions, decided], cache)
    assert keep[:-1].all() and not keep[-1]
    with_decided = implied_elo([*positions, decided], [p["human_move"] for p in positions] + ["best"], cache)
    assert with_decided == implied_elo(positions, [p["human_move"] for p in positions], cache)


def test_bin_stats_mean_loss_and_blunder_rate() -> None:
    positions, cache = make_data()
    losses = lookup_losses(positions, [p["human_move"] for p in positions], cache)
    assert bin_stats(positions, losses, "mean_loss") == {1100: 6.8, 1300: 4.0, 1500: 2.4}
    assert bin_stats(positions, losses, "blunder_rate") == {1100: 0.2, 1300: 0.0, 1500: 0.0}


def test_fit_is_least_squares_line() -> None:
    slope, intercept = fit_elo_map({1100: 9.0, 1300: 5.0, 1500: 3.0})
    assert slope == pytest.approx(-1200 / (56 / 3))
    assert intercept == pytest.approx(1300 - slope * 17 / 3)
    assert intercept + slope * 9.0 == pytest.approx(1085.71, abs=0.01)


def test_fit_rejects_flat_or_increasing_statistic() -> None:
    with pytest.raises(ValueError):
        fit_elo_map({1100: 5.0, 1300: 5.0, 1500: 5.0})
    with pytest.raises(ValueError):
        fit_elo_map({1100: 3.0, 1300: 5.0, 1500: 9.0})


def test_humans_on_a_linear_curve_map_back_exactly() -> None:
    positions, cache = make_data()
    stats = {1100: 6.8, 1300: 4.0, 1500: 2.4}
    slope, intercept = fit_elo_map(stats)
    elo = implied_elo(positions, [p["human_move"] for p in positions], cache)
    assert elo == {k: pytest.approx(intercept + slope * v) for k, v in stats.items()}
    assert all(abs(elo[k] - k) < 60 for k in elo)


def test_stronger_and_weaker_play_read_outside_the_bins() -> None:
    positions, cache = make_data()
    best = implied_elo(positions, ["best"] * len(positions), cache)
    bad = implied_elo(positions, ["bad"] * len(positions), cache)
    assert all(v > 1500 for v in best.values())
    assert all(v < 1100 for v in bad.values())


def test_bootstrap_interval_brackets_the_estimate() -> None:
    positions, cache = separated_bins(100)
    moves = ["m"] * len(positions)
    point = implied_elo(positions, moves, cache)
    lo = implied_elo_quantile(positions, moves, cache, q=0.025)
    hi = implied_elo_quantile(positions, moves, cache, q=0.975)
    for k in point:
        assert lo[k] < point[k] < hi[k]
    assert implied_elo_quantile(positions, moves, cache, q=0.025) == lo


def separated_bins(n_per_bin: int, seed: int = 0) -> tuple[list[dict], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    means = {1100: 10.0, 1300: 6.0, 1500: 2.0}
    positions, rows = [], []
    for k, mean in means.items():
        for i in range(n_per_bin):
            pid = f"{k}-{i}"
            positions.append({"position_id": pid, "target_elo": k, "human_move": "h"})
            rows.append({"position_id": pid, "move_uci": "h", "loss": max(0.0, rng.normal(mean, 1.0)), "cp": 0})
            rows.append({"position_id": pid, "move_uci": "m", "loss": max(0.0, rng.normal(5.0, 2.0)), "cp": 0})
    return positions, pd.DataFrame(rows)


def test_bootstrap_interval_is_undefined_when_the_human_line_is_unstable() -> None:
    positions, cache = make_data()
    moves = ["ok"] * len(positions)
    assert all(np.isnan(v) for v in implied_elo_quantile(positions, moves, cache, 0.975).values())


def test_bootstrap_interval_shrinks_with_more_positions() -> None:
    widths = []
    for n in (20, 200):
        positions, cache = separated_bins(n)
        moves = ["m"] * len(positions)
        lo = implied_elo_quantile(positions, moves, cache, 0.025)
        hi = implied_elo_quantile(positions, moves, cache, 0.975)
        widths.append({k: hi[k] - lo[k] for k in lo})
    assert all(widths[1][k] < 0.5 * widths[0][k] for k in widths[0])


def test_missing_cache_entry_raises() -> None:
    positions, cache = make_data()
    with pytest.raises(KeyError):
        lookup_losses(positions[:1], ["not-a-move"], cache)
