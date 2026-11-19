import pandas as pd
import pytest

from imitation.metric.implied_elo import bin_stats, fit_elo_map, implied_elo, lookup_losses, stat_to_elo

LOSSES = {"best": 0.0, "ok": 4.0, "bad": 30.0}
HUMAN = {1100: ["bad", "ok", "ok", "ok"], 1300: ["ok", "ok", "ok", "best"], 1500: ["ok", "best", "best", "best"]}


def make_data() -> tuple[list[dict], pd.DataFrame]:
    positions, rows = [], []
    for k, human_moves in HUMAN.items():
        for i, move in enumerate(human_moves):
            pid = f"{k}-{i}"
            positions.append({"position_id": pid, "target_elo": k, "human_move": move})
            rows += [{"position_id": pid, "move_uci": m, "loss": loss} for m, loss in LOSSES.items()]
    return positions, pd.DataFrame(rows)


def test_bin_stats_mean_loss_and_blunder_rate() -> None:
    positions, cache = make_data()
    losses = lookup_losses(positions, [p["human_move"] for p in positions], cache)
    assert bin_stats(positions, losses, "mean_loss") == {1100: 10.5, 1300: 3.0, 1500: 1.0}
    assert bin_stats(positions, losses, "blunder_rate") == {1100: 0.25, 1300: 0.0, 1500: 0.0}


def test_humans_map_back_to_their_own_bin() -> None:
    positions, cache = make_data()
    elo = implied_elo(positions, [p["human_move"] for p in positions], cache)
    assert elo == {1100: pytest.approx(1100), 1300: pytest.approx(1300), 1500: pytest.approx(1500)}


def test_always_best_move_is_stronger_than_every_bin() -> None:
    positions, cache = make_data()
    elo = implied_elo(positions, ["best"] * len(positions), cache)
    assert all(v == pytest.approx(1600) for v in elo.values())


def test_always_ok_move_reads_between_bins() -> None:
    positions, cache = make_data()
    elo = implied_elo(positions, ["ok"] * len(positions), cache)
    assert all(v == pytest.approx(1300 - 200 * (4.0 - 3.0) / (10.5 - 3.0)) for v in elo.values())


def test_fit_pools_bins_that_break_monotonicity() -> None:
    stat, elo = fit_elo_map({1100: 10.0, 1300: 12.0, 1500: 8.0})
    assert list(stat) == [8.0, 11.0]
    assert list(elo) == [1500.0, 1200.0]


def test_fit_rejects_flat_statistic() -> None:
    with pytest.raises(ValueError):
        fit_elo_map({1100: 5.0, 1300: 5.0, 1500: 5.0})


def test_extrapolation_is_linear_at_both_ends() -> None:
    stat, elo = fit_elo_map({1100: 9.0, 1300: 5.0, 1500: 3.0})
    assert stat_to_elo(2.0, stat, elo) == pytest.approx(1600)
    assert stat_to_elo(13.0, stat, elo) == pytest.approx(900)


def test_missing_cache_entry_raises() -> None:
    positions, cache = make_data()
    with pytest.raises(KeyError):
        lookup_losses(positions[:1], ["not-a-move"], cache)
