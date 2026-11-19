import numpy as np
import pandas as pd
import pytest
import torch

from imitation.decoding import DecodingConfig, generate_moves, position_to_game
from imitation.decoding.schedule import (
    batched_legal_logits,
    choose_schedule,
    evaluate_schedule,
    sample_moves,
    search_grid,
)

OPENINGS = ["", "e2e4", "e2e4 e7e5", "d2d4 d7d5", "g1f3", "c2c4 e7e5"]


def make_data() -> tuple[list[dict], pd.DataFrame]:
    positions, rows = [], []
    for i, moves in enumerate(OPENINGS):
        pos = {"position_id": f"g{i}-0", "moves_uci": moves, "target_elo": 1100 if i % 2 else 1900}
        legal = position_to_game(pos).legal_moves
        pos["human_move"] = legal[0]
        positions.append(pos)
        rows += [{"position_id": pos["position_id"], "move_uci": m, "loss": float(r % 5), "cp": 0} for r, m in enumerate(legal)]
    return positions, pd.DataFrame(rows)


def test_reused_logits_match_generate_moves(tiny_allie) -> None:
    positions, _ = make_data()
    for shift in (-300, 0, 400):
        logits = batched_legal_logits(tiny_allie, positions, shift, batch_size=4)
        greedy = sample_moves(logits, 0.0, torch.Generator().manual_seed(0))
        assert greedy == generate_moves(tiny_allie, DecodingConfig("greedy", elo_shift=shift), positions)
        sampled = sample_moves(logits, 1.0, torch.Generator().manual_seed(3))
        cfg = DecodingConfig("temperature", temperature=1.0, elo_shift=shift)
        assert sampled == generate_moves(tiny_allie, cfg, positions, batch_size=len(positions), seed=3)


def test_grid_rows_apply_the_human_line(tiny_allie) -> None:
    positions, cache = make_data()
    line = (-100.0, 2000.0)
    grid = search_grid(tiny_allie, positions, cache, line, taus=(0.0, 1.0), shifts=(-200, 0), batch_size=4)
    assert len(grid) == 2 * 2 * 2
    assert set(grid["k"]) == {1100, 1900}
    row = grid[(grid["k"] == 1100) & (grid["shift"] == 0) & (grid["tau"] == 0.0)].iloc[0]
    bin_pos = [p for p in positions if p["target_elo"] == 1100]
    moves = generate_moves(tiny_allie, DecodingConfig("greedy"), bin_pos)
    loss = cache.set_index(["position_id", "move_uci"])["loss"]
    mean_loss = np.mean([loss[(p["position_id"], m)] for p, m in zip(bin_pos, moves)])
    match = np.mean([m == p["human_move"] for p, m in zip(bin_pos, moves)])
    for suffix in ("", "_sampled"):
        assert row[f"implied_elo{suffix}"] == pytest.approx(2000.0 - 100.0 * mean_loss)
        assert row[f"move_match{suffix}"] == pytest.approx(match)


def test_expected_columns_average_over_the_policy(tiny_allie) -> None:
    positions, cache = make_data()
    line = (-100.0, 2000.0)
    row = search_grid(tiny_allie, positions, cache, line, taus=(1.0,), shifts=(0,), batch_size=4).iloc[0]
    bin_pos = [p for p in positions if p["target_elo"] == row["k"]]
    loss = cache.set_index(["position_id", "move_uci"])["loss"]
    expected_loss, p_human = [], []
    for pos, (legal, lg) in zip(bin_pos, batched_legal_logits(tiny_allie, bin_pos, 0, 4)):
        probs = torch.softmax(lg, 0)
        expected_loss.append(sum(float(p) * loss[(pos["position_id"], m)] for p, m in zip(probs, legal)))
        p_human.append(float(probs[legal.index(pos["human_move"])]))
    assert row["implied_elo"] == pytest.approx(2000.0 - 100.0 * np.mean(expected_loss), rel=1e-5)
    assert row["move_match"] == pytest.approx(np.mean(p_human), rel=1e-5)


def test_choose_schedule_minimizes_error_then_prefers_move_match() -> None:
    grid = pd.DataFrame(
        [
            {"k": 1100, "shift": 0, "tau": 1.0, "implied_elo": 1400.0, "move_match": 0.5},
            {"k": 1100, "shift": -200, "tau": 1.2, "implied_elo": 1150.0, "move_match": 0.3},
            {"k": 1100, "shift": -400, "tau": 0.7, "implied_elo": 1050.0, "move_match": 0.4},
            {"k": 1900, "shift": 0, "tau": 0.0, "implied_elo": 1950.0, "move_match": 0.6},
        ]
    )
    schedule = choose_schedule(grid)
    assert schedule[["k", "shift", "tau"]].values.tolist() == [[1100, -400, 0.7], [1900, 0, 0.0]]


def test_evaluate_schedule_uses_each_bins_choice(tiny_allie) -> None:
    positions, cache = make_data()
    schedule = pd.DataFrame([{"k": 1100, "shift": -200, "tau": 0.0}, {"k": 1900, "shift": 300, "tau": 1.0}])
    result = evaluate_schedule(tiny_allie, positions, cache, (-100.0, 2000.0), schedule, batch_size=4)
    assert result[["k", "shift", "tau"]].values.tolist() == [[1100, -200, 0.0], [1900, 300, 1.0]]
    assert (result["n_positions"] == 3).all()
