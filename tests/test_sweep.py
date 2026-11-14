from pathlib import Path

import pandas as pd
import pytest
import torch
from optimum.bettertransformer import BetterTransformer
from transformers import AutoModelForCausalLM, GPT2Config

from modeling.data import UCITokenizer
from modeling.model import CausalLMWithControlToken, CausalLMWithRegressionHead

from imitation.decoding import (
    AllieModel,
    build_global_configs,
    build_stub_cache,
    compute_calibration_error,
    compute_move_match,
    run_global_sweep,
    save_sweep_results,
    select_best_global,
    stub_implied_elo,
)


def _make_tiny_allie(max_length: int = 64) -> AllieModel:
    torch.manual_seed(0)
    tokenizer = UCITokenizer(max_length=max_length)
    cfg = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=max_length,
        n_embd=32,
        n_layer=2,
        n_head=2,
    )
    base = BetterTransformer.transform(AutoModelForCausalLM.from_config(cfg))
    model = CausalLMWithRegressionHead(CausalLMWithControlToken(base))
    model.eval()
    return AllieModel(model=model, tokenizer=tokenizer, device=torch.device("cpu"))


def _sample_positions() -> list[dict]:
    return [
        {"position_id": 0, "moves_uci": "", "target_elo": 1100, "human_move": "e2e4"},
        {"position_id": 1, "moves_uci": "e2e4", "target_elo": 1100, "human_move": "e7e5"},
        {"position_id": 2, "moves_uci": "e2e4 e7e5", "target_elo": 1500, "human_move": "g1f3"},
        {"position_id": 3, "moves_uci": "d2d4 d7d5", "target_elo": 2100, "human_move": "c2c4"},
    ]


def test_compute_move_match_and_calibration_error() -> None:
    positions = _sample_positions()
    moves = ["e2e4", "c7c5", "g1f3", "g1f3"]
    overall, per_bin = compute_move_match(positions, moves)
    assert overall == pytest.approx(0.5)
    assert per_bin == {1100: pytest.approx(0.5), 1500: pytest.approx(1.0), 2100: pytest.approx(0.0)}

    cal_err = compute_calibration_error({1100: 1200.0, 1500: 1400.0, 2100: 2100.0})
    assert cal_err == pytest.approx(200.0 / 3.0)


def test_build_global_configs() -> None:
    cfgs = build_global_configs(temperatures=[0.5, 1.0], top_ps=[0.9], include_greedy=True)
    assert [(c.strategy, c.temperature, c.top_p) for c in cfgs] == [
        ("greedy", 1.0, 1.0),
        ("temperature", 0.5, 1.0),
        ("temperature", 1.0, 1.0),
        ("top_p", 1.0, 0.9),
    ]


def test_run_global_sweep_with_stub_cache_and_csv_roundtrip(tmp_path: Path) -> None:
    allie = _make_tiny_allie()
    positions = _sample_positions()
    cache = build_stub_cache(positions)

    df = run_global_sweep(
        allie,
        positions,
        cache,
        stub_implied_elo,
        temperatures=[0.5, 1.0],
        top_ps=[0.8, 0.95],
        include_greedy=True,
        batch_size=2,
        seed=0,
        config_name="test-sweep",
    )

    assert len(df) == 5
    assert list(df["strategy"]) == ["greedy", "temperature", "temperature", "top_p", "top_p"]
    assert (df["ms_per_move"] > 0.0).all()
    assert ((df["move_match"] >= 0.0) & (df["move_match"] <= 1.0)).all()
    assert (df["cal_error"] >= 0.0).all()
    for col in ("elo_1100", "elo_1500", "elo_2100", "match_1100", "seed", "git_commit", "hardware"):
        assert col in df.columns

    best = select_best_global(df)
    assert best["cal_error"] == df["cal_error"].min()

    out_csv = save_sweep_results(df, tmp_path / "sweep.csv")
    loaded = pd.read_csv(out_csv)
    assert len(loaded) == 5
