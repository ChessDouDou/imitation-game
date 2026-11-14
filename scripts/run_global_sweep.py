import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from optimum.bettertransformer import BetterTransformer
from transformers import AutoModelForCausalLM, GPT2Config

from modeling.data import UCITokenizer
from modeling.model import CausalLMWithControlToken, CausalLMWithRegressionHead

from imitation.decoding import (
    AllieModel,
    build_stub_cache,
    load_allie,
    run_global_sweep,
    save_sweep_results,
    select_best_global,
    stub_implied_elo,
)


def _make_stub_positions(elo_bins: list[int]) -> list[dict[str, Any]]:
    openings = [
        ("", "e2e4"),
        ("e2e4", "e7e5"),
        ("e2e4 e7e5", "g1f3"),
        ("d2d4 d7d5", "c2c4"),
    ]
    positions: list[dict[str, Any]] = []
    for i, k in enumerate(elo_bins):
        moves_uci, human_move = openings[i % len(openings)]
        positions.append(
            {
                "position_id": i,
                "moves_uci": moves_uci,
                "target_elo": k,
                "human_move": human_move,
            }
        )
    return positions


def _make_tiny_allie(max_length: int = 64) -> AllieModel:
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


def _resolve_real_implied_elo():
    try:
        from imitation.metric.implied_elo import implied_elo
    except ImportError as exc:
        raise RuntimeError(
            "imitation.metric.implied_elo is not implemented yet; run with --stub for local smoke tests."
        ) from exc
    return implied_elo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run global temperature and top-p decoding sweep.")
    parser.add_argument("--config", default="configs/global_sweep.yaml")
    parser.add_argument("--positions", default=None, help="Parquet or JSONL dev positions file.")
    parser.add_argument("--cache", default=None, help="Stockfish cache parquet file.")
    parser.add_argument("--output", default=None, help="Output CSV path override.")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Run with a tiny local Allie model, synthetic positions, and stub Stockfish cache.",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)

    if args.stub:
        model = _make_tiny_allie()
        positions = _make_stub_positions(cfg["eval"]["elo_bins"])
        cache = build_stub_cache(positions)
        implied_elo_fn = stub_implied_elo
        config_name = f"{cfg['name']}-stub"
    else:
        data_dir = Path(os.environ["DATA_DIR"])
        ckpt_path = data_dir / cfg["checkpoint_relpath"]
        model = load_allie(
            cfg["model_config"],
            ckpt_path,
            precision=cfg.get("precision", "float32"),
        )
        pos_path = Path(args.positions) if args.positions else data_dir / "calib_dev.parquet"
        cache_path = Path(args.cache) if args.cache else data_dir / "sf_cache_v1.parquet"
        positions_df = (
            pd.read_json(pos_path, lines=True)
            if pos_path.suffix == ".jsonl"
            else pd.read_parquet(pos_path)
        )
        positions = positions_df.to_dict(orient="records")
        cache = pd.read_parquet(cache_path)
        implied_elo_fn = _resolve_real_implied_elo()
        config_name = cfg["name"]

    df = run_global_sweep(
        model,
        positions,
        cache,
        implied_elo_fn,
        temperatures=cfg.get("temperatures", []),
        top_ps=cfg.get("top_ps", []),
        include_greedy=bool(cfg.get("include_greedy", True)),
        batch_size=int(cfg.get("batch_size", 32)),
        seed=seed,
        config_name=config_name,
    )

    out_path = args.output or cfg["output_csv"]
    save_sweep_results(df, out_path)
    best = select_best_global(df)
    print(
        f"Saved {len(df)} rows to {out_path}. "
        f"Best: {best['strategy']} (tau={best['temperature']}, top_p={best['top_p']}), "
        f"cal_error={best['cal_error']:.1f}, move_match={best['move_match']:.3f}, "
        f"ms/move={best['ms_per_move']:.2f}"
    )


if __name__ == "__main__":
    main()
