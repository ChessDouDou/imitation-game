import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import yaml

from imitation.decoding import load_allie, run_global_sweep, save_sweep_results, select_best_global
from imitation.metric.implied_elo import implied_elo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run global temperature and top-p decoding sweep.")
    parser.add_argument("--config", default="configs/global_sweep.yaml")
    parser.add_argument("--positions", default=None, help="Dev positions parquet file.")
    parser.add_argument("--cache", default=None, help="Stockfish cache parquet file.")
    parser.add_argument("--output", default=None, help="Output CSV path override.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    torch.manual_seed(seed)

    data_dir = Path(os.environ["DATA_DIR"])
    model = load_allie(cfg["model_config"], data_dir / cfg["checkpoint_relpath"])
    pos_path = Path(args.positions) if args.positions else data_dir / "calib_dev.parquet"
    cache_path = Path(args.cache) if args.cache else data_dir / "sf_cache_v1.parquet"
    positions = pd.read_parquet(pos_path).to_dict(orient="records")
    cache = pd.read_parquet(cache_path)

    df = run_global_sweep(
        model,
        positions,
        cache,
        implied_elo,
        temperatures=cfg["temperatures"],
        top_ps=cfg["top_ps"],
        include_greedy=cfg["include_greedy"],
        batch_size=cfg["batch_size"],
        seed=seed,
        config_name=cfg["name"],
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
