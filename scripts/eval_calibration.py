import argparse
import os
from pathlib import Path

import pandas as pd

from imitation.decoding import load_allie, run_global_sweep, save_sweep_results
from imitation.decoding.maia import load_maia2
from imitation.metric.implied_elo import implied_elo

ALLIE_CONFIGS = {
    "allie-small": ("third_party/allie/pretrain_config/ablations/small.yaml", "models/ablations/small/best.pt"),
    "allie-medium": ("third_party/allie/pretrain_config/medium.yaml", "models/medium/best.pt"),
}


def load_model(name: str, data_dir: Path, device: str):
    if name == "maia2-blitz":
        return load_maia2(data_dir / "models/maia2", device=device)
    config, checkpoint = ALLIE_CONFIGS[name]
    return load_allie(config, data_dir / checkpoint, device=device)


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="RQ1: implied Elo per bin for released models, greedy vs sampling.")
    parser.add_argument("--models", nargs="+", default=["allie-small", "allie-medium", "maia2-blitz"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--cache_version", default="v1")
    parser.add_argument("--temperatures", nargs="*", type=float, default=[1.0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/rq1_calibration.csv")
    args = parser.parse_args()

    positions = pd.read_parquet(data_dir / f"calib_{args.split}.parquet").to_dict(orient="records")
    cache = pd.read_parquet(data_dir / f"sf_cache_{args.cache_version}.parquet")

    frames = []
    for name in args.models:
        model = load_model(name, data_dir, args.device)
        df = run_global_sweep(
            model,
            positions,
            cache,
            implied_elo,
            temperatures=args.temperatures,
            include_greedy=True,
            batch_size=args.batch_size,
            seed=args.seed,
            config_name=name,
        )
        df.insert(0, "split", args.split)
        frames.append(df)
        elo_cols = [c for c in df.columns if c.startswith("elo_")]
        print(df[["config", "strategy", "temperature", "cal_error", "move_match", *elo_cols]].round(1).to_string(index=False))

    save_sweep_results(pd.concat(frames, ignore_index=True), args.output)


if __name__ == "__main__":
    main()
