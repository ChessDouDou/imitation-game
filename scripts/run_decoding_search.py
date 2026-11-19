import argparse
import os
import time
from pathlib import Path

import pandas as pd

from imitation.decoding.models import MODEL_NAMES, load_grpo_checkpoint, load_named_model, read_yaml
from imitation.decoding.schedule import SHIFTS, TAUS, choose_schedule, evaluate_schedule, search_grid
from imitation.runinfo import git_commit, hardware_label
from imitation.metric.implied_elo import human_line


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="RQ2: per-bin search over temperature tau(k) and Elo shift g(k).")
    parser.add_argument("--model", default="allie-small", choices=MODEL_NAMES)
    parser.add_argument("--grpo_config", default=None, help="Search on this GRPO checkpoint instead of --model.")
    parser.add_argument("--cache_version", default="v1")
    parser.add_argument("--taus", nargs="+", type=float, default=list(TAUS))
    parser.add_argument("--shifts", nargs="+", type=int, default=list(SHIFTS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    cache = pd.read_parquet(data_dir / f"sf_cache_{args.cache_version}.parquet")
    dev = pd.read_parquet(data_dir / "calib_dev.parquet").to_dict(orient="records")
    test = pd.read_parquet(data_dir / "calib_test.parquet").to_dict(orient="records")
    if args.grpo_config:
        cfg = read_yaml(args.grpo_config)
        name, model = cfg["name"], load_grpo_checkpoint(cfg, data_dir, args.device)
    else:
        name, model = args.model, load_named_model(args.model, data_dir, args.device)
    meta = {"model": name, "seed": args.seed, "git_commit": git_commit(), "hardware": hardware_label(model.device)}

    t0 = time.perf_counter()
    grid = search_grid(
        model, dev, cache, human_line(dev, cache), taus=args.taus, shifts=args.shifts, batch_size=args.batch_size, seed=args.seed
    )
    schedule = choose_schedule(grid)
    result = evaluate_schedule(model, test, cache, human_line(test, cache), schedule, batch_size=args.batch_size, seed=args.seed)
    wall_time_s = time.perf_counter() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.assign(split="dev", **meta).to_csv(out_dir / f"rq2_grid_dev_{name}.csv", index=False)
    result = result.assign(split="test", dev_implied_elo=schedule["implied_elo"].to_numpy(), wall_time_s=wall_time_s, **meta)
    result.to_csv(out_dir / f"rq2_test_{name}.csv", index=False)

    cols = ["k", "shift", "tau", "dev_implied_elo", "implied_elo", "implied_elo_sampled", "move_match", "move_match_sampled"]
    print(result[cols].round(3).to_string(index=False))
    for col in ("implied_elo", "implied_elo_sampled"):
        print(f"test calibration error ({col}): {(result[col] - result['k']).abs().mean():.1f}")
    print(f"{wall_time_s:.0f} s")


if __name__ == "__main__":
    main()
