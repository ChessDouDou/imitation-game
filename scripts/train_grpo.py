import argparse
import os
from pathlib import Path
import time

import pandas as pd
import torch
import yaml

from imitation.decoding import load_allie
from imitation.decoding.sweep import _git_commit, _hardware_label
from imitation.metric.implied_elo import balanced_positions
from imitation.train.grpo import GRPOConfig, is_val, train


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO + LoRA fine-tuning on the calibration dev positions.")
    parser.add_argument("--config", default="configs/grpo_small.yaml")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    grpo_cfg = GRPOConfig(seed=int(cfg["seed"]), **cfg["grpo"])

    data_dir = Path(os.environ["DATA_DIR"])
    model = load_allie(cfg["model_config"], data_dir / cfg["checkpoint_relpath"], device=args.device)
    positions = pd.read_parquet(data_dir / "calib_dev.parquet").to_dict(orient="records")
    cache = pd.read_parquet(data_dir / f"sf_cache_{cfg['cache_version']}.parquet")

    keep = balanced_positions(positions, cache)
    positions = [p for p, k in zip(positions, keep) if k]
    train_positions = [p for p in positions if not is_val(p["game_id"])]
    val_positions = [p for p in positions if is_val(p["game_id"])]

    t0 = time.perf_counter()
    log, best_state = train(model, train_positions, val_positions, cache, grpo_cfg)
    wall_time_s = time.perf_counter() - t0

    out_dir = data_dir / "checkpoints" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "lora.pt")
    df = pd.DataFrame(log).assign(
        config=cfg["name"],
        seed=grpo_cfg.seed,
        exact=grpo_cfg.exact,
        n_train=len(train_positions),
        n_val=len(val_positions),
        git_commit=_git_commit(),
        hardware=_hardware_label(model.device),
        wall_time_s=wall_time_s,
    )
    df.to_csv(out_dir / "log.csv", index=False)
    print(df[["step", "human_kl", "ref_kl"]].round(4).to_string(index=False))
    print(f"Saved LoRA weights and log to {out_dir} ({wall_time_s:.0f} s).")


if __name__ == "__main__":
    main()
