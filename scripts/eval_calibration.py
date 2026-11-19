import argparse
import functools
import os
from pathlib import Path

import pandas as pd
import torch
import yaml

from imitation.decoding import load_allie, run_global_sweep, save_sweep_results
from imitation.decoding.maia import load_maia2
from imitation.decoding.sweep import compute_calibration_error
from imitation.metric.implied_elo import implied_elo
from imitation.train.grpo import load_lora

ALLIE_CONFIGS = {
    "allie-small": ("third_party/allie/pretrain_config/ablations/small.yaml", "models/ablations/small/best.pt"),
    "allie-medium": ("third_party/allie/pretrain_config/medium.yaml", "models/medium/best.pt"),
}
EXTRA_ELO_FNS = {"blunder": functools.partial(implied_elo, stat="blunder_rate")}


def load_model(name: str, data_dir: Path, device: str | None):
    if name == "maia2-blitz":
        return load_maia2(data_dir / "models/maia2", device=device or "auto")
    config, checkpoint = ALLIE_CONFIGS[name]
    return load_allie(config, data_dir / checkpoint, device=device)


def read_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_grpo_model(cfg: dict, data_dir: Path, device: str | None):
    model = load_allie(cfg["model_config"], data_dir / cfg["checkpoint_relpath"], device=device)
    state = torch.load(data_dir / "checkpoints" / cfg["name"] / "lora.pt", map_location="cpu")
    load_lora(model, state, cfg["grpo"]["lora_rank"], cfg["grpo"]["lora_alpha"])
    return model


def human_row(positions: list[dict], cache: pd.DataFrame, split: str) -> dict:
    moves = [p["human_move"] for p in positions]
    row = {"split": split, "config": "human", "strategy": "human", "n_positions": len(positions)}
    for prefix, fn in {"": implied_elo, **{f"{n}_": f for n, f in EXTRA_ELO_FNS.items()}}.items():
        per_bin = fn(positions, moves, cache)
        row[f"{prefix}cal_error"] = compute_calibration_error(per_bin)
        row.update({f"{prefix}elo_{k}": v for k, v in per_bin.items()})
    return row


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Implied Elo per bin for released (RQ1) and GRPO-tuned (RQ3) models.")
    parser.add_argument("--models", nargs="*", default=["allie-small", "allie-medium", "maia2-blitz"])
    parser.add_argument("--grpo_configs", nargs="*", default=[], help="GRPO YAMLs whose checkpoints/<name>/lora.pt to evaluate.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--cache_version", default="v1")
    parser.add_argument("--temperatures", nargs="*", type=float, default=[1.0])
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/rq1_calibration.csv")
    args = parser.parse_args()

    positions = pd.read_parquet(data_dir / f"calib_{args.split}.parquet").to_dict(orient="records")
    cache = pd.read_parquet(data_dir / f"sf_cache_{args.cache_version}.parquet")

    models = [(name, lambda name=name: load_model(name, data_dir, args.device)) for name in args.models]
    for cfg in map(read_yaml, args.grpo_configs):
        models.append((cfg["name"], lambda cfg=cfg: load_grpo_model(cfg, data_dir, args.device)))

    frames = [pd.DataFrame([human_row(positions, cache, args.split)])]
    for name, load in models:
        df = run_global_sweep(
            load(),
            positions,
            cache,
            implied_elo,
            temperatures=args.temperatures,
            include_greedy=True,
            batch_size=args.batch_size,
            seed=args.seed,
            config_name=name,
            extra_elo_fns=EXTRA_ELO_FNS,
        )
        df.insert(0, "split", args.split)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    save_sweep_results(out, args.output)
    elo_cols = [c for c in out.columns if c.startswith("elo_")]
    show = ["config", "strategy", "temperature", "cal_error", "blunder_cal_error", "move_match", *elo_cols]
    print(out[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
