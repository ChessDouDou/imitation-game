import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from imitation.decoding import DecodingConfig
from imitation.decoding.models import load_grpo_checkpoint, load_named_model, read_yaml
from imitation.runinfo import git_commit, hardware_label
from imitation.eval.roundrobin import Bot, bootstrap_intervals, bradley_terry, play_games, round_robin_pairings


def sample_openings(path: Path, n: int, plies: int, seed: int) -> list[str]:
    with open(path) as f:
        games = [json.loads(line)["moves-uci"].split() for line in f]
    openings = sorted({" ".join(g[:plies]) for g in games if len(g) > plies})
    return random.Random(seed).sample(openings, n)


def method_label(spec: dict) -> str:
    prefix = "grpo+" if "grpo_config" in spec else ""
    if "schedule" in spec:
        return prefix + "schedule"
    if prefix:
        return "grpo"
    return "greedy" if float(spec["temperature"]) == 0 else "temperature"


def build_bots(specs: list[dict], data_dir: Path, device: str | None) -> list[Bot]:
    models = {}
    bots = []
    for spec in specs:
        key = spec.get("grpo_config") or spec["model"]
        if key not in models:
            models[key] = (
                load_grpo_checkpoint(read_yaml(key), data_dir, device)
                if "grpo_config" in spec
                else load_named_model(key, data_dir, device)
            )
        if "schedule" in spec:
            row = pd.read_csv(spec["schedule"]).set_index("k").loc[int(spec["k"])]
            tau, shift = float(row["tau"]), int(row["shift"])
        else:
            tau, shift = float(spec["temperature"]), int(spec.get("shift", 0))
        if tau == 0:
            decoding = DecodingConfig("greedy", elo_shift=shift)
        else:
            decoding = DecodingConfig("temperature", temperature=tau, elo_shift=shift)
        bots.append(Bot(spec["name"], models[key], int(spec["k"]), decoding))
    return bots


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Bot round-robin with Bradley-Terry ratings (independent strength check).")
    parser.add_argument("--config", default="configs/roundrobin.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()
    cfg = read_yaml(args.config)

    bots = build_bots(cfg["bots"], data_dir, args.device)
    openings = sample_openings(
        data_dir / "data/lichess-2022-blitz-test/2022-test-annotated.jsonl", cfg["n_openings"], cfg["opening_plies"], cfg["seed"]
    )
    pairings = round_robin_pairings(bots, openings)
    print(f"{len(bots)} bots, {len(pairings)} games")

    t0 = time.perf_counter()
    games = pd.DataFrame(play_games(pairings, batch_size=cfg["batch_size"], seed=cfg["seed"], max_plies=cfg["max_plies"]))
    wall_time_s = time.perf_counter() - t0

    by_name = {b.name: b for b in bots}
    methods = {spec["name"]: method_label(spec) for spec in cfg["bots"]}
    records = games.to_dict(orient="records")
    anchor = float(np.mean([b.k for b in bots]))
    ratings = bradley_terry(records, anchor_mean=anchor)
    intervals = bootstrap_intervals(records, anchor_mean=anchor, n_boot=cfg.get("n_boot", 200), seed=cfg["seed"])
    table = pd.DataFrame(
        [
            {
                "bot": n,
                "k": by_name[n].k,
                "method": methods[n],
                "temperature": 0.0 if by_name[n].decoding.strategy == "greedy" else by_name[n].decoding.temperature,
                "shift": by_name[n].decoding.elo_shift,
                "rating": r,
                "ci_lo": intervals[n][0],
                "ci_hi": intervals[n][1],
            }
            for n, r in ratings.items()
        ]
    ).sort_values(["method", "k"])
    meta = {"config": cfg["name"], "seed": cfg["seed"], "git_commit": git_commit(), "hardware": hardware_label(bots[0].model.device)}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    games.assign(**meta).to_csv(out_dir / f"{cfg['name']}_games.csv", index=False)
    table.assign(n_games=len(games), wall_time_s=wall_time_s, **meta).to_csv(out_dir / f"{cfg['name']}_ratings.csv", index=False)

    print(table.round(1).to_string(index=False))
    print(f"draws {np.mean(games['result'] == 0.5):.2f}, mean plies {games['plies'].mean():.0f}, {wall_time_s:.0f} s")
    print("ratings are anchored so their mean equals the mean target k; compare spacing, not level")


if __name__ == "__main__":
    main()
