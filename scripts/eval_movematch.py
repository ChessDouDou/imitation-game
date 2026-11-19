import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch

from imitation.data.allie_test import load_allie_test, mover_elo
from imitation.data.calib_positions import bin_center
from imitation.decoding import load_allie, predict_game_moves
from imitation.runinfo import git_commit, hardware_label


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Allie top-1 move-match on the 2022 blitz test split.")
    parser.add_argument("--config", default="third_party/allie/pretrain_config/ablations/small.yaml")
    parser.add_argument("--checkpoint", default=str(data_dir / "models/ablations/small/best.pt"))
    parser.add_argument("--data", default=str(data_dir / "data/lichess-2022-blitz-test/2022-test-annotated.jsonl"))
    parser.add_argument("--n_games", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="results/allie_small_movematch.csv")
    args = parser.parse_args()

    model = load_allie(args.config, args.checkpoint, device=args.device)
    games = load_allie_test(args.data, args.n_games)

    t0 = time.perf_counter()
    preds = predict_game_moves(model, games, batch_size=args.batch_size)
    wall_time_s = time.perf_counter() - t0

    rows = []
    for game, game_preds in zip(games, preds):
        for ply, pred in enumerate(game_preds):
            elo = mover_elo(game, ply)
            rows.append({"bin": bin_center(elo), "hit": pred == game.moves[ply]})
    df = pd.DataFrame(rows)

    summary = df.groupby("bin")["hit"].agg(["mean", "size"]).reset_index()
    summary.columns = ["bin", "move_match", "n_positions"]
    overall = pd.DataFrame([{"bin": "all", "move_match": df["hit"].mean(), "n_positions": len(df)}])
    out = pd.concat([overall, summary.astype({"bin": int}).astype({"bin": str})], ignore_index=True)
    out["n_games"] = len(games)
    out["git_commit"] = git_commit()
    out["hardware"] = hardware_label(model.device)
    out["wall_time_s"] = round(wall_time_s, 1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out[["bin", "move_match", "n_positions"]].to_string(index=False))
    print(f"{len(games)} games, {len(df)} positions, {wall_time_s:.0f}s on {model.device}")


if __name__ == "__main__":
    main()
