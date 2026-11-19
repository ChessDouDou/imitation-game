import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd

from imitation.data.calib_positions import sample_game_positions


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Sample dev/test calibration positions per rating bin.")
    parser.add_argument("--data", default=str(data_dir / "data/lichess-2022-blitz-test/2022-test-annotated.jsonl"))
    parser.add_argument("--n_per_bin", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default=str(data_dir))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    with open(args.data) as f:
        for line in f:
            rows.extend(sample_game_positions(json.loads(line), rng))
    df = pd.DataFrame(rows)

    for split in ("dev", "test"):
        part = df[df["split"] == split]
        sampled = (
            part.sample(frac=1, random_state=args.seed)
            .groupby("target_elo")
            .head(args.n_per_bin)
            .sort_values("position_id")
            .reset_index(drop=True)
        )
        out = Path(args.out_dir) / f"calib_{split}.parquet"
        sampled.to_parquet(out, index=False)
        print(out, len(sampled))
        print(sampled["target_elo"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
