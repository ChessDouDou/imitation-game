import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from maia2 import model as maia2_model

ALLIE_WEIGHTS = {
    "small": ["ablations/small/best.pt", "ablations/small/config.yaml"],
    "medium": ["medium/best.pt", "medium/config.yaml"],
}


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Download the public weights and data into DATA_DIR.")
    parser.add_argument("--skip_medium", action="store_true", help="Skip Allie-medium (7.3GB).")
    args = parser.parse_args()

    weights = ALLIE_WEIGHTS["small"] + ([] if args.skip_medium else ALLIE_WEIGHTS["medium"])
    snapshot_download("yimingzhang/allie-models", repo_type="dataset", local_dir=data_dir / "models", allow_patterns=weights)
    snapshot_download(
        "yimingzhang/allie-data",
        repo_type="dataset",
        local_dir=data_dir / "data",
        allow_patterns=["lichess-2022-blitz-test/*", "lichess-2022-blitz-sampled/*"],
    )
    maia2_model.from_pretrained(type="blitz", device="cpu", save_root=str(data_dir / "models/maia2"))
    print(f"public files are in {data_dir}; link calib_*.parquet, sf_cache_v1.parquet, and checkpoints/ from the team folder on Delta (docs/delta.md, Shared data)")


if __name__ == "__main__":
    main()
