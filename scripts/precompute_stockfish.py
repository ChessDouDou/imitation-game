import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from imitation.metric.stockfish import evaluate_position, open_engine

_engine = None


def _init_worker() -> None:
    global _engine
    _engine = open_engine()


def _run_chunk(job: tuple[Path, list[dict], int, bool]) -> int:
    out_path, rows, nodes, multipv = job
    records = []
    for row in rows:
        for rec in evaluate_position(_engine, row["moves_uci"], nodes, multipv):
            records.append({"position_id": row["position_id"], **rec})
    tmp_path = out_path.with_suffix(".tmp")
    pd.DataFrame(records).to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    return len(rows)


def main() -> None:
    data_dir = Path(os.environ["DATA_DIR"])
    parser = argparse.ArgumentParser(description="Evaluate every legal move of every calibration position.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--nodes", type=int, default=100_000, help="Per legal move, or per position with --multipv.")
    parser.add_argument("--multipv", action="store_true", help="One search per position scoring all legal moves.")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out = data_dir / f"sf_cache_{args.version}.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; caches are never overwritten, pick a new --version")
    parts_dir = data_dir / f"sf_cache_{args.version}_parts"
    parts_dir.mkdir(exist_ok=True)

    positions = pd.concat(
        [pd.read_parquet(data_dir / f"calib_{split}.parquet") for split in ("dev", "test")]
    )[["position_id", "moves_uci"]]
    if args.limit is not None:
        positions = positions.head(args.limit)
    records = positions.to_dict(orient="records")

    jobs = []
    for i in range(0, len(records), args.chunk_size):
        part = parts_dir / f"{i // args.chunk_size:05d}.parquet"
        if not part.exists():
            jobs.append((part, records[i : i + args.chunk_size], args.nodes, args.multipv))
    mode = "multipv" if args.multipv else "per-move"
    print(f"{len(records)} positions, {len(jobs)} chunks to run, {args.workers} workers, {args.nodes} nodes {mode}")

    t0 = time.perf_counter()
    done = 0
    with Pool(args.workers, initializer=_init_worker) as pool:
        for n in pool.imap_unordered(_run_chunk, jobs):
            done += n
            elapsed = time.perf_counter() - t0
            print(f"{done} positions in {elapsed:.0f}s ({elapsed / done:.2f}s/position wall)", flush=True)

    cache = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))], ignore_index=True)
    assert cache["position_id"].nunique() == len(records)
    assert not cache.duplicated(["position_id", "move_uci"]).any(), "parts overlap; was --chunk_size or --limit changed?"
    cache.to_parquet(out, index=False)
    print(f"wrote {out}: {len(cache)} moves, {cache['position_id'].nunique()} positions")


if __name__ == "__main__":
    main()
