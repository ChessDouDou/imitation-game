from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import subprocess
import time

import pandas as pd
import torch

from imitation.decoding.generate import AllieModel, DecodingConfig, timed_generate_moves

ImpliedEloFn = Callable[
    [Sequence[Mapping[str, Any]], Sequence[str], Any],
    dict[int, float],
]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _hardware_label(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def compute_move_match(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
) -> tuple[float, dict[int, float]]:
    bin_hits: dict[int, int] = defaultdict(int)
    bin_counts: dict[int, int] = defaultdict(int)

    for pos, move in zip(positions, moves):
        k = int(pos["target_elo"])
        bin_hits[k] += int(move == pos["human_move"])
        bin_counts[k] += 1

    total = sum(bin_counts.values())
    overall = sum(bin_hits.values()) / total if total > 0 else float("nan")
    per_bin = {k: bin_hits[k] / bin_counts[k] for k in sorted(bin_counts)}
    return overall, per_bin


def compute_calibration_error(per_bin_elo: Mapping[int, float]) -> float:
    if not per_bin_elo:
        return float("nan")
    return sum(abs(elo - k) for k, elo in per_bin_elo.items()) / len(per_bin_elo)


def build_global_configs(
    temperatures: Sequence[float] = (),
    top_ps: Sequence[float] = (),
    include_greedy: bool = True,
) -> list[DecodingConfig]:
    configs: list[DecodingConfig] = []
    if include_greedy:
        configs.append(DecodingConfig(strategy="greedy"))
    for tau in temperatures:
        configs.append(DecodingConfig(strategy="temperature", temperature=float(tau)))
    for p in top_ps:
        configs.append(DecodingConfig(strategy="top_p", temperature=1.0, top_p=float(p)))
    return configs


def run_global_sweep(
    model: AllieModel,
    positions: Sequence[Mapping[str, Any]],
    cache: Any,
    implied_elo_fn: ImpliedEloFn,
    *,
    temperatures: Sequence[float] = (),
    top_ps: Sequence[float] = (),
    include_greedy: bool = True,
    batch_size: int = 32,
    seed: int = 0,
    config_name: str = "global_sweep",
    extra_elo_fns: Mapping[str, ImpliedEloFn] | None = None,
) -> pd.DataFrame:
    configs = build_global_configs(
        temperatures=temperatures,
        top_ps=top_ps,
        include_greedy=include_greedy,
    )
    commit = _git_commit()
    hardware = _hardware_label(model.device)
    rows: list[dict[str, Any]] = []

    timed_generate_moves(model, configs[0], positions[:batch_size], batch_size=batch_size, seed=seed)

    for cfg in configs:
        t0 = time.perf_counter()
        moves, ms_per_move = timed_generate_moves(
            model,
            cfg,
            positions,
            batch_size=batch_size,
            seed=seed,
        )
        per_bin_elo = implied_elo_fn(positions, moves, cache)
        cal_error = compute_calibration_error(per_bin_elo)
        move_match, per_bin_match = compute_move_match(positions, moves)
        wall_time_s = time.perf_counter() - t0

        row: dict[str, Any] = {
            "config": config_name,
            "strategy": cfg.strategy,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "move_match": move_match,
            "cal_error": cal_error,
            "ms_per_move": ms_per_move,
            "batch_size": batch_size,
            "n_positions": len(positions),
            "seed": seed,
            "git_commit": commit,
            "hardware": hardware,
            "wall_time_s": wall_time_s,
        }
        for k, elo in sorted(per_bin_elo.items()):
            row[f"elo_{k}"] = elo
        for k, match in sorted(per_bin_match.items()):
            row[f"match_{k}"] = match
        for name, fn in (extra_elo_fns or {}).items():
            extra = fn(positions, moves, cache)
            row[f"{name}_cal_error"] = compute_calibration_error(extra)
            for k, elo in sorted(extra.items()):
                row[f"{name}_elo_{k}"] = elo
        rows.append(row)

    return pd.DataFrame(rows)


def select_best_global(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        raise ValueError("Sweep DataFrame is empty")
    return df.loc[df["cal_error"].idxmin()]


def save_sweep_results(df: pd.DataFrame, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
