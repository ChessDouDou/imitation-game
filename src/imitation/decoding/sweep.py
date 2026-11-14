from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import subprocess
import time

import chess
import pandas as pd
import torch

from imitation.decoding.generate import (
    AllieModel,
    DecodingConfig,
    position_to_game,
    timed_generate_moves,
)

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


def _position_id(pos: Mapping[str, Any], idx: int) -> Any:
    return pos.get("position_id", idx)


def _target_bin(pos: Mapping[str, Any]) -> int:
    if "target_elo" in pos:
        return int(pos["target_elo"])
    if "k" in pos:
        return int(pos["k"])
    return int(pos["white_elo"])


def compute_move_match(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
) -> tuple[float, dict[int, float]]:
    total_hits = 0
    total_count = 0
    bin_hits: dict[int, int] = defaultdict(int)
    bin_counts: dict[int, int] = defaultdict(int)

    for pos, move in zip(positions, moves):
        human_move = pos.get("human_move")
        if not human_move:
            continue
        k = _target_bin(pos)
        hit = int(move == human_move)
        total_hits += hit
        total_count += 1
        bin_hits[k] += hit
        bin_counts[k] += 1

    overall = total_hits / total_count if total_count > 0 else float("nan")
    per_bin = {k: bin_hits[k] / bin_counts[k] for k in sorted(bin_counts)}
    return overall, per_bin


def compute_calibration_error(per_bin_elo: Mapping[int, float]) -> float:
    if not per_bin_elo:
        return float("nan")
    return sum(abs(elo - k) for k, elo in per_bin_elo.items()) / len(per_bin_elo)


def build_stub_cache(positions: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Deterministic placeholder Stockfish cache for smoke-testing sweeps before sf_cache_v1 exists."""
    rows: list[dict[str, Any]] = []
    for idx, pos in enumerate(positions):
        pid = _position_id(pos, idx)
        board = position_to_game(pos).board
        legal = [m.uci() for m in board.legal_moves]
        human = pos.get("human_move")
        for rank, move_uci in enumerate(legal):
            loss = 0.0 if move_uci == human else min(50.0, float((rank % 10) * 3))
            rows.append({"position_id": pid, "move_uci": move_uci, "loss": loss})
    return pd.DataFrame(rows)


def stub_implied_elo(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
) -> dict[int, float]:
    """Placeholder implied Elo map from mean move loss for local smoke testing only."""
    lookup = cache.set_index(["position_id", "move_uci"])["loss"].to_dict()
    bin_losses: dict[int, list[float]] = defaultdict(list)

    for idx, (pos, move) in enumerate(zip(positions, moves)):
        pid = _position_id(pos, idx)
        loss = float(lookup.get((pid, move), 15.0))
        bin_losses[_target_bin(pos)].append(loss)

    # Rough decreasing surrogate: 0 loss -> 2500 Elo, 25 loss -> 1100 Elo.
    per_bin: dict[int, float] = {}
    for k, losses in sorted(bin_losses.items()):
        mean_loss = sum(losses) / len(losses)
        elo = 2500.0 - (mean_loss / 25.0) * 1400.0
        per_bin[k] = max(500.0, min(3000.0, elo))
    return per_bin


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
) -> pd.DataFrame:
    configs = build_global_configs(
        temperatures=temperatures,
        top_ps=top_ps,
        include_greedy=include_greedy,
    )
    commit = _git_commit()
    hardware = _hardware_label(model.device)
    rows: list[dict[str, Any]] = []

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
        rows.append(row)

    return pd.DataFrame(rows)


def select_best_global(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        raise ValueError("Sweep DataFrame is empty")
    best_idx = df["cal_error"].idxmin()
    return df.loc[best_idx]


def save_sweep_results(df: pd.DataFrame, output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
