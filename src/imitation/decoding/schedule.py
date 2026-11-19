from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from imitation.decoding.generate import DecodingConfig, select_move_from_logits
from imitation.metric.implied_elo import Stat, balanced_positions
from imitation.metric.winprob import BLUNDER_LOSS

TAUS = (0.0, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0)
SHIFTS = tuple(range(-600, 601, 100))


def batched_legal_logits(model, positions: Sequence[Mapping[str, Any]], shift: int, batch_size: int):
    out = []
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            out.extend(model.legal_logits(positions[start : start + batch_size], shift))
    return out


def sample_moves(logits, tau: float, generator: torch.Generator) -> list[str]:
    cfg = DecodingConfig("greedy") if tau == 0 else DecodingConfig("temperature", temperature=tau)
    return [select_move_from_logits(lg, legal, cfg, generator=generator) for legal, lg in logits]


def policy_probs(logits: torch.Tensor, tau: float) -> torch.Tensor:
    if tau == 0:
        return torch.nn.functional.one_hot(logits.argmax(), len(logits)).float()
    return torch.softmax(logits.float() / tau, dim=0)


def _statistic(losses: torch.Tensor, stat: Stat) -> torch.Tensor:
    return losses if stat == "mean_loss" else (losses >= BLUNDER_LOSS).float()


def search_grid(
    model,
    positions: Sequence[Mapping[str, Any]],
    cache: pd.DataFrame,
    line: tuple[float, float],
    *,
    taus: Sequence[float] = TAUS,
    shifts: Sequence[int] = SHIFTS,
    batch_size: int = 64,
    seed: int = 0,
    stat: Stat = "mean_loss",
) -> pd.DataFrame:
    """Expected columns average over the policy using the cache's score for every legal move, so
    they carry no sampling noise; *_sampled columns draw one move per position, as RQ1 does."""
    loss = cache.set_index(["position_id", "move_uci"])["loss"].to_dict()
    keep = balanced_positions(positions, cache)
    slope, intercept = line
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for k in sorted({int(p["target_elo"]) for p in positions}):
        idx = [i for i, p in enumerate(positions) if int(p["target_elo"]) == k]
        bin_pos = [positions[i] for i in idx]
        bin_keep = keep[idx]
        for shift in shifts:
            logits = batched_legal_logits(model, bin_pos, shift, batch_size)
            move_losses = [torch.tensor([loss[(p["position_id"], m)] for m in legal]) for p, (legal, _) in zip(bin_pos, logits)]
            human_idx = [legal.index(p["human_move"]) for p, (legal, _) in zip(bin_pos, logits)]
            for tau in taus:
                probs = [policy_probs(lg, tau) for _, lg in logits]
                expected = np.array([float(pr @ _statistic(ml, stat)) for pr, ml in zip(probs, move_losses)])
                moves = sample_moves(logits, tau, generator)
                sampled = _statistic(torch.tensor([loss[(p["position_id"], m)] for p, m in zip(bin_pos, moves)]), stat)
                rows.append(
                    {
                        "k": k,
                        "shift": shift,
                        "tau": tau,
                        "implied_elo": intercept + slope * float(expected[bin_keep].mean()),
                        "implied_elo_sampled": intercept + slope * float(sampled.numpy()[bin_keep].mean()),
                        "move_match": float(np.mean([float(pr[h]) for pr, h in zip(probs, human_idx)])),
                        "move_match_sampled": float(np.mean([m == p["human_move"] for p, m in zip(bin_pos, moves)])),
                        "n_positions": len(bin_pos),
                        "n_balanced": int(bin_keep.sum()),
                    }
                )
    return pd.DataFrame(rows)


def choose_schedule(grid: pd.DataFrame) -> pd.DataFrame:
    ranked = grid.assign(abs_error=(grid["implied_elo"] - grid["k"]).abs())
    ranked = ranked.sort_values(["k", "abs_error", "move_match"], ascending=[True, True, False])
    return ranked.groupby("k").head(1).reset_index(drop=True)


def evaluate_schedule(
    model,
    positions: Sequence[Mapping[str, Any]],
    cache: pd.DataFrame,
    line: tuple[float, float],
    schedule: pd.DataFrame,
    *,
    batch_size: int = 64,
    seed: int = 0,
    stat: Stat = "mean_loss",
) -> pd.DataFrame:
    frames = []
    for row in schedule.itertuples():
        bin_pos = [p for p in positions if int(p["target_elo"]) == row.k]
        frames.append(
            search_grid(
                model, bin_pos, cache, line, taus=(row.tau,), shifts=(row.shift,), batch_size=batch_size, seed=seed, stat=stat
            )
        )
    return pd.concat(frames, ignore_index=True)
