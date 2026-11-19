from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import hashlib
import random

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, inject_adapter_in_model

from imitation.decoding.generate import AllieModel, position_to_game
from imitation.train.reward import (
    N_BUCKETS,
    density_ratio_reward,
    human_histograms,
    kl_divergence,
    loss_buckets,
    smoothed_histogram,
)

LORA_TARGETS = ["c_attn", "c_proj", "c_fc"]
ADV_EPS = 1e-4
VAL_ONE_IN = 5


@dataclass(frozen=True)
class GRPOConfig:
    group_size: int = 8
    exact: bool = False
    beta: float = 0.05
    reward_clip: float = 5.0
    q_decay: float = 0.9
    lora_rank: int = 16
    lora_alpha: int = 32
    lr: float = 1e-4
    batch_size: int = 64
    steps: int = 1000
    eval_every: int = 100
    seed: int = 0


def is_val(game_id: str) -> bool:
    return int(hashlib.md5(game_id.encode()).hexdigest(), 16) % VAL_ONE_IN == 0


def add_lora(model: AllieModel, rank: int, alpha: int) -> list[torch.nn.Parameter]:
    config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=LORA_TARGETS, fan_in_fan_out=True)
    inject_adapter_in_model(config, model.model)
    for name, param in model.model.named_parameters():
        param.requires_grad = "lora_" in name
    return [p for p in model.model.parameters() if p.requires_grad]


def lora_state(model: AllieModel) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if "lora_" in n}


def load_lora(model: AllieModel, state: Mapping[str, torch.Tensor], rank: int, alpha: int) -> None:
    add_lora(model, rank, alpha)
    result = model.model.load_state_dict(dict(state), strict=False)
    missing = [n for n in result.missing_keys if "lora_" in n]
    if missing or result.unexpected_keys:
        raise ValueError(f"LoRA weights do not match the model: {missing[:3]} {result.unexpected_keys[:3]}")
    model.model.to(model.device)


def move_buckets(positions: Sequence[Mapping[str, Any]], cache: pd.DataFrame) -> list[torch.Tensor]:
    loss = cache.set_index(["position_id", "move_uci"])["loss"].to_dict()
    out = []
    for pos in positions:
        legal = position_to_game(pos).legal_moves
        out.append(torch.from_numpy(loss_buckets([loss[(pos["position_id"], m)] for m in legal])))
    return out


def policy_log_probs(model: AllieModel, positions: Sequence[Mapping[str, Any]]) -> list[torch.Tensor]:
    return [torch.log_softmax(logits, dim=-1) for _, logits in model.legal_logits(positions)]


def reference_log_probs(
    model: AllieModel, positions: Sequence[Mapping[str, Any]], batch_size: int
) -> list[torch.Tensor]:
    out = []
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            out.extend(policy_log_probs(model, positions[start : start + batch_size]))
    return [logp.clone() for logp in out]


def bucket_mass(probs: torch.Tensor, buckets: torch.Tensor) -> np.ndarray:
    return torch.zeros(N_BUCKETS).scatter_add_(0, buckets, probs.detach()).numpy().astype(float)


class ModelHistogram:
    """Running estimate of q_k, the policy's loss-bucket distribution at each target rating."""

    def __init__(self, bins: Sequence[int], decay: float) -> None:
        self.decay = decay
        self.mass = {k: np.zeros(N_BUCKETS) for k in bins}
        self.count = {k: 0.0 for k in bins}

    def update(self, ks: Sequence[int], masses: Sequence[np.ndarray], decay: float | None = None) -> None:
        decay = self.decay if decay is None else decay
        for k in set(ks):
            self.mass[k] *= decay
            self.count[k] *= decay
        for k, mass in zip(ks, masses):
            self.mass[k] += mass
            self.count[k] += 1.0

    def q(self, k: int) -> np.ndarray:
        return smoothed_histogram(self.mass[k], self.count[k])


def policy_gradient_loss(
    logp: torch.Tensor, rewards: torch.Tensor, cfg: GRPOConfig, generator: torch.Generator
) -> torch.Tensor:
    probs = logp.exp()
    if cfg.exact:
        # Every legal move is in the cache, so the expectation over moves is a plain sum.
        # This is the group_size -> infinity limit of the sampled branch below.
        p = probs.detach()
        mean = (p * rewards).sum()
        std = (p * (rewards - mean) ** 2).sum().sqrt()
        return -(probs * (rewards - mean) / (std + ADV_EPS)).sum()
    idx = torch.multinomial(probs.detach(), cfg.group_size, replacement=True, generator=generator)
    group = rewards[idx]
    advantage = (group - group.mean()) / (group.std(correction=0) + ADV_EPS)
    return -(advantage * logp[idx]).mean()


def kl_to_reference(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    return (logp.exp() * (logp - ref_logp)).sum()


def evaluate(
    model: AllieModel,
    positions: Sequence[Mapping[str, Any]],
    buckets: Sequence[torch.Tensor],
    ref_logp: Sequence[torch.Tensor],
    human: Mapping[int, np.ndarray],
    batch_size: int,
) -> dict[str, float]:
    hist = ModelHistogram(sorted(human), decay=1.0)
    ref_kl = 0.0
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            chunk = range(start, min(start + batch_size, len(positions)))
            logps = policy_log_probs(model, [positions[i] for i in chunk])
            hist.update(
                [int(positions[i]["target_elo"]) for i in chunk],
                [bucket_mass(logp.exp(), buckets[i]) for i, logp in zip(chunk, logps)],
            )
            ref_kl += sum(float(kl_to_reference(logp, ref_logp[i])) for i, logp in zip(chunk, logps))
    per_bin = {k: kl_divergence(hist.q(k), human[k]) for k in human if hist.count[k] > 0}
    out = {f"kl_{k}": v for k, v in per_bin.items()}
    out["human_kl"] = sum(per_bin.values()) / len(per_bin)
    out["ref_kl"] = ref_kl / len(positions)
    return out


def train(
    model: AllieModel,
    train_positions: Sequence[Mapping[str, Any]],
    val_positions: Sequence[Mapping[str, Any]],
    cache: pd.DataFrame,
    cfg: GRPOConfig,
) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
    """Returns the eval log and the LoRA weights with the lowest validation human_kl."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    model.model.eval()

    human = human_histograms(train_positions, cache)
    train_buckets = move_buckets(train_positions, cache)
    val_buckets = move_buckets(val_positions, cache)
    train_ref = reference_log_probs(model, train_positions, cfg.batch_size)
    val_ref = reference_log_probs(model, val_positions, cfg.batch_size)

    params = add_lora(model, cfg.lora_rank, cfg.lora_alpha)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr)

    # Seed q_k with the reference policy on all training positions.
    hist = ModelHistogram(sorted(human), cfg.q_decay)
    hist.update(
        [int(p["target_elo"]) for p in train_positions],
        [bucket_mass(logp.exp(), b) for logp, b in zip(train_ref, train_buckets)],
        decay=1.0,
    )

    def run_eval(step: int) -> dict[str, Any]:
        return {"step": step, **evaluate(model, val_positions, val_buckets, val_ref, human, cfg.batch_size)}

    log = [run_eval(0)]
    best_kl, best_state = log[0]["human_kl"], lora_state(model)

    for step in range(1, cfg.steps + 1):
        batch = rng.sample(range(len(train_positions)), min(cfg.batch_size, len(train_positions)))
        ks = [int(train_positions[i]["target_elo"]) for i in batch]
        reward = {
            k: torch.from_numpy(density_ratio_reward(human[k], hist.q(k), cfg.reward_clip)).float()
            for k in set(ks)
        }
        logps = policy_log_probs(model, [train_positions[i] for i in batch])

        loss = torch.zeros(())
        for i, k, logp in zip(batch, ks, logps):
            rewards = reward[k][train_buckets[i]]
            loss = loss + policy_gradient_loss(logp, rewards, cfg, generator)
            loss = loss + cfg.beta * kl_to_reference(logp, train_ref[i])
        loss = loss / len(batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        hist.update(ks, [bucket_mass(logp.exp(), train_buckets[i]) for i, logp in zip(batch, logps)])

        if step % cfg.eval_every == 0 or step == cfg.steps:
            row = run_eval(step)
            row["train_loss"] = float(loss.detach())
            log.append(row)
            if row["human_kl"] < best_kl:
                best_kl, best_state = row["human_kl"], lora_state(model)

    return log, best_state
