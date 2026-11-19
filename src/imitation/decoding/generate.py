from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import time

import chess
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from modeling.data import Game, UCITokenizer
from modeling.model import initialize_model

ELO_MIN = 500
ELO_MAX = 3000
DEFAULT_TIME_CONTROL = "300+0"


@dataclass(frozen=True)
class DecodingConfig:
    strategy: Literal["greedy", "temperature", "top_p"] = "greedy"
    temperature: float = 1.0
    top_p: float = 1.0
    elo_shift: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in ("greedy", "temperature", "top_p"):
            raise ValueError(f"Unknown decoding strategy: {self.strategy}")
        if self.strategy != "greedy" and self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.strategy == "top_p" and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


@dataclass
class AllieModel:
    model: torch.nn.Module
    tokenizer: UCITokenizer
    device: torch.device

    def legal_logits(
        self, positions: Sequence[Mapping[str, Any]], elo_shift: int = 0
    ) -> list[tuple[list[str], torch.Tensor]]:
        games = [position_to_game(pos, elo_shift=elo_shift) for pos in positions]
        batch = self.tokenizer.pad_and_collate(games, return_labels=False)
        attention_mask = batch["attention_mask"].to(self.device)
        outputs = self.model(
            input_ids=batch["input_ids"].to(self.device),
            attention_mask=attention_mask,
            position_ids=batch["position_ids"].to(self.device),
        )
        last_idx = attention_mask.sum(dim=1).long() - 1
        batch_idx = torch.arange(len(games), device=self.device)
        next_logits = outputs["logits"][batch_idx, last_idx].float().cpu()
        out = []
        for i, game in enumerate(games):
            legal = game.legal_moves
            ids = torch.tensor([self.tokenizer.token_to_id[m] for m in legal], dtype=torch.long)
            out.append((legal, next_logits[i, ids]))
        return out


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_allie(
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: str | None = None,
) -> AllieModel:
    cfg = OmegaConf.load(str(config_path))
    tokenizer = UCITokenizer(**cfg.data_config.tokenizer_config)

    model_cfg = OmegaConf.to_container(cfg.model_config, resolve=True)
    model_cfg["use_pretrained"] = False
    model = initialize_model(tokenizer, **model_cfg)

    dev = torch.device(device or default_device())
    ckpt = torch.load(str(checkpoint_path), map_location=dev)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    model.eval()
    return AllieModel(model=model, tokenizer=tokenizer, device=dev)


def position_to_game(position: Mapping[str, Any], elo_shift: int = 0) -> Game:
    moves = position["moves_uci"].split()
    k_eff = max(ELO_MIN, min(ELO_MAX, int(position["target_elo"]) + elo_shift))
    return Game(
        time_control=position.get("time_control") or DEFAULT_TIME_CONTROL,
        white_elo=k_eff,
        black_elo=k_eff,
        outcome=None,
        normal_termination=False,
        moves=moves,
        moves_seconds=[0] * len(moves),
    )


def select_move_from_logits(
    legal_logits: torch.Tensor,
    legal_moves: Sequence[str],
    decoding: DecodingConfig,
    generator: torch.Generator | None = None,
) -> str:
    if decoding.strategy == "greedy":
        return legal_moves[int(legal_logits.argmax().item())]

    probs = F.softmax(legal_logits.float() / decoding.temperature, dim=-1)
    if decoding.strategy == "top_p" and decoding.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative mass over top_p.
        drop = (cum_probs - sorted_probs) >= decoding.top_p
        drop[0] = False
        filtered = sorted_probs.masked_fill(drop, 0.0)
        filtered = filtered / filtered.sum()
        sampled = int(torch.multinomial(filtered, 1, generator=generator).item())
        return legal_moves[int(sorted_idx[sampled].item())]

    sampled = int(torch.multinomial(probs, 1, generator=generator).item())
    return legal_moves[sampled]


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_generate_moves(
    model: AllieModel,
    decoding: DecodingConfig,
    positions: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    seed: int | None = None,
) -> tuple[list[str], float]:
    if len(positions) == 0:
        return [], 0.0

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()

    moves_out: list[str] = []
    _sync_if_cuda(model.device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            chunk = positions[start : start + batch_size]
            for legal, logits in model.legal_logits(chunk, decoding.elo_shift):
                moves_out.append(select_move_from_logits(logits, legal, decoding, generator=generator))

    _sync_if_cuda(model.device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return moves_out, elapsed_ms / len(positions)


def _greedy_along_game(tokenizer: UCITokenizer, logits: torch.Tensor, game: Game) -> list[str]:
    board = chess.Board()
    preds = []
    for ply in range(min(len(game.moves), tokenizer.max_length - 2)):
        legal = [m.uci() for m in board.legal_moves]
        ids = torch.tensor([tokenizer.token_to_id[m] for m in legal], dtype=torch.long)
        preds.append(legal[int(logits[2 + ply, ids].argmax().item())])
        board.push_uci(game.moves[ply])
    return preds


def predict_game_moves(model: AllieModel, games: Sequence[Game], batch_size: int = 32) -> list[list[str]]:
    preds = []
    with torch.inference_mode():
        for start in range(0, len(games), batch_size):
            chunk = list(games[start : start + batch_size])
            batch = model.tokenizer.pad_and_collate(chunk, return_labels=False)
            outputs = model.model(
                input_ids=batch["input_ids"].to(model.device),
                attention_mask=batch["attention_mask"].to(model.device),
                position_ids=batch["position_ids"].to(model.device),
            )
            logits = outputs["logits"].float().cpu()
            for i, game in enumerate(chunk):
                preds.append(_greedy_along_game(model.tokenizer, logits[i], game))
    return preds


def generate_moves(
    model: AllieModel,
    decoding: DecodingConfig,
    positions: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    seed: int | None = None,
) -> list[str]:
    moves, _ = timed_generate_moves(
        model,
        decoding,
        positions,
        batch_size=batch_size,
        seed=seed,
    )
    return moves
