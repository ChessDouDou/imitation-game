from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import time

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from modeling.data import Game, UCITokenizer
from modeling.model import initialize_model

ELO_MIN = 500
ELO_MAX = 3000
DEFAULT_TIME_CONTROL = "300+0"

PRECISIONS = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class DecodingConfig:
    strategy: Literal["greedy", "temperature", "top_p", "policy"] = "greedy"
    temperature: float = 1.0
    top_p: float = 1.0
    elo_shift: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in ("greedy", "temperature", "top_p", "policy"):
            raise ValueError(f"Unknown decoding strategy: {self.strategy}")
        if self.strategy in ("temperature", "top_p", "policy") and self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.strategy == "top_p" and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")


@dataclass
class AllieModel:
    model: torch.nn.Module
    tokenizer: UCITokenizer
    device: torch.device
    dtype: torch.dtype = torch.float32


def load_allie(
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: str | None = None,
    precision: str = "float32",
) -> AllieModel:
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision: {precision}")
    cfg = OmegaConf.load(str(config_path))
    tokenizer = UCITokenizer(**cfg.data_config.tokenizer_config)

    model_cfg = OmegaConf.to_container(cfg.model_config, resolve=True)
    model_cfg["use_pretrained"] = False
    model = initialize_model(tokenizer, **model_cfg)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(str(checkpoint_path), map_location=dev)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(dev)
    model.eval()
    return AllieModel(model=model, tokenizer=tokenizer, device=dev, dtype=PRECISIONS[precision])


def _clamp_elo(elo: int) -> int:
    return max(ELO_MIN, min(ELO_MAX, int(elo)))


def position_to_game(position: Game | Mapping[str, Any], elo_shift: int = 0) -> Game:
    if isinstance(position, Game):
        base_elo = position.white_elo if position.white_elo is not None else position.black_elo
        if base_elo is None:
            raise ValueError("Game must have white_elo or black_elo set")
        k_eff = _clamp_elo(base_elo + elo_shift)
        return Game(
            time_control=position.time_control or DEFAULT_TIME_CONTROL,
            white_elo=k_eff,
            black_elo=k_eff,
            outcome=None,
            normal_termination=False,
            moves=list(position.moves),
            moves_seconds=list(position.moves_seconds),
        )

    raw_moves = position["moves_uci"]
    moves = raw_moves.split() if isinstance(raw_moves, str) else list(raw_moves)

    if "target_elo" in position:
        base_elo = int(position["target_elo"])
    elif "k" in position:
        base_elo = int(position["k"])
    elif "white_elo" in position:
        base_elo = int(position["white_elo"])
    else:
        raise KeyError("Position dict must contain 'target_elo', 'k', or 'white_elo'")

    k_eff = _clamp_elo(base_elo + elo_shift)
    time_control = str(position.get("time_control") or DEFAULT_TIME_CONTROL)
    raw_secs = position.get("moves_seconds")
    moves_seconds = [0] * len(moves) if raw_secs is None else list(raw_secs)
    return Game(
        time_control=time_control,
        white_elo=k_eff,
        black_elo=k_eff,
        outcome=None,
        normal_termination=False,
        moves=moves,
        moves_seconds=moves_seconds,
    )


def select_move_from_logits(
    legal_logits: torch.Tensor,
    legal_moves: Sequence[str],
    decoding: DecodingConfig,
    generator: torch.Generator | None = None,
) -> str:
    if len(legal_moves) == 0:
        raise ValueError("Position has no legal moves")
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


def _coerce_decoding(decoding: DecodingConfig | Mapping[str, Any]) -> DecodingConfig:
    if isinstance(decoding, DecodingConfig):
        return decoding
    return DecodingConfig(**decoding)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_generate_moves(
    model: AllieModel,
    decoding: DecodingConfig | Mapping[str, Any],
    positions: Sequence[Game | Mapping[str, Any]],
    *,
    batch_size: int = 32,
    seed: int | None = None,
) -> tuple[list[str], float]:
    cfg = _coerce_decoding(decoding)
    if len(positions) == 0:
        return [], 0.0

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=model.dtype)
        if model.device.type == "cuda" and model.dtype != torch.float32
        else nullcontext()
    )

    moves_out: list[str] = []
    _sync_if_cuda(model.device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            chunk = positions[start : start + batch_size]
            games = [position_to_game(pos, elo_shift=cfg.elo_shift) for pos in chunk]
            batch = model.tokenizer.pad_and_collate(games, return_labels=False)

            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)
            position_ids = batch["position_ids"].to(model.device)
            last_idx = attention_mask.sum(dim=1).long() - 1

            with amp_ctx:
                outputs = model.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )

            batch_idx = torch.arange(len(games), device=model.device)
            next_logits = outputs["logits"][batch_idx, last_idx].float().cpu()

            for i, game in enumerate(games):
                legal_moves = game.legal_moves
                legal_ids = torch.tensor(
                    [model.tokenizer.token_to_id[m] for m in legal_moves],
                    dtype=torch.long,
                )
                move = select_move_from_logits(
                    next_logits[i, legal_ids],
                    legal_moves,
                    cfg,
                    generator=generator,
                )
                moves_out.append(move)

    _sync_if_cuda(model.device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return moves_out, elapsed_ms / len(positions)


def generate_moves(
    model: AllieModel,
    decoding: DecodingConfig | Mapping[str, Any],
    positions: Sequence[Game | Mapping[str, Any]],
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
