from pathlib import Path

import torch
import yaml

from imitation.decoding.generate import load_allie
from imitation.decoding.maia import load_maia2

ALLIE_CONFIGS = {
    "allie-small": ("third_party/allie/pretrain_config/ablations/small.yaml", "models/ablations/small/best.pt"),
    "allie-medium": ("third_party/allie/pretrain_config/medium.yaml", "models/medium/best.pt"),
}
MODEL_NAMES = [*ALLIE_CONFIGS, "maia2-blitz"]


def load_named_model(name: str, data_dir: Path, device: str | None = None):
    if name == "maia2-blitz":
        return load_maia2(data_dir / "models/maia2", device=device or "auto")
    config, checkpoint = ALLIE_CONFIGS[name]
    return load_allie(config, data_dir / checkpoint, device=device)


def load_grpo_checkpoint(cfg: dict, data_dir: Path, device: str | None = None):
    from imitation.train.grpo import load_lora

    model = load_allie(cfg["model_config"], data_dir / cfg["checkpoint_relpath"], device=device)
    state = torch.load(data_dir / "checkpoints" / cfg["name"] / "lora.pt", map_location="cpu")
    load_lora(model, state, cfg["grpo"]["lora_rank"], cfg["grpo"]["lora_alpha"])
    return model


def read_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
