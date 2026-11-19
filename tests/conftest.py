from collections import defaultdict
from typing import Any, Mapping, Sequence

import pandas as pd
import pytest
import torch
from optimum.bettertransformer import BetterTransformer
from transformers import AutoModelForCausalLM, GPT2Config

from modeling.data import UCITokenizer
from modeling.model import CausalLMWithControlToken, CausalLMWithRegressionHead

from imitation.decoding import AllieModel, position_to_game


@pytest.fixture
def tiny_allie() -> AllieModel:
    return make_tiny_allie()


def make_tiny_allie() -> AllieModel:
    torch.manual_seed(0)
    tokenizer = UCITokenizer(max_length=64)
    cfg = GPT2Config(vocab_size=len(tokenizer), n_positions=64, n_embd=32, n_layer=2, n_head=2)
    base = BetterTransformer.transform(AutoModelForCausalLM.from_config(cfg))
    model = CausalLMWithRegressionHead(CausalLMWithControlToken(base))
    model.eval()
    return AllieModel(model=model, tokenizer=tokenizer, device=torch.device("cpu"))


def build_stub_cache(positions: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for pos in positions:
        legal = position_to_game(pos).legal_moves
        for rank, move in enumerate(legal):
            loss = 0.0 if move == pos["human_move"] else min(50.0, float((rank % 10) * 3))
            rows.append({"position_id": pos["position_id"], "move_uci": move, "loss": loss})
    return pd.DataFrame(rows)


def stub_implied_elo(
    positions: Sequence[Mapping[str, Any]],
    moves: Sequence[str],
    cache: pd.DataFrame,
) -> dict[int, float]:
    lookup = cache.set_index(["position_id", "move_uci"])["loss"].to_dict()
    bin_losses: dict[int, list[float]] = defaultdict(list)
    for pos, move in zip(positions, moves):
        bin_losses[int(pos["target_elo"])].append(lookup[(pos["position_id"], move)])
    return {
        k: 2500.0 - (sum(losses) / len(losses) / 25.0) * 1400.0
        for k, losses in sorted(bin_losses.items())
    }
