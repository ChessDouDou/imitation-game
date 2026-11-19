import pandas as pd
import pytest
import torch
from conftest import make_tiny_allie

from imitation.decoding import position_to_game
from imitation.train.grpo import (
    GRPOConfig,
    ModelHistogram,
    add_lora,
    bucket_mass,
    is_val,
    kl_to_reference,
    load_lora,
    lora_state,
    move_buckets,
    policy_gradient_loss,
    policy_log_probs,
    train,
)
from imitation.train.reward import N_BUCKETS, UNIFORM_MIX

OPENINGS = ["", "e2e4", "e2e4 e7e5", "d2d4 d7d5", "g1f3", "c2c4 e7e5", "e2e4 c7c5", "d2d4 g8f6"]


def make_data() -> tuple[list[dict], pd.DataFrame]:
    positions, rows = [], []
    for i, moves in enumerate(OPENINGS):
        pos = {"position_id": f"g{i}-0", "moves_uci": moves, "target_elo": 1100 if i % 2 else 1900}
        legal = position_to_game(pos).legal_moves
        # Humans always blunder here, so the target histogram is far from the initial policy.
        pos["human_move"] = legal[-1]
        positions.append(pos)
        for rank, move in enumerate(legal):
            loss = 30.0 if move == legal[-1] else float(rank % 4)
            rows.append({"position_id": pos["position_id"], "move_uci": move, "loss": loss})
    return positions, pd.DataFrame(rows)


def test_lora_is_a_noop_at_init_and_only_lora_trains(tiny_allie) -> None:
    positions, _ = make_data()
    before = [logp.detach() for logp in policy_log_probs(tiny_allie, positions)]
    params = add_lora(tiny_allie, rank=4, alpha=8)
    after = policy_log_probs(tiny_allie, positions)
    for b, a in zip(before, after):
        assert torch.allclose(b, a, atol=1e-6)
        assert float(kl_to_reference(a.detach(), b)) == pytest.approx(0.0, abs=1e-6)
    trainable = [n for n, p in tiny_allie.model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert len(params) == len(trainable)


def test_saved_lora_reloads_into_a_fresh_model(tiny_allie) -> None:
    positions, _ = make_data()
    add_lora(tiny_allie, rank=4, alpha=8)
    for name, param in tiny_allie.model.named_parameters():
        if "lora_" in name:
            param.data.normal_(std=0.5)
    trained = [logp.detach() for logp in policy_log_probs(tiny_allie, positions)]
    state = lora_state(tiny_allie)

    fresh = make_tiny_allie()
    base = [logp.detach() for logp in policy_log_probs(fresh, positions)]
    load_lora(fresh, state, rank=4, alpha=8)
    reloaded = [logp.detach() for logp in policy_log_probs(fresh, positions)]
    assert any(not torch.allclose(b, t, atol=1e-3) for b, t in zip(base, trained))
    for r, t in zip(reloaded, trained):
        assert torch.allclose(r, t, atol=1e-5)

    with pytest.raises(RuntimeError, match="size mismatch"):
        load_lora(make_tiny_allie(), state, rank=8, alpha=8)
    with pytest.raises(ValueError):
        load_lora(make_tiny_allie(), {}, rank=4, alpha=8)


def test_move_buckets_follow_legal_move_order() -> None:
    positions, cache = make_data()
    buckets = move_buckets(positions, cache)
    assert buckets[0].tolist()[:5] == [0, 1, 2, 2, 0]
    assert buckets[0][-1].item() == 5


def test_sampled_gradient_matches_exact_for_large_groups() -> None:
    logits = torch.tensor([1.0, 0.5, 0.0, -0.5, -1.0])
    rewards = torch.tensor([-0.3, 0.2, 0.2, 1.0, -1.5])
    grads = []
    for cfg in (GRPOConfig(exact=True), GRPOConfig(group_size=200_000)):
        x = logits.clone().requires_grad_()
        loss = policy_gradient_loss(torch.log_softmax(x, -1), rewards, cfg, torch.Generator().manual_seed(0))
        grads.append(torch.autograd.grad(loss, x)[0])
    assert torch.allclose(grads[0], grads[1], atol=0.01)


def test_equal_rewards_give_zero_gradient() -> None:
    rewards = torch.full((4,), 0.7)
    for cfg in (GRPOConfig(exact=True), GRPOConfig()):
        x = torch.tensor([1.0, 0.0, -1.0, 2.0], requires_grad=True)
        loss = policy_gradient_loss(torch.log_softmax(x, -1), rewards, cfg, torch.Generator().manual_seed(0))
        # Probabilities sum to 1 only up to ~1e-7, so "zero" is rounding noise that varies by platform.
        assert torch.autograd.grad(loss, x)[0].abs().max() < 1e-3


def test_model_histogram_decay() -> None:
    hist = ModelHistogram([1100], decay=0.5)
    first = bucket_mass(torch.tensor([0.25, 0.75]), torch.tensor([0, 5]))
    hist.update([1100], [first])
    hist.update([1100], [bucket_mass(torch.tensor([1.0]), torch.tensor([0]))])
    assert hist.count[1100] == pytest.approx(1.5)
    assert hist.mass[1100][0] == pytest.approx(0.125 + 1.0)
    assert hist.q(1100).sum() == pytest.approx(1.0)
    assert hist.q(1100)[5] == pytest.approx(0.99 * 0.375 / 1.5 + UNIFORM_MIX / N_BUCKETS)


def test_val_split_is_by_game_and_about_one_fifth() -> None:
    flags = [is_val(f"game{i}") for i in range(2000)]
    assert is_val("game7") == is_val("game7")
    assert 0.15 < sum(flags) / len(flags) < 0.25


@pytest.mark.parametrize("exact", [True, False])
def test_training_moves_policy_toward_human_histogram(tiny_allie, exact: bool) -> None:
    positions, cache = make_data()
    # The fixture's random 0.02-scale output embeddings cap every logit gap below 1, so no
    # update could make one move likely. Trained checkpoints do not have this limit.
    tiny_allie.model.model.model.transformer.wte.weight.data *= 25
    cfg = GRPOConfig(exact=exact, lora_rank=4, lora_alpha=8, lr=1e-2, batch_size=8, steps=60, eval_every=30)
    log, best = train(tiny_allie, positions, positions, cache, cfg)
    assert [row["step"] for row in log] == [0, 30, 60]
    assert log[0]["ref_kl"] == pytest.approx(0.0, abs=1e-6)
    assert min(row["human_kl"] for row in log) < 0.5 * log[0]["human_kl"]
    if exact:
        assert log[-1]["human_kl"] < 0.05 * log[0]["human_kl"]
    assert log[-1]["ref_kl"] > 0
    assert best and all("lora_" in name for name in best)
