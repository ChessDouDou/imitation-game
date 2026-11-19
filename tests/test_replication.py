import json

import torch

from modeling.data import json_to_game, json_to_partial_game

from imitation.data.allie_test import load_allie_test, mover_elo
from imitation.decoding import predict_game_moves

GAMES = [
    {
        "moves-uci": "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6",
        "moves-seconds": [2, 2, 1, 1, 2, 0, 1, 2],
        "result": "1-0",
        "white-elo": 1695,
        "black-elo": 1778,
        "termination": "Normal",
        "time-control": "180+2",
    },
    {
        "moves-uci": "d2d4 d7d5 c2c4",
        "moves-seconds": [1, 3, 2],
        "result": "0-1",
        "white-elo": 2210,
        "black-elo": 1240,
        "termination": "Time forfeit",
        "time-control": "300+0",
    },
]


def per_prefix_predictions(allie, game_dict: dict) -> list[str]:
    preds = []
    for ply in range(len(game_dict["moves-uci"].split())):
        prefix = json_to_partial_game(game_dict, ply)
        batch = allie.tokenizer.pad_and_collate([prefix], return_labels=False)
        with torch.inference_mode():
            logits = allie.model(**batch)["logits"][0, -1]
        legal = prefix.legal_moves
        ids = torch.tensor([allie.tokenizer.token_to_id[m] for m in legal])
        preds.append(legal[int(logits[ids].argmax())])
    return preds


def test_one_pass_matches_allie_per_prefix(tiny_allie) -> None:
    games = [json_to_game(g) for g in GAMES]
    batched = predict_game_moves(tiny_allie, games, batch_size=2)
    for game_dict, preds in zip(GAMES, batched):
        assert preds == per_prefix_predictions(tiny_allie, game_dict)


def test_load_allie_test_and_mover_elo(tmp_path) -> None:
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(g) for g in GAMES) + "\n")
    games = load_allie_test(path)
    assert len(games) == 2
    assert len(load_allie_test(path, n_games=1)) == 1
    assert mover_elo(games[0], 0) == 1695
    assert mover_elo(games[0], 1) == 1778
