from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import chess
import torch
from maia2 import model as maia2_model
from maia2.utils import board_to_tensor, create_elo_dict, get_all_possible_moves, map_to_category, mirror_move


@dataclass
class Maia2Model:
    model: torch.nn.Module
    all_moves_dict: dict[str, int]
    elo_dict: dict[str, int]
    device: torch.device

    def legal_logits(
        self, positions: Sequence[Mapping[str, Any]], elo_shift: int = 0
    ) -> list[tuple[list[str], torch.Tensor]]:
        boards, elos, legal_lists, idx_lists = [], [], [], []
        for pos in positions:
            board = chess.Board()
            for move in pos["moves_uci"].split():
                board.push_uci(move)
            black = board.turn == chess.BLACK
            # Maia-2 builds boards from FEN, which drops en passant squares with no legal capture.
            view = chess.Board(board.fen())
            view = view.mirror() if black else view
            moves = [m.uci() for m in view.legal_moves]
            boards.append(board_to_tensor(view))
            elos.append(map_to_category(int(pos["target_elo"]) + elo_shift, self.elo_dict))
            idx_lists.append(torch.tensor([self.all_moves_dict[m] for m in moves], dtype=torch.long))
            legal_lists.append([mirror_move(m) for m in moves] if black else moves)

        elo = torch.tensor(elos, device=self.device)
        logits, _, _ = self.model(torch.stack(boards).to(self.device), elo, elo)
        logits = logits.float().cpu()
        return [(legal, logits[i, idx]) for i, (legal, idx) in enumerate(zip(legal_lists, idx_lists))]


def load_maia2(save_root: str | Path, device: str = "cpu") -> Maia2Model:
    model = maia2_model.from_pretrained(type="blitz", device=device, save_root=str(save_root))
    model.eval()
    all_moves = get_all_possible_moves()
    return Maia2Model(
        model=model,
        all_moves_dict={m: i for i, m in enumerate(all_moves)},
        elo_dict=create_elo_dict(),
        device=next(model.parameters()).device,
    )
