# Research log

What we tried, what failed, and why we changed course. Newest entries at the bottom.

| Date | Person | Entry |
|---|---|---|
| 2026-11-18 | Andrew | Move-match replication: score every ply of a test game in one forward pass instead of one forward per prefix. Checked equal to Allie's per-prefix decoding (tiny model in tests; 151/151 positions with the real small checkpoint). Uses real white/black Elo and time control, as Allie's `evaluate.py` does. |
| 2026-11-18 | Andrew | Allie-small (87M params: GPT-2 small body, 2k-token vocab) gets 54.4% top-1 on all 18,239 test games (1.24M positions); paper's 55.7% is the 355M medium model. Move-match rises with rating: 52.2% (1100 bin) to 57.2% (2500). |
| 2026-11-18 | Andrew | Replication: Allie-medium (355M, the paper's model) gets 55.57% top-1 on the same 1.24M test positions vs 55.7% in the paper (Table 3). Rises from 52.9% (1100 bin) to 59.2% (2500). |
| 2026-11-18 | Andrew | Calibration positions: switched from a 2023-01 Lichess month (tens of GB) to Allie's held-out 2022 blitz test split. One position per player per game, plies >= 10, clock >= 30s, dev/test split by game. Only ~2k positions per bin per split exist (1.1k in the 2500 bin), so we use 1k per bin per split instead of 5k. |
| 2026-11-18 | Andrew | Stockfish 19 (Homebrew; spec said 17). Per-move search at 1e5 nodes, 1 thread: 6.0 s/position (33 legal moves avg) on an M5. One MultiPV search over all legal moves: 1.73 s/position at 1e6 nodes, 5.66 s at 3e6, all moves scored. |
