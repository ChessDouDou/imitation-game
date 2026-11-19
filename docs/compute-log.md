# Compute log

For the compute thought-experiment in the midway and final reports.

| Date | Person | Run | Hardware (GPU/CPU) | Wall time | Notes |
|---|---|---|---|---|---|
| 2026-11-18 | Andrew | Allie-small move-match, full test split | Apple M5 (MPS), 32GB | 280 s | 18,239 games, 1.24M positions |
| 2026-11-18 | Andrew | Allie-medium move-match, full test split | Apple M5 (MPS), 32GB | 1121 s | 18,239 games, 1.24M positions |
| 2026-11-18 | Andrew | Stockfish timing, 100 positions | Apple M5, 1 CPU thread | 600 s | 1e5 nodes per legal move |
| 2026-11-18 | Andrew | Stockfish MultiPV timing, 20 positions x 2 budgets | Apple M5, 1 CPU thread | 150 s | 1e6 and 3e6 nodes |
| 2026-11-18 | Andrew | Smoke Stockfish caches (200 and 800 positions) | Apple M5, 10 CPU workers | about 2 min | 5k nodes per move, scratch only |
| 2026-11-18 | Andrew | Smoke RQ1, 3 models x greedy/sampling on 800 positions | Apple M5 (MPS) | about 1 min | directional only |
