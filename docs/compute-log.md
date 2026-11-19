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
| 2026-11-18 | Andrew | GRPO check, 10 steps on real Allie-small (800-position smoke cache) | Apple M5 (MPS) | 29 s | includes 3 evals on 90 positions |
| 2026-11-18 | Andrew | GRPO smoke (2 steps) + RQ1/RQ3 eval smoke | Apple M5 (MPS) | about 1 min | scratch only |
| 2026-11-18 | Andrew | Stockfish cache v1 (option B), 40k positions | Apple M5, 10 CPU workers | about 2.9 h (started 10:45pm) | MultiPV, 1e6 nodes per position |
