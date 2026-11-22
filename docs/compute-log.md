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
| 2026-11-18 | Andrew | Stockfish cache v1 (option B), 40k positions | Apple M5, 10 CPU workers | 9936 s (2 h 46 min, 10:29pm to 1:15am) | MultiPV, 1e6 nodes per position; 1,295,779 moves scored |
| 2026-11-18 | Andrew | Round-robin, 8 Allie-small bots (4 k x greedy/T=1), 560 games | Apple M5 (MPS) | 540 s | ran alongside the cache; mean 85 plies, 15% draws |
| 2026-11-19 | Andrew | RQ1: 3 models x greedy/T=1 on 20k test positions | Apple M5 (MPS) | 29 min (1:15 to 1:44am) | Allie-small 3.2 min per decoding, Allie-medium 11 min, Maia-2 11 s |
| 2026-11-19 | Andrew | RQ2 search, Allie-small: 8 bins x 13 shifts x 9 temperatures on 20k dev positions, chosen schedule on 20k test | Apple M5 (MPS) | 2979 s (50 min) | GPU-bound |
| 2026-11-19 | Andrew | Global sweep, Allie-small, 16 settings on 20k dev positions | Apple M5 (MPS) | 47 min (2:34 to 3:21am) | about 3 min per setting |
| 2026-11-19 | Andrew | GRPO Allie-small, sampled G=8, 1000 steps, batch 64 | Apple M5 (MPS) | 1953 s (33 min) | 11 evals on 2210 val positions included |
| 2026-11-19 | Andrew | GRPO Allie-small, exact, 1000 steps, batch 64 | Apple M5 (MPS) | 1940 s (32 min) | same setup |
| 2026-11-19 | Andrew | RQ3: 2 GRPO checkpoints x greedy/T=1 on 20k test positions | Apple M5 (MPS) | 16 min (4:26 to 4:42am) | |
| 2026-11-19 | Andrew | RQ1 rerun with bootstrap intervals | Apple M5 (MPS) | 28 min (4:43 to 5:11am) | 200 bootstrap draws per row |
| 2026-11-19 | Andrew | RQ3 rerun with bootstrap intervals, final figures | Apple M5 (MPS) | 16 min (5:11 to 5:27am) | |
| 2026-11-19 | Andrew | Delta GPU check: tests + 500-game move-match | NCSA Delta, 1x A40 | 45 s | 34,659 positions in 4 s on CUDA |
| 2026-11-19 | Andrew | GRPO Allie-medium, 1000 steps, batch 32 | NCSA Delta, 1x A40 | 10 min (580 s training) | job 24207705 |
| 2026-11-19 | Andrew | RQ3 eval of GRPO medium (greedy, T=1) | NCSA Delta, 1x A40 | 5 min | job 24207708 |
| 2026-11-19 | Andrew | RQ2 search, Allie-medium | NCSA Delta, 1x A40 | 28 min | job 24207711 |
| 2026-11-19 | Andrew | RQ2 search, Maia-2 | NCSA Delta, 1x A40 | 6 min | job 24207712 |
| 2026-11-19 | Andrew | RQ2 search on GRPO-exact small | NCSA Delta, 1x A40 | 15 min | job 24207775 |
| 2026-11-21 | Andrew | GRPO Allie-small, seed 1, 1000 steps | NCSA Delta, 1x A100 | 5 min (326 s training) | job 24295940 |
| 2026-11-21 | Andrew | GRPO Allie-small, seed 2, 1000 steps | NCSA Delta, 1x A100 | 5 min (325 s training) | job 24295941 |
| 2026-11-21 | Andrew | GRPO Allie-medium, seed 1, 1000 steps | NCSA Delta, 1x A100 | 8 min (482 s training) | job 24295942 |
| 2026-11-21 | Andrew | GRPO Allie-medium, seed 2, 1000 steps | NCSA Delta, 1x A100 | 8 min (483 s training) | job 24295943 |
| 2026-11-21 | Andrew | RQ3 eval of 4 GRPO seed checkpoints (greedy, T=1) on 20k test positions | NCSA Delta, 1x A100 (interactive) | 12 min | job 24330022 |
| 2026-11-21 | Andrew | RQ2 search on GRPO-medium | NCSA Delta, 1x A100 (interactive) | 29 min (1681 s search) | job 24330676 |
| 2026-11-21 | Andrew | Methods round-robin, small (16 bots, 2,400 games) | NCSA Delta, 1x A100 | 7 min (397 s games) | job 24295800 |
| 2026-11-21 | Andrew | Methods round-robin, medium (16 bots, 2,400 games) | NCSA Delta, 1x A100 | 14 min (757 s games) | job 24295801 |
