# Claims sheet (poster and final report)

The poster and the final report both quote from this list, so every number appears once, with its
source. Calibration error is the mean absolute gap between implied Elo and target k over the 8 bins
(1100 to 2500), on the 20k test positions unless marked dev. "Small / medium" means Allie-small /
Allie-medium. Checked against the CSVs on Dec 2. If a result changes before the Dec 1 freeze,
update the row here in the same PR.

## Story in four lines
1. Without search, human-like models miss their target rating by 150 to 480 Elo.
2. A per-bin temperature and rating shift (no training) brings that to 54-58, near the human noise
   floor of 65, except at the top, where greedy play is a ceiling.
3. GRPO lowers sampling error (153 -> 106 on medium) and lifts the top bin, but does not break the
   greedy ceiling and does not stack with the schedule.
4. Games between bots confirm the ordering of methods, but every method spans about half the target
   range, so implied Elo overstates calibration. This is our main limitation.

## Claims
| # | Claim | Numbers | Source | Figure / table |
|---|---|---|---|---|
| C1 | We replicate Allie's move-match | medium 55.57% vs paper 55.7%; small 54.39% | `allie_{medium,small}_movematch.csv` | `replication_table.tex` |
| C2 | Humans set the noise floor | humans read 65 against their own bins | `rq1_calibration.csv` (human row) | `calibration.pdf` |
| C3 | RQ1: released models are miscalibrated (H1 holds) | greedy 394 / 423 / 483, T=1 177 / 153 / 227 (small / medium / Maia-2); greedy overshoots low k (small at k=1100 reads 1823), T=1 undershoots high k (k=2500 reads 1935 / 2019 / 1790) | `rq1_calibration.csv` | `calibration.pdf`, `results_table.tex` |
| C4 | One global setting is not enough | best single setting T=0.9 gives 172 on dev; top-p is worse | `global_sweep_dev.csv` | none |
| C5 | RQ2: per-bin tau(k), g(k) nearly fixes it | 58 / 54 / 90 expected, 62 / 79 / 122 sampled | `rq2_test_{allie-small,allie-medium,maia2-blitz}.csv` | `rq2_calibration.pdf`, `rq2_schedule.pdf` |
| C6 | RQ2 ceiling at the top (H2 holds) | k=2500 reaches 2356 / 2454 / 2168; the ceiling rises with model size; Maia-2 is capped by its single 2000+ bucket | same | `rq2_calibration.pdf` |
| C7 | Calibration costs move-match | move-match greedy 54.4% / 55.9%, T=1 41.9% / 43.5%, schedule 47.0% / 46.6% sampled (47.3% / 46.5% expected) | `rq1_calibration.csv`, `rq2_test_*.csv` | `tradeoff.pdf` |
| C8 | RQ3: GRPO lowers sampling error, beyond seed noise | T=1 error 140 +/- 12 (small, base 177), 106 +/- 9 (medium, base 153), 3 seeds; top bin 2151 +/- 28 and 2206 +/- 45 (base 1935, 2019) | `rq3_calibration.csv`, `rq3_seeds.csv` | `grpo_seeds.tex`, `tradeoff.pdf`, `poster/rq3_calibration_base.pdf` (seed 0) |
| C9 | GRPO changes sampling, not the argmax | greedy error 375 to 397 over seeds (387 / 389 means; base 394 / 423) | `rq3_calibration.csv`, `rq3_seeds.csv` | `grpo_seeds.tex` |
| C10 | GRPO and the schedule do not stack (H3 partly holds) | schedule on GRPO (seed 0) 60 (small, exact) / 63 (medium) expected (72 / 80 sampled) vs 58 / 54 (62 / 79 sampled) on the base models | `rq2_test_grpo-*.csv` | `tradeoff.pdf` |
| C11 | GRPO is cheap and converges early | validation KL drops mostly in the first 200 of 1000 steps; 5 min (small) / 8 min (medium) per seed on one A100; T=1 move-match 41.9% -> 43.8 +/- 0.1% (small), 43.5% -> 44.3 +/- 0.2% (medium), 3 seeds | `grpo-*_log.csv`, `rq3_calibration.csv`, `rq3_seeds.csv` | `grpo_convergence.pdf`, `timing.tex`, `tradeoff.pdf` |
| C12 | Real games agree on the order of methods | GRPO (seed 0) beats T=1 in games, so its gain is not gaming the Stockfish metric | `roundrobin-methods-*_ratings.csv` | `roundrobin-methods-*_ratings.{pdf,tex}` |
| C13 | But every method is compressed in games | rating spread from k=1100 to 2300 (ideal 1200): greedy 185 / 310, T=1 188 / 308, GRPO 326 / 480, schedule 591 / 580 (small / medium) | same | same |

## Limitations (say these before a grader does)
- **Compression in games (C13), unexplained.** Decided Nov 25: we present it as a limitation, with no
  new runs before the freeze. Ruled out: the 300-ply cap (no game reached it); the game files pass
  sanity checks (white scores 0.50-0.51, head-to-heads follow the ratings). Open causes: Bradley-Terry
  ratings within one pool are not on the Lichess scale, draws (14-16%) shrink gaps, each bot assumes
  the opponent shares its k, and implied Elo uses only balanced positions. The next step we would
  take: anchor the pool with bots of known Lichess rating.
- **Top-bin choice is noisy from dev to test.** GRPO-medium's k=2500 setting reads 2500 on dev but
  2396 on test.
- **Implied Elo depends on one Stockfish setup** (one cache, depth and settings in
  `docs/research-log.md`), and it only uses balanced positions.
- **Maia-2 is capped** by its rating buckets, so its top bins cannot be fixed by decoding.
