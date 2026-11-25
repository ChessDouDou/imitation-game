# Project plan (Nov 13 to Dec 10)

What needs to be done and when. Owners are in the midway's plan table. Last updated Wed Nov 25.

## Milestones
| Date | Deliverable | Weight |
|---|---|---|
| Fri Nov 20, 11:59pm | Midway exec summary, 3-4 pp | 20% |
| Nov 28 - Dec 1 | Liaison meeting 2 (book now; target was Nov 24) | |
| Wed Dec 2, 11:59pm | Poster PDF | 20% |
| Fri Dec 4, 6:50-10pm, GHC 6115 | Poster session: group 1, session B (8:00pm, set up 7:50); peer review in session C (9 min talk + 4 min Q&A) | |
| Thu Dec 10, 11:59pm | Final exec summary, 5-6 pp, and code upload | 32.5% + 10% |
Internal deadline for every deliverable: submit by 6pm on the due date. No grace days.
Other conflicts: Thanksgiving Thu Nov 26, Quiz 6 Mon Nov 30.

## Status (Sat Nov 21)
Midway submitted on Phigrade Nov 20. Week-3 runs all done Nov 21 (Delta A100s, Andrew's account): GRPO seeds,
search on GRPO-medium, methods round-robin for small and medium (rows below, research log). Next: analysis of
these (Jeffrey: seeds; Leo: GRPO-medium search; Andrew: round-robin), liaison meeting 2 by Nov 24, poster.
| Piece | Status |
|---|---|
| Repo, setup, push block, Colab bootstrap | Done |
| Allie replication (`scripts/eval_movematch.py`) | Done: medium 55.57% vs paper 55.7%; small 54.4% (`results/`) |
| Calibration positions (`scripts/make_calib_positions.py`) | Done: 2.5k dev + 2.5k test per bin, up to 3 per player-game |
| Win%, move loss, blunders (`metric/winprob.py`) | Done |
| Stockfish cache v1 (`scripts/precompute_stockfish.py`) | Done Nov 19 1:15am: 40k positions, 1.30M moves, 2 h 46 min; validated (research log). Shared on Delta; Drive has a backup |
| Implied Elo (`metric/implied_elo.py`) | Done: balanced positions, least-squares line, mean loss + blunder rate, 95% bootstrap intervals (in the RQ1/RQ3 CSVs and figures) |
| Allie + Maia-2 decoding (`decoding/`) | Done; Maia-2 matches its own inference to 1e-4 |
| RQ1/RQ3 eval (`scripts/eval_calibration.py`) | Done: human noise-floor row, blunder columns, `--grpo_configs` for LoRA checkpoints |
| **RQ1 results** (`results/rq1_calibration.csv`) | Done Nov 19 1:44am on test (20k positions): calibration error greedy 394/423/483, T=1 178/153/227 (Allie-small/medium/Maia-2), noise floor 65. Rerun 5:11am with 95% bootstrap intervals (identical point estimates) |
| Global temperature/top-p sweep (`scripts/run_global_sweep.py`) | Done Nov 19 3:21am on dev (`results/global_sweep_dev.csv`): best single setting T=0.9, calibration error 172; top-p worse; per-bin schedule (RQ2) is about 3x better |
| GRPO + LoRA (`train/`, `scripts/train_grpo.py`) | Done on Allie-small, sampled G=8 and exact, 1000 steps each (~33 min); logs in `results/grpo-allie-small*_log.csv` |
| **RQ3 results, Allie-small** (`results/rq3_calibration.csv`) | Done Nov 19 4:42am: T=1 calibration error 178 -> 154 (G=8) / 130 (exact), top bins +184/+276 Elo, 1100 bin now too weak, greedy ceiling (~2350) unchanged, move-match 41.9% -> 43.9%/43.6%. Rerun 5:27am with 95% intervals: the top-bin gain is outside the noise, the 1100 drop is not. Next: RQ2 search on top of the GRPO model, medium GRPO |
| **Week-2 results on Delta** (Nov 19, A40s) | Done: GRPO on Allie-medium (T=1 calibration error 153 -> 117, k=1100 not hurt), RQ2 on Allie-medium (54 expected / 79 sampled; k=2500 reaches 2454), RQ2 on Maia-2 (90 / 122; capped near 2170 by its 2000+ bucket), RQ2 on the exact-GRPO small model (60 / 72; no gain over plain RQ2). Files: `results/rq2_*_{allie-medium,maia2-blitz,grpo-allie-small-exact}.csv`, `results/rq3_calibration.csv` (medium rows), `results/grpo-allie-medium_log.csv` |
| Figures (`scripts/make_figures.py`) | Done and built from the final CSVs (Nov 19 5:27am) in `results/figures/`: calibration with 95% bands (+ blunder version), RQ2 calibration and schedule, RQ3 calibration, round-robin ratings, `replication_table.tex`, `results_table.tex`. Ready for the midway |
| RQ2 per-bin tau(k), g(k) search (`decoding/schedule.py`, `scripts/run_decoding_search.py`) | Code done: 9 temperatures x 13 shifts per bin on dev, chosen on expected loss, reported on test |
| **RQ2 results, Allie-small** (`results/rq2_*_allie-small.csv`) | Done Nov 19 2:34am: test calibration error 58 (expected) / 62 (sampled) vs 178 (T=1) and 394 (greedy); top bin capped at about 2360 (ceiling). Medium and Maia-2 in week 2 |
| Round-robin Bradley-Terry check (`eval/roundrobin.py`, `scripts/run_roundrobin.py`) | Done for Allie-small greedy vs T=1 at 4 k (560 games, `results/roundrobin-allie-small_*.csv`): ratings rise only ~150-200 Elo across a 1200 Elo range of k. Methods round-robin (greedy, T=1, RQ2 schedule, GRPO at k = 1100, 1500, 1900, 2300; 16 bots, 2,400 games each, 95% bootstrap intervals) done Nov 21 (`results/roundrobin-methods-{small,medium}_*.csv`, tables with intervals in `results/figures/`): rating spread from k = 1100 to 2300 is greedy 185/310, T=1 188/308, GRPO 326/480, per-bin tau(k), g(k) 590/580 (small/medium), so the order matches implied Elo but every method is compressed |
| **GRPO seeds** (`results/rq3_seeds.csv`, `grpo_seeds.tex`) | Done Nov 21: T=1 calibration error over 3 seeds 140 +/- 12 (small, base 177) and 106 +/- 9 (medium, base 153); top bin 2151 +/- 28 and 2206 +/- 45 (base 1935, 2019) |
| **RQ2 search on GRPO-medium** (`results/rq2_test_grpo-allie-medium.csv`) | Done Nov 21: 63 expected / 80 sampled vs 54 / 79 on base medium, so the methods do not stack at medium either; k = 2500 reads 2500 on dev but 2396 (2430 sampled) on test |
| Midway write-up | **Submitted Nov 20** (Overleaf `midway.tex`): 4 pages plus references, 0 errors and 0 warnings |

## Results still to commit (owner: Andrew, by Thu Nov 19)
The overnight pipeline wrote these on Andrew's Mac. Committed one PR per result as each landed
(#24, #27, #29, #30, #31) instead of one combined PR.
- [x] Check `$DATA_DIR/logs/pipeline.log` for FAILED steps: none failed (all 7 steps done by 4:42am)
- [x] Rerun RQ1 for bootstrap intervals, then `scripts/make_figures.py` (#31; RQ3 rerun too)
- [x] Global sweep: `results/global_sweep_dev.csv` (#29)
- [x] RQ3, both GRPO checkpoints: `results/rq3_calibration.csv` (#30, intervals in #31)
- [x] Figures and tables: `results/figures/` (#31)
- [x] Both GRPO logs: `results/grpo-allie-small_log.csv`, `results/grpo-allie-small-exact_log.csv` (#30)
- [x] Compute-log rows for each run
- [x] Upload the files we generated to the shared Drive (about 37MB, done Nov 19): `calib_dev.parquet`,
  `calib_test.parquet`, `sf_cache_v1.parquet`, `checkpoints/`. Public weights and data come from
  `scripts/fetch_data.py`, so the 5GB of model files do not need to go on Drive

Review checks:
- GRPO `human_kl` falls (0.0150 to 0.0093 sampled, 0.0088 exact) and `ref_kl` stays small but
  noisy (0.02 to 0.11 nats). Sampled G=8 converges slower than exact but is stable.
- RQ3 vs T=1 (178) and the RQ2 schedule (58): GRPO T=1 is 154 (G=8) / 130 (exact); move-match
  43.9% / 43.6% vs 41.9%. RQ2 is still best overall.
- Every results CSV has `git_commit` and `hardware`; all have `seed` except the two move-match
  replication files, which use greedy argmax only (no randomness).

## Decisions log
| Date | Decision | Why |
|---|---|---|
| Nov 18 | Calibration positions from Allie's held-out 2022 test split, not a 2023 Lichess month | Already blitz, held out from Allie's training, 45MB instead of tens of GB |
| Nov 18 | Cache option B: 2.5k positions per bin per split (up to 3 per player-game), one MultiPV search at 1e6 nodes | Noise floor falls as 1/sqrt(n); B gives 2.5x the positions of the spec setting in less time. Humans and models are scored with the same settings either way |
| Nov 18 | Implied Elo on balanced positions (\|best cp\| <= 300), least-squares line across bins | Win% saturates in decided positions; isotonic fit extrapolated wildly on noisy bins (research log) |
| Nov 18 | Headline statistic mean Win% loss; blunder rate secondary | Mean loss uses every move; blunders are rare, so noisier per bin |
| Nov 18 | GRPO for the midway: sampled G = 8 (headline) and exact (ablation), both on Allie-small; medium in week 2 | Small is ~4x faster; exact isolates the effect of sampling noise |
| Nov 18 | RQ2 keeps the per-bin grid over tau(k) and g(k) on dev, reported on test | As proposed; simplest to explain |
| Nov 18 | RQ2 selects on **expected** loss under the policy (exact over legal moves, from the cache), not on one sampled move per position; test reports both | Sampled selection over 117 configs per bin picked lucky noise (winner's curse, research log) |
| Nov 18 | Keep a small bot round-robin (Bradley-Terry) in week 2 | Only check that GRPO is not gaming the shared Stockfish metric |
| Nov 18 | Drop the Maia-2 replication | Needs the 12.9GB Dec 2019 dump; the Allie replication meets the course requirement |
| Nov 18 | Mac runs the cache and small-model runs; Andrew's PC runs medium GRPO | Mac is free tonight; medium needs the 5080 |
| Nov 19 | Delta is the team's shared data location (Andrew's `/work` folder, group-readable; `setup.sh` symlinks it); Google Drive becomes a frozen backup | No copying; same files for everyone; Drive only matters if Delta is lost |
| Nov 19 | Week-2+ GPU runs move to NCSA Delta (A40s, free course allocation) instead of Colab or Andrew's PC | Free, about 10x faster than the Mac, jobs run in parallel and up to 48 h; set up and tested Nov 19 (`docs/delta.md`) |
| Nov 20 | Week-3 owners: round-robin (Andrew), GRPO seeds (Jeffrey), search on GRPO-medium (Leo) | Set in the midway plan table |
| Nov 25 | No new experiments; the round-robin compression goes in the poster and report as a limitation | Its likely causes need a new anchored bot pool, which would not land before the Dec 1 freeze; the order of methods already agrees with implied Elo |
| Nov 25 | Poster and report quote numbers only from `docs/claims.md`; each person writes and presents the parts they own | One checked source for every number; the rubric grades whole-group presenting and Q&A understanding |

## Midway (Nov 19-20)
**Overnight pipeline (done):** `scripts/run_midway.sh` ran RQ1, RQ2 (Allie-small), the global
sweep, both GRPO runs, RQ3, and the figures from 1:15am to 4:42am Nov 19 with no failures; RQ1
and RQ3 were rerun with bootstrap intervals by 5:27am. Logs are in `$DATA_DIR/logs/`. The
commands, for re-running one step by hand:
```bash
python scripts/eval_calibration.py --split test                    # RQ1 -> results/rq1_calibration.csv
python scripts/run_global_sweep.py --positions $DATA_DIR/calib_dev.parquet --output results/global_sweep_dev.csv
python scripts/run_decoding_search.py --model allie-small         # RQ2 -> results/rq2_*_allie-small.csv
python scripts/train_grpo.py --config configs/grpo_small.yaml      # sampled G=8
python scripts/train_grpo.py --config configs/grpo_small_exact.yaml  # exact ablation
python scripts/eval_calibration.py --models --grpo_configs configs/grpo_small.yaml configs/grpo_small_exact.yaml --output results/rq3_calibration.csv
python scripts/run_roundrobin.py --config configs/roundrobin.yaml  # 8 bots, 560 games -> results/roundrobin-allie-small_*.csv
python scripts/make_figures.py                                     # results/figures/
```
| When | Work |
|---|---|
| Wed 18 night | Done: cache, RQ1, RQ2, global sweep, GRPO x2, RQ3, figures |
| Thu 19 | Split sections; full draft in Overleaf from `results/figures/` and the logs; all three read all of it. Generated files are on the shared Drive; fill in hours in `docs/hours.md` |
| Fri 20 | Fix review issues, run the checklist below, submit by 6pm |

Changes from the proposal to state in the midway: calibration positions from Allie's test split
instead of a 2023 Lichess month; 2.5k positions per bin instead of 5k (one MultiPV search per
position instead of a search per move); Stockfish 19 instead of 17; implied Elo on balanced
positions only, fit with a least-squares line, mean loss headline with blunder rate secondary;
Maia-2 conditions identically for all ratings >= 2000; Maia-2 replication dropped.

### Midway checklist (handout 2.3 + rubric)
- [ ] Course template, title box with 3 names + Andrew emails, 3-4 pp excluding refs, no appendix
- [ ] Sec 1 Intro, long-abstract style: motivation, method, expected results
- [ ] Sec 2 Dataset, Task: nearly final; how data is obtained, with links
- [ ] Sec 3 Related Work: 8+ papers as a narrative, nearly final
- [ ] Sec 4 Approach: baseline and main methods, replication-level detail, nearly final
- [ ] Sec 5 Experiments: **baseline results** (table or figure) with setup, timing, and why the
  numbers are right; replication table (paper vs ours); skeleton tables/plots for RQ2 and RQ3,
  each referenced in prose
- [ ] Sec 6 Plan, Human Work, AI Use: remaining milestones with dates and owners; human work so
  far; AI use so far, how it was verified, plan for remaining AI use
- [ ] Sec 7 Compute: actual GPU/CPU hours, types, dollar equivalent; plan for extra credits
  (handout says $1,000, rubric says $450 AWS: write the $450 plan and note what $1,000 adds)
- [ ] Overview figure, every figure referenced in prose
- [ ] Changes from the proposal (including liaison feedback) stated
- [ ] One Phigrade group submission, all 3 members added

## Week 2: methods (Nov 21-27)
Ready to run on Delta (`docs/delta.md`, one `sbatch scripts/delta/run.slurm ...` per job, in
parallel): `configs/grpo_medium.yaml` (batch 32; an A40 has 48GB, so 64 also fits), `scripts/run_decoding_search.py --model allie-medium` and `--model maia2-blitz`, and
`configs/roundrobin_methods.yaml` and `roundrobin_methods_medium.yaml` (greedy vs T=1 vs RQ2 schedule
vs GRPO bots at k = 1100, 1500, 1900, 2300, matching the midway's Table 2; needs the RQ2 test CSVs
and the GRPO checkpoints). GRPO seeds 1 and 2 for small and medium: `configs/grpo_{small,medium}_seed{1,2}.yaml`,
evaluated into `results/rq3_seeds.csv`; `make_figures.py` writes `grpo_seeds.{csv,tex}` (mean and sd
over seeds) and a round-robin table with intervals per ratings file (commands in `docs/delta.md`).
Move-match vs calibration error for every method: `results/figures/tradeoff.{pdf,csv}` (done from current
results; tuned bots beat T=1 on both axes for every model).
| Work | Done when |
|---|---|
| Fit tau(k) and g(k) per bin on dev, evaluate on test (RQ2) | RQ2 table filled |
| Density-ratio reward, model loss histograms, reward sanity checks | Reward unit tests pass |
| GRPO on 124M tuned, then 355M (RQ3) | RQ3 row in results CSV |
| Round-robin harness, Bradley-Terry Elo | Independent check runs on 2 models |
| Stretch: Maia Testset build, Maia-2 replication (53.25%) | Row in replication table |

## Week 3: final results (Nov 28 - Dec 1)
- Every run finished Nov 21; no new experiments (decided Nov 25). **Results frozen Tue Dec 1.**
- Liaison meeting 2. Everyone ready to explain every part of the code.
- Main figures: calibration error per bin by method; move-match vs calibration frontier;
  replication table; ms/move.

## Poster (Nov 26 - Dec 4)
Slot layout, owners, and checks are in `docs/final-plan.md`; numbers come from `docs/claims.md`.
Must cover motivation, methods, results with error analysis, and a brief legible AI-use and
human-work disclosure. Dec 3: rehearse the 9-minute talk; everyone can answer questions on every part.

## Final report and code (Dec 5-10)
Sections: 1 Intro; 2 Dataset and Task; 3 Related Work (8+); 4 Methods; 5 Experiments (pilots,
timing per epoch and eval, hardware); 6 Code overview with line numbers; 7 Timeline, human work,
AI use (hours table from `docs/hours.md`); 8 Research log (from `docs/research-log.md`, "arguably
the most important"); 9 Conclusion; 10 Compute thought-experiment ($1,000).
- Dec 5-7 draft, Dec 8 full read by all three, Dec 9 fixes, Dec 10 submit by 6pm.
- Strict 5-6 pp; appendices allowed but core content stays in the main 6 pages.
- Code upload: code only, no data. Freeze the commit referenced by line numbers (tag `final`).
  At that commit, run `python scripts/code_overview.py` to write `docs/code-overview.md` (every
  function and class with its line range) for report section 6, and commit it with the tag.

## Risks
| Risk | Fallback |
|---|---|
| Implied Elo too noisy to separate methods | Resolved: noise floor 65 Elo, 95% intervals 140-315 wide per bin; headline gaps are well outside them |
| Allie needs Python 3.11, Colab ships 3.12 | Colab installs Allie with `--ignore-requires-python`; or run on the Mac/PC |
| GRPO does not move strength | Partly happened: GRPO lifts T=1 at the top bins but not the greedy ceiling. Week 2 tries RQ2 on the GRPO model, medium, and per-bin reward weighting; decoding results plus analysis are a complete project either way |
| Only Andrew's Mac has the generated data | Resolved Nov 19: generated files on the shared Drive; everything else comes from `scripts/fetch_data.py` |
| Replication numbers don't match | Resolved: matched within 0.13 points |

`docs/proposal.pdf` is the submitted proposal, compiled from Overleaf on Nov 18 (last source edit
Nov 4); the date line shows the compile date because the source uses `\today`.
