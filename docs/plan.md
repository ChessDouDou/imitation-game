# Project plan (Nov 13 to Dec 10)

What needs to be done and when. Ownership is not decided yet. Last updated Wed Nov 18.

## Milestones
| Date | Deliverable | Weight |
|---|---|---|
| Fri Nov 20, 11:59pm | Midway exec summary, 3-4 pp | 20% |
| Nov 28 - Dec 1 | Liaison meeting 2 (book by Nov 24) | |
| Wed Dec 2, 11:59pm | Poster PDF | 20% |
| Fri Dec 4, 6:50-10pm | Poster session (all attend, 9 min talk + 3 min Q&A) | |
| Thu Dec 10, 11:59pm | Final exec summary, 5-6 pp, and code upload | 32.5% + 10% |
Internal deadline for every deliverable: submit by 6pm on the due date. No grace days.
Other conflicts: Thanksgiving Thu Nov 26, Quiz 6 Mon Nov 30.

## Status (Nov 18)
| Piece | Status |
|---|---|
| Repo, setup, push block, Colab bootstrap | Done |
| Allie replication (`scripts/eval_movematch.py`) | Done: medium 55.57% vs paper 55.7%; small 54.4% (`results/`) |
| Calibration positions (`scripts/make_calib_positions.py`) | Done: 1k dev + 1k test per bin from Allie's test split |
| Win%, move loss, blunders (`metric/winprob.py`) | Done |
| Stockfish cache script (`scripts/precompute_stockfish.py`) | Code done; full run not started |
| Implied Elo (`metric/implied_elo.py`) | Done: balanced positions only, least-squares fit |
| Allie + Maia-2 decoding, RQ1 script (`scripts/eval_calibration.py`) | Code done; smoke-tested only |
| Global temperature/top-p sweep (`scripts/run_global_sweep.py`) | Code done; needs the cache |
| GRPO + LoRA (`train/grpo.py`, `scripts/train_grpo.py`) | Code done, unit-tested on a tiny model; needs the cache for a real run |
| Midway write-up | Not started |

## Open decision: cache size
Noise in implied Elo falls as 1/sqrt(positions); Stockfish time grows with positions.
| Option | Positions | Time on an M5 (8 workers) |
|---|---|---|
| A. 1k per bin, 1e5 nodes per legal move (spec) | 16k | about 3.5 h |
| B. 2.5k per bin (up to 3 positions per player-game), one MultiPV search at 1e6 nodes | 40k | about 2.5 h |
| C. 2.5k per bin, 1e5 nodes per legal move | 40k | about 8 h |

## Midway (Nov 18-20)
| When | Work |
|---|---|
| Wed 18 night | Decide cache size, start the full cache run overnight; upload `imitation-game-data` to the shared Drive |
| Thu 19 morning | RQ1 on test: implied Elo per bin for Allie-small, Allie-medium, Maia-2, greedy vs sampling, with the human noise floor; calibration plot |
| Thu 19 | Global sweeps on dev; GRPO reward from the cache and a smoke run on Allie-small (fallback: loop design only) |
| Thu 19 | Full draft in Overleaf; all three read all of it |
| Fri 20 | Fix review issues, run the checklist below, submit by 6pm |

Changes from the proposal to state in the midway: calibration positions from Allie's test split
instead of a 2023 Lichess month; 1k (or 2.5k) positions per bin instead of 5k; Stockfish 19
instead of 17; implied Elo on balanced positions only, fit with a least-squares line; Maia-2
conditions identically for all ratings >= 2000.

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
| Work | Done when |
|---|---|
| Fit tau(k) and g(k) per bin on dev, evaluate on test (RQ2) | RQ2 table filled |
| Density-ratio reward, model loss histograms, reward sanity checks | Reward unit tests pass |
| GRPO on 124M tuned, then 355M (RQ3) | RQ3 row in results CSV |
| Round-robin harness, Bradley-Terry Elo | Independent check runs on 2 models |
| Stretch: Maia Testset build, Maia-2 replication (53.25%) | Row in replication table |

## Week 3: final results (Nov 28 - Dec 1)
- Final test-split evaluation of every method. **Results frozen Tue Dec 1.**
- Liaison meeting 2. Everyone ready to explain every part of the code.
- Main figures: calibration error per bin by method; move-match vs calibration frontier;
  replication table; ms/move.

## Poster (Dec 1-4)
- Dec 1-2: build from template (3x3 slides under 3x1 header, nothing below header line), file
  named `{GROUP NUMBER} - {PROJECT TITLE}`.
- Must cover motivation, methods, results with error analysis, and a brief legible AI-use and
  human-work disclosure.
- Dec 3: rehearse the 9-minute talk; everyone can answer questions on every part.

## Final report and code (Dec 5-10)
Sections: 1 Intro; 2 Dataset and Task; 3 Related Work (8+); 4 Methods; 5 Experiments (pilots,
timing per epoch and eval, hardware); 6 Code overview with line numbers; 7 Timeline, human work,
AI use (hours table from `docs/hours.md`); 8 Research log (from `docs/research-log.md`, "arguably
the most important"); 9 Conclusion; 10 Compute thought-experiment ($1,000).
- Dec 5-7 draft, Dec 8 full read by all three, Dec 9 fixes, Dec 10 submit by 6pm.
- Strict 5-6 pp; appendices allowed but core content stays in the main 6 pages.
- Code upload: code only, no data. Freeze the commit referenced by line numbers (tag `final`).

## Risks
| Risk | Fallback |
|---|---|
| Cache not done by Thu morning | Run RQ1 on the dev or partial cache; state the size in the midway |
| Implied Elo too noisy to separate methods | Report the human noise floor; add positions (more per game) or a 2023 Lichess month |
| Allie needs Python 3.11, Colab ships 3.12 | Colab installs Allie with `--ignore-requires-python`; or run on the Mac/PC |
| GRPO not running by Nov 20 | Midway reports the loop design and a smoke run; tuned results in week 2 |
| GRPO does not move strength | Decoding results plus analysis is still a complete project |
| Replication numbers don't match | Done: matched within 0.13 points |

`docs/proposal.pdf` is the submitted proposal, compiled from Overleaf on Nov 18 (last source edit
Nov 4); the date line shows the compile date because the source uses `\today`.
