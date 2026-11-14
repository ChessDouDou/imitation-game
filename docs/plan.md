# Project plan (Nov 13 to Dec 10)

What needs to be done and when. Ownership is not decided yet.

## Milestones
| Date | Deliverable | Weight |
|---|---|---|
| Fri Nov 20, 11:59pm | Midway exec summary, 3-4 pp | 20% |
| Nov 28 - Dec 1 | Liaison meeting 2 (book by Nov 24) | |
| Wed Dec 2, 11:59pm | Poster PDF | 20% |
| Fri Dec 4, 6:50-10pm | Poster session (all attend, 9 min talk + 3 min Q&A) | |
| Thu Dec 10, 11:59pm | Final exec summary, 5-6 pp, and code upload | 32.5% + 10% |
Internal deadline for every deliverable: submit by 6pm on the due date. No grace days.
Other conflicts: Quiz 5 Mon Nov 16, Thanksgiving Thu Nov 26, Quiz 6 Mon Nov 30.

## Week 1: midway (Nov 13-20)
Promised in the proposal for Nov 20. "Done" means a merged PR and a CSV in `results/`.
1. Allie replication table
2. Stockfish cache and implied-Elo fit
3. RQ1 implied-Elo curves for Allie and Maia-2, greedy and sampling
4. Global temperature and top-p sweeps
5. GRPO running on the 124M model (fallback: loop runs on a small subset, no tuned result)

| Day | Replication and data | Strength metric | Decoding and GRPO |
|---|---|---|---|
| Fri 13 | Everyone: clone, Python 3.11 env. Shared Drive folder with Allie weights + test split | | |
| Sat 14 | `allie_test.py`, move-match on 1k positions | `winprob.py` + tests; `precompute_stockfish.py`, time 100 positions | `generate_moves` (greedy, temperature, top-p), ms/move timing |
| Sun 15 | `calib_positions.py` dev/test splits, **due noon** (blocks the cache) | Start full cache run overnight | Sweep script on a stub cache |
| Mon 16 | Full Allie move-match run (target 55.7%) | `implied_elo.py` + tests (pair-program) | Global sweeps on dev once cache lands |
| Tue 17 | Maia-2 Blitz in `generate_moves` | RQ1 runs and calibration plot | GRPO loop on 124M (`train/grpo.py`) |
| Wed 18 | Replication table | RQ1 figure | Sweep figure, GRPO smoke run |
| Thu 19 | Full draft in Overleaf; all three read all of it | | |
| Fri 20 | Fix review issues, run the checklist below, submit by 6pm | | |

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
| Calibration month download too large or slow | Stream the dump and stop once each bin has enough positions |
| Stockfish cache slower than 2-5 hours | Fewer positions per bin, or lower node limit; record it in the research log |
| Allie needs Python 3.11, Colab ships 3.12 | Run Allie on the PC or a 3.11 Colab runtime |
| GRPO not running by Nov 20 | Midway reports the loop design and a smoke run; tuned results in week 2 |
| GRPO does not move strength | Decoding results plus analysis is still a complete project |
| Replication numbers don't match | Report the gap and likely causes; mismatches are acceptable |
