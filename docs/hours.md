# Hours log

One row per work session. Activities: reading, code docs, understanding code, running existing
code, writing new code, experiment scripts, running experiments, compiling results, writing.

| Date | Person | Activity | Hours | Notes |
|---|---|---|---|---|
| before 2026-11-13 | Jeffrey | writing | 2.0 | Project proposal |
| before 2026-11-13 | Jeffrey | reading | 2.0 | Papers for the proposal and related work |
| before 2026-11-13 | Jeffrey | writing | 1.0 | Liaison meeting 1, with preparation |
| before 2026-11-13 | Andrew | writing | 2.0 | Project proposal |
| before 2026-11-13 | Andrew | writing | 1.0 | Liaison meeting 1, with preparation |
| before 2026-11-13 | Leo | writing | 2.0 | Project proposal |
| before 2026-11-13 | Leo | writing | 1.0 | Liaison meeting 1, with preparation |
| before 2026-11-13 | Leo | reading | 0.5 | Read the project handout against our proposal: difficulty and the work split |
| 2026-11-13 | Andrew | writing new code | 1.5 | Repo skeleton, CLAUDE.md/AGENTS.md, push block, plan (PR #1) |
| 2026-11-14 | Leo | writing new code | 4.0 | Set up Python 3.11 env, implement Allie decoding and global sweep script with tests |
| 2026-11-14 | Andrew | understanding code | 0.5 | Reviewed Leo's PR #2 against Allie's source; follow-up cleanup commit |
| 2026-11-18 | Andrew | writing new code, running experiments | 6.0 | 6pm to midnight: setup fix, metric, Allie replication runs, positions, Stockfish cache code and timing, implied Elo, Maia-2, RQ2 search, round-robin, figures, pipeline (PRs #3 to #19) |
| 2026-11-18 | Jeffrey | writing new code | 5.0 | GRPO reward and training loop with tests (PR #10) |
| 2026-11-19 | Andrew | running experiments, compiling results | 5.0 | Overnight: cache run, pipeline monitoring, reviewing and committing each result (PRs #20 to #31) |
| 2026-11-19 | Andrew | compiling results | 1.0 | PR #28 checklist, docs tidy (PR #32) |
| 2026-11-19 | Jeffrey | code docs | 1.0 | Results checklist in the plan (PR #28) |
| 2026-11-19 | Andrew | running existing code, running experiments | 3.0 | NCSA Delta setup and week-2 jobs (medium GRPO, RQ2 search on medium and Maia-2), results back (PRs #33 to #39) |
| 2026-11-19 | Andrew | writing | 4.0 | Midway draft in Overleaf: all sections, figures, tables |
| 2026-11-20 | Jeffrey | writing | 2.0 | Midway: read the draft, checked numbers against the result CSVs, final read-through |
| 2026-11-20 | Andrew | writing | 1.0 | Midway: applied Jeffrey's and Leo's edits, final read-through, Phigrade submission |
| 2026-11-20 | Leo | writing | 2.0 | Midway review against the handout and rubric: fixed the interval width (140 to 167-315 on test) and the plan paragraph |
| 2026-11-21 | Andrew | experiment scripts, running experiments | 4.0 | Methods round-robin, GRPO seed configs, report tables, trade-off figure, final plan; queued 8 Delta jobs (PRs #40 to #45) |
| 2026-11-21 | Andrew | compiling results | 3.0 | Week-3 results back from Delta, seeds and timing tables, convergence figure, research log, play script (PRs #46 to #51) |
| 2026-11-21 | Jeffrey | running experiments | 1.0 | GRPO seed runs (jobs queued by Andrew) |
| 2026-11-22 | Andrew | understanding code, writing new code | 2.0 | Code audit and fixes (PRs #52, #53) |
| 2026-11-24 | Leo | writing | 2.0 | Split reviewer questions with Jeffrey (Nov 24); answered the question on move prediction vs playing at rating k (Nov 25) |
| 2026-11-25 | Andrew | writing | 1.5 | Claims sheet checked against results, poster and report plan, poster session details (PRs #54, #55) |
| 2026-11-26 | Andrew | writing | 2.0 | Poster layout pass: figures resized, slide text reworded and checked in Slides (PR #57) |
| 2026-11-26 to 2026-12-02 | Andrew | understanding code | 1.5 | Two sessions reviewing the code (dates not recorded) |
| 2026-11-28 | Jeffrey | understanding code | 1.0 | Went through reviewer questions on the metric, GRPO checkpoint selection, and the round-robin |
| 2026-11-30 | Jeffrey | writing | 2.0 | Poster figures and slide edits (PR #59) |
| 2026-12-01 | Leo | understanding code | 2.5 | Project walkthrough: decoding, implied Elo, RL and GRPO, Stockfish cache |
| 2026-12-02 | Leo | understanding code | 1.0 | dev and test splits, rating bins, target k, global sweep vs per-bin search |
| 2026-12-02 | Leo | understanding code | 0.75 | implied Elo, round-robin assess strength, balanced positions |
| 2026-12-02 | Leo | experiment scripts | 1.0 | Updated `tradeoff_points` and `tradeoff_figure` in `scripts/make_figures.py` (and unit test) to plot the GRPO 3-seed mean with seed sd error bars so poster panel 8 matches panels 6 and 9 (140 / 106); verified means against `grpo_seeds.tex` and C8 |
| 2026-12-02 | Leo | compiling results | 1.0 | Audited `docs/claims.md` (C1-C13) against `results/*.csv` and updated C7-C13 (seed-0 vs 3-seed numbers, sampled vs expected schedule move-match, sources, rounding); capped `tradeoff_figure` legend columns (`max_ncol=4`) in `scripts/make_figures.py` and rebuilt `results/figures/tradeoff.{pdf,png}` to fix clipped legend; checked poster slides against `docs/claims.md` |
| 2026-12-02 | Andrew | writing | 1.0 | Liaison meeting 2, with preparation |
| 2026-12-02 | Jeffrey | writing | 0.5 | Liaison meeting 2, with preparation |
| 2026-12-02 to 2026-12-04 | Jeffrey | writing new code | 3.0 | Poster demo: replay page for the recorded round-robin games and a browser game against one bot (PR #60) |
| 2026-12-02 to 2026-12-04 | Jeffrey | writing | 2.0 | Final report draft: experiments, research log, code overview, conclusion, compute |
| 2026-12-02 | Leo | writing | 1.0 | Liaison meeting 2, with preparation |
| 2026-12-04 | Andrew | writing | 2.5 | Poster session: presented (session B) and peer reviewed three posters (session C) |
| 2026-12-03 to 2026-12-04 | Jeffrey | writing | 2.0 | Poster preparation: rehearsed slots 3, 6, 9 and likely questions |
| 2026-12-04 | Jeffrey | writing | 3.0 | Poster session: presented and peer reviewed |
| 2026-12-03 | Leo | understanding code | 2.0 | Reviewed the project for the poster presentation |
| 2026-12-04 | Leo | understanding code, writing | 3.0 | Went over the project again and rehearsed the poster presentation |
| 2026-12-04 | Leo | writing | 3.0 | Poster session: presented and peer reviewed groups 6, 23, and 25 |
| 2026-12-05 | Andrew | writing | 1.0 | Final report review against the handout, rubric, and result CSVs; fixes in Overleaf |
| 2026-12-05 | Leo | writing | 2.0 | Final report: LaTeX fixes in Overleaf and review |
| 2026-12-05 | Leo | experiment scripts | 0.5 | Renamed the poster RQ3 figure to `rq3_calibration_base` in `scripts/make_poster_figures.py` so the report's figure is the one the script writes; checked the regenerated figure and reran tests |
