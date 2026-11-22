# Final report and poster plan

From handout 2.4 to 2.6 and `rubric/Final.csv`, `rubric/Poster.csv` (re-read both before calling
either ready). Results freeze Tue Dec 1; every number comes from `results/`.

## Final executive summary (due Thu Dec 10, 11:59pm; submit by 6pm)
5-6 pages excluding references; **over 6 is penalized**. Appendices allowed, but graders read the
main 6 pages carefully and appendices only loosely, so nothing graded goes only in an appendix. Start
from the midway (`midway.tex` in Overleaf) and extend it; it is 4 pages now, leaving about 2 pages for
new results, code overview, timeline, and research log.

| Section (handout) | Source in the repo | New since the midway |
|---|---|---|
| Title box | midway | none |
| 1 Introduction | midway | final headline numbers |
| 2 Dataset, task, model | midway, CLAUDE.md method spec | none |
| 3 Related work (8+ papers, narrative) | midway (22 cited) | none |
| 4 Methods (replicable detail) | midway, CLAUDE.md | none unless the method changes |
| 5 Experiments: design, pilots, full runs, timing, hardware | `results/*.csv`, `results/figures/*`, `docs/compute-log.md`, `docs/research-log.md` | methods round-robin table with intervals, GRPO seeds (mean and sd), search on GRPO-medium, trade-off figure, per-run timing table |
| 6 Code overview (prose plus line numbers) | `python scripts/code_overview.py` (functions with line ranges at a commit); say what came from Allie and Maia-2 | regenerate at the final commit and cite those line numbers |
| 7 Timeline, human work, AI use (hours table by activity) | `docs/hours.md`, `docs/ai-use.md`, midway section 6 | hours table; everyone fills in their rows first |
| 8 Research log (pivots, failures, missing results) | `docs/research-log.md` | "arguably the most important part"; give it most of a page |
| 9 Conclusion | | new |
| 10 Compute thought-experiment ($1,000; rubric says $450, cover both) | `docs/compute-log.md`, midway section 7 | final GPU-hour totals |

Timing the rubric asks for (`results/figures/timing.tex` and `grpo_convergence.pdf`, built from the CSVs): GRPO training time to convergence (`checkpoints/*/log.csv` wall times),
eval time on test, and hardware specs (M5, A40, A100).

## Poster (PDF due Wed Dec 2, 11:59pm; session Fri Dec 4, 6:50-10pm, all attend)
Course template (Google Slides or PowerPoint, links in the project CLAUDE.md): a 3x1 header with
title and names, nothing else below its line; content in a 3x3 grid of slides. File name
`{GROUP NUMBER} - {PROJECT TITLE}`. Must include a brief, legible AI use and human work disclosure.
Talk: 9 minutes plus 3 of Q&A; each of us must be able to explain any part of the code and results.

| Slot | Content | Figure |
|---|---|---|
| 1 | Problem: models predict human moves but do not play at rating k | Allie's study numbers |
| 2 | Task, data, metric (implied Elo, noise floor) | overview figure from the midway |
| 3 | Methods: per-bin tau(k), g(k) and GRPO density-ratio reward | reward equation |
| 4 | RQ1: released models are miscalibrated | `calibration.pdf` |
| 5 | RQ2: decoding fixes most bins, not the top | `rq2_calibration.pdf` |
| 6 | RQ3: GRPO lowers sampling error, ceiling stays | `rq3_calibration.pdf`, `grpo_seeds.tex` |
| 7 | Independent check: round-robin ratings | `roundrobin-methods-*_ratings.pdf` |
| 8 | Trade-off: calibration vs move-match | `tradeoff.pdf` |
| 9 | Takeaways, limitations, AI use and human work | none |

## Code upload (with the final report)
Code only, never data. Decided Nov 22: `results/` counts as data (it holds generated game
records and result CSVs), so it is left out. At the final commit, regenerate the code overview
(`python scripts/code_overview.py`, cite its line numbers), then build the upload with
`git archive HEAD -o code.zip -- . ':!results'`. That is exactly the tracked code, so weights,
`DATA_DIR`, checkpoints, and caches are never included. The Allie submodule is not in the archive;
the report links it (large open source libraries may be added, but it is not our code).

## Schedule
| Date | Work | Owner |
|---|---|---|
| Nov 21-27 | Round-robin with tuned and GRPO bots; GRPO seeds; search on GRPO-medium | Andrew; Jeffrey; Leo |
| by Nov 24 | Book liaison meeting 2 | all |
| Nov 28-Dec 1 | Final test evaluation, results frozen Dec 1; liaison meeting 2 | all |
| Nov 29-Dec 2 | Poster | all |
| Dec 4 | Poster session | all |
| Dec 3-10 | Final report: experiments and research log first, then code overview, timeline, conclusion | all |
