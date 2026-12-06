# Final report and poster plan

From handout 2.4 to 2.6 and `rubric/Final.csv`, `rubric/Poster.csv` (re-read both before calling
either ready). Results freeze Tue Dec 1; every number comes from `results/`.

## How we write it
1. **Claims first.** `docs/claims.md` holds every claim with its number, source CSV, and figure. The
   poster and the report quote from it, so numbers cannot drift between them. Change a number there
   first, by PR.
2. **Poster before report.** The poster forces the story into 9 slots; the report then adds the
   prose, the code overview, the hours, and the research log.
3. **Where:** poster in the Google Slides template (all three edit at once); report in Overleaf,
   starting from a copy of `midway.tex`. Figures are the PNGs and PDFs in `results/figures/`.
4. **Each person writes the parts they present** (slot owners below), in their own words. That
   covers the Q&A rubric line and keeps the AI use disclosure true. AI help with wording is allowed
   but goes in the disclosure.
5. **No new experiments.** Decided Nov 25: everything the plan needs has run. The round-robin
   compression is reported as a limitation (`docs/claims.md`), not chased before the freeze.

## Final executive summary (due Thu Dec 10, 11:59pm; submit by 6pm)
5-6 pages excluding references; **over 6 is penalized**. Appendices allowed, but graders read the
main 6 pages carefully and appendices only loosely, so nothing graded goes only in an appendix. Start
from the midway (`midway.tex` in Overleaf) and extend it; it is 4 pages now, so sections 1-4 must
shrink to make room. Page budget (main text, figures included):

| Sections | Pages |
|---|---|
| Title box, 1 Introduction | 0.4 |
| 2 Dataset, task, model (with the overview figure) | 0.6 |
| 3 Related work | 0.6 |
| 4 Methods | 0.8 |
| 5 Experiments | 1.8 |
| 6 Code overview | 0.4 |
| 7 Timeline, human work, AI use | 0.4 |
| 8 Research log | 0.6 |
| 9 Conclusion, 10 Compute | 0.4 |

Section owners (proposed, matching the poster): Andrew 1, 2, 6, 8 and the round-robin part of 5;
Jeffrey 4, 9 and the GRPO part of 5; Leo 3, 10 and the RQ1/RQ2 part of 5. Section 7: each person
fills in their own hours and AI use, then Andrew assembles the table.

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

## Poster (PDF due Wed Dec 2, 11:59pm; session Fri Dec 4, all attend)
**We are group 1, presenting in session B** (Ed #443, Nov 24). Session runs 6:50-10pm in GHC 6115.
Set up at 7:50pm and present 8:00-8:50pm; the printed poster is in a sleeve under our board (map in
#443). All three peer review in session C (9:00-9:55pm): Andrew groups 15, 24, 40; Jeffrey 22, 55,
45; Leo 23, 6, 25. Submit one form per poster (https://forms.gle/eKfgoGgGLzfJHuSJA), each before
opening the next, at least 10 minutes before session C ends; it counts for participation. Staff
print the Phigrade PDF on cardstock, so it must keep the template's page size.
Course template (Google Slides or PowerPoint, links in the project CLAUDE.md): a 3x1 header with
title and names, nothing else below its line; content in a 3x3 grid of slides. File name
`1 - The Imitation Game`. Must include a brief, legible AI use and human work disclosure.
Talk: 9 minutes (strict) plus 4 of Q&A, given 2-3 times to separate staff (restart from the top
when one arrives), graded on length and on everyone speaking equally, so each owner presents their
slots (about 3 minutes each). Owners are a proposal by who built each piece; swap
freely. Each of us must still be able to explain any part of the code and results.

| Slot | Content | Claims | Figure | Owner |
|---|---|---|---|---|
| 1 | Problem: models predict human moves but do not play at rating k | | Allie's study numbers | Andrew |
| 2 | Task, data, metric (implied Elo, noise floor), Allie replication | C1, C2 | overview figure from the midway, `replication_table.tex` | Andrew |
| 3 | Methods: per-bin tau(k), g(k) and GRPO density-ratio reward | | reward equation | Jeffrey |
| 4 | RQ1: released models are miscalibrated | C3, C4 | `calibration.pdf` | Leo |
| 5 | RQ2: decoding fixes most bins, not the top | C5, C6 | `rq2_calibration.pdf` | Leo |
| 6 | RQ3: GRPO lowers sampling error, ceiling stays | C8-C11 | `poster/rq3_calibration_base.pdf`, `grpo_seeds.tex` | Jeffrey |
| 7 | Independent check: round-robin ratings, and why it is compressed | C12, C13 | `roundrobin-methods-*_ratings.pdf` | Andrew |
| 8 | Trade-off: calibration vs move-match | C7 | `tradeoff.pdf` | Leo |
| 9 | Takeaways, limitations, AI use and human work | limitations | none | Jeffrey |

Draft built Nov 25 in our copy of the Google Slides template (deck `1 - The Imitation Game`, link in
the project CLAUDE.md): 3 header slides, then the 9 slots above. Figures come from
`results/figures/poster/` (`python scripts/make_poster_figures.py`: fewer, smaller, taller panels at 300 dpi, so labels
read about 1.5x larger than the report versions). Owners revise their slots in their own words.
Before submitting: File > Download > PDF (keeps the 11 x 8.5 in template size; the file is named
after the deck), check every label at full size, then a timed run-through: 9 minutes.

## Code upload (with the final report)
Changed by staff on Dec 4 (Ed #493): instead of a zip, upload to Phigrade a PDF with a GitHub
**commit** link (`github.com/ChessDouDou/imitation-game/commit/<sha>`) to a **public** repository;
the commit's timestamp shows it was on time. So the repository must be public by then. Weights,
`DATA_DIR`, checkpoints, and caches were never committed; `results/` holds only small CSVs and
figures. At the final commit, regenerate the code overview (`python scripts/code_overview.py`)
and cite its line numbers and that commit in the report. The Allie submodule is linked, not ours.

## Schedule
| Date | Work | Owner |
|---|---|---|
| Nov 21 | Round-robin with tuned and GRPO bots; GRPO seeds; search on GRPO-medium (all done) | Andrew; Jeffrey; Leo |
| Nov 25 | Claims sheet, writing plan | Andrew |
| now (was due Nov 24) | Book liaison meeting 2 | all |
| by Nov 29 | Fill in your own rows of `docs/hours.md` (every TODO) | each |
| Nov 26-29 | Poster draft, one owner per slot | owners |
| Nov 28-Dec 1 | Liaison meeting 2: bring the poster draft; results frozen Dec 1 | all |
| Dec 2, by 6pm | Poster final check (sizes, disclosure, file name), submit on Phigrade | Andrew |
| Dec 3 | Timed rehearsal | all |
| Dec 4 | Poster session | all |
| Dec 5-7 | Final report draft: experiments and research log first, then code overview (at the commit tagged `final`), timeline, conclusion, compute totals | section owners |
| Dec 8-9 | Full read by all three against `rubric/Final.csv` and the 6-page limit; fixes | all |
| Dec 10, by 6pm | Report PDF and the commit-link PDF on Phigrade (repository public) | Andrew |
