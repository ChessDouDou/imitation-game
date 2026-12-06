# The Imitation Game (10-423 course project, Fall 2026, CMU)

Team: Andrew Peng (apeng2), Jeffrey Shen (jshen3), Leo Yao (leoyao). Undergrad section (10-423).
This file is the shared context for everyone's coding agents. Keep it current: if a decision
changes, update it here in the same PR.

## Current state: read `docs/` first
This file is the **spec** (what we do and how). `docs/` is the **live state** (what is done, what
was decided, what is left). Before starting any task:
1. Read `docs/plan.md`: status table, decisions log, what is left, and the deadline schedule.
   For the poster, final report, or code upload, also read `docs/final-plan.md`.
2. Skim the newest rows of `docs/research-log.md`: recent findings, failures, and changes of
   course, with causes. Don't redo something that already failed there.
3. Check `results/` for the latest numbers; never quote a number that isn't in a CSV there.

Keep docs updated **in the same PR as the change**, not afterwards:
- `docs/plan.md`: update the status row when a piece lands; add to the decisions log when a
  choice is made; keep "what is left" accurate.
- `docs/research-log.md`: anything that surprised us, failed, or changed the method, with the
  cause. The final report's research log is built from it.
- `docs/compute-log.md`: every non-trivial run (hardware, wall time).
- `docs/ai-use.md`: every agent-written or agent-changed piece of code, and how it was verified.
- This file: any change to the method spec, data formats, or interfaces.
Status lives only in `docs/plan.md`; don't copy it here.

## Project in one paragraph
Human-like chess models (Allie, Maia-2) condition on a target rating k and predict human moves
well, but do not *play* at rating k. In Allie's online study (7,483 games), greedy decoding
missed the target by 328 Elo on average and sampling by 127; greedy overshoots low targets and
undershoots high ones. Every published fix adds search at every move (piKL, Allie's adaptive
MCTS at 49 Elo error, SE-MCTS, Matilda). We test whether **search-free** methods make the model
play at its target rating while staying human-like:
1. **Rating-dependent decoding** (no training): temperature schedule tau(k) and Elo shift g(k).
2. **GRPO + LoRA fine-tuning** (main method): reward pushes the model's distribution of
   move-quality losses at rating k toward the human distribution at k.

## Research questions (from the proposal)
- **RQ1:** Do released models play at their target rating without search? H1: no.
- **RQ2:** Can decoding alone fix it? H2: fixes low/middle bins, but hits a ceiling at the top
  because sampling cannot beat greedy play (Allie greedy reaches about 2260 at a 2500 target).
- **RQ3:** Can GRPO break that ceiling at no per-move cost? H3: yes, with some risk of lower
  move-match. If it fails, the top bins likely need search.

## Course rules that affect code (handout is the source of truth)
Handout: https://www.mlcourse.org/files/cmuwxz326000kpl0p7ttm8g6e (linked from
mlcourse.org/10423/project). Re-read the relevant section before calling a deliverable ready.
- We must replicate at least one prior result (table: paper number vs ours).
- **Code upload is code only, never data.** Data, weights, checkpoints, caches stay out of git.
- **Every use of AI must be disclosed truthfully.** Log it in `docs/ai-use.md` (tool, what for,
  how it was verified). Each of us must be able to explain our own code and results at liaison
  meetings and poster Q&A, so understand what your agent writes before merging it.
- The final report includes a code overview with line numbers, an hours table, a research log,
  and a compute thought-experiment. The `docs/` logs feed these; fill them in as you go.

## Deadlines
| Deliverable | Due |
|---|---|
| Midway exec summary, 3-4 pp (needs real baseline results) | Fri Nov 20, 11:59pm |
| Liaison meeting 2 | Nov 28 - Dec 1 |
| Poster PDF | Wed Dec 2, 11:59pm |
| Poster session (all attend; group 1, session B, 8:00pm) | Fri Dec 4, 6:50-10pm, GHC 6115 |
| Final exec summary, 5-6 pp + code upload | Thu Dec 10, 11:59pm |
No grace days on project work. Late: 1-5 days = 90/75/55/30/0%.

## Upstream code and data
- **Allie** (ICLR 2025): `third_party/allie` submodule (github.com/ippolito-cmu/allie). Needs
  Python 3.11. Data: HF `yimingzhang/allie-data` (we need only the test split, 0.04GB). Weights:
  HF `yimingzhang/allie-models` (small 2.1GB, medium 7.3GB). Replication target: 55.7% top-1
  move-match (Table 3). Strength gap numbers: Table 4.
- **Maia-2** (NeurIPS 2024): `pip install maia2` (pinned 0.11.0), github.com/CSSLab/maia2.
  Blitz weights in `$DATA_DIR/models/maia2`. Its rating input saturates at a single ">=2000"
  bucket, so our 2100-2500 bins condition it identically. Its replication (53.25%, needs the
  12.9GB Dec 2019 dump) is **dropped**: the Allie replication meets the course requirement.
- **Lichess open database** (CC0): database.lichess.org.
- Public weights and data come from Hugging Face (`scripts/fetch_data.py`); our generated data is shared on Delta (`docs/delta.md`). Google Drive holds a frozen Nov 19 backup only.

## Method spec (starting values; change them here if we change them)
- **Time control:** Allie is blitz-only, so all calibration is on **blitz**. Use Maia-2's Blitz
  checkpoint (`from_pretrained(type="blitz")`) for calibration comparisons.
- **Elo conditioning:** self and opponent rating both set to k.
- **Rating bins:** 1000-2600 in eight 200-Elo bins (centers 1100, 1300, ..., 2500).
- **Calibration positions:** Allie's held-out 2022 blitz test split (`scripts/make_calib_positions.py`).
  Bin by the mover's rating; up to 3 positions per player per game (`--per_player 3`); skip
  plies < 10 and positions with under 30s on the clock; dev/test split by game. 2.5k dev and
  2.5k test positions per bin (`--n_per_bin 2500`), 40k total. The earlier 1-per-player, 1k-per-bin
  set is archived in `$DATA_DIR/archive/`. A 2023 Lichess month is the fallback if we need more.
- **Move quality:** Stockfish 19, 1 thread per worker. Cache v1 uses one MultiPV search per
  position over all legal moves at 1e6 nodes (`--multipv --nodes 1000000`); per-move search at
  1e5 nodes is the other supported mode.
  Win% = 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1) (Lichess formula).
  Move loss = Win%(best move) - Win%(after move). Blunder = loss >= 20. Also report centipawn
  loss capped at 1000 for comparability.
- **Stockfish cache:** evaluate *every* legal move of every calibration position once and store
  it (`sf_cache_v1.parquet`, shared on Delta). All metrics and GRPO rewards are lookups into it; no
  Stockfish in the training loop. Score human and model moves in the same positions with the
  same settings. Never overwrite a cache version; make `v2`.
- **Implied Elo** (`metric/implied_elo.py`): only **balanced** positions (|best-move cp| <= 300),
  for humans and models alike, because decided positions give near-zero Win% loss for any move.
  Per bin, compute the human statistic; fit one least-squares line Elo ~ statistic across the 8
  bins; a model conditioned at k gets implied Elo = line(its statistic on band-k positions).
  **Headline statistic: mean Win% loss.** Blunder rate is reported as a secondary metric
  (`blunder_*` columns). **Calibration error** = mean over bins of |implied Elo - k|. The
  `human` row (humans' own moves through the same line) is the noise floor; report it with
  every result. **Uncertainty:** 95% bootstrap intervals per bin (`implied_elo_quantile`,
  `ci_lo_*`/`ci_hi_*` columns): resample positions within each bin, human and model moves
  together, refit the human line every draw. If more than 2.5% of draws give a non-decreasing
  human line the interval is reported as undefined (NaN), because the data cannot pin the line.
- **Decoding (RQ2):** per bin, grid-search tau in {0 (greedy), 0.3, ..., 2.0} and g(k) in k +/- 600
  (step 100) on dev; choose the config with the smallest |implied Elo - k| using **expected** loss
  under the policy (exact over legal moves via the cache, no sampling noise), ties broken by
  move-match; report test with both expected and sampled estimates.
- **GRPO reward:** humans at k mostly play good moves and occasionally blunder, so match the
  *distribution* p_k(loss), not its mean. Reward r(m) = log p_k(loss(m)) - log q_k(loss(m)),
  where q_k is the model's own loss histogram at k (see GRPO details; maximizing E[r] minimizes
  KL(q || p_k)). Naive rewards fail: closeness to the mean loss teaches steady middling play;
  log p_k(loss) alone makes nearly every move perfect.
  Group size G = 8, KL to the reference policy (beta about 0.05), LoRA rank 16 on attention +
  MLP. Develop on Allie-small (124M as the Allie paper counts it; 87M with its 2k vocab), final runs on
  medium (355M). Headline is sampled G = 8; `exact: true` is reported as an ablation.
- **GRPO details** (`src/imitation/train/`): loss buckets with lower edges 0, 1, 2, 5, 10, 20,
  40 Win%; p_k and q_k are mixed with 1% uniform. q_k is a running average of the policy's exact
  bucket mass (the cache has every legal move), not a sample histogram. Policy = softmax over
  legal moves at temperature 1. One gradient step per batch, advantages normalized within the
  group. `exact: true` replaces the G samples with the full sum over legal moves (the G to
  infinity limit). Trains on balanced dev positions, split 80/20 by game into train and
  validation; keeps the LoRA weights with the lowest validation KL(q_k || p_k). Test is untouched.
- **Independent check:** the reward and the metric share the Stockfish cache, so GRPO could game
  the metric. Bot round-robin games with Bradley-Terry Elo check strength independently: bots
  play each other from openings taken from test games (both colors), games end by the rules or
  as a draw at 300 plies, no Stockfish involved. Ratings are relative (anchored to the mean
  target k), so compare spacing and order across bots, not absolute level.
- **Terms (use these everywhere):** target rating k, implied Elo, calibration error, move-match
  (top-1), search-free.

## Code map
| Piece | Code | Entry point |
|---|---|---|
| Allie test split, replication | `data/allie_test.py`, `decoding/generate.py:predict_game_moves` | `scripts/eval_movematch.py` |
| Calibration positions | `data/calib_positions.py` | `scripts/make_calib_positions.py` |
| Stockfish cache | `metric/stockfish.py`, `metric/winprob.py` | `scripts/precompute_stockfish.py` |
| Implied Elo | `metric/implied_elo.py` | used by every eval script |
| Decoding (Allie, Maia-2) | `decoding/generate.py`, `decoding/maia.py` | |
| RQ1 + RQ3 eval | `decoding/sweep.py:run_global_sweep` | `scripts/eval_calibration.py` |
| Global sweep (RQ2 first step) | `decoding/sweep.py` | `scripts/run_global_sweep.py` |
| Per-bin tau(k), g(k) search (RQ2) | `decoding/schedule.py` | `scripts/run_decoding_search.py` (`--model` or `--grpo_config`) |
| Load a model by name or a GRPO checkpoint | `decoding/models.py` | |
| Bot round-robin, Bradley-Terry (independent check) | `eval/roundrobin.py` | `scripts/run_roundrobin.py` (bots in `configs/roundrobin*.yaml`; a bot is a model or GRPO checkpoint, a k, and a temperature/shift or an RQ2 schedule CSV; output has a method column and 95% bootstrap intervals) |
| GRPO + LoRA (RQ3) | `train/reward.py`, `train/grpo.py` | `scripts/train_grpo.py` |
| Figures and tables (incl. timing table and GRPO convergence) | | `scripts/make_figures.py` |
| Poster figures (fewer, smaller panels; `results/figures/poster/`) | reuses `make_figures.py` | `scripts/make_poster_figures.py` |
| Play against one bot in the terminal (demo) | uses `run_roundrobin.build_bots` | `scripts/play.py` |
| Poster demo page, local server: play against one bot, replay the recorded round-robin games | reuses `play.py`, `make_demo.py` | `scripts/play_web.py`, `scripts/demo/index.html` |
| Static copy of the demo page (replays only, no model) | | `scripts/make_demo.py` |
| Run metadata (git commit, hardware) | `runinfo.py` | |
| Download public weights and data into `DATA_DIR` | | `scripts/fetch_data.py` |
| Run on NCSA Delta (setup, any job on one A40, GPU check, copy results back) | `scripts/delta/env.sh` | `scripts/delta/setup.sh`, `run.slurm`, `test_gpu.slurm`, `fetch_results.sh` (laptop) |
| Overnight midway pipeline | | `scripts/run_midway.sh` |
All paths under `src/imitation/`. Shared interfaces: every model wrapper has
`legal_logits(positions, elo_shift) -> [(legal_moves, logits)]`;
`generate_moves(model, decoding, positions) -> moves`;
`implied_elo(positions, moves, cache, stat) -> per-bin Elo`. Update this section if they change.

Data formats:
- Positions: `$DATA_DIR/calib_{dev,test}.parquet`, one row per position with `position_id`
  (`{game_id}-{ply}`), `moves_uci` (space-separated history), `target_elo` (the **bin center**,
  e.g. 1500, not the player's rating), `human_move`, `time_control`, plus `game_id`, `split`,
  `ply`, `mover_elo`, `opponent_elo`, `clock_s`.
- `$DATA_DIR` layout mirrors Hugging Face: `models/{ablations/small,medium}/best.pt`,
  `models/maia2/blitz_model.pt`, `data/lichess-2022-blitz-test/2022-test-annotated.jsonl`;
  GRPO outputs go to `checkpoints/<config name>/{lora.pt,log.csv}`.
- Stockfish cache: `$DATA_DIR/sf_cache_v1.parquet` (`scripts/precompute_stockfish.py`,
  resumable), one row per legal move with `position_id`, `move_uci`, `cp` (mover's view after
  the move, capped at +/-1000), `loss` (Win% loss vs the best legal move), `cpl`.

## Style and git workflow (follow exactly)
- **All changes go through PRs.** Branch per task (`name/short-topic`), open a PR, a teammate
  reviews before merge. Never push to `main` directly. This is enforced by `.githooks/pre-push`
  (enabled with `git config core.hooksPath .githooks`; Claude Code sets it at session start)
  and by deny rules in `.claude/settings.json`. Never bypass them (`--no-verify`, force push,
  changing `core.hooksPath`).
- **Commit messages and PR descriptions are short.** One-line imperative commit subject; PR
  description is 1-3 lines on what changed and why. No long summaries, checklists, or headers.
- **No AI attribution text anywhere in git.** No `Co-Authored-By: Claude`, no "Generated with
  Claude Code", no agent signatures in commits, PRs, issues, or code. (AI use is disclosed in
  `docs/ai-use.md` instead, which the course requires.)
- **Minimal or no code comments.** Write clear names and small functions instead. Comment only
  when something is genuinely non-obvious (e.g. why a formula or threshold was chosen).
- **Simple, clean code.** No speculative abstractions, config systems, or defensive handling for
  cases that cannot happen. Don't add features nobody asked for.
- **Never use em dashes** in code, docs, commits, or report text. Use commas, periods, or
  parentheses.
- Keep docs and replies concise; skip preamble and trailing summaries.

## Repo conventions
- Layout: our code in `src/imitation/`, entry points in `scripts/`, one YAML per experiment in
  `configs/`, notebooks only for analysis and the Colab bootstrap, tests in `tests/`.
- Configs name models by `model:` (`allie-small`, `allie-medium`, `maia2-blitz`); paths to Allie
  configs and checkpoints live only in `decoding/models.py`.
- Data root comes from the `DATA_DIR` env var. Never hardcode personal paths.
- Every run logs config, seed, git commit, hardware, and wall time. Final
  numbers go in `results/*.csv`; report tables are built from those files, never typed by hand.
- Add a row to `docs/compute-log.md` for every non-trivial run, and to `docs/ai-use.md` when an
  agent wrote or changed code.
- Keep code simple and readable; no speculative abstractions. Run `pytest` before opening a PR.

## Compute
- Andrew's Mac (Apple M5, 32GB, MPS): ran the replication, the Stockfish cache, and every midway
  experiment (`scripts/run_midway.sh`, about 3.5 h for all of them). Models load on MPS by
  default (`load_allie` picks CUDA, then MPS, then CPU). Long runs: launch detached under
  `caffeinate -i` and keep the lid open.
- **NCSA Delta (main GPU compute from week 2):** free course allocation `bjop-delta-gpu`, A40
  GPUs via Slurm batch jobs; setup, storage, and job commands in `docs/delta.md`. Submit any
  experiment with `sbatch scripts/delta/run.slurm python scripts/...`. About 10x faster than the
  Mac (500-game move-match: 4 s). The repo's Delta deploy key is read-only: copy results back
  and commit them by PR from a laptop.
- Andrew's PC (RTX 5080 16GB, Ryzen 9800X3D, 32GB RAM): backup. Blackwell (sm_120) needs torch
  built with CUDA 12.8+ (torch 2.8 from Maia-2 is fine).
- Colab: fallback only. Colab ships Python 3.12; the bootstrap installs Allie with
  `--ignore-requires-python`.
