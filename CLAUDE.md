# The Imitation Game (10-423 course project, Fall 2026, CMU)

Team: Andrew Peng (apeng2), Jeffrey Shen (jshen3), Leo Yao (leoyao). Undergrad section (10-423).
This file is the shared context for everyone's coding agents. Keep it current: if a decision
changes, update it here in the same PR.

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
| Poster session (all attend) | Fri Dec 4, 6:50-10pm |
| Final exec summary, 5-6 pp + code upload | Thu Dec 10, 11:59pm |
No grace days on project work. Late: 1-5 days = 90/75/55/30/0%.

## Upstream code and data
- **Allie** (ICLR 2025): `third_party/allie` submodule (github.com/ippolito-cmu/allie). Needs
  Python 3.11. Data: HF `yimingzhang/allie-data` (we need only the test split, 0.04GB). Weights:
  HF `yimingzhang/allie-models` (small 2.1GB, medium 7.3GB). Replication target: 55.7% top-1
  move-match (Table 3). Strength gap numbers: Table 4.
- **Maia-2** (NeurIPS 2024): `pip install maia2` (pinned 0.11.0), github.com/CSSLab/maia2.
  Replication target: 53.25% avg top-1 on the Maia Testset (Table 1), built from the Dec 2019
  Lichess dump (12.9GB). Use the **Rapid** checkpoint for that replication only.
- **Lichess open database** (CC0): database.lichess.org.
- Large downloads (anything over ~1GB) go to the shared Drive folder once, not to every machine.

## Method spec (starting values; change them here if we change them)
- **Time control:** Allie is blitz-only, so all calibration is on **blitz**. Use Maia-2's Blitz
  checkpoint (`from_pretrained(type="blitz")`) for calibration comparisons.
- **Elo conditioning:** self and opponent rating both set to k.
- **Rating bins:** 1000-2600 in eight 200-Elo bins (centers 1100, 1300, ..., 2500).
- **Calibration positions:** Allie's held-out 2022 blitz test split (`scripts/make_calib_positions.py`).
  Bin by the mover's rating; one position per player per game; skip plies < 10 and positions
  with under 30s on the clock; dev/test split by game. 1k dev and 1k test positions per bin
  (only ~2k per bin per split exist). A 2023 Lichess month is the fallback if we need more.
- **Move quality:** Stockfish 19, fixed node limit (start 1e5 nodes), 1 thread per process.
  Win% = 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1) (Lichess formula).
  Move loss = Win%(best move) - Win%(after move). Blunder = loss >= 20. Also report centipawn
  loss capped at 1000 for comparability.
- **Stockfish cache:** evaluate *every* legal move of every calibration position once and store
  it (`sf_cache_v1.parquet` on Drive). All metrics and GRPO rewards are lookups into it; no
  Stockfish in the training loop. Score human and model moves in the same positions with the
  same settings. Never overwrite a cache version; make `v2`.
- **Implied Elo:** per bin, human loss statistics (mean loss, blunder rate); fit a monotone map
  from stats to Elo across bins. A model conditioned at k gets implied Elo = map(its stats on
  band-k positions). **Calibration error** = mean over bins of |implied Elo - k|.
- **Decoding:** per bin, grid-search tau in [0.3, 2.0] and g(k) in k +/- 600 on dev; report test.
- **GRPO reward:** humans at k mostly play good moves and occasionally blunder, so match the
  *distribution* p_k(loss), not its mean. Reward r(m) = log p_k(loss(m)) - log q_k(loss(m)),
  where q_k is the model's own loss histogram at k from its samples (maximizing E[r] minimizes
  KL(q || p_k)). Naive rewards fail: closeness to the mean loss teaches steady middling play;
  log p_k(loss) alone makes nearly every move perfect.
  Group size G = 8, KL to the reference policy (beta about 0.05), LoRA rank 16 on attention +
  MLP. Develop on Allie-small (124M), final runs on medium (355M).
- **GRPO details** (`src/imitation/train/`): loss buckets with lower edges 0, 1, 2, 5, 10, 20,
  40 Win%; p_k and q_k are mixed with 1% uniform. q_k is a running average of the policy's exact
  bucket mass (the cache has every legal move), not a sample histogram. Policy = softmax over
  legal moves at temperature 1. One gradient step per batch, advantages normalized within the
  group. `exact: true` replaces the G samples with the full sum over legal moves (the G to
  infinity limit). Trains on balanced dev positions, split 80/20 by game into train and
  validation; keeps the LoRA weights with the lowest validation KL(q_k || p_k). Test is untouched.
- **Independent check:** the reward and the metric share the Stockfish cache, so GRPO could game
  the metric. Bot round-robin games with Bradley-Terry Elo check strength independently.
- **Terms (use these everywhere):** target rating k, implied Elo, calibration error, move-match
  (top-1), search-free.

## Code plan
| # | Module | Purpose | Needed for midway |
|---|---|---|---|
| 1 | `src/imitation/data/allie_test.py` | Load Allie's test split | yes |
| 2 | `scripts/eval_movematch.py` | Allie move-match per bin (target 55.7%) | yes |
| 3 | `src/imitation/data/maia_testset.py` | Build Maia Testset, Maia-2 replication (53.25%) | if time |
| 4 | `src/imitation/data/calib_positions.py` | Sample dev/test calibration positions | yes |
| 5 | `scripts/precompute_stockfish.py` | Build the Stockfish cache (time on 100 positions first) | yes |
| 6 | `src/imitation/metric/winprob.py` | cp to Win%, move loss, blunder flags | yes |
| 7 | `src/imitation/metric/implied_elo.py` | Human stats, monotone fit, implied Elo, calibration error | yes |
| 8 | `tests/test_metric.py` | Hand-checked positions (pair-program) | yes |
| 9 | `scripts/eval_calibration.py` | Released Allie/Maia-2, greedy vs sampling, implied Elo per bin (RQ1) | yes |
| 10 | `src/imitation/decoding/sweep.py` | tau(k), g(k) sweep and ms/move (RQ2) | after |
| 11 | `src/imitation/train/grpo.py` | GRPO + LoRA (RQ3) | after |
| 12 | `src/imitation/eval/roundrobin.py` | Bot round-robin, Bradley-Terry Elo | after |
Tasks, dates, and per-deliverable checklists live in `docs/plan.md`. Shared interfaces (agree before coding modules 2, 7, 9):
`generate_moves(model, decoding, positions) -> moves` and
`implied_elo(positions, moves, cache) -> per-bin Elo`. Update this section if they change.

Data formats (proposed in PR #2, confirm before building modules 4, 5, 7):
- Positions: `$DATA_DIR/calib_{dev,test}.parquet`, one row per position with `position_id`
  (`{game_id}-{ply}`), `moves_uci` (space-separated history), `target_elo` (the **bin center**,
  e.g. 1500, not the player's rating), `human_move`, `time_control`, plus `game_id`, `split`,
  `ply`, `mover_elo`, `opponent_elo`, `clock_s`.
- `$DATA_DIR` layout mirrors Hugging Face: `models/{ablations/small,medium}/best.pt`,
  `data/lichess-2022-blitz-test/2022-test-annotated.jsonl`.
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
- Data root comes from the `DATA_DIR` env var. Never hardcode personal paths.
- Every run logs config, seed, git commit, hardware, and wall time. Final
  numbers go in `results/*.csv`; report tables are built from those files, never typed by hand.
- Add a row to `docs/compute-log.md` for every non-trivial run, and to `docs/ai-use.md` when an
  agent wrote or changed code.
- Keep code simple and readable; no speculative abstractions. Run `pytest` before opening a PR.

## Compute
- Colab (each member has their own account) is the default for short jobs and sweeps.
- Andrew's PC (RTX 5080 16GB, Ryzen 9800X3D, 32GB RAM) for long jobs: Stockfish precompute,
  full GRPO runs. Coordinate use in the group chat. Blackwell (sm_120) needs torch built with
  CUDA 12.8+.
- Colab ships Python 3.12; Allie needs 3.11. Check this first if installs fail on Colab.
