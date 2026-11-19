# AI-use log

| Date | Person | Tool | What for | How we verified it |
|---|---|---|---|---|
| 2026-11-14 | Leo | Antigravity | Implement `generate_moves`, `timed_generate_moves`, and decoding unit tests | Ran `pytest -v` (5/5 tests pass on tiny Allie GPT-2 model; batched vs unbatched equivalence checked) |
| 2026-11-14 | Leo | Antigravity | Implement global temperature/top-p sweep module, config, CLI script, and stub-cache tests | Ran `pytest -v` and `scripts/run_global_sweep.py --stub` |
| 2026-11-13 | Andrew | Claude Code | Repo skeleton, CLAUDE.md/AGENTS.md, push-block hook, `docs/plan.md` | Andrew reviewed every file in PR #1 before merge |
| 2026-11-14 | Andrew | Claude Code | Review of PR #2 against Allie upstream source; follow-up commit simplifying decoding, moving stubs to tests, timing warmup | On 11-18: 8/8 tests pass on torch 2.8.0 and on Allie's pinned 2.2.2 |
| 2026-11-18 | Andrew | Claude Code | Setup fix (install Allie with `--no-deps`, pin its deps) | Fresh env from README steps: torch 2.8.0, Maia-2 imports, 8/8 tests pass |
| 2026-11-18 | Andrew | Claude Code | `metric/winprob.py` (Win%, move loss, blunder, CPL) and tests | Expected values computed independently from the Lichess formula; 14/14 tests pass |
| 2026-11-18 | Andrew | Claude Code | Move-match replication (`predict_game_moves`, `allie_test.py`, `eval_movematch.py`), calibration positions (`calib_positions.py`, `make_calib_positions.py`), Stockfish timing | One-pass predictions equal Allie's per-prefix decoding (tiny model in tests; 151/151 real positions with the small checkpoint); position filters unit-tested and replayed with python-chess; dev/test game overlap checked to be 0; medium result 55.57% vs paper's 55.7% |
| 2026-11-18 | Andrew | Claude Code | Stockfish cache script and engine wrapper (`precompute_stockfish.py`, `metric/stockfish.py`) | Engine tests on hand-picked positions (mate in 1, hanging queen); smoke run interrupted and resumed, refuses to overwrite a cache |
| 2026-11-18 | Andrew | Claude Code | `metric/implied_elo.py` (balanced-position filter, least-squares fit) | Hand-computed expected values in tests; smoke runs on 200 and 800 real positions exposed the flat-loss and extrapolation problems, both fixed |
| 2026-11-18 | Andrew | Claude Code | Maia-2 Blitz wrapper, shared `legal_logits` decoding, RQ1 script (`eval_calibration.py`) | Probabilities match Maia-2's `inference_each` to 1e-4 on both colors; RQ1 smoke run end to end |
| 2026-11-18 | Andrew | Claude Code | Docs update: research/compute/AI-use logs, `docs/plan.md` rewrite, proposal PDF added | Andrew reviewed the PR |
| 2026-11-18 | Jeffrey | Claude Code | GRPO reward and training loop (`train/reward.py`, `train/grpo.py`, `scripts/train_grpo.py`, config, tests), `peft` pin | 12 new tests pass (40 total): reward values computed by hand, LoRA is a no-op at init, sampled gradient matches the exact one at G = 200k, a toy run drives KL(q \|\| p) down. No run on real data yet |
