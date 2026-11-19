# AI-use log

| Date | Person | Tool | What for | How we verified it |
|---|---|---|---|---|
| 2026-11-14 | Leo | Antigravity | Implement `generate_moves`, `timed_generate_moves`, and decoding unit tests | Ran `pytest -v` (5/5 tests pass on tiny Allie GPT-2 model; batched vs unbatched equivalence checked) |
| 2026-11-14 | Leo | Antigravity | Implement global temperature/top-p sweep module, config, CLI script, and stub-cache tests | Ran `pytest -v` and `scripts/run_global_sweep.py --stub` |
| 2026-11-18 | Andrew | Claude Code | Move-match replication (`predict_game_moves`, `allie_test.py`, `eval_movematch.py`), calibration positions (`calib_positions.py`, `make_calib_positions.py`), Stockfish timing | One-pass predictions equal Allie's per-prefix decoding (tiny model in tests; 151/151 real positions with the small checkpoint); position filters unit-tested and replayed with python-chess; dev/test game overlap checked to be 0; medium result 55.57% vs paper's 55.7% |
