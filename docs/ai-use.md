# AI-use log

| Date | Person | Tool | What for | How we verified it |
|---|---|---|---|---|
| 2026-11-14 | Leo | Antigravity | Implement `generate_moves`, `timed_generate_moves`, and decoding unit tests | Ran `pytest -v` (5/5 tests pass on tiny Allie GPT-2 model; batched vs unbatched equivalence checked) |
| 2026-11-14 | Leo | Antigravity | Implement global temperature/top-p sweep module, config, CLI script, and stub-cache tests | Ran `pytest -v` and `scripts/run_global_sweep.py --stub` |
