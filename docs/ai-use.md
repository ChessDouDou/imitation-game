# AI-use log

| Date | Person | Tool | What for | How we verified it |
|---|---|---|---|---|
| 2026-11-14 | Leo | Antigravity | Implement `generate_moves`, `timed_generate_moves`, and decoding unit tests | Ran `pytest -v` (5/5 tests pass on tiny Allie GPT-2 model; batched vs unbatched equivalence checked) |
| 2026-11-14 | Leo | Antigravity | Implement global temperature/top-p sweep module, config, CLI script, and stub-cache tests | Ran `pytest -v` and `scripts/run_global_sweep.py --stub` |
| 2026-11-13 | Andrew | Claude Code | Repo skeleton, CLAUDE.md/AGENTS.md, push-block hook, `docs/plan.md` | Andrew reviewed every file in PR #1 before merge |
| 2026-11-14 | Andrew | Claude Code | Review of PR #2 against Allie upstream source; follow-up commit simplifying decoding, moving stubs to tests, timing warmup | On 11-18: 8/8 tests pass on torch 2.8.0 and on Allie's pinned 2.2.2 |
| 2026-11-18 | Andrew | Claude Code | Setup fix (install Allie with `--no-deps`, pin its deps) | Fresh env from README steps: torch 2.8.0, Maia-2 imports, 8/8 tests pass |
| 2026-11-18 | Andrew | Claude Code | `metric/winprob.py` (Win%, move loss, blunder, CPL) and tests | Expected values computed independently from the Lichess formula; 14/14 tests pass |
