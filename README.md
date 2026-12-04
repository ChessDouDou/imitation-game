# The Imitation Game

10-423 course project (Fall 2026): Andrew Peng, Jeffrey Shen, Leo Yao.

Human-like chess models (Allie, Maia-2) predict human moves well but do not play at the rating
they condition on. We test whether search-free methods (rating-dependent decoding, GRPO + LoRA
fine-tuning) close that strength gap while staying human-like.

## Layout
| Path | Contents |
|---|---|
| `src/imitation/` | Our code: data loading, strength metric, decoding, GRPO |
| `scripts/` | Runnable entry points (eval, Stockfish precompute, training) |
| `configs/` | One YAML per experiment |
| `notebooks/` | Analysis, plots, and the Colab bootstrap |
| `tests/` | Unit tests (metric code on hand-checked positions) |
| `results/` | Small CSVs of final numbers used in reports |
| `docs/` | Plan, submitted proposal (`proposal.pdf`), hours, research, AI-use, and compute logs |
| `third_party/allie/` | Allie (submodule, upstream code, not ours) |

Data, model weights, checkpoints, and the Stockfish cache are **not** in git. Everything is read
from `DATA_DIR`. Public files (Allie and Maia-2 weights, Allie's test split; about 5GB) come from
Hugging Face via `scripts/fetch_data.py`. Files we generated (`calib_dev.parquet`,
`calib_test.parquet`, `sf_cache_v1.parquet`, `checkpoints/`) live on NCSA Delta in
`/work/hdd/bjop/apeng5/imitation-game-data`, where `scripts/delta/setup.sh` links them for each of
us (see `docs/delta.md`). The shared Google Drive folder is a frozen Nov 19 backup of them.

## Setup
Python 3.11 (Allie requires it).
```bash
git clone --recurse-submodules git@github.com:ChessDouDou/imitation-game.git
cd imitation-game
git config core.hooksPath .githooks
conda create -n imitation python=3.11 && conda activate imitation
pip install -r requirements.txt
pip install --no-deps -e third_party/allie
pip install -e .
export DATA_DIR=/path/to/imitation-game-data
python scripts/fetch_data.py        # public weights and data; --skip_medium saves 3.7GB
# off Delta: copy calib_*.parquet, sf_cache_v1.parquet, checkpoints/ from Delta (or the Drive backup)
```
Allie goes in with `--no-deps` because it pins `torch==2.2.2`, which conflicts with Maia-2
(torch 2.8) and doesn't support the RTX 5080. Allie's code runs fine on torch 2.8.

On Colab, run `notebooks/colab_bootstrap.ipynb` first.

## Where things stand
`docs/plan.md` has the current status, the decisions log, what is left, and the commands to run
each experiment. `docs/research-log.md` has what we found and why the method changed.

## Results
Every number comes from a CSV in `results/` (each records git commit, seed, and hardware).
`python scripts/make_figures.py` rebuilds the figures and LaTeX tables in `results/figures/` from
those CSVs: calibration curves with 95% intervals, RQ2 and RQ3 comparisons, round-robin
ratings, `replication_table.tex`, and `results_table.tex`.

## Play against a bot
```bash
python scripts/play.py --model allie-medium --method schedule --k 1500          # tuned tau(k), g(k)
python scripts/play.py --model allie-small --method greedy --k 1100 --color black
python scripts/play.py --grpo_config configs/grpo_medium.yaml --method sampling --k 1900
```
Moves in SAN (`e4`, `Nf3`) or UCI (`e2e4`); `resign` stops. Schedules exist for k = 1100, 1300, ..., 2500.

## Poster demo
```bash
python scripts/play_web.py --model allie-small        # demo page at http://127.0.0.1:8000: play a bot, watch recorded bot games
python scripts/make_demo.py --out_dir /tmp/demo       # same page without a model: replays only
python -m http.server --directory /tmp/demo 8001      # then open http://127.0.0.1:8001
```
`play_web.py` needs the weights in `DATA_DIR` and loads them once; method and target rating change
per game. `make_demo.py` needs only `results/`, so the replay page works without a model.

## Workflow
- One branch per task (`name/short-topic`), small PRs, one teammate reviews before merge.
- Every experiment run logs config, seed, git commit, hardware, and wall time.
- Run `pytest` before opening a PR (tests that need Stockfish or `DATA_DIR` skip without them).
- Final numbers go in `results/*.csv`; report tables are built from those files.
- Shared data files are versioned (`sf_cache_v1`, `v2`, ...) and never overwritten.
- Log hours, AI use, and course changes in `docs/` as you go.
