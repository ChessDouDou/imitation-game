#!/bin/bash
# One-time setup on a Delta login node. Prerequisite: this repo cloned to ~/imitation-game
# (see docs/delta.md for the GitHub key). Safe to rerun.
set -e
WORK=/work/hdd/bjop/$USER
mkdir -p "$WORK/.cache" "$WORK/imitation-game-data" "$HOME/logs"

if ! grep -q "imitation-game caches" ~/.bashrc; then
  cat >> ~/.bashrc << 'EOF'

# imitation-game caches: keep Hugging Face, pip, and torch downloads out of $HOME
export XDG_CACHE_HOME=/work/hdd/bjop/$USER/.cache
export HF_HOME=$XDG_CACHE_HOME/huggingface
export DATA_DIR=/work/hdd/bjop/$USER/imitation-game-data
EOF
fi
source "$HOME/imitation-game/scripts/delta/env.sh"

if [ ! -x "$HOME/envs/imitation/bin/python" ]; then
  module load miniforge3-python
  conda create -p "$HOME/envs/imitation" python=3.11 -y -q
fi

git config core.hooksPath .githooks
python -m pip install -q -r requirements.txt
python -m pip install -q --no-deps -e third_party/allie
python -m pip install -q -e .
python scripts/fetch_data.py
echo "Now copy calib_*.parquet, sf_cache_v1.parquet, and checkpoints/ from the shared Drive into $DATA_DIR"
