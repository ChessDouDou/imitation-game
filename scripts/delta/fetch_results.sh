#!/bin/bash
# Run on a laptop: copy new results CSVs and GRPO training logs from Delta into this repo.
# Needs a working `ssh delta` (docs/delta.md). Checkpoints (lora.pt) stay on Delta.
set -e
cd "$(dirname "$0")/../.."
rsync -av --include='*.csv' --exclude='*' delta:imitation-game/results/ results/
for log in $(ssh delta 'ls /work/hdd/bjop/$USER/imitation-game-data/checkpoints/*/log.csv'); do
  name=$(basename "$(dirname "$log")")
  rsync -a "delta:$log" "results/${name}_log.csv"
done
git status --short results/
