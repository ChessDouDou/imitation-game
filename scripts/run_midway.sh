#!/bin/sh
# Runs every midway experiment once the Stockfish cache exists. Each step logs to
# $DATA_DIR/logs/<step>.log; a failed step is reported and the rest still run.
cd "$(dirname "$0")/.." || exit 1
: "${DATA_DIR:?set DATA_DIR}"
PY="${PYTHON:-python}"
LOGS="$DATA_DIR/logs"
mkdir -p "$LOGS"

while [ ! -f "$DATA_DIR/sf_cache_v1.parquet" ]; do sleep 60; done

step() {
  name="$1"; shift
  echo "$(date +%T) start $name"
  if "$PY" "$@" > "$LOGS/$name.log" 2>&1; then
    echo "$(date +%T) done  $name"
  else
    echo "$(date +%T) FAILED $name (see $LOGS/$name.log)"
  fi
}

step rq1 scripts/eval_calibration.py --split test --output results/rq1_calibration.csv
step rq2_small scripts/run_decoding_search.py --model allie-small
step global_sweep scripts/run_global_sweep.py --output results/global_sweep_dev.csv
step grpo_small scripts/train_grpo.py --config configs/grpo_small.yaml
step grpo_small_exact scripts/train_grpo.py --config configs/grpo_small_exact.yaml
step rq3 scripts/eval_calibration.py --models --grpo_configs configs/grpo_small.yaml configs/grpo_small_exact.yaml --output results/rq3_calibration.csv
step figures scripts/make_figures.py
echo "$(date +%T) all steps finished"
