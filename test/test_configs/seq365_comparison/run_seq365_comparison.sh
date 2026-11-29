#!/usr/bin/env bash
# Daily seq_length = 365 comparison: fixed-sequence LSTM vs persistent LSTM (homogeneous) vs persistent LSTM (parallel).
#
# Usage, from anywhere inside the repository (branch parallel-on-v2):
#     bash test/test_configs/seq365_comparison/run_seq365_comparison.sh          # GPU from the configs (cuda:1)
#     GPU=0 bash test/test_configs/seq365_comparison/run_seq365_comparison.sh    # override the GPU
#
# Trains the three runs one after the other, evaluates each on the test period (weights of the last epoch) and
# prints the comparison. To run the three trainings at the same time on different GPUs, start the three
# `nh-run train` commands below yourself with different --gpu values, then run the evaluate and compare steps.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR/../../.."  # repository root
DIR=${CONFIG_DIR:-test/test_configs/seq365_comparison}  # folder with the three configs
CONFIGS=(fixed_lstm_seq365 persistent_homogeneous_seq365 persistent_parallel_seq365)
GPU_ARG=()
if [[ -n "${GPU:-}" ]]; then GPU_ARG=(--gpu "$GPU"); fi

RUN_ROOT=$(grep '^run_dir:' "$DIR/fixed_lstm_seq365.yml" | awk '{print $2}')

for cfg in "${CONFIGS[@]}"; do
  echo "=== Training $cfg"
  nh-run train --config-file "$DIR/$cfg.yml" "${GPU_ARG[@]}"
done

for cfg in "${CONFIGS[@]}"; do
  exp=$(grep '^experiment_name:' "$DIR/$cfg.yml" | awk '{print $2}')
  run=$(ls -dt "$RUN_ROOT/${exp}"_* | head -1)
  echo "=== Evaluating $run on the test period"
  nh-run evaluate --run-dir "$run" --period test "${GPU_ARG[@]}"
done

python "$SCRIPT_DIR/compare_seq365.py" "$RUN_ROOT"
