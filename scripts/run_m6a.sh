#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

echo "=== STARTING MILESTONE 6A: R4b (bytehash-v2b-20m) ==="
$PY -m brec.train --arch brec --preset bytehash-v2b-20m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --val-edu-shard data/mix_50mb/val_edu.bin \
  --out-dir runs/m6a_r4b_bytehash_v2b \
  --steps 1600 --batch-size 8 --lr 8e-4 --hash-lr-mult 3.0 \
  --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
  --log-every 160 --eval-every 400

echo "=== EVALUATING R4b ==="
$PY -m brec.eval --run-dir runs/m6a_r4b_bytehash_v2b --data-dir data/mix_50mb --loops 1 --max-algo-samples 100

echo "=== DIAGNOSING R4b ==="
$PY scripts/diagnose_core.py --run-dir runs/m6a_r4b_bytehash_v2b --data-dir data/mix_50mb

echo "=== GENERATING MILESTONE 6A SCORECARD ==="
$PY scripts/summarize_m6a.py
