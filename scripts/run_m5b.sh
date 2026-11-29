#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

echo "=== STARTING MILESTONE 5B RUN 4: ByteHash-HNet-v2 (Dual-Gate) ==="
$PY -m brec.train --arch brec --preset bytehash-v2-20m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --val-edu-shard data/mix_50mb/val_edu.bin \
  --out-dir runs/m5b_r4_bytehash_v2 \
  --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
  --log-every 160 --eval-every 400

echo "=== STARTING MILESTONE 5B RUN 5: Single-Gate Ablation ==="
$PY -m brec.train --arch brec --preset bytehash-v2-sg-20m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --val-edu-shard data/mix_50mb/val_edu.bin \
  --out-dir runs/m5b_r5_bytehash_v2_sg \
  --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
  --log-every 160 --eval-every 400

echo "=== RUNNING EVALUATIONS & DIAGNOSTICS ==="
for d in runs/m5b_r4_bytehash_v2 runs/m5b_r5_bytehash_v2_sg; do
  echo "Evaluating $d..."
  $PY -m brec.eval --run-dir "$d" --data-dir data/mix_50mb --loops 1 --max-algo-samples 100
  echo "Diagnosing $d..."
  $PY scripts/diagnose_core.py --run-dir "$d" --data-dir data/mix_50mb
done

echo "=== GENERATING MILESTONE 5B SCORECARD ==="
$PY scripts/summarize_m5b.py
