#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"

if [ ! -f "runs/m5a_r1_hbyte20m/model.safetensors" ]; then
  echo "=== STARTING MILESTONE 5A RUN 1: H-Byte-20M ==="
  $PY -m brec.train \
    --arch brec --preset hbyte-20m \
    --train-shard data/mix_50mb/train.bin \
    --val-shard data/mix_50mb/val_code.bin \
    --val-edu-shard data/mix_50mb/val_edu.bin \
    --out-dir runs/m5a_r1_hbyte20m \
    --steps 1600 --batch-size 8 --lr 8e-4 \
    --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
    --log-every 160 --eval-every 400
else
  echo "=== RUN 1 (H-Byte-20M) ALREADY COMPLETED, SKIPPING TO RUN 2 ==="
fi

echo "=== STARTING MILESTONE 5A RUN 2: ByteGram-HNet-20M ==="
$PY -m brec.train \
  --arch brec --preset bytegram-20m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --val-edu-shard data/mix_50mb/val_edu.bin \
  --out-dir runs/m5a_r2_bytegram20m \
  --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
  --log-every 160 --eval-every 400

echo "=== STARTING MILESTONE 5A RUN 3: ByteHash-HNet-20M ==="
$PY -m brec.train \
  --arch brec --preset bytehash-20m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --val-edu-shard data/mix_50mb/val_edu.bin \
  --out-dir runs/m5a_r3_bytehash20m \
  --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.10 --prior-max-weight 0.5 \
  --log-every 160 --eval-every 400

echo "=== RUNNING EVALUATIONS & DIAGNOSTICS ==="
for d in runs/m5a_r1_hbyte20m runs/m5a_r2_bytegram20m runs/m5a_r3_bytehash20m; do
  echo "Evaluating $d..."
  $PY -m brec.eval --run-dir "$d" --data-dir data/mix_50mb --loops 1 --max-algo-samples 100
  echo "Diagnosing $d..."
  $PY scripts/diagnose_core.py --run-dir "$d" --data-dir data/mix_50mb
done

echo "=== GENERATING MILESTONE 5A SCORECARD ==="
$PY scripts/summarize_m5a.py
