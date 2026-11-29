#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=========================================================="
echo "MILESTONE 4: RUN 1/4 — Base-FLOP-85M (Compute Upper-Bound)"
echo "=========================================================="
.venv/bin/python -m brec.train \
  --arch dense --preset base-flop-85m \
  --train-shard data/mix_50mb/train.tok.bin \
  --val-shard data/mix_50mb/val_code.tok.bin \
  --out-dir runs/race26m_base85m \
  --steps 2098 --batch-size 8 --lr 6e-4 \
  --bytes-per-token 3.0505 \
  --log-every 105 --eval-every 525

.venv/bin/python -m brec.eval --run-dir runs/race26m_base85m --data-dir data/mix_50mb --max-algo-samples 50

echo "=========================================================="
echo "MILESTONE 4: RUN 2/4 — Ablation A: No Word-End Prior"
echo "=========================================================="
.venv/bin/python -m brec.train \
  --arch brec --preset 38m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --out-dir runs/race26m_abl_noprior \
  --steps 1600 --batch-size 8 --lr 6e-4 \
  --prior-warmup-frac 0.0 --benice-steps 80 \
  --log-every 100 --eval-every 400

.venv/bin/python -m brec.eval --run-dir runs/race26m_abl_noprior --data-dir data/mix_50mb --loops 1,2,4,6,8,12 --max-algo-samples 50
.venv/bin/python scripts/diagnose_core.py --run-dir runs/race26m_abl_noprior --data-dir data/mix_50mb

echo "=========================================================="
echo "MILESTONE 4: RUN 3/4 — Ablation B: No Soft-MTP"
echo "=========================================================="
.venv/bin/python -m brec.train \
  --arch brec --preset 38m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --out-dir runs/race26m_abl_nomtp \
  --steps 1600 --batch-size 8 --lr 6e-4 \
  --prior-warmup-frac 0.15 --no-soft-mtp --benice-steps 80 \
  --log-every 100 --eval-every 400

.venv/bin/python -m brec.eval --run-dir runs/race26m_abl_nomtp --data-dir data/mix_50mb --loops 1,2,4,6,8,12 --max-algo-samples 50
.venv/bin/python scripts/diagnose_core.py --run-dir runs/race26m_abl_nomtp --data-dir data/mix_50mb

echo "=========================================================="
echo "MILESTONE 4: RUN 4/4 — Ablation C: Plain Additive Looping"
echo "=========================================================="
.venv/bin/python -m brec.train \
  --arch brec --preset 38m \
  --train-shard data/mix_50mb/train.bin \
  --val-shard data/mix_50mb/val_code.bin \
  --out-dir runs/race26m_abl_plainloop \
  --steps 1600 --batch-size 8 --lr 6e-4 \
  --prior-warmup-frac 0.15 --plain-loop --benice-steps 80 \
  --log-every 100 --eval-every 400

.venv/bin/python -m brec.eval --run-dir runs/race26m_abl_plainloop --data-dir data/mix_50mb --loops 1,2,4,6,8,12 --max-algo-samples 50
.venv/bin/python scripts/diagnose_core.py --run-dir runs/race26m_abl_plainloop --data-dir data/mix_50mb

echo "=========================================================="
echo "MILESTONE 4: FINAL SCORECARD"
echo "=========================================================="
.venv/bin/python scripts/summarize_matrix.py
