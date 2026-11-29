#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"

# ---- GATE A: 10.49 MB Pure Algorithmic Depth-Extrapolation Sandbox ----
BPT_A=$($PY -c "import json; print(json.load(open('data/algo_10mb/meta.json'))['shards']['train']['bytes_per_token'])")
DSEQ_A=$($PY -c "bpt=$BPT_A; print(max(256, int(round(1024.0 / bpt / 32.0)) * 32))")
DSTEPS_A=$($PY -c "bpt=$BPT_A; dseq=$DSEQ_A; print(int(round(10485760.0 / (16 * dseq * bpt))))")
echo "Gate A parity: BPT=$BPT_A | Dense seq_len=$DSEQ_A | Dense steps=$DSTEPS_A"

$PY -m brec.train --arch brec --preset 20m --seq-len 1024 \
  --train-shard data/algo_10mb/train.bin --val-shard data/algo_10mb/val_algo_id.bin \
  --out-dir runs/gateA_brec20m --steps 640 --batch-size 16 --lr 8e-4 \
  --prior-warmup-frac 0.05 --prior-max-weight 0.3 --benice-steps 40 --log-every 80 --eval-every 320

$PY -m brec.train --arch brec --preset 20m --seq-len 1024 --fixed-loops 1 \
  --train-shard data/algo_10mb/train.bin --val-shard data/algo_10mb/val_algo_id.bin \
  --out-dir runs/gateA_brec20m_r1 --steps 640 --batch-size 16 --lr 8e-4 \
  --prior-warmup-frac 0.05 --prior-max-weight 0.3 --benice-steps 0 --log-every 80 --eval-every 320

$PY -m brec.train --arch dense --preset base-fair-20m --vocab-size 4096 --seq-len $DSEQ_A \
  --train-shard data/algo_10mb/train.tok.bin --val-shard data/algo_10mb/val_algo_id.tok.bin \
  --out-dir runs/gateA_base20m --steps $DSTEPS_A --batch-size 16 --lr 8e-4 \
  --bytes-per-token $BPT_A --log-every 80 --eval-every 320

# Evaluate Gate A (BOTH Pre-BeNice! and Post-BeNice! on 150 ID + 150 OOD problems)
$PY -m brec.eval --run-dir runs/gateA_brec20m --data-dir data/algo_10mb --ckpt-name model_pre_benice.safetensors --out-name eval_pre_benice.json --loops 1,2,4,6,8,12 --max-algo-samples 150
$PY -m brec.eval --run-dir runs/gateA_brec20m --data-dir data/algo_10mb --loops 1,2,4,6,8,12 --max-algo-samples 150
$PY -m brec.eval --run-dir runs/gateA_brec20m_r1 --data-dir data/algo_10mb --loops 1 --max-algo-samples 150
$PY -m brec.eval --run-dir runs/gateA_base20m --data-dir data/algo_10mb --max-algo-samples 150
$PY scripts/diagnose_core.py --run-dir runs/gateA_brec20m --data-dir data/algo_10mb --ckpt-name model_pre_benice.safetensors

# ---- GATE B: Fair 26.21 MB Mixed Language/Code/Algo Shootout ----
$PY -m brec.train --arch brec --preset 20m \
  --train-shard data/mix_50mb/train.bin --val-shard data/mix_50mb/val_code.bin \
  --out-dir runs/gateB_brec20m --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.05 --prior-max-weight 0.3 --benice-steps 80 --log-every 160 --eval-every 400

$PY -m brec.train --arch brec --preset 20m --fixed-loops 1 \
  --train-shard data/mix_50mb/train.bin --val-shard data/mix_50mb/val_code.bin \
  --out-dir runs/gateB_brec20m_r1 --steps 1600 --batch-size 8 --lr 8e-4 \
  --prior-warmup-frac 0.05 --prior-max-weight 0.3 --benice-steps 0 --log-every 160 --eval-every 400

$PY -m brec.train --arch dense --preset base-fair-20m \
  --train-shard data/mix_50mb/train.tok.bin --val-shard data/mix_50mb/val_code.tok.bin \
  --out-dir runs/gateB_base20m --steps 1599 --batch-size 8 --lr 8e-4 \
  --bytes-per-token 3.0505 --log-every 160 --eval-every 400

$PY -m brec.train --arch dense --preset base-fair-36m \
  --train-shard data/mix_50mb/train.tok.bin --val-shard data/mix_50mb/val_code.tok.bin \
  --out-dir runs/gateB_base36m --steps 1599 --batch-size 8 --lr 6e-4 \
  --bytes-per-token 3.0505 --log-every 160 --eval-every 400

$PY -m brec.eval --run-dir runs/gateB_brec20m --data-dir data/mix_50mb --ckpt-name model_pre_benice.safetensors --out-name eval_pre_benice.json --loops 1,2,4,6,8 --max-algo-samples 100
$PY -m brec.eval --run-dir runs/gateB_brec20m --data-dir data/mix_50mb --loops 1,2,4,6,8 --max-algo-samples 100
$PY -m brec.eval --run-dir runs/gateB_brec20m_r1 --data-dir data/mix_50mb --loops 1 --max-algo-samples 100
$PY -m brec.eval --run-dir runs/gateB_base20m --data-dir data/mix_50mb --max-algo-samples 100
$PY -m brec.eval --run-dir runs/gateB_base36m --data-dir data/mix_50mb --max-algo-samples 100
$PY scripts/diagnose_core.py --run-dir runs/gateB_brec20m --data-dir data/mix_50mb --ckpt-name model_pre_benice.safetensors
$PY scripts/diagnose_core.py --run-dir runs/gateB_brec20m --data-dir data/mix_50mb
$PY scripts/summarize_v41.py
