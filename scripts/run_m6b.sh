#!/usr/bin/env bash
set -euo pipefail
PY=".venv/bin/python"
DATA="data/mix_250mb"

# Compute exact byte-parity context & step count for Dense baselines from data/mix_250mb/meta.json
BPT_TR=$($PY -c "import json; print(json.load(open('$DATA/meta.json'))['shards']['train']['bytes_per_token'])")
BPT_CODE=$($PY -c "import json; print(json.load(open('$DATA/meta.json'))['shards']['val_code']['bytes_per_token'])")
BPT_EDU=$($PY -c "import json; print(json.load(open('$DATA/meta.json'))['shards']['val_edu']['bytes_per_token'])")
DSEQ=$($PY -c "bpt=$BPT_TR; print(max(256, int(round(2048.0 / bpt / 32.0)) * 32))")
DSTEPS=$($PY -c "bpt=$BPT_TR; dseq=$DSEQ; print(int(round(251658240.0 / (8 * 2 * dseq * bpt))))")
DEVAL=$($PY -c "print(max(1, int(round($DSTEPS / 10.0))))")
DSAVE=$($PY -c "print(max(1, int(round($DSTEPS / 5.0))))")
echo "Milestone 6B exact parity: BPT_TR=$BPT_TR | BPT_CODE=$BPT_CODE | BPT_EDU=$BPT_EDU | Dense seq_len=$DSEQ | Dense steps=$DSTEPS"

# 1. Flagship: R4c ByteHash-HNet-v2c-20M (19.03M, 7,680 steps x 32,768 B = 251.66 MB)
$PY -m brec.train --arch brec --preset bytehash-v2c-20m \
  --train-shard "$DATA/train.bin" \
  --val-shard "$DATA/val_code.bin" \
  --val-edu-shard "$DATA/val_edu.bin" \
  --out-dir runs/m6b_r4c_bytehash_v2c_250m \
  --steps 7680 --batch-size 8 --grad-accum 2 --lr 8e-4 --hash-lr-mult 3.0 \
  --warmup-frac 0.025 --prior-warmup-frac 0.02 --prior-max-weight 0.5 \
  --log-every 192 --eval-every 768 --save-every 1536 --resume

# 2. Fair Iso-Param Baseline: Base-Fair-20M (+SoftMTP, 19.18M)
$PY -m brec.train --arch dense --preset base-fair-20m --seq-len "$DSEQ" \
  --train-shard "$DATA/train.tok.bin" \
  --val-shard "$DATA/val_code.tok.bin" \
  --val-edu-shard "$DATA/val_edu.tok.bin" \
  --out-dir runs/m6b_b0_base20m_250m \
  --steps "$DSTEPS" --batch-size 8 --grad-accum 2 --lr 8e-4 \
  --warmup-frac 0.025 --bytes-per-token "$BPT_TR" \
  --val-code-bpt "$BPT_CODE" --val-edu-bpt "$BPT_EDU" \
  --log-every 192 --eval-every "$DEVAL" --save-every "$DSAVE" --resume

# 3. 2x Larger Dense Upper Bound: Base-Fair-36M (+SoftMTP, 37.11M)
$PY -m brec.train --arch dense --preset base-fair-36m --seq-len "$DSEQ" \
  --train-shard "$DATA/train.tok.bin" \
  --val-shard "$DATA/val_code.tok.bin" \
  --val-edu-shard "$DATA/val_edu.tok.bin" \
  --out-dir runs/m6b_b1_base36m_250m \
  --steps "$DSTEPS" --batch-size 8 --grad-accum 2 --lr 6e-4 \
  --warmup-frac 0.025 --bytes-per-token "$BPT_TR" \
  --val-code-bpt "$BPT_CODE" --val-edu-bpt "$BPT_EDU" \
  --log-every 192 --eval-every "$DEVAL" --save-every "$DSAVE" --resume

# Full High-Precision Evaluations (32 val batches, all 200 ID + 200 OOD algo samples)
$PY -m brec.eval --run-dir runs/m6b_r4c_bytehash_v2c_250m --data-dir "$DATA" --loops 1 --max-algo-samples 200 --max-bpb-batches 32
$PY -m brec.eval --run-dir runs/m6b_b0_base20m_250m --data-dir "$DATA" --max-algo-samples 200 --max-bpb-batches 32
$PY -m brec.eval --run-dir runs/m6b_b1_base36m_250m --data-dir "$DATA" --max-algo-samples 200 --max-bpb-batches 32

# Surgical X-Ray on Flagship R4c + Full Milestone 6B Scorecard
$PY scripts/diagnose_core.py --run-dir runs/m6b_r4c_bytehash_v2c_250m --data-dir "$DATA"
$PY scripts/summarize_m6b.py
