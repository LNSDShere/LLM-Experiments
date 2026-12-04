#!/bin/sh
# Experiment 4 - ternary weights {-1,0,+1}: train + evaluate + generate, end to end.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "== unit tests =="
python3 tests/test_core.py

echo "== training (train-at-deploy-precision, STE) =="
python3 train.py

echo "== evaluation (val quantized vs latent gap, test, ops+bytes accounting) =="
python3 evaluate.py

echo "== greedy generation =="
python3 generate.py

echo "== checkpoint verification =="
python3 verify_checkpoint.py
