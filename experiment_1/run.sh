#!/usr/bin/env bash
# Experiment 1: train + probe fine-tune + evaluate + generate + tests, end to end.
set -e
cd "$(dirname "$0")"
echo "=== [1/5] train (main corpus) ==="
python3 train.py 2>&1 | tee logs/train_stdout.txt
echo "=== [2/5] probe fine-tune (optional secondary eval) ==="
python3 probe_finetune.py 2>&1 | tee logs/probe_stdout.txt
echo "=== [3/5] evaluate ==="
python3 evaluate.py 2>&1 | tee logs/eval_stdout.txt
echo "=== [4/5] generate ==="
python3 generate.py --n 200 2>&1 | tee logs/generate_stdout.txt
echo "=== [5/5] tests ==="
python3 tests/test_core.py 2>&1 | tee logs/tests_stdout.txt
echo "=== run.sh complete ==="
