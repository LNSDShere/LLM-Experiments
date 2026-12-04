#!/usr/bin/env bash
# Experiment 5 end-to-end: train (control + gated) -> test -> evaluate -> generate -> verify.
# NOTE: checkpoints/ ships pre-trained in the zip; retraining takes ~10 min on 2 cores.
set -e
cd "$(dirname "$0")"

python3 train.py --mode control --tag control
python3 train.py --mode gated   --tag final
python3 tests/test_core.py
python3 evaluate.py --checkpoint checkpoints/model_final.npz
python3 evaluate.py --checkpoint checkpoints/model_control.npz
python3 generate.py --checkpoint checkpoints/model_final.npz --out logs/samples_final.txt
python3 generate.py --checkpoint checkpoints/model_control.npz --out logs/samples_control.txt
python3 verify_checkpoint.py
