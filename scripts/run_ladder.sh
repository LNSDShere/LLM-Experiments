#!/bin/bash
# WU4 experiment ladder driver (protocol WU4 §2, frozen).
# Two parallel streams; every scored run lands in results/<name>.json.
cd "$(dirname "$0")/.." || exit 1
PY=python3

run() { # name task arch d seed tokens [extra...]
  local name=$1 task=$2 arch=$3 d=$4 seed=$5 tokens=$6; shift 6
  if [ -f "results/$name.json" ]; then echo "SKIP $name"; return; fi
  echo "RUN  $name  start $(date +%H:%M:%S)"
  $PY training/train.py --task "$task" --arch "$arch" --d "$d" --seed "$seed" \
      --tokens "$tokens" \
      --ckpt-path "checkpoints/$name.npz" --out "results/$name.json" \
      --log-path "logs/$name.jsonl" "$@" > "logs/$name.stdout" 2>&1
  local rc=$?
  echo "DONE $name  rc=$rc  $(date +%H:%M:%S)"
}

stream_a() {
  for k in 1 2 4; do
    for s in 1 2 3; do
      run "e1_markov${k}_dfn_s${s}" markov dfn 64 "$s" 1024000 --markov-k "$k" --markov-train-tokens 1024000 --eval-every 250
    done
  done
  for s in 1 2 3; do run "e2a_copy64_dfn_s${s}"   copy64  dfn 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e2b_delayed_dfn_s${s}"  delayed dfn 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e2c_assoc_dfn_s${s}"    assoc   dfn 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e9a_lmchar_d64_dfn_s${s}" lm_char dfn 64 "$s" 8000000; done
  echo "STREAM A COMPLETE"
}

stream_b() {
  for k in 1 2 4; do
    for s in 1 2 3; do
      run "e1_markov${k}_gru_s${s}" markov gru 64 "$s" 1024000 --markov-k "$k" --markov-train-tokens 1024000 --eval-every 250
    done
  done
  for s in 1 2 3; do run "e2a_copy64_gru_s${s}"   copy64  gru 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e2b_delayed_gru_s${s}"  delayed gru 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e2c_assoc_gru_s${s}"    assoc   gru 64 "$s" 1000000 --updates-budget 2000; done
  for s in 1 2 3; do run "e9a_lmchar_d64_gru_s${s}" lm_char gru 64 "$s" 8000000; done
  for s in 1 2 3; do run "e9a_lmchar_d78_gru_s${s}" lm_char gru 78 "$s" 8000000; done
  run "e10_lmchar_d32_gru_s1" lm_char gru 32 1 8000000
  run "e10_lmchar_d96_gru_s1" lm_char gru 96 1 8000000
  run "viii_lmword_full_dfn_s1"    lm_char dfn 64 1 2000000 --head full   --task-tag word 2>/dev/null || true
  echo "STREAM B COMPLETE"
}

# NOTE: word-task runs use the dedicated lm_word entry below (see stream_c)
stream_c() {
  run "viii_lmword_full_dfn_s1"    lm_word dfn 64 1 2000000 --head full
  run "viii_lmword_sampled_dfn_s1" lm_word dfn 64 1 2000000 --head sampled --sample-k 256
  run "opt_lmchar_sgd_dfn_s1"      lm_char dfn 64 1 8000000 --optimizer sgd
  run "e10_lmchar_d32_dfn_s1"      lm_char dfn 32 1 8000000
  run "e10_lmchar_d96_dfn_s1"      lm_char dfn 96 1 8000000
  echo "STREAM C COMPLETE"
}

case "$1" in
  a) stream_a ;;
  b) stream_b ;;
  c) stream_c ;;
  *) echo "usage: run_ladder.sh a|b|c" ;;
esac
