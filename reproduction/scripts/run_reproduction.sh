#!/usr/bin/env bash
# Reproduce AdaptCLIP's zero-/few-shot protocol on MVTec AD and VisA (Tab. 1 / Tab. 2 of the paper).
# Protocol (as in the paper): MVTec AD is tested with the checkpoint trained on VisA,
# VisA is tested with the checkpoint trained on MVTec AD. 0-shot: seed 10; 1/2/4-shot: seeds 10 20 30.
#
#   GPU=0 DATA_ROOT=./data CKPT_ROOT=./adaptclip_checkpoints bash reproduction/scripts/run_reproduction.sh   (add SMOKE=1 for a quick check)
set -u
GPU=${GPU:-0}
DATA_ROOT=${DATA_ROOT:-./data}
CKPT_ROOT=${CKPT_ROOT:-./adaptclip_checkpoints}
OUT=${OUT:-reproduction/results}
PY=${PY:-python}
n_ctx=12; vl_reduction=4; pq_mid_dim=128
mkdir -p "$OUT/logs" "$OUT/maps"
COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)

run_one () {  # test_dataset train_dataset shot seed
  local td=$1 trd=$2 shot=$3 seed=$4
  local ckpt=$CKPT_ROOT/${n_ctx}_${vl_reduction}_${pq_mid_dim}_train_on_${trd}_3adapters_batch8/epoch_15.pth
  local log=$OUT/logs/${td}_${shot}shot_seed${seed}.log
  [ -s "$log" ] && grep -q "Avg" "$log" && { echo "skip $log"; return; }
  local cmd="CUDA_VISIBLE_DEVICES=$GPU $PY test.py --dataset $td --test_data_path $DATA_ROOT/$td --seed $seed --k_shots $shot --checkpoint_path $ckpt --save_path $OUT/maps/${td}_${shot}shot_seed${seed} --features_list 6 12 18 24 --image_size 518 --batch_size 8 --n_ctx $n_ctx --vl_reduction $vl_reduction --pq_mid_dim $pq_mid_dim --visual_learner --textual_learner --pq_learner --pq_context"
  echo "$(date -u +%FT%TZ)	$COMMIT	$cmd" >> "$OUT/commands.tsv"
  eval "$cmd" > "$log" 2>&1
}

# SMOKE=1: only the MVTec AD zero-shot run (about 7 minutes), to check that the installation works.
if [ "${SMOKE:-0}" = 1 ]; then run_one mvtec visa 0 10; echo ALL_DONE; exit 0; fi
for pair in "mvtec visa" "visa mvtec"; do
  set -- $pair; td=$1; trd=$2
  run_one $td $trd 0 10
  for shot in 1 2 4; do for seed in 10 20 30; do run_one $td $trd $shot $seed; done; done
done
echo ALL_DONE
