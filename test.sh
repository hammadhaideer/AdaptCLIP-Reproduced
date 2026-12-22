#!/usr/bin/env bash
# Reproduce the AdaptCLIP evaluation protocol (paper Tab. 1 / Tab. 2): 20 runs, MVTec AD and VisA, 0/1/2/4-shot.
GPU=${GPU:-0} DATA_ROOT=${DATA_ROOT:-./data} CKPT_ROOT=${CKPT_ROOT:-./adaptclip_checkpoints} bash reproduction/scripts/run_reproduction.sh
