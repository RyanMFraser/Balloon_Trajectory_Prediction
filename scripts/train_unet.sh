#!/bin/bash
# Train the U-Net wind model end to end (docs/unet.md) and score it. Needs one GPU, about 3 hours.
#   bash scripts/train_unet.sh unet          # -> runs/unet/{s1,s2_k2,s2_k4,s2_k8}
# Each stage resumes from its last checkpoint, so running the same line again continues an interrupted run.
set -e
RUN=runs/${1:?run name}
# stage 1: single ERA5 windows
[ -e $RUN/s1/DONE ] || python -m balloon.unet.train --out $RUN/s1 --k 1 --seqs 16 --steps 6000 --lr 3e-4
# stage 2: sequences of 2, 4 and 8 windows, the model's own hour-6 winds fed forward
PREV=$RUN/s1
for K in 2 4 8; do
  [ -e $RUN/s2_k$K/DONE ] || python -m balloon.unet.train --out $RUN/s2_k$K --init $PREV/last.pt --k $K \
      --seqs $((16 / K)) --steps 1500 --lr 1e-4 --warmup 200 --val-every 500
  PREV=$RUN/s2_k$K
done
python -m balloon.unet.evaluate --ckpt $PREV/last.pt --split test                 # 48 h, all FCN3 runs of 2021
python scripts/evaluate_unet.py --ckpt $PREV/last.pt --split test                 # the team's windows
