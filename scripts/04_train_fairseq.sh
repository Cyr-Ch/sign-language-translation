#!/usr/bin/env bash
set -euo pipefail

DATA=data/bin
CKPT=checkpoints/base

fairseq-train $DATA \
  --task slt_task \
  --arch feat_transformer \
  --encoder-layers 3 --decoder-layers 2 \
  --encoder-ffn-embed-dim 1024 --decoder-ffn-embed-dim 1024 \
  --encoder-attention-heads 4 --decoder-attention-heads 4 \
  --encoder-embed-dim 512 --decoder-embed-dim 512 \
  --dropout 0.1 \
  --optimizer adam --adam-betas '(0.9,0.98)' --lr 1e-3 \
  --clip-norm 0.0 \
  --criterion label_smoothed_cross_entropy --label-smoothing 0.1 \
  --max-epoch 2000 \
  --batch-size 16 \
  --save-dir $CKPT
