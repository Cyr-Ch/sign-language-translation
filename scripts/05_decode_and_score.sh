#!/usr/bin/env bash
set -euo pipefail

CKPT=checkpoints/base
DATA=data/bin
OUT=decode/valid
mkdir -p $OUT

fairseq-generate $DATA --path $CKPT/checkpoint_best.pt \
  --task slt_task --gen-subset valid --beam 1 --max-len-b 200 > $OUT/hyp.txt

# Simple post-processing: map ids to words and compute BLEU
python - << 'PY'
import re, sys, pathlib
from sacrebleu.metrics import BLEU

data_dir = pathlib.Path("data/bin")
dict_path = data_dir/"dict.txt"
vocab = [l.strip() for l in open(dict_path, encoding="utf-8")]
itos = {i:w for i,w in enumerate(vocab)}

# Load refs
refs = [line.strip().split("\t")[-1] for line in open("data/splits/valid.clean.tsv", encoding="utf-8")]
refs = [" ".join(ref.split()) for ref in refs]

# Extract hyps from fairseq-generate output (lines starting with H- and D-)
hyps = []
for line in open("decode/valid/hyp.txt", encoding="utf-8"):
    if line.startswith("H-"):
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            ids = [int(x) for x in parts[2].split()]
            # strip <bos>=1, stop at <eos>=2
            out = []
            for i in ids:
                if i==2: break
                if i in (0,1): continue
                out.append(itos.get(i, "<unk>"))
            hyps.append(" ".join(out))

# align lengths if needed
m = min(len(refs), len(hyps))
bleu = BLEU().corpus_score(hyps[:m], [refs[:m]])
print(bleu)
PY
