import os, sys, numpy as np
from collections import Counter
from pathlib import Path

def read_split(tsv):
    items = []
    for line in Path(tsv).read_text(encoding="utf-8").splitlines():
        utt, vid, txt = line.split("\t",2)
        items.append((utt, txt))
    return items

def build_vocab(train_items, min_freq=1, max_types=30000):
    cnt = Counter()
    for _, txt in train_items:
        cnt.update(txt.split())
    most = [(w,c) for w,c in cnt.items() if c>=min_freq]
    most.sort(key=lambda x: (-x[1], x[0]))
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + [w for w,_ in most][:max_types]
    stoi = {w:i for i,w in enumerate(vocab)}
    return vocab, stoi

def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        for w in vocab:
            f.write(w+"\n")

def to_indexed(items, split, out_dir, feat_dir, stoi):
    src_out = Path(out_dir)/f"{split}.src"
    tgt_out = Path(out_dir)/f"{split}.tgt"
    with open(src_out, "w", encoding="utf-8") as fs, open(tgt_out, "w", encoding="utf-8") as ft:
        for utt, txt in items:
            fs.write(str(Path(feat_dir)/f"{utt}.npy")+"\n")
            ids = [str(stoi.get(w, stoi["<unk>"])) for w in txt.split()]
            ft.write(" ".join(ids)+"\n")

if __name__ == "__main__":
    _, train_tsv, dev_tsv, out_dir, feat_dir = sys.argv
    os.makedirs(out_dir, exist_ok=True)
    tr = read_split(train_tsv); dv = read_split(dev_tsv)
    vocab, stoi = build_vocab(tr)
    save_vocab(vocab, os.path.join(out_dir, "dict.txt"))
    to_indexed(tr, "train", out_dir, feat_dir, stoi)
    to_indexed(dv, "valid", out_dir, feat_dir, stoi)
