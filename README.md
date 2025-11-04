# SLT-Repro: Minimal Reproduction Scaffold for 2210.13326 (Sign-to-Text, Word-Level Transformer)

This repository is a **ready-to-run scaffold** to reproduce the core pipeline of the paper:
> _Sign Language Translation with Text Clean-up and Word-level Transformer_ (arXiv:2210.13326).

**Paper Link**: [https://arxiv.org/pdf/2210.13326](https://arxiv.org/pdf/2210.13326)

It mirrors the main choices described in the paper:
- Video features from a **3D CNN** (the paper uses **I3D trained on BSL-1K** and takes embeddings from `mixed_5c` on 64-frame windows, stride=8; we provide a **drop-in stub** using a torchvision video backbone so you can wire in your exact I3D).
- **Word-level** Transformer (no BPE), small stack (3 encoder / 2 decoder layers), FFN=1024, **Adam lr=1e-3**, **beam=1**, long training.
- Aggressive **text cleaning/normalization** to reduce vocabulary size and singletons.

> ⚠️ Note: The provided extractor uses a torchvision backbone as a placeholder. For faithful reproduction, replace it with **I3D + BSL‑1K weights** and hook features at `mixed_5c` as described in the paper.

---

## Architecture

The system employs a two-stage architecture for sign language translation:

### 1. Feature Extraction
- **Model**: Pre-trained Inflated 3D ConvNet (I3D) trained on BSL-1K dataset
- **Feature Extraction Layer**: Features extracted from `mixed_5c` layer
- **Processing**: 
  - Video frames processed in **64-frame windows** with **stride 8**
  - Input frames resized to **224×224** with **gray padding**
  - Extracts spatiotemporal features capturing full-body sign language dynamics

### 2. Translation Model
A Transformer-based encoder-decoder architecture processes the extracted features:

**Encoder**:
- **Layers**: 3 transformer encoder layers
- **Embedding Dimension**: 512
- **Attention Heads**: 4
- **Feed-Forward Network (FFN)**: 1024 dimensions
- **Positional Encoding**: Sinusoidal positional encoding
- **Input Projection**: Learnable linear projection from I3D feature dimensions (typically 1024 from `mixed_5c`) to encoder embedding dimension (512)

**Decoder**:
- **Layers**: 2 transformer decoder layers
- **Embedding Dimension**: 512
- **Attention Heads**: 4
- **Feed-Forward Network (FFN)**: 1024 dimensions
- **Vocabulary**: Word-level tokenization (not BPE/subword)

**Training Configuration**:
- **Optimizer**: Adam with learning rate 1e-3, betas (0.9, 0.98)
- **Regularization**: Dropout 0.1, label smoothing 0.1
- **Training Duration**: ~2000 epochs
- **Decoding**: Greedy decoding (beam=1)

This architecture enables the model to effectively translate sign language video sequences into spoken language text by leveraging spatiotemporal video features and the self-attention mechanism of Transformers for handling long-range dependencies in sign language.

---

## Quickstart

### 0) Create environment
```bash
conda env create -f env.yml
conda activate slt-repro
```

### 1) Prepare splits (TSV)
Place your TSVs under `data/splits/{train,valid,test}.tsv` with columns:
```
utt_id<TAB>absolute_path_to_video<TAB>text
```
Then **clean** text (this reduces vocab and boosts BLEU):
```bash
python scripts/01_text_clean.py data/splits/train.tsv data/splits/train.clean.tsv
python scripts/01_text_clean.py data/splits/valid.tsv data/splits/valid.clean.tsv
# (optional) test
```

### 2) Extract video features
Edit `--ckpt` to point to your I3D/BSL‑1K checkpoint (if you have it). The current stub uses `torchvision.models.video.r3d_18` as a placeholder.
```bash
python scripts/02_extract_i3d.py --tsv data/splits/train.clean.tsv --out_dir features/i3d
python scripts/02_extract_i3d.py --tsv data/splits/valid.clean.tsv --out_dir features/i3d
```

### 3) Build word vocab + Fairseq-style index files
```bash
python scripts/03_build_fairseq_bin.py data/splits/train.clean.tsv data/splits/valid.clean.tsv data/bin features/i3d
```

### 4) Train
```bash
bash scripts/04_train_fairseq.sh
```

### 5) Decode + BLEU
```bash
bash scripts/05_decode_and_score.sh
```


---

## Notes

- **Feature extraction**: Replace the placeholder extractor with **I3D (BSL‑1K)** and take features from `mixed_5c` on **64-frame window** with **stride 8**, input resized to **224×224** with **gray padding** (as in the paper). The stub still respects window/stride/resize so you can swap the backbone cleanly.
- **Model**: We register a **custom Fairseq model** (`feat_transformer`) that accepts continuous feature sequences (T×C) via a learnable linear projection into the encoder `d_model`. Decoder is word-level.
- **Vocabulary**: **Word-level**, not BPE. Expect ~tens of thousands of tokens after cleaning—mirrors the paper’s emphasis on text normalization gains.
- **Training length**: Paper trains ~2000 epochs with Adam lr=1e-3. Tailor to your compute; early stop for dev experiments.
- **Beam=1**: Paper uses greedy/beam=1 at decode time.

Happy training!
