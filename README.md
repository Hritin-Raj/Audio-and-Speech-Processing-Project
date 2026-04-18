# Robust Speaker Verification from Short Speech Utterances

**Authors:** Vinay Kumar (B22CS062), Hritin Raj (B22ES015)  
**Course:** Audio and Speech Processing — Course Project

---

## Overview

This project fine-tunes the **ECAPA-TDNN** speaker embedding model to perform
speaker verification on **1–2 second speech clips**, using a three-phase curriculum
learning strategy on the **LibriSpeech train-clean-100** dataset.

**Achieved results (LibriSpeech, no augmentation):**

| Condition | EER (%) | MinDCF | EER Threshold |
|---|---|---|---|
| 2-second clips | **0.82** | **0.0974** | 0.3113 |
| 1-second clips | **3.86** | **0.3506** | 0.2233 |
| Live demo (20 pairs) | 0 errors | — | — |

---

## Repository Structure

```
Speech Project/
├── config.py              # All hyperparameters and paths (single source of truth)
├── model.py               # ECAPA-TDNN architecture (from scratch)
├── loss.py                # AAM-Softmax (ArcFace) loss function
├── augmentation.py        # Optional waveform augmentation (disabled by default)
├── dataset.py             # PyTorch Dataset classes, MFCC extraction, DataLoader
├── prepare_dataset.py     # Scan LibriSpeech, assign labels, write CSV manifests
├── download_dataset.py    # Download pretrained ECAPA-TDNN from HuggingFace
├── train.py               # Three-phase curriculum fine-tuning loop
├── evaluate.py            # EER and MinDCF evaluation on trial pairs
├── verify.py              # Single-pair and batch inference / demo
├── requirements.txt       # Python package dependencies
└── final_code.ipynb       # End-to-end Google Colab notebook (recommended entry point)
```

---

## Recommended: Run Everything via the Colab Notebook

Open **`final_code.ipynb`** in Google Colab with a **T4 GPU runtime**.  
Run all cells **top to bottom**. The notebook handles every step automatically.

**Before running**, upload the project zip to Google Drive:
1. Zip the project folder: `Speech Project.zip`
2. Place it at: `My Drive/Speech Project/Speech Project.zip`
3. Open `final_code.ipynb` in Colab and run all cells in order.

Checkpoints are saved to `My Drive/Speech Project/checkpoints/` so they survive
session resets.

**Estimated time on T4 GPU:** ~1.6 hours for all 25 training epochs.

---

## Manual Reproduction (command-line, step by step)

### Prerequisites

- Python 3.9 or later
- CUDA-capable GPU recommended (training on CPU takes ~20× longer)

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Download the pretrained ECAPA-TDNN model

Downloads `embedding_model.ckpt` (~95 MB) from HuggingFace into
`pretrained_ecapa/`:

```bash
python download_dataset.py
```

### Step 3 — Download LibriSpeech train-clean-100

LibriSpeech is downloaded via `torchaudio`. Run the following Python snippet
once (or add it to your shell setup):

```python
import torchaudio
torchaudio.datasets.LIBRISPEECH("data/", url="train-clean-100", download=True)
```

This places audio files at `data/LibriSpeech/train-clean-100/`.  
Total size: ~6.3 GB, 28,539 FLAC files, 251 speakers.

### Step 4 — Prepare dataset manifests

Scans LibriSpeech, assigns speaker labels (0–250), creates a 90/10
utterance-level train/val split, and auto-generates 10,000 evaluation
trial pairs:

```bash
python prepare_dataset.py \
    --use-librispeech data/ \
    --manifest-dir    data/manifests \
    --min-duration    0.2
```

**Outputs written to `data/manifests/`:**

| File | Description |
|---|---|
| `train_manifest.csv` | 25,798 utterances, 251 speakers |
| `val_manifest.csv` | 2,741 utterances, 251 speakers |
| `speaker_map.csv` | Speaker ID → integer label mapping |
| `generated_trials.txt` | 10,000 trial pairs (5,000 genuine + 5,000 impostor) |

### Step 5 — Fine-tune the model

Runs all three curriculum phases (25 epochs total):

```bash
python train.py
```

**What each phase does:**

| Phase | Epochs | Segment length | Backbone | Max LR |
|---|---|---|---|---|
| 1 — Warm-up | 1–5 | 2.0 s (fixed) | Frozen | 1×10⁻³ |
| 2 — Full fine-tune | 6–15 | 1.5–2.0 s (random) | Unfrozen | 1×10⁻⁴ |
| 3 — Short hardening | 16–25 | 1.0–1.5 s (random) | Unfrozen | 5×10⁻⁵ |

**Outputs written to `checkpoints/`:**

| File | Description |
|---|---|
| `best_model.pt` | Checkpoint with lowest validation loss (epoch 20) |
| `latest_model.pt` | Checkpoint from the most recent epoch |
| `training_log.csv` | Per-epoch train/val loss and accuracy |

Expected console output format:
```
[Epoch   1/25] Phase 1 | Seg [2.0-2.0s] | Train Loss: 11.7956 Acc: 0.000 | Val Loss: 10.3254 | LR: 7.99e-04 | Time: 235s
...
[Epoch  20/25] Phase 3 | Seg [1.0-1.5s] | Train Loss: 1.0518 Acc: 0.764 | Val Loss: 1.1851 | LR: 3.60e-07 | Time: 233s
  [CKPT] New best model saved to: checkpoints/best_model.pt
```

### Step 6 — Evaluate (2-second clips)

```bash
python evaluate.py \
    --absolute-paths \
    --max-sec 2.0
```

Expected output:
```
EER:     0.8200%
MinDCF:  0.0974
EER threshold: 0.3113 (cosine similarity)
```

### Step 7 — Evaluate (1-second clips)

```bash
python evaluate.py \
    --absolute-paths \
    --max-sec 1.0
```

Expected output:
```
EER:     3.8600%
MinDCF:  0.3506
EER threshold: 0.2233 (cosine similarity)
```

### Step 8 — Run live demo

Verify a same-speaker pair:

```bash
python verify.py \
    path/to/speaker_A_clip1.flac \
    path/to/speaker_A_clip2.flac \
    --threshold 0.3113 \
    --max-sec   2.0
```

Verify a different-speaker pair:

```bash
python verify.py \
    path/to/speaker_A_clip1.flac \
    path/to/speaker_B_clip1.flac \
    --threshold 0.3113 \
    --max-sec   2.0
```

---

## Key Configuration Options

All settings live in `config.py`. The most important ones for reproduction:

| Parameter | Default | Effect |
|---|---|---|
| `BATCH_SIZE` | 64 | Reduce to 32 if GPU OOM |
| `AAM_MARGIN` | 0.3 | Angular margin for ArcFace loss |
| `CHANNELS` | 512 | ECAPA-TDNN channel width (6.2 M params) |
| `EMBEDDING_DIM` | 192 | Speaker embedding dimension |
| `USE_AUGMENTATION` | False | Set True to enable MUSAN/RIR augmentation |
| `CHECKPOINT_DIR` | `checkpoints` | Where model weights are saved |
| `PRETRAINED_MODEL_DIR` | `pretrained_ecapa` | Where pretrained weights are stored |

---

## Results Reproducibility

The random seed used throughout is `seed=42` (in `prepare_dataset.py` for the
utterance shuffle and trial pair generation). The train/val split is deterministic
given the same LibriSpeech download. Model training has minor GPU non-determinism
but results should fall within:

- EER @ 2 s: **0.8–1.2%**
- EER @ 1 s: **3.5–4.5%**

---

## Hardware Requirements

| Component | Minimum | Used in this project |
|---|---|---|
| GPU VRAM | 8 GB | 15.6 GB (Tesla T4) |
| RAM | 8 GB | 12 GB (Colab) |
| Disk | 10 GB | ~8 GB (LibriSpeech + checkpoints) |
| Training time | ~8 h (CPU) | ~1.6 h (T4 GPU) |

---

## References

1. Desplanques et al., "ECAPA-TDNN: Emphasized Channel Attention, Propagation and
   Aggregation in TDNN Based Speaker Verification," *Interspeech 2020*.
   arXiv:2005.07143
2. Panayotov et al., "LibriSpeech: An ASR corpus based on public domain audio
   books," *ICASSP 2015*.
3. Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face Recognition,"
   *CVPR 2019*.
