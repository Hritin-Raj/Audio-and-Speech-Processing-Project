"""
config.py
---------
Central configuration for all components of the speaker verification project.

Every hyperparameter, path, and training setting is defined here so that
changing a single value propagates through the entire pipeline without
editing individual script files.

Usage
-----
    from config import Config
    cfg = Config()
    print(cfg.SAMPLE_RATE)
"""

import os
import torch


class Config:
    # ------------------------------------------------------------------
    # Paths — edit these to match where your data lives
    # ------------------------------------------------------------------

    # Root directory of the VoxCeleb1 dataset.
    # Expected structure:
    #   VOXCELEB1_ROOT/
    #     wav/
    #       id10001/
    #         utterance_id/
    #           00001.wav
    #           ...
    VOXCELEB1_ROOT: str = "data/voxceleb1"

    # Root directory of the MUSAN noise dataset.
    # Downloaded automatically by download_dataset.py.
    MUSAN_ROOT: str = "data/musan"

    # Root directory of the RIR (Room Impulse Response) dataset.
    # Downloaded automatically by download_dataset.py.
    RIR_ROOT: str = "data/rirs_noises"

    # Directory where generated data manifests (CSV files) are stored.
    MANIFEST_DIR: str = "data/manifests"

    # Directory where model checkpoints are saved during training.
    CHECKPOINT_DIR: str = "checkpoints"

    # Path to the pre-trained ECAPA-TDNN weights (loaded from SpeechBrain).
    # Set to None to train from scratch.
    PRETRAINED_MODEL_DIR: str = "pretrained_ecapa"

    # ------------------------------------------------------------------
    # Audio signal parameters
    # ------------------------------------------------------------------

    # Target sample rate for all audio. VoxCeleb1 is already at 16 kHz.
    SAMPLE_RATE: int = 16000

    # Number of Mel filterbank / MFCC coefficients per frame.
    # The paper uses 80-dimensional MFCCs.
    N_MFCC: int = 80

    # Window length and hop size for the Short-Time Fourier Transform.
    # 25 ms window / 10 ms hop → ~100 frames per second.
    WIN_LENGTH_MS: int = 25  # milliseconds
    HOP_LENGTH_MS: int = 10  # milliseconds

    # ------------------------------------------------------------------
    # Segment duration for training — the core focus of this project
    # ------------------------------------------------------------------

    # Phase 1 warm-up: fixed 2-second segments.
    PHASE1_DURATION_SEC: float = 2.0

    # Phase 2 full fine-tune: random duration in [min, max].
    PHASE2_MIN_SEC: float = 1.5
    PHASE2_MAX_SEC: float = 2.0

    # Phase 3 short-segment hardening: truly short clips.
    PHASE3_MIN_SEC: float = 1.0
    PHASE3_MAX_SEC: float = 1.5

    # ------------------------------------------------------------------
    # Model architecture (ECAPA-TDNN)
    # ------------------------------------------------------------------

    # Number of channels C in the convolutional frame layers.
    # Paper uses 512 (6.2M params) or 1024 (14.7M params).
    # For a student project on a single GPU, C=512 is recommended.
    CHANNELS: int = 512

    # Dimension of the final speaker embedding vector (output of FC layer).
    EMBEDDING_DIM: int = 192

    # Bottleneck dimension R in the SE module and attention module.
    SE_BOTTLENECK: int = 128

    # Res2Net scale factor s (number of parallel branches inside each block).
    RES2NET_SCALE: int = 8

    # ------------------------------------------------------------------
    # Training hyperparameters
    # ------------------------------------------------------------------

    # Mini-batch size. Reduce to 64 if you run out of GPU memory.
    BATCH_SIZE: int = 64

    # Cyclical learning rate bounds.
    # Fine-tuning uses a lower max LR (1e-4) vs. the paper's from-scratch 1e-3.
    LR_MIN: float = 1e-8
    LR_MAX: float = 1e-4

    # Total number of fine-tuning epochs, split into three curriculum phases.
    NUM_EPOCHS_PHASE1: int = 5   # freeze backbone, train classifier only
    NUM_EPOCHS_PHASE2: int = 10  # full fine-tune with 1.5-2 sec segments
    NUM_EPOCHS_PHASE3: int = 10  # full fine-tune with 1.0-1.5 sec segments

    @property
    def TOTAL_EPOCHS(self) -> int:
        return self.NUM_EPOCHS_PHASE1 + self.NUM_EPOCHS_PHASE2 + self.NUM_EPOCHS_PHASE3

    # Gradient clipping norm. Prevents exploding gradients during fine-tuning.
    GRAD_CLIP: float = 3.0

    # ------------------------------------------------------------------
    # AAM-Softmax (ArcFace) loss parameters
    # ------------------------------------------------------------------

    # Angular margin m. Original paper uses 0.2; we increase to 0.3 to
    # push speaker clusters further apart when only 1-2 sec are available.
    AAM_MARGIN: float = 0.3

    # Feature re-scaling factor s. Unchanged from original paper.
    AAM_SCALE: float = 30.0

    # Weight decay applied to all parameters except the AAM-Softmax weights.
    WEIGHT_DECAY: float = 2e-5

    # Heavier weight decay specifically for the AAM-Softmax weight matrix.
    WEIGHT_DECAY_AAM: float = 2e-4

    # ------------------------------------------------------------------
    # Master augmentation switch
    # ------------------------------------------------------------------

    # Set to False to disable ALL waveform augmentation (volume, tempo,
    # reverb, noise) AND feature-domain SpecAugment.
    # Recommended when MUSAN / RIR are not downloaded or when you want a
    # clean baseline with no augmentation.
    # Effect on results: EER will be slightly higher on noisy/in-the-wild
    # audio, but on clean datasets like LibriSpeech the difference is small.
    USE_AUGMENTATION: bool = False

    # ------------------------------------------------------------------
    # Data augmentation probabilities (only used when USE_AUGMENTATION=True)
    # ------------------------------------------------------------------

    # Probability of applying additive noise (MUSAN) to a training sample.
    NOISE_PROB: float = 0.75

    # Probability of applying room reverberation (RIR convolution).
    REVERB_PROB: float = 0.5

    # Probability of applying tempo perturbation (speed up / slow down).
    TEMPO_PROB: float = 0.5

    # Probability of applying random volume scaling.
    VOLUME_PROB: float = 0.5

    # Range for tempo perturbation factor (0.9 = 10% slower, 1.1 = 10% faster).
    TEMPO_RANGE: tuple = (0.9, 1.1)

    # Signal-to-noise ratio (dB) ranges for each noise type.
    SNR_NOISE:  tuple = (0,  15)
    SNR_MUSIC:  tuple = (5,  15)
    SNR_BABBLE: tuple = (13, 20)

    # SpecAugment: maximum number of frames/channels to mask.
    SPEC_MAX_TIME_MASK: int = 3   # fewer than original (5) since clips are shorter
    SPEC_MAX_FREQ_MASK: int = 10

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    # URL of the standard VoxCeleb1 O-clean trial file.
    TRIAL_URL: str = (
        "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test2.txt"
    )
    TRIAL_FILE: str = "data/manifests/veri_test2.txt"

    # Number of automatically generated trial pairs when the official file
    # is not available (fallback used during validation).
    NUM_AUTO_TRIALS: int = 10000

    # ------------------------------------------------------------------
    # Hardware
    # ------------------------------------------------------------------

    # Device: automatically select GPU if available, else CPU.
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Number of DataLoader worker processes.
    # On Windows, set to 0 if you encounter issues with multiprocessing.
    NUM_WORKERS: int = 0  # safe default for Windows

    # Number of speakers in VoxCeleb1 dev split used for training.
    NUM_SPEAKERS: int = 1211
