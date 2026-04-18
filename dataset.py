"""
dataset.py
----------
PyTorch Dataset classes for loading, segmenting, and augmenting VoxCeleb1
audio for short-duration speaker verification training and evaluation.

Three Dataset classes are provided:

  1. VoxCelebTrainDataset  — Loads training utterances.
     - Reads a CSV manifest (produced by prepare_dataset.py).
     - Randomly crops a segment of duration [min_sec, max_sec] from each
       utterance. This is the core of the short-duration fine-tuning strategy.
     - Applies waveform augmentation via AudioAugmenter.
     - Extracts 80-dim MFCCs and applies SpecAugment.

  2. VoxCelebEvalDataset   — Loads evaluation utterances.
     - Reads full utterances (or fixed-length segments if the utterance is
       shorter than the target length).
     - No augmentation is applied during evaluation.

  3. TrialDataset          — Wraps a list of (label, path1, path2) trial pairs
     for EER computation. Used by evaluate.py.

CSV manifest format (produced by prepare_dataset.py):
    path          speaker_id   speaker_label   duration
    data/vox1/... id10001      0               4.52
    ...

Trial file format (VoxCeleb1 standard, one pair per line):
    1 id10270/x6uYqmx31kE/00001.wav id10270/x6uYqmx31kE/00002.wav
    0 id10270/x6uYqmx31kE/00001.wav id10300/ize_eiCFiX0/00001.wav
"""

import random
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import torch
import torchaudio
import torchaudio.functional as AF
import torchaudio.transforms as T

from augmentation import AudioAugmenter


# ===========================================================================
# SpecAugment (applied in feature domain after MFCC extraction)
# ===========================================================================


class SpecAugment:
    """
    SpecAugment: randomly mask contiguous blocks of time frames and
    frequency channels in the MFCC feature map.

    Applied after MFCC extraction and cepstral mean subtraction. Masked
    values are set to zero, which equals the mean value after CMS.

    For short-duration clips we use smaller masks than the original paper
    (max 3 time frames vs. 5) to avoid masking too large a fraction of the
    already-limited temporal content.

    Reference:
        Park et al., "SpecAugment: A Simple Data Augmentation Method for
        Automatic Speech Recognition," Interspeech 2019.

    Args:
        max_time_mask (int): Maximum number of consecutive frames to mask.
        max_freq_mask (int): Maximum number of consecutive frequency bins to mask.
    """

    def __init__(self, max_time_mask: int = 3, max_freq_mask: int = 10):
        self.max_time_mask = max_time_mask
        self.max_freq_mask = max_freq_mask

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: MFCC tensor [n_mfcc, T].
        Returns:
            Augmented features [n_mfcc, T] with random masks applied.
        """
        n_mfcc, T = features.shape

        # Apply up to 2 independent time masks.
        for _ in range(2):
            t = random.randint(0, self.max_time_mask)
            if t > 0 and T > t:
                t0 = random.randint(0, T - t)
                features[:, t0 : t0 + t] = 0.0

        # Apply up to 2 independent frequency masks.
        for _ in range(2):
            f = random.randint(0, self.max_freq_mask)
            if f > 0 and n_mfcc > f:
                f0 = random.randint(0, n_mfcc - f)
                features[f0 : f0 + f, :] = 0.0

        return features


# ===========================================================================
# Helper: load and preprocess a waveform
# ===========================================================================


def load_waveform(path: str, target_sr: int = 16000) -> torch.Tensor:
    """
    Load a .wav file, convert to mono, and resample to target_sr.

    Args:
        path:      Path to the audio file.
        target_sr: Desired sample rate.

    Returns:
        Mono waveform [1, T_samples] as float32.
    """
    wav, sr = torchaudio.load(str(path))

    # Collapse multi-channel audio to mono by averaging.
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    # Resample if the file rate differs from the target rate.
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)

    return wav  # [1, T]


def extract_mfcc(
    wav:        torch.Tensor,
    sample_rate: int = 16000,
    n_mfcc:     int = 80,
) -> torch.Tensor:
    """
    Extract 80-dim MFCCs with cepstral mean subtraction (CMS).

    Window:     25 ms  (400 samples at 16 kHz)
    Hop:        10 ms  (160 samples at 16 kHz)
    → ~100 frames per second of audio.

    CMS removes the mean MFCC value across the utterance to reduce the
    effect of channel and microphone differences — essential for cross-
    condition robustness on short clips.

    Args:
        wav:         Mono waveform [1, T].
        sample_rate: Audio sample rate.
        n_mfcc:      Number of MFCC coefficients.

    Returns:
        MFCC features [n_mfcc, T_frames] with CMS applied.
    """
    win_length = int(sample_rate * 0.025)  # 25 ms
    hop_length = int(sample_rate * 0.010)  # 10 ms

    transform = T.MFCC(
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        melkwargs={
            "n_fft":      512,
            "win_length": win_length,
            "hop_length": hop_length,
            "n_mels":     n_mfcc,
            "f_min":      20,
            "f_max":      sample_rate // 2,
        },
    )

    # wav shape is [1, T]; MFCC output is [1, n_mfcc, T_frames].
    features = transform(wav).squeeze(0)  # [n_mfcc, T_frames]

    # Cepstral Mean Subtraction: subtract per-utterance mean over time.
    features = features - features.mean(dim=1, keepdim=True)

    return features  # [n_mfcc, T_frames]


# ===========================================================================
# Training Dataset
# ===========================================================================


class VoxCelebTrainDataset(torch.utils.data.Dataset):
    """
    Training dataset for short-duration speaker verification fine-tuning.

    For each __getitem__ call:
      1. Select a random utterance from the manifest.
      2. Load the waveform.
      3. Randomly crop a segment of duration [min_sec, max_sec].
         This random crop is the core of the short-duration fine-tuning:
         the model is always trained on randomly selected 1-2 second windows,
         making it robust to the segment starting anywhere in an utterance.
      4. Apply waveform-domain augmentation (noise, reverb, tempo, volume).
      5. Extract 80-dim MFCCs and apply cepstral mean subtraction.
      6. Apply SpecAugment in the feature domain.

    The augmenter parameter can be None to disable augmentation (e.g., for
    validation or ablation runs).

    Args:
        manifest_path (str):            Path to the CSV manifest file.
        sample_rate   (int):            Target audio sample rate.
        n_mfcc        (int):            Number of MFCC features.
        min_sec       (float):          Minimum segment length in seconds.
        max_sec       (float):          Maximum segment length in seconds.
        augmenter     (AudioAugmenter): Waveform augmenter (or None).
        spec_augment  (SpecAugment):    Feature-domain masking (or None).
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate:   int = 16000,
        n_mfcc:        int = 80,
        min_sec:       float = 1.0,
        max_sec:       float = 2.0,
        augmenter:     Optional[AudioAugmenter] = None,
        spec_augment:  Optional[SpecAugment]    = None,
    ):
        self.sample_rate  = sample_rate
        self.n_mfcc       = n_mfcc
        self.min_sec      = min_sec
        self.max_sec      = max_sec
        self.augmenter    = augmenter
        self.spec_augment = spec_augment

        # Load the manifest CSV.
        self.df = pd.read_csv(manifest_path)

        # Build a mapping from integer label to list of row indices for that speaker.
        # Used by get_speaker_samples() for potential hard negative mining.
        self.label_to_indices = {}
        for idx, row in self.df.iterrows():
            lbl = int(row["speaker_label"])
            self.label_to_indices.setdefault(lbl, []).append(idx)

        print(
            f"[TrainDataset] Loaded {len(self.df)} utterances, "
            f"{self.df['speaker_label'].nunique()} speakers, "
            f"from '{manifest_path}'. "
            f"Segment duration: [{min_sec:.1f}, {max_sec:.1f}] sec."
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Load one training sample.

        Returns:
            features: MFCC tensor [n_mfcc, T_frames].
            label:    Integer speaker label.
        """
        row = self.df.iloc[idx]
        path  = str(row["path"])
        label = int(row["speaker_label"])

        # Load full utterance waveform.
        wav = load_waveform(path, self.sample_rate)  # [1, T]

        # Randomly select a segment duration in [min_sec, max_sec].
        target_sec     = random.uniform(self.min_sec, self.max_sec)
        target_samples = int(target_sec * self.sample_rate)

        # Crop or pad the waveform to the target length.
        wav = self._crop_or_pad(wav, target_samples)

        # Apply waveform-domain augmentation.
        if self.augmenter is not None:
            wav = self.augmenter(wav)

        # Extract MFCCs with cepstral mean subtraction.
        features = extract_mfcc(wav, self.sample_rate, self.n_mfcc)

        # Apply SpecAugment in the feature domain.
        if self.spec_augment is not None:
            features = self.spec_augment(features)

        return features, label

    def _crop_or_pad(self, wav: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Randomly crop a window of target_len samples from wav, or zero-pad
        if the waveform is shorter than target_len.

        A random start offset is used so the model learns from all positions
        within an utterance, not just the beginning.

        Args:
            wav:        Waveform [1, T].
            target_len: Desired number of samples.

        Returns:
            Cropped/padded waveform [1, target_len].
        """
        T = wav.shape[1]
        if T >= target_len:
            # Random crop.
            start = random.randint(0, T - target_len)
            wav   = wav[:, start : start + target_len]
        else:
            # Zero-pad on the right.
            pad = target_len - T
            wav = torch.nn.functional.pad(wav, (0, pad))
        return wav


# ===========================================================================
# Evaluation Dataset
# ===========================================================================


class VoxCelebEvalDataset(torch.utils.data.Dataset):
    """
    Evaluation dataset: loads full utterances for embedding extraction.

    No augmentation is applied. If the utterance is shorter than min_samples,
    it is zero-padded. If it is longer, the first max_samples samples are used
    (or the whole utterance if max_samples is None).

    Args:
        manifest_path (str):       CSV manifest or plain list of file paths.
        sample_rate   (int):       Target audio sample rate.
        n_mfcc        (int):       Number of MFCC features.
        max_sec       (float):     Maximum segment length (None = use full).
        min_sec       (float):     Minimum segment length for padding.
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate:   int   = 16000,
        n_mfcc:        int   = 80,
        max_sec:       Optional[float] = 4.0,
        min_sec:       float = 1.0,
    ):
        self.sample_rate = sample_rate
        self.n_mfcc      = n_mfcc
        self.max_samples = int(max_sec * sample_rate) if max_sec else None
        self.min_samples = int(min_sec * sample_rate)

        self.df = pd.read_csv(manifest_path)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        """
        Returns:
            features:   MFCC tensor [n_mfcc, T_frames].
            label:      Integer speaker label.
            path:       Audio file path string (used for trial matching).
        """
        row = self.df.iloc[idx]
        path  = str(row["path"])
        label = int(row["speaker_label"])

        wav = load_waveform(path, self.sample_rate)

        # Trim to max_samples if configured.
        if self.max_samples is not None and wav.shape[1] > self.max_samples:
            wav = wav[:, :self.max_samples]

        # Pad if too short.
        if wav.shape[1] < self.min_samples:
            pad = self.min_samples - wav.shape[1]
            wav = torch.nn.functional.pad(wav, (0, pad))

        features = extract_mfcc(wav, self.sample_rate, self.n_mfcc)

        return features, label, path


# ===========================================================================
# Trial Dataset (for EER evaluation)
# ===========================================================================


class TrialDataset(torch.utils.data.Dataset):
    """
    Loads trial pairs for EER / MinDCF evaluation.

    The trial file has one pair per line in the format:
        <label> <path1> <path2>
    where label is 1 (same speaker) or 0 (different speakers).

    The two paths refer to utterances in the VoxCeleb1 directory tree.
    Embeddings are extracted from each utterance and compared with cosine
    similarity to produce a verification score.

    Args:
        trial_file  (str):    Path to the trial list file.
        data_root   (str):    Root directory that prefixes each trial path.
        sample_rate (int):    Target audio sample rate.
        n_mfcc      (int):    Number of MFCC features.
        max_sec     (float):  Maximum utterance length for embedding extraction.
    """

    def __init__(
        self,
        trial_file:  str,
        data_root:   str,
        sample_rate: int   = 16000,
        n_mfcc:      int   = 80,
        max_sec:     float = 4.0,
    ):
        self.data_root   = Path(data_root)
        self.sample_rate = sample_rate
        self.n_mfcc      = n_mfcc
        self.max_samples = int(max_sec * sample_rate)
        self.min_samples = sample_rate  # at least 1 second

        # Parse the trial file.
        self.trials = []
        with open(trial_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    label = int(parts[0])
                    path1 = str(self.data_root / "wav" / parts[1])
                    path2 = str(self.data_root / "wav" / parts[2])
                    self.trials.append((label, path1, path2))

        print(
            f"[TrialDataset] Loaded {len(self.trials)} trial pairs "
            f"from '{trial_file}'."
        )

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Returns:
            feat1:  MFCC features of utterance 1  [n_mfcc, T].
            feat2:  MFCC features of utterance 2  [n_mfcc, T].
            label:  1 = same speaker, 0 = different speakers.
        """
        label, path1, path2 = self.trials[idx]

        feat1 = self._load_features(path1)
        feat2 = self._load_features(path2)

        return feat1, feat2, label

    def _load_features(self, path: str) -> torch.Tensor:
        """Load audio, trim/pad, and extract MFCCs."""
        wav = load_waveform(path, self.sample_rate)

        if wav.shape[1] > self.max_samples:
            wav = wav[:, :self.max_samples]

        if wav.shape[1] < self.min_samples:
            pad = self.min_samples - wav.shape[1]
            wav = torch.nn.functional.pad(wav, (0, pad))

        return extract_mfcc(wav, self.sample_rate, self.n_mfcc)


# ===========================================================================
# Collate function for variable-length features
# ===========================================================================


def pad_collate_fn(batch):
    """
    Custom collate function that pads MFCC tensors in a batch to the same
    temporal length (the length of the longest item in the batch).

    In practice, when training with fixed-duration crops from _crop_or_pad(),
    all items in a batch have the same T, so this function is a no-op.
    It becomes useful during evaluation where utterances may differ in length.

    Args:
        batch: List of (features [n_mfcc, T_i], label) tuples.

    Returns:
        features_padded: [B, n_mfcc, T_max]
        labels:          [B]
    """
    features, labels = zip(*batch)

    max_T = max(f.shape[1] for f in features)

    padded = torch.zeros(len(features), features[0].shape[0], max_T)
    for i, f in enumerate(features):
        padded[i, :, :f.shape[1]] = f

    return padded, torch.tensor(labels, dtype=torch.long)
