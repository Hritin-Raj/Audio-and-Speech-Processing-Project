"""
augmentation.py
---------------
Audio data augmentation pipeline for training robust speaker embeddings
from short 1-2 second clips.

The augmentation strategy follows the ECAPA-TDNN paper exactly, with one
additional consideration for short-duration fine-tuning: all augmentations
are applied in the waveform domain BEFORE feature extraction so that the
model never sees clean, unaugmented audio during training. This forces the
embedding extractor to become invariant to these perturbations.

Augmentation types implemented:
  1. Volume perturbation   — random amplitude scaling
  2. Tempo perturbation    — speed change via resampling (no pitch shift)
  3. Reverberation         — FFT convolution with random room impulse responses
  4. Additive noise        — MUSAN babble / music / background noise at random SNR
  5. SpecAugment           — random masking of time/frequency bins (applied in
                             feature domain in dataset.py, not here)

The AudioAugmenter class is called once per training sample. Each augmentation
is independently applied with its configured probability so that the model
sees varied combinations across different batches.

Requirements:
  - MUSAN dataset in data/musan/   (downloaded by download_dataset.py)
  - RIR dataset  in data/rirs_noises/ (downloaded by download_dataset.py)
"""

import math
import random
from pathlib import Path
from typing import List, Optional

import torch
import torchaudio
import torchaudio.functional as AF
import torch.nn.functional as F


class AudioAugmenter:
    """
    Callable augmentation pipeline for raw mono waveform tensors.

    All methods operate on tensors of shape [1, T] (mono, float32) at the
    configured sample rate. They return tensors of the same shape so that
    augmentations can be chained arbitrarily.

    Args:
        sample_rate      (int):   Audio sample rate (16000 Hz).
        musan_root       (str):   Path to the MUSAN dataset root.
        rir_root         (str):   Path to the RIR dataset root.
        noise_prob       (float): Probability of adding MUSAN noise.
        reverb_prob      (float): Probability of applying reverberation.
        tempo_prob       (float): Probability of tempo perturbation.
        volume_prob      (float): Probability of volume perturbation.
        tempo_range      (tuple): (min_factor, max_factor) for speed change.
        snr_range_noise  (tuple): SNR range in dB for background noise.
        snr_range_music  (tuple): SNR range in dB for music noise.
        snr_range_babble (tuple): SNR range in dB for babble noise.
        volume_range     (tuple): (min_scale, max_scale) for amplitude.
    """

    def __init__(
        self,
        sample_rate:      int   = 16000,
        musan_root:       Optional[str] = None,
        rir_root:         Optional[str] = None,
        noise_prob:       float = 0.75,
        reverb_prob:      float = 0.5,
        tempo_prob:       float = 0.5,
        volume_prob:      float = 0.5,
        tempo_range:      tuple = (0.9, 1.1),
        snr_range_noise:  tuple = (0,  15),
        snr_range_music:  tuple = (5,  15),
        snr_range_babble: tuple = (13, 20),
        volume_range:     tuple = (0.7, 1.3),
    ):
        self.sample_rate      = sample_rate
        self.musan_root       = Path(musan_root) if musan_root else None
        self.rir_root         = Path(rir_root)   if rir_root   else None
        self.noise_prob       = noise_prob
        self.reverb_prob      = reverb_prob
        self.tempo_prob       = tempo_prob
        self.volume_prob      = volume_prob
        self.tempo_range      = tempo_range
        self.snr_range_noise  = snr_range_noise
        self.snr_range_music  = snr_range_music
        self.snr_range_babble = snr_range_babble
        self.volume_range     = volume_range

        # Collect file paths at init time so they are not re-scanned per sample.
        self._noise_files  = self._collect_wav_files(self.musan_root, "noise")
        self._music_files  = self._collect_wav_files(self.musan_root, "music")
        self._babble_files = self._collect_wav_files(self.musan_root, "speech")
        self._rir_files    = self._collect_wav_files(self.rir_root,   "")

        if not self._noise_files:
            print("[AudioAugmenter] WARNING: No MUSAN noise files found. "
                  "Noise augmentation will be skipped. "
                  "Run download_dataset.py to get MUSAN.")
        if not self._rir_files:
            print("[AudioAugmenter] WARNING: No RIR files found. "
                  "Reverberation augmentation will be skipped. "
                  "Run download_dataset.py to get RIR data.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _collect_wav_files(
        self, root: Optional[Path], subdir: str
    ) -> List[Path]:
        """
        Recursively collect all .wav files under root/subdir.
        Returns an empty list if the path does not exist.
        """
        if root is None:
            return []
        target = root / subdir if subdir else root
        if not target.exists():
            return []
        return sorted(target.rglob("*.wav"))

    def _load_random_audio(
        self,
        file_list:  List[Path],
        min_length: int,
    ) -> Optional[torch.Tensor]:
        """
        Load a random .wav file from file_list that has at least min_length
        samples. Resamples to self.sample_rate if needed. Returns None if
        the list is empty or all sampled files are too short.

        Args:
            file_list:  List of candidate .wav paths.
            min_length: Minimum required waveform length in samples.

        Returns:
            Mono waveform tensor [1, T] or None.
        """
        if not file_list:
            return None

        # Try up to 10 random candidates to find one long enough.
        for _ in range(10):
            path = random.choice(file_list)
            try:
                wav, sr = torchaudio.load(str(path))
                # Resample to target rate if needed.
                if sr != self.sample_rate:
                    wav = AF.resample(wav, sr, self.sample_rate)
                # Collapse to mono.
                wav = wav.mean(dim=0, keepdim=True)
                if wav.shape[1] >= min_length:
                    return wav
            except Exception:
                continue
        return None

    def _mix_at_snr(
        self,
        signal:    torch.Tensor,
        noise:     torch.Tensor,
        snr_range: tuple,
    ) -> torch.Tensor:
        """
        Mix signal with noise at a random SNR drawn from snr_range (in dB).

        SNR_dB = 10 * log10(P_signal / P_noise)
        => noise_scale = sqrt(P_signal / (10^(SNR/10) * P_noise))

        The noise is tiled or cropped to match the signal length, then
        a random start offset is chosen to prevent the same noise segment
        from always appearing at the same position.

        Args:
            signal:    Clean speech [1, T].
            noise:     Noise waveform [1, T_noise] (any length >= 1 sample).
            snr_range: (min_snr_db, max_snr_db).

        Returns:
            Noisy mixture [1, T].
        """
        sig_len = signal.shape[1]

        # Tile noise to be at least as long as the signal.
        if noise.shape[1] < sig_len:
            repeats = math.ceil(sig_len / noise.shape[1])
            noise   = noise.repeat(1, repeats)

        # Crop a random segment of the noise.
        start = random.randint(0, noise.shape[1] - sig_len)
        noise = noise[:, start : start + sig_len]

        # Compute scale factor to achieve the target SNR.
        snr_db    = random.uniform(*snr_range)
        p_signal  = signal.pow(2).mean().clamp(min=1e-9)
        p_noise   = noise.pow(2).mean().clamp(min=1e-9)
        scale     = torch.sqrt(p_signal / (10 ** (snr_db / 10) * p_noise))

        return signal + scale * noise

    # ------------------------------------------------------------------
    # Public augmentation methods
    # ------------------------------------------------------------------

    def volume_perturbation(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Scale the amplitude by a random factor in volume_range.

        This simulates microphone gain differences and recording level
        variation — common in real-world short-utterance scenarios.
        """
        factor = random.uniform(*self.volume_range)
        return wav * factor

    def tempo_perturbation(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Perturb speech speed by resampling without changing pitch.

        A tempo factor of 0.9 slows speech by 10%; 1.1 speeds it up by 10%.
        Implemented via torchaudio.functional.resample:
          - Resample from (sample_rate * factor) to sample_rate.
        The output length differs from the input, so we trim or zero-pad
        to restore the original number of samples.

        Note: For 1-2 second clips this changes the effective phoneme rate
        and is a strong regularizer against memorizing specific timing patterns.
        """
        factor  = random.uniform(*self.tempo_range)
        new_sr  = int(self.sample_rate * factor)
        perturb = AF.resample(wav, new_sr, self.sample_rate)

        orig_len = wav.shape[1]
        if perturb.shape[1] >= orig_len:
            # Trim to original length.
            return perturb[:, :orig_len]
        else:
            # Zero-pad to original length.
            pad = orig_len - perturb.shape[1]
            return F.pad(perturb, (0, pad))

    def add_reverb(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Convolve the signal with a random room impulse response (RIR)
        to simulate different acoustic environments (office, hallway, etc.).

        RIR convolution is performed in the frequency domain using torch.fft
        for efficiency. The convolved output is trimmed to the original length
        and normalized to prevent amplitude blow-up from long RIRs.

        If no RIR files are available, returns the original signal unchanged.
        """
        rir = self._load_random_audio(self._rir_files, 1)
        if rir is None:
            return wav

        # Normalize RIR to unit peak amplitude.
        rir = rir / (rir.abs().max() + 1e-9)

        sig_len = wav.shape[1]
        rir_len = rir.shape[1]
        fft_len = sig_len + rir_len - 1  # full linear convolution length

        # Compute full linear convolution via frequency-domain multiplication.
        sig_fft = torch.fft.rfft(wav, n=fft_len)
        rir_fft = torch.fft.rfft(rir, n=fft_len)
        out     = torch.fft.irfft(sig_fft * rir_fft, n=fft_len)

        # Trim to original signal length (drop the convolution tail).
        out = out[:, :sig_len]

        # Normalize the output to prevent large amplitude excursions.
        peak = out.abs().max()
        if peak > 1e-9:
            out = out / peak

        return out

    def add_noise(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Add a randomly chosen MUSAN noise type at a random SNR:
          - 'noise'  : environmental background sounds
          - 'music'  : music signals
          - 'babble' : overlapping speech (simulates crowded environments)

        The SNR ranges differ per type to match typical real-world conditions
        (background noise is usually quieter relative to speech than babble).
        If MUSAN files are not available, returns the original signal.
        """
        choice = random.choice(["noise", "music", "babble"])

        if choice == "noise":
            noise_wav = self._load_random_audio(self._noise_files, wav.shape[1])
            if noise_wav is not None:
                return self._mix_at_snr(wav, noise_wav, self.snr_range_noise)

        elif choice == "music":
            noise_wav = self._load_random_audio(self._music_files, wav.shape[1])
            if noise_wav is not None:
                return self._mix_at_snr(wav, noise_wav, self.snr_range_music)

        else:  # babble
            noise_wav = self._load_random_audio(self._babble_files, wav.shape[1])
            if noise_wav is not None:
                return self._mix_at_snr(wav, noise_wav, self.snr_range_babble)

        return wav

    def __call__(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Apply the full augmentation pipeline to a mono waveform.

        Each augmentation is applied independently with its own probability.
        The application order is:
          volume → tempo → reverb → noise

        Reverb is applied before noise because in a real room, the speech
        reverberates and then encounters background noise — not the other way.

        Args:
            wav: Mono waveform [1, T] at self.sample_rate, dtype float32.

        Returns:
            Augmented waveform [1, T], same shape as input.
        """
        if random.random() < self.volume_prob:
            wav = self.volume_perturbation(wav)

        if random.random() < self.tempo_prob:
            wav = self.tempo_perturbation(wav)

        if random.random() < self.reverb_prob:
            wav = self.add_reverb(wav)

        if random.random() < self.noise_prob:
            wav = self.add_noise(wav)

        return wav
