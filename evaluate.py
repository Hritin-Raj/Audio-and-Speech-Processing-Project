"""
evaluate.py
-----------
Evaluation script that computes Equal Error Rate (EER) and minimum
Detection Cost Function (MinDCF) on the standard VoxCeleb1 trial pairs.

How evaluation works:
  1. Load the fine-tuned ECAPA-TDNN model from the best checkpoint.
  2. Pre-extract speaker embeddings for all unique utterances referenced
     in the trial file. Each embedding is 192-dimensional and L2-normalized.
  3. For each trial pair (label, path1, path2), compute the cosine similarity
     between embedding1 and embedding2 as the verification score.
  4. Compute EER: the threshold at which false accept rate = false reject rate.
  5. Compute MinDCF: weighted cost metric balancing false alarms and misses.

EER and MinDCF interpretation:
  - Lower EER = better. A random system has EER = 50%.
  - ECAPA-TDNN from the paper: ~1.0% EER on full-length VoxCeleb1 utterances.
  - For 1-2 second clips, EER will be higher (roughly 3-6% before fine-tuning,
    and improved toward 2-4% after fine-tuning, depending on conditions).

Usage:
    python evaluate.py [--checkpoint checkpoints/best_model.pt]
                       [--trial-file data/manifests/veri_test2.txt]
                       [--vox1-root data/voxceleb1]
                       [--max-sec 4.0]  (max utterance length for embedding)

Outputs:
    Prints EER and MinDCF to console.
    Saves score file to checkpoints/scores.txt for further analysis.
    Saves ROC curve plot to checkpoints/roc_curve.png.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (safe for servers without a display)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import Config
from model import ECAPA_TDNN
from dataset import load_waveform, extract_mfcc


# ===========================================================================
# Embedding extraction
# ===========================================================================


def extract_embeddings_from_paths(
    model:        ECAPA_TDNN,
    paths:        List[str],
    device:       str,
    sample_rate:  int,
    n_mfcc:       int,
    max_samples:  int,
    min_samples:  int,
) -> Dict[str, torch.Tensor]:
    """
    Extract L2-normalized speaker embeddings for a list of audio file paths.

    For efficiency, each unique path is processed only once. The embeddings
    are cached in a dictionary keyed by the relative trial path (as it appears
    in the trial file, e.g. 'id10270/x6uYqmx31kE/00001.wav').

    Args:
        model:        Fine-tuned ECAPA_TDNN in eval mode.
        paths:        List of absolute audio file paths.
        device:       Torch device string.
        sample_rate:  Target sample rate.
        n_mfcc:       Number of MFCC coefficients.
        max_samples:  Maximum number of audio samples to process.
        min_samples:  Minimum number of audio samples (pad if shorter).

    Returns:
        Dict mapping absolute path string → 192-dim embedding tensor (CPU).
    """
    model.eval()
    embeddings: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for path in tqdm(paths, desc="Extracting embeddings", unit="utt"):
            if path in embeddings:
                continue

            try:
                wav = load_waveform(path, sample_rate)
            except Exception as exc:
                print(f"[WARNING] Could not load {path}: {exc}. Using zeros.")
                emb = torch.zeros(1, 192)
                embeddings[path] = emb
                continue

            # Trim to max length.
            if wav.shape[1] > max_samples:
                wav = wav[:, :max_samples]

            # Pad to min length.
            if wav.shape[1] < min_samples:
                wav = F.pad(wav, (0, min_samples - wav.shape[1]))

            # Extract MFCCs.
            features = extract_mfcc(wav, sample_rate, n_mfcc)
            features = features.unsqueeze(0).to(device)   # [1, n_mfcc, T]

            # Forward pass → embedding → L2 normalize.
            emb = model(features)                          # [1, 192]
            emb = F.normalize(emb, p=2, dim=1)            # unit norm
            embeddings[path] = emb.cpu()

    return embeddings


# ===========================================================================
# Evaluation metrics
# ===========================================================================


def compute_eer(
    scores: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute the Equal Error Rate (EER) from cosine similarity scores and
    binary labels.

    EER is the operating point where:
        False Accept Rate (FAR) == False Reject Rate (FRR)

    FAR(t)  = number of impostor pairs with score >= t / total impostors
    FRR(t)  = number of genuine pairs with score <  t / total genuines

    The EER is found by linear interpolation between the two adjacent
    thresholds where FAR and FRR cross.

    Args:
        scores: Cosine similarity scores [N]. Higher = more similar.
        labels: Binary labels [N]. 1 = same speaker, 0 = different.

    Returns:
        eer      (float): Equal Error Rate in percent.
        threshold (float): Cosine similarity threshold at EER.
    """
    genuine_scores  = scores[labels == 1]
    impostor_scores = scores[labels == 0]

    # Sweep thresholds from min to max score.
    thresholds = np.linspace(scores.min(), scores.max(), num=1000)

    far_values = np.array([
        np.mean(impostor_scores >= t) for t in thresholds
    ])
    frr_values = np.array([
        np.mean(genuine_scores < t)   for t in thresholds
    ])

    # Find the crossing point where FAR transitions from above to below FRR.
    abs_diff = np.abs(far_values - frr_values)
    idx      = np.argmin(abs_diff)

    eer       = (far_values[idx] + frr_values[idx]) / 2.0 * 100.0  # percent
    threshold = thresholds[idx]

    return eer, threshold


def compute_min_dcf(
    scores:       np.ndarray,
    labels:       np.ndarray,
    p_target:     float = 0.01,
    c_miss:       float = 1.0,
    c_false_alarm: float = 1.0,
) -> float:
    """
    Compute the minimum normalized Detection Cost Function (MinDCF).

    DCF(t) = C_miss * P_miss(t) * P_target + C_fa * P_fa(t) * (1 - P_target)

    where P_miss(t) = FRR(t) and P_fa(t) = FAR(t).

    The normalized DCF divides by the default cost of always accepting
    or always rejecting (whichever is smaller).

    Args:
        scores:        Cosine similarity scores [N].
        labels:        Binary labels [N].
        p_target:      Prior probability of a genuine trial (0.01 per paper).
        c_miss:        Cost of a miss (false rejection). Default 1.0.
        c_false_alarm: Cost of a false alarm (false accept). Default 1.0.

    Returns:
        MinDCF (float): Minimum normalized detection cost. Lower is better.
    """
    genuine_scores  = scores[labels == 1]
    impostor_scores = scores[labels == 0]

    thresholds = np.linspace(scores.min(), scores.max(), num=1000)

    min_dcf = float("inf")
    for t in thresholds:
        p_miss = np.mean(genuine_scores < t)       # false rejection rate
        p_fa   = np.mean(impostor_scores >= t)     # false alarm rate

        dcf = c_miss * p_miss * p_target + c_false_alarm * p_fa * (1 - p_target)

        # Normalize by the cost of the trivially optimal single-decision system.
        norm = min(
            c_miss * p_target,
            c_false_alarm * (1 - p_target)
        )
        dcf_norm = dcf / norm if norm > 0 else dcf

        if dcf_norm < min_dcf:
            min_dcf = dcf_norm

    return min_dcf


def plot_roc_curve(
    scores:    np.ndarray,
    labels:    np.ndarray,
    save_path: str,
    eer:       float,
) -> None:
    """
    Plot the ROC (DET) curve and save it as a PNG.

    The x-axis is the False Alarm Rate (FAR) and y-axis is the False
    Rejection Rate (FRR), on a linear scale. The EER point is marked.

    Args:
        scores:    Cosine similarity scores [N].
        labels:    Binary labels [N].
        save_path: Path to save the PNG image.
        eer:       Pre-computed EER (percent) to annotate on the plot.
    """
    genuine_scores  = scores[labels == 1]
    impostor_scores = scores[labels == 0]

    thresholds = np.linspace(scores.min(), scores.max(), num=1000)
    far_values = [np.mean(impostor_scores >= t) for t in thresholds]
    frr_values = [np.mean(genuine_scores < t)   for t in thresholds]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(far_values, frr_values, color="steelblue", linewidth=2, label="DET curve")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random baseline")

    # Mark EER point (on the diagonal where FAR ≈ FRR).
    ax.scatter([eer / 100], [eer / 100], color="red", zorder=5,
               label=f"EER = {eer:.2f}%")

    ax.set_xlabel("False Alarm Rate (FAR)", fontsize=12)
    ax.set_ylabel("False Rejection Rate (FRR)", fontsize=12)
    ax.set_title("Detection Error Trade-off (DET) Curve\n"
                 "ECAPA-TDNN — Short Duration Fine-tuned", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[OK] ROC curve saved to: {save_path}")


# ===========================================================================
# Main evaluation function
# ===========================================================================


def evaluate(
    checkpoint_path: str,
    trial_file:      str,
    cfg:             Config,
    max_sec:         float = 4.0,
    vox1_root:       str   = None,
    absolute_paths:  bool  = False,
) -> None:
    """
    Full evaluation pipeline: load model, extract embeddings, score trials,
    compute EER and MinDCF.

    Supports two trial file formats:
      1. VoxCeleb1 format — relative paths that get prefixed with vox1_root/wav/.
         Example line:  1 id10270/abc/00001.wav id10270/abc/00002.wav
         Use with:      --vox1-root data/voxceleb1

      2. Absolute-path format — paths are already absolute (generated by
         prepare_dataset.py for LibriSpeech or any other dataset).
         Example line:  1 /full/path/to/utt1.flac /full/path/to/utt2.flac
         Use with:      --absolute-paths

    Args:
        checkpoint_path: Path to the model checkpoint (.pt file).
        trial_file:      Path to the trial pairs file.
        cfg:             Config instance.
        max_sec:         Maximum utterance length for embedding extraction.
        vox1_root:       Root directory of VoxCeleb1 (only needed for format 1).
        absolute_paths:  If True, treat paths in the trial file as absolute.
    """
    device      = cfg.DEVICE
    max_samples = int(max_sec * cfg.SAMPLE_RATE)
    min_samples = cfg.SAMPLE_RATE  # at least 1 second

    # ----------------------------------------------------------------
    # Load model from checkpoint.
    # ----------------------------------------------------------------
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run: python train.py  first."
        )

    ckpt = torch.load(checkpoint_path, map_location=device)

    # Read model configuration from the checkpoint.
    ckpt_cfg      = ckpt.get("config", {})
    channels      = ckpt_cfg.get("channels",      cfg.CHANNELS)
    embedding_dim = ckpt_cfg.get("embedding_dim", cfg.EMBEDDING_DIM)
    n_mfcc        = ckpt_cfg.get("n_mfcc",        cfg.N_MFCC)

    model = ECAPA_TDNN(
        input_size    = n_mfcc,
        channels      = channels,
        embedding_dim = embedding_dim,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[OK] Loaded model from: {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")

    # ----------------------------------------------------------------
    # Parse trial file.
    # ----------------------------------------------------------------
    if not os.path.exists(trial_file):
        raise FileNotFoundError(
            f"Trial file not found: {trial_file}\n"
            "Run: python download_dataset.py  to download it."
        )

    labels_list = []
    paths1_list = []
    paths2_list = []

    with open(trial_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            lbl = int(parts[0])

            if absolute_paths:
                # Generated trial file (LibriSpeech etc.): paths are absolute.
                path1 = parts[1]
                path2 = parts[2]
            else:
                # VoxCeleb1 trial file: paths are relative to vox1_root/wav/.
                if vox1_root is None:
                    raise ValueError(
                        "vox1_root must be provided when using a VoxCeleb1 "
                        "trial file (relative paths). Either pass --vox1-root "
                        "or use --absolute-paths for a generated trial file."
                    )
                prefix = Path(vox1_root) / "wav"
                path1  = str(prefix / parts[1])
                path2  = str(prefix / parts[2])

            labels_list.append(lbl)
            paths1_list.append(path1)
            paths2_list.append(path2)

    print(f"[INFO] Trial pairs: {len(labels_list):,} "
          f"({sum(labels_list):,} genuine, {len(labels_list)-sum(labels_list):,} impostor)")

    # ----------------------------------------------------------------
    # Extract embeddings for all unique utterances.
    # ----------------------------------------------------------------
    all_paths = list(set(paths1_list + paths2_list))
    embeddings = extract_embeddings_from_paths(
        model        = model,
        paths        = all_paths,
        device       = device,
        sample_rate  = cfg.SAMPLE_RATE,
        n_mfcc       = n_mfcc,
        max_samples  = max_samples,
        min_samples  = min_samples,
    )

    # ----------------------------------------------------------------
    # Score all trial pairs using cosine similarity.
    # ----------------------------------------------------------------
    print("Scoring trial pairs...")
    scores_list = []

    for path1, path2 in zip(paths1_list, paths2_list):
        emb1 = embeddings[path1]  # [1, 192]
        emb2 = embeddings[path2]  # [1, 192]

        # Cosine similarity: since embeddings are L2-normalized, this is
        # simply the dot product. Range: [-1, +1]. Higher = more similar.
        score = torch.sum(emb1 * emb2).item()
        scores_list.append(score)

    scores = np.array(scores_list)
    labels = np.array(labels_list)

    # ----------------------------------------------------------------
    # Save score file for offline analysis.
    # ----------------------------------------------------------------
    ckpt_dir   = Path(cfg.CHECKPOINT_DIR)
    score_file = str(ckpt_dir / "scores.txt")
    with open(score_file, "w") as f:
        for s, l in zip(scores, labels):
            f.write(f"{l} {s:.6f}\n")
    print(f"[OK] Scores saved to: {score_file}")

    # ----------------------------------------------------------------
    # Compute EER and MinDCF.
    # ----------------------------------------------------------------
    eer, eer_threshold = compute_eer(scores, labels)
    min_dcf            = compute_min_dcf(scores, labels, p_target=0.01)

    # ----------------------------------------------------------------
    # Plot ROC / DET curve.
    # ----------------------------------------------------------------
    roc_path = str(ckpt_dir / "roc_curve.png")
    plot_roc_curve(scores, labels, roc_path, eer)

    # ----------------------------------------------------------------
    # Print results.
    # ----------------------------------------------------------------
    print(f"\n{'='*50}")
    print(f"  ECAPA-TDNN Evaluation Results")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Max utterance length: {max_sec:.1f} sec")
    print(f"{'='*50}")
    print(f"  EER:     {eer:.4f}%")
    print(f"  MinDCF:  {min_dcf:.4f}")
    print(f"  EER threshold: {eer_threshold:.4f} (cosine similarity)")
    print(f"{'='*50}\n")

    # Print interpretation guide.
    _print_interpretation(eer)


def _print_interpretation(eer: float) -> None:
    """Print a plain-language interpretation of the EER result."""
    print("Interpretation:")
    print(f"  EER = {eer:.2f}% means that at the optimal threshold,")
    print(f"  {eer:.2f}% of genuine speaker pairs are incorrectly REJECTED, AND")
    print(f"  {eer:.2f}% of impostor pairs are incorrectly ACCEPTED.")
    print()
    if eer < 2.0:
        print("  EXCELLENT — competitive with state-of-the-art on long utterances.")
    elif eer < 5.0:
        print("  GOOD — strong performance for short-duration speaker verification.")
    elif eer < 10.0:
        print("  ACCEPTABLE — typical for 1-2 second clips without fine-tuning.")
    else:
        print("  HIGH ERROR — consider more training epochs or stronger augmentation.")


# ===========================================================================
# Entry point
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned ECAPA-TDNN on speaker verification trial pairs.\n\n"
                    "VoxCeleb1 mode (relative paths):\n"
                    "  python evaluate.py --vox1-root data/voxceleb1\n\n"
                    "LibriSpeech / generated trial mode (absolute paths):\n"
                    "  python evaluate.py --trial-file data/manifests/generated_trials.txt "
                    "--absolute-paths",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to the model checkpoint file. "
             "Defaults to <CHECKPOINT_DIR>/best_model.pt from config.py "
             "so that the Google Drive path set by the Colab setup cell is "
             "used automatically when --checkpoint is not supplied.",
    )
    parser.add_argument(
        "--trial-file",
        type=str,
        default=None,
        help="Path to the trial pairs file. "
             "Defaults to data/manifests/generated_trials.txt if --absolute-paths "
             "is set, otherwise data/manifests/veri_test2.txt.",
    )
    parser.add_argument(
        "--vox1-root",
        type=str,
        default=None,
        help="Root directory of the VoxCeleb1 dataset. "
             "Required when using the official veri_test2.txt trial file "
             "(relative path format). Not needed for --absolute-paths mode.",
    )
    parser.add_argument(
        "--absolute-paths",
        action="store_true",
        default=False,
        help="Treat paths in the trial file as absolute. "
             "Use this with the generated_trials.txt file produced by "
             "prepare_dataset.py when using LibriSpeech or other datasets.",
    )
    parser.add_argument(
        "--max-sec",
        type=float,
        default=4.0,
        help="Maximum utterance length in seconds for embedding extraction. "
             "Use 1.0 or 2.0 to evaluate specifically on short clips.",
    )
    args = parser.parse_args()

    cfg = Config()

    # Resolve checkpoint path: if not supplied on the command line, use
    # <CHECKPOINT_DIR>/best_model.pt from config.py.  This allows the Drive
    # path configured by the Colab setup cell (Cell 1.5) to be picked up
    # automatically without having to pass --checkpoint every time.
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pt")

    # Set sensible default trial file based on mode.
    trial_file = args.trial_file
    if trial_file is None:
        if args.absolute_paths:
            trial_file = "data/manifests/generated_trials.txt"
        else:
            trial_file = "data/manifests/veri_test2.txt"

    evaluate(
        checkpoint_path = checkpoint_path,
        trial_file      = trial_file,
        cfg             = cfg,
        max_sec         = args.max_sec,
        vox1_root       = args.vox1_root,
        absolute_paths  = args.absolute_paths,
    )


if __name__ == "__main__":
    main()
