"""
verify.py
---------
Inference script: determine whether two audio files belong to the same speaker.

This is the final end-to-end demonstration of the trained system. Given two
audio files (each 1-2 seconds long), it:
  1. Loads both audio files.
  2. Extracts 80-dim MFCCs from each.
  3. Passes each through the fine-tuned ECAPA-TDNN to get a 192-dim embedding.
  4. Computes the cosine similarity between the two embeddings.
  5. Compares the similarity to a threshold and outputs ACCEPT or REJECT.

The threshold is the EER operating point determined during evaluation
(see evaluate.py). A default of 0.25 is a reasonable starting point for
VoxCeleb1-fine-tuned models on short utterances, but you should set this
to the EER threshold reported by evaluate.py for your specific checkpoint.

Usage:
    # Basic comparison of two audio files:
    python verify.py audio1.wav audio2.wav

    # With a specific checkpoint and custom threshold:
    python verify.py audio1.wav audio2.wav \
        --checkpoint checkpoints/best_model.pt \
        --threshold 0.30

    # Batch mode: verify multiple pairs from a text file:
    python verify.py --pairs-file trial_pairs.txt \
        --checkpoint checkpoints/best_model.pt

    # Demo mode: generate two synthetic clips and verify them:
    python verify.py --demo

Output:
    Prints the cosine similarity score and a SAME SPEAKER / DIFFERENT SPEAKER
    decision with a confidence level.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from config import Config
from model import ECAPA_TDNN
from dataset import load_waveform, extract_mfcc


# ===========================================================================
# Core verification function
# ===========================================================================


def load_model(checkpoint_path: str, cfg: Config) -> tuple:
    """
    Load the fine-tuned ECAPA-TDNN model from a checkpoint.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        cfg:             Config instance.

    Returns:
        (model, n_mfcc, device):
            model   — ECAPA_TDNN in eval mode on the configured device.
            n_mfcc  — Number of MFCC features the model expects.
            device  — Torch device string used.
    """
    device = cfg.DEVICE

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first with: python train.py\n"
            "Or specify a different checkpoint with --checkpoint."
        )

    ckpt = torch.load(checkpoint_path, map_location=device)

    # Read architecture config saved in the checkpoint.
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

    epoch = ckpt.get("epoch", "?")
    phase = ckpt.get("phase", "?")
    print(
        f"[OK] Loaded model from: {checkpoint_path} "
        f"(epoch {epoch}, phase {phase})"
    )

    return model, n_mfcc, device


def extract_embedding(
    model:       ECAPA_TDNN,
    audio_path:  str,
    n_mfcc:      int,
    sample_rate: int,
    device:      str,
    max_sec:     float = 4.0,
) -> torch.Tensor:
    """
    Load an audio file and extract a L2-normalized speaker embedding.

    If the audio is longer than max_sec, the first max_sec of audio is used.
    If it is shorter than 1 second, it is zero-padded.

    Args:
        model:       ECAPA_TDNN model in eval mode.
        audio_path:  Path to the audio file (.wav or .flac).
        n_mfcc:      Number of MFCC features.
        sample_rate: Target sample rate.
        device:      Torch device string.
        max_sec:     Maximum segment length for embedding extraction.

    Returns:
        L2-normalized speaker embedding [192] on CPU.
    """
    max_samples = int(max_sec * sample_rate)
    min_samples = sample_rate  # at least 1 second

    # Load and preprocess audio.
    wav = load_waveform(audio_path, sample_rate)

    if wav.shape[1] > max_samples:
        wav = wav[:, :max_samples]

    if wav.shape[1] < min_samples:
        pad = min_samples - wav.shape[1]
        wav = torch.nn.functional.pad(wav, (0, pad))

    # Extract features.
    features = extract_mfcc(wav, sample_rate, n_mfcc)  # [n_mfcc, T]
    features = features.unsqueeze(0).to(device)          # [1, n_mfcc, T]

    # Forward pass and normalize.
    with torch.no_grad():
        emb = model(features)                            # [1, embedding_dim]
        emb = F.normalize(emb, p=2, dim=1)              # unit norm

    return emb.squeeze(0).cpu()                          # [embedding_dim]


def verify_pair(
    model:       ECAPA_TDNN,
    path1:       str,
    path2:       str,
    threshold:   float,
    n_mfcc:      int,
    sample_rate: int,
    device:      str,
    max_sec:     float = 4.0,
    verbose:     bool  = True,
) -> dict:
    """
    Verify whether two audio files belong to the same speaker.

    Args:
        model:      Fine-tuned ECAPA_TDNN model.
        path1:      Path to the first audio file (enrollment or query 1).
        path2:      Path to the second audio file (enrollment or query 2).
        threshold:  Cosine similarity decision threshold.
                    Score >= threshold → ACCEPT (same speaker).
                    Score <  threshold → REJECT (different speakers).
        n_mfcc:     Number of MFCC features.
        sample_rate: Audio sample rate.
        device:     Torch device string.
        max_sec:    Maximum segment length for embedding extraction.
        verbose:    Whether to print results to stdout.

    Returns:
        Dict with keys:
            'score'     — Cosine similarity in [-1, +1].
            'decision'  — 'SAME SPEAKER' or 'DIFFERENT SPEAKER'.
            'accepted'  — Boolean.
            'confidence' — String describing confidence level.
    """
    emb1 = extract_embedding(model, path1, n_mfcc, sample_rate, device, max_sec)
    emb2 = extract_embedding(model, path2, n_mfcc, sample_rate, device, max_sec)

    # Cosine similarity (both embeddings are already L2-normalized).
    score = torch.dot(emb1, emb2).item()

    accepted = score >= threshold
    decision = "SAME SPEAKER" if accepted else "DIFFERENT SPEAKER"

    # Compute a rough confidence: how far the score is from the threshold,
    # expressed as a fraction of the decision range.
    margin     = abs(score - threshold)
    confidence = _get_confidence(margin)

    if verbose:
        _print_result(path1, path2, score, threshold, decision, confidence)

    return {
        "score":      score,
        "decision":   decision,
        "accepted":   accepted,
        "confidence": confidence,
    }


def _get_confidence(margin: float) -> str:
    """Return a qualitative confidence label based on distance from threshold."""
    if margin > 0.20:
        return "HIGH"
    elif margin > 0.10:
        return "MEDIUM"
    else:
        return "LOW (near decision boundary)"


def _print_result(
    path1:      str,
    path2:      str,
    score:      float,
    threshold:  float,
    decision:   str,
    confidence: str,
) -> None:
    """Print formatted verification result to stdout."""
    print()
    print("=" * 55)
    print("  Speaker Verification Result")
    print("=" * 55)
    print(f"  Audio 1:    {Path(path1).name}")
    print(f"  Audio 2:    {Path(path2).name}")
    print(f"  Similarity: {score:+.4f}  (threshold: {threshold:+.4f})")
    print(f"  Decision:   {decision}")
    print(f"  Confidence: {confidence}")
    print("=" * 55)
    print()


# ===========================================================================
# Batch verification
# ===========================================================================


def verify_from_file(
    model:     ECAPA_TDNN,
    pairs_file: str,
    threshold:  float,
    n_mfcc:     int,
    sample_rate: int,
    device:    str,
    output_file: str = None,
) -> None:
    """
    Verify multiple trial pairs from a text file.

    File format (one pair per line):
        <optional_label> <path1> <path2>
    or just:
        <path1> <path2>

    If labels are provided (0 or 1), accuracy metrics are computed.

    Args:
        model:       ECAPA_TDNN model.
        pairs_file:  Path to the pairs text file.
        threshold:   Decision threshold.
        n_mfcc:      MFCC feature dimension.
        sample_rate: Audio sample rate.
        device:      Torch device.
        output_file: If set, write results to this file.
    """
    pairs  = []
    labels = []
    has_labels = True

    with open(pairs_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                labels.append(int(parts[0]))
                pairs.append((parts[1], parts[2]))
            elif len(parts) == 2:
                has_labels = False
                pairs.append((parts[0], parts[1]))
            else:
                continue

    print(f"[INFO] Verifying {len(pairs)} pairs from '{pairs_file}'...")

    results = []
    correct = 0

    for i, (p1, p2) in enumerate(pairs):
        res = verify_pair(
            model, p1, p2, threshold, n_mfcc, sample_rate, device,
            verbose=False
        )
        results.append(res)

        if has_labels:
            gt       = labels[i]
            pred     = 1 if res["accepted"] else 0
            is_right = (gt == pred)
            if is_right:
                correct += 1
            print(
                f"  Pair {i+1:4d}: score={res['score']:+.4f}  "
                f"decision={res['decision']:17s}  "
                f"label={'GENUINE' if gt==1 else 'IMPOSTOR'}  "
                f"{'CORRECT' if is_right else 'WRONG'}"
            )
        else:
            print(
                f"  Pair {i+1:4d}: score={res['score']:+.4f}  "
                f"decision={res['decision']}"
            )

    if has_labels and results:
        accuracy = correct / len(results) * 100
        print(f"\n  Batch accuracy: {accuracy:.1f}%  ({correct}/{len(results)} correct)")

    if output_file:
        with open(output_file, "w") as f:
            for res in results:
                f.write(f"{res['score']:.6f} {1 if res['accepted'] else 0}\n")
        print(f"[OK] Results saved to: {output_file}")


# ===========================================================================
# Demo mode: test the model on synthetic audio
# ===========================================================================


def run_demo(cfg: Config, checkpoint_path: str, threshold: float) -> None:
    """
    Generate two synthetic 1-second tones and verify them.
    This is purely for testing that the code runs without actual audio files.

    Same-speaker simulation: two clips of the same 220 Hz sine tone.
    Different-speaker simulation: one 220 Hz and one 440 Hz sine tone.
    (These will not produce meaningful speaker verification results since
     they are not real speech, but they confirm the pipeline is functional.)
    """
    import numpy as np
    import tempfile
    import torchaudio

    sr = cfg.SAMPLE_RATE
    t  = np.linspace(0, 1.0, sr, endpoint=False)

    # Create a temporary directory for demo files.
    tmpdir = Path(tempfile.mkdtemp())

    def make_wav(freq: float, path: Path) -> None:
        wav = torch.tensor(
            np.sin(2 * np.pi * freq * t), dtype=torch.float32
        ).unsqueeze(0)  # [1, T]
        torchaudio.save(str(path), wav, sr)

    path_a1 = tmpdir / "speaker_A_clip1.wav"
    path_a2 = tmpdir / "speaker_A_clip2.wav"
    path_b  = tmpdir / "speaker_B_clip1.wav"

    make_wav(220.0, path_a1)
    make_wav(220.0, path_a2)  # same frequency → should score higher
    make_wav(440.0, path_b)   # different → should score lower

    model, n_mfcc, device = load_model(checkpoint_path, cfg)

    print("\n--- Demo: Same-signal pair (expect higher similarity) ---")
    verify_pair(model, str(path_a1), str(path_a2), threshold,
                n_mfcc, sr, device, verbose=True)

    print("--- Demo: Different-signal pair (expect lower similarity) ---")
    verify_pair(model, str(path_a1), str(path_b), threshold,
                n_mfcc, sr, device, verbose=True)

    print("[INFO] Demo complete. Replace demo files with real speech audio.")


# ===========================================================================
# Entry point
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify whether two audio clips belong to the same speaker "
                    "using the fine-tuned ECAPA-TDNN model."
    )
    parser.add_argument(
        "audio1",
        nargs="?",
        type=str,
        default=None,
        help="Path to the first audio file.",
    )
    parser.add_argument(
        "audio2",
        nargs="?",
        type=str,
        default=None,
        help="Path to the second audio file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to the fine-tuned model checkpoint. "
             "Defaults to <CHECKPOINT_DIR>/best_model.pt from config.py "
             "so that the Google Drive path configured by the Colab setup "
             "cell is used automatically when --checkpoint is not supplied.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Cosine similarity threshold. Scores >= threshold are ACCEPTED. "
             "Set this to the EER threshold printed by evaluate.py.",
    )
    parser.add_argument(
        "--max-sec",
        type=float,
        default=2.0,
        help="Maximum audio length to use for embedding extraction (seconds). "
             "Use 1.0 to strictly evaluate on 1-second clips.",
    )
    parser.add_argument(
        "--pairs-file",
        type=str,
        default=None,
        help="Text file with multiple trial pairs (one per line). "
             "Format: [label] path1 path2",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output file for batch verification scores.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in demo mode with synthetic audio (no real audio files needed).",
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

    # ----------------------------------------------------------------
    # Demo mode.
    # ----------------------------------------------------------------
    if args.demo:
        run_demo(cfg, checkpoint_path, args.threshold)
        return

    # ----------------------------------------------------------------
    # Batch verification from a pairs file.
    # ----------------------------------------------------------------
    if args.pairs_file is not None:
        model, n_mfcc, device = load_model(checkpoint_path, cfg)
        verify_from_file(
            model        = model,
            pairs_file   = args.pairs_file,
            threshold    = args.threshold,
            n_mfcc       = n_mfcc,
            sample_rate  = cfg.SAMPLE_RATE,
            device       = device,
            output_file  = args.output_file,
        )
        return

    # ----------------------------------------------------------------
    # Single pair verification.
    # ----------------------------------------------------------------
    if args.audio1 is None or args.audio2 is None:
        parser.print_help()
        print(
            "\nExamples:\n"
            "  python verify.py speaker1.wav speaker2.wav\n"
            "  python verify.py speaker1.wav speaker2.wav --threshold 0.30\n"
            "  python verify.py --demo\n"
        )
        sys.exit(1)

    for path in [args.audio1, args.audio2]:
        if not os.path.exists(path):
            print(f"[ERROR] Audio file not found: {path}")
            sys.exit(1)

    model, n_mfcc, device = load_model(checkpoint_path, cfg)

    verify_pair(
        model       = model,
        path1       = args.audio1,
        path2       = args.audio2,
        threshold   = args.threshold,
        n_mfcc      = n_mfcc,
        sample_rate = cfg.SAMPLE_RATE,
        device      = device,
        max_sec     = args.max_sec,
        verbose     = True,
    )


if __name__ == "__main__":
    main()
