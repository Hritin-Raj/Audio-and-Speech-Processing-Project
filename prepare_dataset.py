"""
prepare_dataset.py
------------------
Scans the VoxCeleb1 directory, segments audio into short clips, assigns
speaker labels, and writes train/validation/test CSV manifests used by
dataset.py during training and evaluation.

What this script produces in data/manifests/:
  train_manifest.csv   — training utterances (90% of dev speakers)
  val_manifest.csv     — validation utterances (10% of dev speakers)
  eval_manifest.csv    — evaluation utterances (all unique utterances in trials)
  veri_test2.txt       — official trial pairs (downloaded by download_dataset.py)
  speaker_map.csv      — speaker_id to integer label mapping

CSV manifest format:
    path            speaker_id  speaker_label  duration
    data/vox1/...   id10001     0              4.52

Notes:
  - This script does NOT physically chop the audio files. Instead, it
    records the full utterance paths in the manifest. The actual random
    cropping to 1-2 seconds is done on-the-fly in VoxCelebTrainDataset.
    This avoids the large disk space cost of pre-segmented copies.
  - Utterances shorter than MIN_DURATION_SEC (0.1 sec) are discarded since
    they cannot reliably produce a 1-second crop.

Usage:
    python prepare_dataset.py [--vox1-root data/voxceleb1]
                              [--manifest-dir data/manifests]
                              [--val-fraction 0.1]
                              [--min-duration 0.8]
                              [--use-librispeech data/librispeech]
"""

import argparse
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torchaudio
import librosa


# ===========================================================================
# Utilities
# ===========================================================================


def get_audio_duration(path: str) -> float:
    """
    Return the duration of a .wav or .flac file in seconds without loading
    the full waveform. Uses torchaudio metadata for efficiency.
    """
    # try:
    #     info = torchaudio.info(path)
    #     return info.num_frames / info.sample_rate
    # except Exception:
    #     return 0.0

    try:
        info = torchaudio.info(path)
        dur = info.num_frames / info.sample_rate
        if dur > 0:
            return dur
    except:
        pass

    try:
        return librosa.get_duration(path=path)
    except:
        return 0.0


def scan_voxceleb1(root: Path) -> List[Tuple[str, str]]:
    """
    Scan VoxCeleb1 directory tree and return a list of (path, speaker_id) tuples.

    Expected directory layout:
        root/
          wav/
            id10001/      <- speaker_id
              video_id/   <- segment group
                00001.wav
                00002.wav
            ...

    Args:
        root: Path to VoxCeleb1 root directory.

    Returns:
        List of (absolute_path_str, speaker_id_str) tuples.
    """
    wav_root = root / "wav"
    if not wav_root.exists():
        raise FileNotFoundError(
            f"Expected VoxCeleb1 wav directory at: {wav_root}\n"
            "Please download VoxCeleb1 and place it at the configured path.\n"
            "See instructions printed by: python download_dataset.py"
        )

    entries = []
    for speaker_dir in sorted(wav_root.iterdir()):
        if not speaker_dir.is_dir():
            continue
        speaker_id = speaker_dir.name
        if not speaker_id.startswith("id"):
            continue
        for utt_dir in sorted(speaker_dir.iterdir()):
            if not utt_dir.is_dir():
                continue
            for wav_file in sorted(utt_dir.glob("*.wav")):
                entries.append((str(wav_file), speaker_id))

    return entries


def scan_librispeech(root: Path) -> List[Tuple[str, str]]:
    """
    Scan a LibriSpeech directory and return (path, speaker_id) tuples.

    Expected layout after torchaudio.datasets.LIBRISPEECH download:
        root/
          LibriSpeech/
            train-clean-100/    <- split directory (one or more splits)
              84/               <- speaker_id (numeric, e.g. 84, 174, ...)
                121123/         <- chapter_id
                  84-121123-0000.flac
                  84-121123-0001.flac
                  ...

    The speaker IDs are prefixed with "ls_" to avoid collisions if multiple
    datasets are ever combined (e.g., "ls_84" instead of "84").

    Args:
        root: Directory passed to torchaudio.datasets.LIBRISPEECH as 'root'.
              LibriSpeech data is expected at root/LibriSpeech/<split>/...

    Returns:
        List of (absolute_path_str, speaker_id_str) tuples for all .flac files.
    """
    lib_root = root / "LibriSpeech"

    if not lib_root.exists():
        raise FileNotFoundError(
            f"\nLibriSpeech directory not found at: {lib_root}\n\n"
            "Download it first by running this Python snippet:\n\n"
            "    import torchaudio, os\n"
            f"    os.makedirs('{root}', exist_ok=True)\n"
            f"    torchaudio.datasets.LIBRISPEECH(\n"
            f"        root='{root}', url='train-clean-100', download=True)\n\n"
            "Or run:  python download_dataset.py --use-librispeech\n"
        )

    entries = []
    for split_dir in sorted(lib_root.iterdir()):
        if not split_dir.is_dir():
            continue
        for spk_dir in sorted(split_dir.iterdir()):
            if not spk_dir.is_dir():
                continue
            speaker_id = f"ls_{spk_dir.name}"
            for chap_dir in sorted(spk_dir.iterdir()):
                if not chap_dir.is_dir():
                    continue
                for flac_file in sorted(chap_dir.glob("*.flac")):
                    entries.append((str(flac_file), speaker_id))

    if not entries:
        raise RuntimeError(
            f"No .flac files found inside: {lib_root}\n"
            "Make sure the download completed successfully and the directory "
            "contains speaker subdirectories with .flac files."
        )

    return entries


def build_speaker_map(speaker_ids: List[str]) -> Dict[str, int]:
    """
    Map each unique speaker ID string to a contiguous integer label
    (required by the AAM-Softmax classification head).

    Args:
        speaker_ids: List of speaker ID strings (possibly with duplicates).

    Returns:
        Dict mapping speaker_id -> integer label (0-indexed).
    """
    unique = sorted(set(speaker_ids))
    return {spk: idx for idx, spk in enumerate(unique)}


# ===========================================================================
# Main preparation logic
# ===========================================================================


def prepare(
    vox1_root:        Path,
    manifest_dir:     Path,
    val_fraction:     float = 0.1,
    min_duration_sec: float = 0.1,
    librispeech_root: Path  = None,
    seed:             int   = 42,
) -> None:
    """
    Full dataset preparation pipeline.

    Steps:
      1. Scan audio files and their speaker IDs.
      2. Filter out utterances that are too short.
      3. Assign integer speaker labels.
      4. Split speakers into train (90%) and validation (10%) groups.
         Splitting by speaker (not by utterance) is essential to avoid
         data leakage: the model must not see the same speaker during both
         training and validation.
      5. Write train and validation CSV manifests.
      6. Write a speaker label map CSV.

    Args:
        vox1_root:        Root directory of VoxCeleb1.
        manifest_dir:     Directory to write manifest files.
        val_fraction:     Fraction of speakers reserved for validation.
        min_duration_sec: Minimum utterance duration to include.
        librispeech_root: If set, use LibriSpeech instead of VoxCeleb1.
        seed:             Random seed for reproducible train/val split.
    """
    random.seed(seed)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------
    # Step 1: Scan audio files.
    #
    # If --use-librispeech was passed, librispeech_root is not None.
    # We ALWAYS respect this flag — we never fall back to VoxCeleb1.
    # The old code checked librispeech_root.exists() which silently fell
    # through to VoxCeleb1 when the LibriSpeech path had not been created
    # yet, causing the "Expected VoxCeleb1 wav directory" error.
    # ----------------------------------------------------------------
    if librispeech_root is not None:
        print(f"[INFO] Using LibriSpeech from: {librispeech_root}")
        entries = scan_librispeech(librispeech_root)
    else:
        print(f"[INFO] Scanning VoxCeleb1 from: {vox1_root}")
        entries = scan_voxceleb1(vox1_root)

    print(f"[INFO] Found {len(entries):,} audio files. Checking durations...")

    # ----------------------------------------------------------------
    # Step 2: Filter short utterances and collect metadata.
    # ----------------------------------------------------------------
    records = []
    skipped = 0
    for path, speaker_id in entries:
        dur = get_audio_duration(path)
        if dur < min_duration_sec:
            skipped += 1
            continue
        records.append({
            "path":       path,
            "speaker_id": speaker_id,
            "duration":   round(dur, 3),
        })

    print(
        f"[INFO] Retained {len(records):,} utterances "
        f"(skipped {skipped:,} shorter than {min_duration_sec:.1f} sec)."
    )

    # ----------------------------------------------------------------
    # Step 3: Build speaker label map.
    # ----------------------------------------------------------------
    speaker_ids = [r["speaker_id"] for r in records]
    speaker_map = build_speaker_map(speaker_ids)

    for r in records:
        r["speaker_label"] = speaker_map[r["speaker_id"]]

    # Save speaker map for reference.
    spk_map_df = pd.DataFrame(
        [(k, v) for k, v in speaker_map.items()],
        columns=["speaker_id", "speaker_label"],
    )
    spk_map_path = manifest_dir / "speaker_map.csv"
    spk_map_df.to_csv(spk_map_path, index=False)
    print(
        f"[INFO] {len(speaker_map):,} speakers. "
        f"Speaker map saved to: {spk_map_path}"
    )

    # ----------------------------------------------------------------
    # Step 4: Split utterances per-speaker into train and validation.
    #
    # IMPORTANT: We split at the *utterance* level (not the speaker level).
    # Each speaker contributes ~90 % of their utterances to training and
    # ~10 % to validation.  This guarantees that:
    #   a) All N speakers appear in both the train and val manifests.
    #   b) The speaker_label values in train are the full contiguous set
    #      0 … N-1, so AAM-Softmax (initialised with num_classes=N) never
    #      receives an out-of-range label (the CUDA index-OOB crash that
    #      occurs when speakers are split by identity rather than utterance).
    #   c) The validation loss is meaningful because it measures the model's
    #      performance on unseen utterances from the *same* speaker pool that
    #      the classifier head was trained on.
    # ----------------------------------------------------------------
    df = pd.DataFrame(records)

    train_rows: list = []
    val_rows:   list = []

    for _, spk_df in df.groupby("speaker_id"):
        # Deterministic shuffle per speaker using the global seed.
        shuffled = spk_df.sample(frac=1, random_state=seed).reset_index(drop=True)
        n_val_utts = max(1, int(len(shuffled) * val_fraction))
        val_rows.append(shuffled.iloc[:n_val_utts])
        train_rows.append(shuffled.iloc[n_val_utts:])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    val_df   = pd.concat(val_rows).reset_index(drop=True)

    print(
        f"[INFO] Utterance split: {len(train_df):,} train, "
        f"{len(val_df):,} val  ({len(speaker_map):,} speakers in both sets)."
    )

    # ----------------------------------------------------------------
    # Step 5: Write CSVs.
    # ----------------------------------------------------------------

    train_path = manifest_dir / "train_manifest.csv"
    val_path   = manifest_dir / "val_manifest.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(  val_path,   index=False)

    print(f"[OK] Train manifest: {train_path}  ({len(train_df):,} utterances)")
    print(f"[OK] Val   manifest: {val_path}    ({len(val_df):,} utterances)")

    # ----------------------------------------------------------------
    # Step 6: Build evaluation trial pairs.
    #
    # If the official VoxCeleb1 trial file exists, use it (VoxCeleb1 mode).
    # Otherwise (LibriSpeech or any other dataset), auto-generate trial pairs
    # from the validation split speakers.
    # ----------------------------------------------------------------
    official_trial = manifest_dir / "veri_test2.txt"
    if official_trial.exists() and librispeech_root is None:
        _build_eval_manifest_voxceleb(manifest_dir, df, vox1_root)
    else:
        _generate_trial_pairs(manifest_dir, val_df, n_pairs=10000, seed=seed)

    # ----------------------------------------------------------------
    # Step 7: Print dataset statistics.
    # ----------------------------------------------------------------
    _print_stats(train_df, val_df)


def _build_eval_manifest_voxceleb(
    manifest_dir: Path,
    full_df:      "pd.DataFrame",
    vox1_root:    Path,
) -> None:
    """
    Build an evaluation manifest from the official VoxCeleb1 trial file.
    Used only when veri_test2.txt is present (VoxCeleb1 path).
    """
    trial_file = manifest_dir / "veri_test2.txt"

    trial_paths = set()
    with open(trial_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                trial_paths.add(parts[1])
                trial_paths.add(parts[2])

    # Build path → row map from the full DataFrame.
    path_to_row = {}
    for _, row in full_df.iterrows():
        try:
            rel = Path(row["path"]).relative_to(vox1_root / "wav").as_posix()
            path_to_row[rel] = row
        except ValueError:
            pass

    eval_records = []
    for rel_path in sorted(trial_paths):
        abs_path = str(vox1_root / "wav" / rel_path)
        spk      = rel_path.split("/")[0]
        row      = path_to_row.get(rel_path)
        lbl      = int(row["speaker_label"]) if row is not None else -1
        eval_records.append({
            "path":          abs_path,
            "speaker_id":    spk,
            "speaker_label": lbl,
            "duration":      get_audio_duration(abs_path),
        })

    eval_df   = pd.DataFrame(eval_records)
    eval_path = manifest_dir / "eval_manifest.csv"
    eval_df.to_csv(eval_path, index=False)
    print(
        f"[OK] Eval manifest (VoxCeleb1): {eval_path}  "
        f"({len(eval_df):,} unique utterances)"
    )


def _generate_trial_pairs(
    manifest_dir: Path,
    val_df:       "pd.DataFrame",
    n_pairs:      int = 10000,
    seed:         int = 42,
) -> None:
    """
    Auto-generate balanced evaluation trial pairs from the validation split.

    Used when no official trial file is available (e.g., LibriSpeech).
    Produces n_pairs // 2 genuine pairs (same speaker) and n_pairs // 2
    impostor pairs (different speakers). Uses absolute paths so evaluate.py
    does not need to know any dataset-specific root directory.

    Genuine pair  → label 1
    Impostor pair → label 0

    The generated file is saved as:
        manifest_dir/generated_trials.txt

    Format (absolute paths, compatible with evaluate.py --trial-file):
        <label> <abs_path1> <abs_path2>

    Args:
        manifest_dir: Where to write the trial file.
        val_df:       Validation manifest DataFrame.
        n_pairs:      Total number of pairs to generate (half genuine, half impostor).
        seed:         Random seed for reproducibility.
    """
    random.seed(seed)

    # Group utterances by speaker.
    spk_to_utts: Dict[str, List[str]] = {}
    for _, row in val_df.iterrows():
        spk = str(row["speaker_id"])
        spk_to_utts.setdefault(spk, []).append(str(row["path"]))

    # Only keep speakers with at least 2 utterances (needed for genuine pairs).
    eligible_spks = [s for s, utts in spk_to_utts.items() if len(utts) >= 2]
    all_spks      = list(spk_to_utts.keys())

    if len(eligible_spks) < 2:
        print(
            "[WARNING] Not enough speakers with multiple utterances to generate "
            "meaningful trial pairs. Using all utterances."
        )
        eligible_spks = all_spks

    n_each  = n_pairs // 2
    trials  = []

    # Generate genuine pairs (same speaker, different utterances).
    for _ in range(n_each):
        spk   = random.choice(eligible_spks)
        utts  = spk_to_utts[spk]
        p1, p2 = random.sample(utts, 2)
        trials.append(f"1 {p1} {p2}")

    # Generate impostor pairs (different speakers).
    for _ in range(n_each):
        spk1, spk2 = random.sample(all_spks, 2)
        p1 = random.choice(spk_to_utts[spk1])
        p2 = random.choice(spk_to_utts[spk2])
        trials.append(f"0 {p1} {p2}")

    random.shuffle(trials)

    trial_path = manifest_dir / "generated_trials.txt"
    with open(trial_path, "w") as f:
        f.write("\n".join(trials) + "\n")

    print(
        f"[OK] Generated {len(trials):,} trial pairs "
        f"({n_each:,} genuine + {n_each:,} impostor)\n"
        f"     Saved to: {trial_path}\n"
        f"     Use this with: python evaluate.py "
        f"--trial-file {trial_path} --absolute-paths"
    )


def _print_stats(train_df: "pd.DataFrame", val_df: "pd.DataFrame") -> None:
    """Print a summary of dataset statistics."""
    print("\n--- Dataset Statistics ---")
    for name, df in [("Train", train_df), ("Validation", val_df)]:
        n_spk  = df["speaker_id"].nunique()
        n_utt  = len(df)
        mean_d = df["duration"].mean()
        total  = df["duration"].sum() / 3600
        print(
            f"  {name:12s}: {n_spk:4d} speakers, "
            f"{n_utt:7,d} utterances, "
            f"mean {mean_d:.2f}s, "
            f"total {total:.1f}h"
        )
    print()


# ===========================================================================
# Main entry point
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare VoxCeleb1 CSV manifests for short-duration "
                    "speaker verification fine-tuning."
    )
    parser.add_argument(
        "--vox1-root",
        type=str,
        default="data/voxceleb1",
        help="Root directory of the VoxCeleb1 dataset. Default: data/voxceleb1",
    )
    parser.add_argument(
        "--manifest-dir",
        type=str,
        default="data/manifests",
        help="Directory to write manifest CSV files. Default: data/manifests",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of speakers to reserve for validation (0.1 = 10%%).",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=0.1,
        help="Minimum utterance duration in seconds (shorter clips are discarded).",
    )
    parser.add_argument(
        "--use-librispeech",
        type=str,
        default=None,
        metavar="PATH",
        help="Use LibriSpeech instead of VoxCeleb1 (provide LibriSpeech root path).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the train/val speaker split.",
    )
    args = parser.parse_args()

    librispeech_root = Path(args.use_librispeech) if args.use_librispeech else None

    prepare(
        vox1_root        = Path(args.vox1_root),
        manifest_dir     = Path(args.manifest_dir),
        val_fraction     = args.val_fraction,
        min_duration_sec = args.min_duration,
        librispeech_root = librispeech_root,
        seed             = args.seed,
    )

    print("=== Preparation complete. ===")
    print("Next step: python train.py")


if __name__ == "__main__":
    main()
