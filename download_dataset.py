"""
download_dataset.py
-------------------
Downloads all freely available datasets and resources needed for this project.
Also downloads and caches the pretrained ECAPA-TDNN model from SpeechBrain.

What this script downloads automatically:
  1. MUSAN noise dataset (~10 GB) — music, noise, speech for augmentation.
     Source: OpenSLR-17 (https://www.openslr.org/17/)

  2. RIR Noises dataset (~1 GB) — Room Impulse Responses for reverb.
     Source: OpenSLR-28 (https://www.openslr.org/28/)

  3. Pretrained ECAPA-TDNN model (SpeechBrain, ~50 MB) — starting checkpoint
     for fine-tuning, already trained on VoxCeleb2.
     Source: HuggingFace (speechbrain/spkrec-ecapa-voxceleb)

  4. VoxCeleb1 trial pairs file (~1 MB) — standard evaluation trial list.
     Source: Oxford VGG group mirror.

What you must download manually (requires free registration):
  5. VoxCeleb1 audio dataset (~40 GB) — the primary training dataset.
     Steps:
       a. Go to https://mm.kaist.ac.kr/datasets/voxceleb/
       b. Register for free access.
       c. Download "VoxCeleb1 Audio" — the .zip file containing the wav/ folder.
       d. Extract it so that the following path exists:
              data/voxceleb1/wav/id10001/...
       e. Optionally also download the identification and verification splits
          from the same page (used by prepare_dataset.py).

Usage:
    python download_dataset.py [--skip-musan] [--skip-rir] [--skip-pretrained]

After this script completes, run:
    python prepare_dataset.py
"""

import argparse
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


# ===========================================================================
# Download helpers
# ===========================================================================


def download_file(url: str, dest_path: Path, desc: str = "") -> bool:
    """
    Download a file from url to dest_path with a progress bar.

    Skips the download if dest_path already exists and its size is > 0.

    Args:
        url:       URL of the file to download.
        dest_path: Local path to save the downloaded file.
        desc:      Description string shown in the progress bar.

    Returns:
        True if the download succeeded (or was skipped), False otherwise.
    """
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[SKIP] Already exists: {dest_path}")
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[DOWNLOAD] {desc}\n  URL:  {url}\n  Dest: {dest_path}")
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))
        with open(dest_path, "wb") as f, tqdm(
            desc=desc,
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                size = f.write(chunk)
                bar.update(size)

        print(f"[OK] Downloaded: {dest_path}")
        return True

    except Exception as exc:
        print(f"[ERROR] Failed to download {url}: {exc}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def extract_tar(archive_path: Path, dest_dir: Path) -> bool:
    """
    Extract a .tar.gz or .tar file to dest_dir.

    Args:
        archive_path: Path to the tar archive.
        dest_dir:     Directory to extract into.

    Returns:
        True on success, False on failure.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive_path} -> {dest_dir}")
    try:
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(path=dest_dir)
        print(f"[OK] Extracted: {archive_path}")
        return True
    except Exception as exc:
        print(f"[ERROR] Failed to extract {archive_path}: {exc}")
        return False


def extract_zip(archive_path: Path, dest_dir: Path) -> bool:
    """
    Extract a .zip file to dest_dir.

    Args:
        archive_path: Path to the zip archive.
        dest_dir:     Directory to extract into.

    Returns:
        True on success, False on failure.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive_path} -> {dest_dir}")
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(path=dest_dir)
        print(f"[OK] Extracted: {archive_path}")
        return True
    except Exception as exc:
        print(f"[ERROR] Failed to extract {archive_path}: {exc}")
        return False


# ===========================================================================
# Dataset download functions
# ===========================================================================


def download_musan(data_dir: Path) -> None:
    """
    Download and extract the MUSAN noise corpus (~10 GB).

    MUSAN contains music, speech, and environmental noise recordings used
    for additive noise augmentation during training.

    Directory structure after extraction:
        data/musan/
          noise/ (environmental noise .wav files)
          music/ (music .wav files)
          speech/ (speech .wav files)
    """
    musan_dir = data_dir / "musan"

    # Check if MUSAN is already extracted.
    if (musan_dir / "noise").exists() and (musan_dir / "music").exists():
        print("[SKIP] MUSAN already extracted at:", musan_dir)
        return

    archive = data_dir / "musan.tar.gz"
    url     = "https://www.openslr.org/resources/17/musan.tar.gz"

    if download_file(url, archive, desc="MUSAN noise corpus"):
        extract_tar(archive, data_dir)
        # Remove the archive to save disk space (optional).
        try:
            archive.unlink()
            print(f"[CLEANUP] Removed archive: {archive}")
        except Exception:
            pass


def download_rir(data_dir: Path) -> None:
    """
    Download and extract the Room Impulse Response (RIR) dataset (~1 GB).

    RIR files are used for convolution-based reverberation augmentation.

    Directory structure after extraction:
        data/rirs_noises/
          simulated_rirs/
          real_rirs/
          pointsource_noises/
    """
    rir_dir = data_dir / "rirs_noises"

    # Check if RIR data is already present.
    if (rir_dir / "simulated_rirs").exists():
        print("[SKIP] RIR dataset already extracted at:", rir_dir)
        return

    archive = data_dir / "rirs_noises.zip"
    url     = "https://www.openslr.org/resources/28/rirs_noises.zip"

    if download_file(url, archive, desc="RIR Noises dataset"):
        extract_zip(archive, data_dir)
        try:
            archive.unlink()
            print(f"[CLEANUP] Removed archive: {archive}")
        except Exception:
            pass


def download_pretrained_model(pretrained_dir: str) -> None:
    """
    Download the pretrained ECAPA-TDNN model from SpeechBrain / HuggingFace.

    The model was trained on VoxCeleb2 (5994 speakers) and achieves ~0.8% EER
    on VoxCeleb1. This is our starting checkpoint for fine-tuning.

    The download uses the SpeechBrain API which handles caching automatically.
    The model files are saved to pretrained_dir.

    After download, the relevant file is:
        pretrained_dir/embedding_model.ckpt
    """
    try:
        from speechbrain.pretrained import EncoderClassifier
    except ImportError:
        print(
            "[ERROR] SpeechBrain is not installed.\n"
            "Install it with: pip install speechbrain\n"
            "Then re-run this script."
        )
        return

    save_dir = Path(pretrained_dir)
    ckpt     = save_dir / "embedding_model.ckpt"

    if ckpt.exists():
        print(f"[SKIP] Pretrained model already at: {ckpt}")
        return

    print(
        f"[DOWNLOAD] Pretrained ECAPA-TDNN from HuggingFace...\n"
        f"  Model: speechbrain/spkrec-ecapa-voxceleb\n"
        f"  Dest:  {save_dir}"
    )

    try:
        # SpeechBrain downloads the model and all config/hyperparameter files
        # to save_dir automatically. The EncoderClassifier API handles
        # HuggingFace Hub caching.
        EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(save_dir),
            run_opts={"device": "cpu"},
        )
        print(f"[OK] Pretrained model saved to: {save_dir}")
    except Exception as exc:
        print(f"[ERROR] Failed to download pretrained model: {exc}")


def download_trial_file(manifest_dir: Path) -> None:
    """
    Download the official VoxCeleb1 verification trial pairs file.

    The file 'veri_test2.txt' contains ~37,720 trial pairs (same format as
    used in the original VoxCeleb1 paper). Each line:
        <label> <path1_relative> <path2_relative>
    label = 1 means same speaker, 0 means different speakers.
    """
    manifest_dir.mkdir(parents=True, exist_ok=True)
    trial_path = manifest_dir / "veri_test2.txt"

    url = "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/veri_test2.txt"
    download_file(url, trial_path, desc="VoxCeleb1 verification trial file")


# ===========================================================================
# VoxCeleb1 manual download instructions
# ===========================================================================


def print_voxceleb1_instructions() -> None:
    """Print clear instructions for manually downloading VoxCeleb1."""
    instructions = """
============================================================
  VoxCeleb1 Dataset — MANUAL DOWNLOAD REQUIRED
============================================================

VoxCeleb1 requires free registration at the Oxford VGG website.
Automatic download is not possible without an account.

Steps to download VoxCeleb1:

  1. Go to: https://mm.kaist.ac.kr/datasets/voxceleb/
     (The website redirects from the old Oxford URL.)

  2. Click "Request access" and register with your institutional email.
     Access is usually granted within a few minutes.

  3. After receiving the download link/credentials, download:
       - vox1_dev_wav.zip  (~36 GB) — training audio
       - vox1_test_wav.zip (~1.3 GB) — test audio

  4. Extract both archives into:  data/voxceleb1/

  5. After extraction, your directory should look like:
       data/voxceleb1/
         wav/
           id10001/
             1zcIwhmdeo4/
               00001.wav
               00002.wav
             2n2HZDZcetk/
               ...
           id10002/
             ...

  6. Once VoxCeleb1 is in place, run:
       python prepare_dataset.py

Alternative for quick testing (small dataset, 109 speakers):
  LibriSpeech dev-clean can be downloaded automatically:
       python download_dataset.py --use-librispeech
  This runs the full pipeline with fewer speakers but verifies the code.

============================================================
"""
    print(instructions)


# ===========================================================================
# LibriSpeech fallback (small, publicly available, for testing pipeline)
# ===========================================================================


def download_librispeech(data_dir: Path, split: str = "train-clean-100") -> None:
    """
    Download a LibriSpeech split as a publicly available alternative to VoxCeleb1.

    Recommended splits for this project:
      train-clean-100  : 251 speakers, ~100 hours, ~6.3 GB  [RECOMMENDED]
                         Enough speakers for meaningful speaker verification training.
      train-clean-360  : 921 speakers, ~360 hours, ~23 GB   [larger, better]
      dev-clean        : 40 speakers,  ~5.4 hours, ~1 GB    [pipeline testing only]

    Note: LibriSpeech audio files are .flac format. torchaudio handles .flac
    natively so no conversion is needed.

    Directory after extraction:
        data/librispeech/
          LibriSpeech/
            <split>/
              <speaker_id>/
                <chapter_id>/
                  *.flac

    Args:
        data_dir: Root data directory (files go to data_dir/librispeech/).
        split:    Which LibriSpeech split to download.
    """
    # Map split name to OpenSLR URL filename.
    split_urls = {
        "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        "train-clean-360": "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
        "dev-clean":       "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "test-clean":      "https://www.openslr.org/resources/12/test-clean.tar.gz",
    }

    if split not in split_urls:
        print(
            f"[ERROR] Unknown LibriSpeech split '{split}'. "
            f"Choose from: {list(split_urls.keys())}"
        )
        return

    lib_dir = data_dir / "librispeech"

    if (lib_dir / "LibriSpeech" / split).exists():
        print(f"[SKIP] LibriSpeech {split} already at: {lib_dir}")
        return

    url     = split_urls[split]
    archive = lib_dir / f"{split}.tar.gz"

    sizes = {
        "train-clean-100": "~6.3 GB",
        "train-clean-360": "~23 GB",
        "dev-clean":       "~1 GB",
        "test-clean":      "~0.4 GB",
    }
    desc = f"LibriSpeech {split} ({sizes.get(split, '')})"

    if download_file(url, archive, desc=desc):
        extract_tar(archive, lib_dir)
        try:
            archive.unlink()
        except Exception:
            pass


# ===========================================================================
# Main entry point
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download datasets and pretrained model for the speaker "
                    "verification project."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root directory where datasets are stored. Default: 'data'.",
    )
    parser.add_argument(
        "--pretrained-dir",
        type=str,
        default="pretrained_ecapa",
        help="Directory to save the pretrained ECAPA-TDNN model.",
    )
    parser.add_argument(
        "--skip-musan",
        action="store_true",
        help="Skip downloading the MUSAN noise dataset.",
    )
    parser.add_argument(
        "--skip-rir",
        action="store_true",
        help="Skip downloading the RIR dataset.",
    )
    parser.add_argument(
        "--skip-pretrained",
        action="store_true",
        help="Skip downloading the pretrained ECAPA-TDNN model.",
    )
    parser.add_argument(
        "--use-librispeech",
        action="store_true",
        help="Download LibriSpeech train-clean-100 (~6.3 GB, 251 speakers) "
             "as a full alternative to VoxCeleb1.",
    )
    parser.add_argument(
        "--librispeech-split",
        type=str,
        default="train-clean-100",
        choices=["train-clean-100", "train-clean-360", "dev-clean", "test-clean"],
        help="Which LibriSpeech split to download (default: train-clean-100).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Always download the trial file (it is small and needed for evaluation).
    manifest_dir = data_dir / "manifests"
    print("\n--- VoxCeleb1 Trial File ---")
    download_trial_file(manifest_dir)

    # MUSAN noise corpus.
    if not args.skip_musan:
        print("\n--- MUSAN Noise Corpus (~10 GB) ---")
        download_musan(data_dir)
    else:
        print("[SKIP] MUSAN download skipped by user.")

    # RIR dataset.
    if not args.skip_rir:
        print("\n--- RIR Noises Dataset (~1 GB) ---")
        download_rir(data_dir)
    else:
        print("[SKIP] RIR download skipped by user.")

    # Pretrained ECAPA-TDNN model.
    if not args.skip_pretrained:
        print("\n--- Pretrained ECAPA-TDNN Model ---")
        download_pretrained_model(args.pretrained_dir)
    else:
        print("[SKIP] Pretrained model download skipped by user.")

    # LibriSpeech (full alternative to VoxCeleb1).
    if args.use_librispeech:
        split = args.librispeech_split
        print(f"\n--- LibriSpeech {split} ---")
        download_librispeech(data_dir, split=split)

    # Always print VoxCeleb1 instructions since it requires manual registration.
    print_voxceleb1_instructions()

    print("\n=== Download complete. ===")
    print("Next step: python prepare_dataset.py")


if __name__ == "__main__":
    main()
