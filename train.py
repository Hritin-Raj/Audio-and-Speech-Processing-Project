"""
train.py
--------
Three-phase curriculum fine-tuning of ECAPA-TDNN for short-duration
speaker verification.

Fine-tuning strategy (see config.py for all numeric values):

  PHASE 1 — Classifier Warm-up (epochs 1 to NUM_EPOCHS_PHASE1)
    - Load pretrained ECAPA-TDNN backbone (trained on VoxCeleb2 via SpeechBrain).
    - Freeze ALL backbone parameters. Only the AAM-Softmax head is trainable.
    - Train with 2-second crops (the simplest, most information-rich case).
    - Goal: adapt the new classification head to VoxCeleb1 speaker labels
      WITHOUT disturbing the pretrained backbone features.
    - LR: 1e-3 for the head only.

  PHASE 2 — Full Fine-tune, Moderate Duration (epochs PHASE1+1 to PHASE1+PHASE2)
    - Unfreeze ALL layers.
    - Gradually reduce segment length from 2 sec down to 1.5 sec.
    - Lower cyclical LR (max 1e-4) to prevent destroying pretrained features.
    - Apply full augmentation pipeline.
    - Goal: adapt all layers to the short-duration distribution while
      retaining the general speaker discriminability of the pretrained model.

  PHASE 3 — Short-segment Hardening (final NUM_EPOCHS_PHASE3 epochs)
    - All layers unfrozen.
    - Segment length: 1.0–1.5 seconds (the hardest regime).
    - Lowest LR (max 5e-5).
    - Strongest augmentation.
    - Goal: maximize speaker discriminability specifically for 1-sec clips.

Why curriculum learning works here:
    If you immediately fine-tune on 1-second clips, the model's gradients
    are noisy (fewer frames → noisier embedding → noisier loss gradient).
    Starting with easier 2-sec samples gives stable gradients that correctly
    update the model, and then the transition to shorter clips applies
    incrementally, so the model retains what it learned at each stage.

Usage:
    python train.py [--config-override key=value ...]

Outputs:
    checkpoints/best_model.pt        — best checkpoint by validation loss
    checkpoints/latest_model.pt      — checkpoint saved after each epoch
    checkpoints/training_log.csv     — per-epoch metrics for plotting
"""

import argparse
import csv
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config
from model import ECAPA_TDNN, MFCCExtractor, load_pretrained_weights
from loss import AAMSoftmax
from dataset import (
    VoxCelebTrainDataset,
    SpecAugment,
    pad_collate_fn,
)
from augmentation import AudioAugmenter


# ===========================================================================
# Learning rate scheduler (cyclical triangular2)
# ===========================================================================


class CyclicalLR:
    """
    Cyclical learning rate schedule (triangular2 policy).

    The LR oscillates linearly between lr_min and lr_max. After each full
    cycle the amplitude is halved ('triangular2'). This allows the optimizer
    to escape local minima while still converging.

    Reference:
        Smith, "Cyclical Learning Rates for Training Neural Networks,"
        IEEE WACV 2017.

    Args:
        optimizer:      PyTorch optimizer.
        lr_min (float): Minimum learning rate.
        lr_max (float): Maximum learning rate.
        cycle_steps (int): Number of optimizer steps per half-cycle.
    """

    def __init__(
        self,
        optimizer:   torch.optim.Optimizer,
        lr_min:      float,
        lr_max:      float,
        cycle_steps: int,
    ):
        self.optimizer   = optimizer
        self.lr_min      = lr_min
        self.lr_max      = lr_max
        self.cycle_steps = cycle_steps
        self.step_num    = 0

    def step(self) -> float:
        """Advance one step and update the optimizer LR. Returns current LR."""
        self.step_num += 1

        # Compute which cycle we are in and our position within it.
        cycle   = (self.step_num - 1) // (2 * self.cycle_steps)
        x       = abs((self.step_num - 1) % (2 * self.cycle_steps) - self.cycle_steps)
        x       = x / self.cycle_steps

        # Halve the amplitude each cycle (triangular2).
        amplitude = (self.lr_max - self.lr_min) / (2 ** cycle)
        lr        = self.lr_min + amplitude * x

        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        return lr


# ===========================================================================
# Checkpoint utilities
# ===========================================================================


def save_checkpoint(
    state:    dict,
    path:     str,
    is_best:  bool = False,
    best_path: str = None,
) -> None:
    """
    Save a training checkpoint to 'path'. If is_best, also copy to best_path.

    The state dict typically includes:
        epoch, phase, model_state_dict, loss_state_dict,
        optimizer_state_dict, best_val_loss, metrics_history.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    if is_best and best_path:
        import shutil
        shutil.copy(path, best_path)
        print(f"  [CKPT] New best model saved to: {best_path}")


def load_checkpoint(path: str, device: str) -> dict:
    """Load a checkpoint from path and return the state dict."""
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location=device)
    print(f"[CKPT] Loaded checkpoint from: {path} (epoch {state.get('epoch', '?')})")
    return state


# ===========================================================================
# Training helpers
# ===========================================================================


def set_backbone_frozen(model: ECAPA_TDNN, frozen: bool) -> None:
    """
    Freeze or unfreeze all ECAPA-TDNN backbone parameters.

    During Phase 1, the backbone is frozen so only the AAM-Softmax head
    adapts. This prevents catastrophic forgetting of the pretrained features.

    Args:
        model:  The ECAPA_TDNN model instance.
        frozen: True = freeze (requires_grad=False), False = unfreeze.
    """
    for param in model.parameters():
        param.requires_grad = not frozen

    status = "FROZEN" if frozen else "UNFROZEN"
    print(f"  [PHASE] Backbone is now {status}.")


def build_dataloader(
    manifest_path: str,
    cfg:           Config,
    min_sec:       float,
    max_sec:       float,
    augmenter:     AudioAugmenter,
    shuffle:       bool = True,
) -> DataLoader:
    """
    Construct a DataLoader for the given manifest and segment length range.

    Args:
        manifest_path: Path to the train or val CSV manifest.
        cfg:           Global Config instance.
        min_sec:       Minimum random crop duration in seconds.
        max_sec:       Maximum random crop duration in seconds.
        augmenter:     AudioAugmenter (None for validation loaders).
        shuffle:       Whether to shuffle the dataset.

    Returns:
        Configured PyTorch DataLoader.
    """
    spec_aug = SpecAugment(
        max_time_mask=cfg.SPEC_MAX_TIME_MASK,
        max_freq_mask=cfg.SPEC_MAX_FREQ_MASK,
    ) if augmenter is not None else None

    dataset = VoxCelebTrainDataset(
        manifest_path=manifest_path,
        sample_rate=cfg.SAMPLE_RATE,
        n_mfcc=cfg.N_MFCC,
        min_sec=min_sec,
        max_sec=max_sec,
        augmenter=augmenter,
        spec_augment=spec_aug,
    )

    return DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=(cfg.DEVICE == "cuda"),
        drop_last=True,    # drop last incomplete batch to keep batch size constant
        collate_fn=pad_collate_fn,
    )


def run_epoch(
    model:      ECAPA_TDNN,
    loss_fn:    AAMSoftmax,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    scheduler:  CyclicalLR,
    device:     str,
    cfg:        Config,
    train:      bool,
) -> dict:
    """
    Run a single training or validation epoch.

    During a training epoch:
      - Forward pass → embedding → AAM-Softmax loss.
      - Backward pass → gradient clipping → optimizer step → LR update.

    During a validation epoch:
      - Forward pass only (torch.no_grad).
      - Loss and accuracy are computed to monitor generalization.

    Args:
        model:     ECAPA-TDNN model.
        loss_fn:   AAMSoftmax loss module.
        loader:    DataLoader for this epoch.
        optimizer: Adam optimizer.
        scheduler: CyclicalLR scheduler.
        device:    'cuda' or 'cpu'.
        cfg:       Config object.
        train:     True for training, False for validation.

    Returns:
        Dict with keys 'loss' and 'accuracy' (averages over the epoch).
    """
    model.train(train)
    loss_fn.train(train)

    total_loss = 0.0
    total_acc  = 0.0
    n_batches  = 0

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for features, labels in loader:
            features = features.to(device)  # [B, n_mfcc, T]
            labels   = labels.to(device)    # [B]

            # Forward pass: extract 192-dim speaker embeddings.
            embeddings = model(features)    # [B, 192]

            # Compute AAM-Softmax loss and batch accuracy.
            loss, acc = loss_fn(embeddings, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping: prevents large gradient steps that would
                # destabilize the pretrained features during fine-tuning.
                nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(loss_fn.parameters()),
                    max_norm=cfg.GRAD_CLIP,
                )

                optimizer.step()
                scheduler.step()

            total_loss += loss.item()
            total_acc  += acc
            n_batches  += 1

    return {
        "loss":     total_loss / max(n_batches, 1),
        "accuracy": total_acc  / max(n_batches, 1),
    }


# ===========================================================================
# Main training pipeline
# ===========================================================================


def train(cfg: Config) -> None:
    """
    Execute the full three-phase curriculum fine-tuning pipeline.

    Args:
        cfg: Config instance with all hyperparameters and paths.
    """
    print(f"\n{'='*60}")
    print("  Short-Duration ECAPA-TDNN Fine-tuning")
    print(f"  Device: {cfg.DEVICE}")
    print(f"  Channels C: {cfg.CHANNELS} | Embedding dim: {cfg.EMBEDDING_DIM}")
    print(f"  Batch size: {cfg.BATCH_SIZE} | AAM margin: {cfg.AAM_MARGIN}")
    print(f"{'='*60}\n")

    device = cfg.DEVICE

    # ----------------------------------------------------------------
    # Verify manifests exist.
    # ----------------------------------------------------------------
    train_manifest = Path(cfg.MANIFEST_DIR) / "train_manifest.csv"
    val_manifest   = Path(cfg.MANIFEST_DIR) / "val_manifest.csv"

    for f in [train_manifest, val_manifest]:
        if not f.exists():
            raise FileNotFoundError(
                f"Manifest not found: {f}\n"
                "Run: python prepare_dataset.py"
            )

    # ----------------------------------------------------------------
    # Auto-detect the number of training speakers from the manifest.
    # This means the code works correctly for both VoxCeleb1 (1211 speakers)
    # and LibriSpeech train-clean-100 (~226 train speakers after the val split)
    # without needing to manually edit config.py.
    # ----------------------------------------------------------------
    import pandas as _pd
    _train_df    = _pd.read_csv(str(train_manifest))
    num_speakers = int(_train_df["speaker_label"].nunique())
    print(f"  Auto-detected training speakers: {num_speakers}")

    # ----------------------------------------------------------------
    # Build augmenter (for training only; validation always uses None).
    # When cfg.USE_AUGMENTATION is False, augmenter is set to None which
    # disables ALL augmentation: no noise, no reverb, no tempo/volume
    # perturbation, and no SpecAugment (the SpecAugment check in
    # build_dataloader also gates on augmenter being not None).
    # ----------------------------------------------------------------
    if cfg.USE_AUGMENTATION:
        augmenter = AudioAugmenter(
            sample_rate      = cfg.SAMPLE_RATE,
            musan_root       = cfg.MUSAN_ROOT if Path(cfg.MUSAN_ROOT).exists() else None,
            rir_root         = cfg.RIR_ROOT   if Path(cfg.RIR_ROOT).exists()   else None,
            noise_prob       = cfg.NOISE_PROB,
            reverb_prob      = cfg.REVERB_PROB,
            tempo_prob       = cfg.TEMPO_PROB,
            volume_prob      = cfg.VOLUME_PROB,
            tempo_range      = cfg.TEMPO_RANGE,
            snr_range_noise  = cfg.SNR_NOISE,
            snr_range_music  = cfg.SNR_MUSIC,
            snr_range_babble = cfg.SNR_BABBLE,
        )
        print("  Augmentation: ENABLED (noise, reverb, tempo, volume, SpecAugment)")
    else:
        augmenter = None
        print("  Augmentation: DISABLED (USE_AUGMENTATION=False in config.py)")

    # ----------------------------------------------------------------
    # Build model and loss function.
    # ----------------------------------------------------------------
    model = ECAPA_TDNN(
        input_size    = cfg.N_MFCC,
        channels      = cfg.CHANNELS,
        embedding_dim = cfg.EMBEDDING_DIM,
        num_speakers  = num_speakers,     # read from manifest, not config
        se_bottleneck = cfg.SE_BOTTLENECK,
        attention_dim = cfg.SE_BOTTLENECK,
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")

    # Load pretrained weights from SpeechBrain checkpoint.
    model = load_pretrained_weights(
        model,
        pretrained_dir = cfg.PRETRAINED_MODEL_DIR,
        device         = device,
        strict         = False,
    )

    loss_fn = AAMSoftmax(
        embedding_dim = cfg.EMBEDDING_DIM,
        num_speakers  = num_speakers,     # read from manifest, not config
        margin        = cfg.AAM_MARGIN,
        scale         = cfg.AAM_SCALE,
        easy_margin   = True,
    ).to(device)

    # ----------------------------------------------------------------
    # Checkpoint directory and log file.
    # ----------------------------------------------------------------
    ckpt_dir   = Path(cfg.CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path  = str(ckpt_dir / "best_model.pt")
    latest_path = str(ckpt_dir / "latest_model.pt")
    log_path   = str(ckpt_dir / "training_log.csv")

    # Resume from checkpoint if it exists.
    start_epoch    = 0
    best_val_loss  = float("inf")
    metrics_history = []

    resume_state = load_checkpoint(latest_path, device)
    if resume_state:
        model.load_state_dict(  resume_state["model_state_dict"])
        loss_fn.load_state_dict(resume_state["loss_state_dict"])
        start_epoch      = resume_state["epoch"]
        best_val_loss    = resume_state.get("best_val_loss", float("inf"))
        metrics_history  = resume_state.get("metrics_history", [])
        print(f"[RESUME] Resuming from epoch {start_epoch}.")

    # ----------------------------------------------------------------
    # Phase definitions — each phase has its own LR range and segment lengths.
    # ----------------------------------------------------------------
    total_epochs = cfg.TOTAL_EPOCHS
    phases = []

    # Phase 1: warm up classifier head only.
    phases += [{
        "epoch":       e,
        "phase_num":   1,
        "freeze":      True,
        "min_sec":     cfg.PHASE1_DURATION_SEC,
        "max_sec":     cfg.PHASE1_DURATION_SEC,
        "lr_max":      1e-3,                     # higher LR for head-only training
    } for e in range(1, cfg.NUM_EPOCHS_PHASE1 + 1)]

    # Phase 2: full fine-tune, moderate segment lengths.
    phases += [{
        "epoch":       e,
        "phase_num":   2,
        "freeze":      False,
        "min_sec":     cfg.PHASE2_MIN_SEC,
        "max_sec":     cfg.PHASE2_MAX_SEC,
        "lr_max":      cfg.LR_MAX,
    } for e in range(cfg.NUM_EPOCHS_PHASE1 + 1,
                     cfg.NUM_EPOCHS_PHASE1 + cfg.NUM_EPOCHS_PHASE2 + 1)]

    # Phase 3: full fine-tune, short 1-1.5 sec segments.
    phases += [{
        "epoch":       e,
        "phase_num":   3,
        "freeze":      False,
        "min_sec":     cfg.PHASE3_MIN_SEC,
        "max_sec":     cfg.PHASE3_MAX_SEC,
        "lr_max":      5e-5,                     # lowest LR for final hardening
    } for e in range(cfg.NUM_EPOCHS_PHASE1 + cfg.NUM_EPOCHS_PHASE2 + 1,
                     total_epochs + 1)]

    # ----------------------------------------------------------------
    # Training loop over all phases and epochs.
    # ----------------------------------------------------------------
    current_phase_num = None
    optimizer  = None
    scheduler  = None
    train_loader = None
    val_loader   = None

    for phase_cfg in phases:
        epoch     = phase_cfg["epoch"]
        phase_num = phase_cfg["phase_num"]

        # Skip epochs we have already completed (for resume support).
        if epoch <= start_epoch:
            continue

        # --------------------------------------------------------
        # Rebuild optimizer and data loaders when entering a new phase.
        # --------------------------------------------------------
        if phase_num != current_phase_num:
            print(f"\n{'='*60}")
            print(f"  Entering PHASE {phase_num}")
            print(
                f"  Segment: [{phase_cfg['min_sec']:.1f}, "
                f"{phase_cfg['max_sec']:.1f}] sec | "
                f"Max LR: {phase_cfg['lr_max']:.1e}"
            )
            print(f"{'='*60}")

            # Freeze or unfreeze backbone.
            set_backbone_frozen(model, phase_cfg["freeze"])

            # Separate parameter groups: backbone and head may have different LR.
            if phase_cfg["freeze"]:
                # Phase 1: only train the AAM-Softmax head.
                params = [{"params": loss_fn.parameters(), "weight_decay": cfg.WEIGHT_DECAY_AAM}]
            else:
                # Phases 2 & 3: train all layers.
                params = [
                    {
                        "params":       model.parameters(),
                        "weight_decay": cfg.WEIGHT_DECAY,
                    },
                    {
                        "params":       loss_fn.parameters(),
                        "weight_decay": cfg.WEIGHT_DECAY_AAM,
                        "lr":           phase_cfg["lr_max"],
                    },
                ]

            optimizer = optim.Adam(params, lr=phase_cfg["lr_max"])

            # Estimate steps per epoch for the cyclical scheduler.
            # We use a cycle of 2 epochs so the LR oscillates twice per phase.
            estimated_steps_per_epoch = 1000   # rough estimate; scheduler adapts
            cycle_steps = estimated_steps_per_epoch * 2

            scheduler = CyclicalLR(
                optimizer,
                lr_min      = cfg.LR_MIN,
                lr_max      = phase_cfg["lr_max"],
                cycle_steps = cycle_steps,
            )

            # Rebuild data loaders for the new segment length.
            print(f"  Building DataLoaders for phase {phase_num}...")
            train_loader = build_dataloader(
                str(train_manifest),
                cfg,
                min_sec   = phase_cfg["min_sec"],
                max_sec   = phase_cfg["max_sec"],
                augmenter = augmenter,
                shuffle   = True,
            )
            val_loader = build_dataloader(
                str(val_manifest),
                cfg,
                min_sec   = phase_cfg["min_sec"],
                max_sec   = phase_cfg["max_sec"],
                augmenter = None,    # no augmentation during validation
                shuffle   = False,
            )

            current_phase_num = phase_num

        # --------------------------------------------------------
        # Run training epoch.
        # --------------------------------------------------------
        t_start = time.time()

        train_metrics = run_epoch(
            model, loss_fn, train_loader, optimizer, scheduler,
            device, cfg, train=True
        )
        val_metrics = run_epoch(
            model, loss_fn, val_loader, optimizer, scheduler,
            device, cfg, train=False
        )

        elapsed = time.time() - t_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"[Epoch {epoch:3d}/{total_epochs}] Phase {phase_num} | "
            f"Seg [{phase_cfg['min_sec']:.1f}-{phase_cfg['max_sec']:.1f}s] | "
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"Acc: {train_metrics['accuracy']:.3f} | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Acc: {val_metrics['accuracy']:.3f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {elapsed:.0f}s"
        )

        # --------------------------------------------------------
        # Record metrics and save checkpoint.
        # --------------------------------------------------------
        row = {
            "epoch":      epoch,
            "phase":      phase_num,
            "train_loss": round(train_metrics["loss"],     4),
            "train_acc":  round(train_metrics["accuracy"], 4),
            "val_loss":   round(val_metrics["loss"],       4),
            "val_acc":    round(val_metrics["accuracy"],   4),
            "lr":         round(current_lr, 8),
        }
        metrics_history.append(row)
        _write_log(log_path, metrics_history)

        is_best = val_metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["loss"]

        checkpoint_state = {
            "epoch":               epoch,
            "phase":               phase_num,
            "model_state_dict":    model.state_dict(),
            "loss_state_dict":     loss_fn.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss":       best_val_loss,
            "metrics_history":     metrics_history,
            "config": {
                "channels":      cfg.CHANNELS,
                "embedding_dim": cfg.EMBEDDING_DIM,
                "n_mfcc":        cfg.N_MFCC,
                "num_speakers":  num_speakers,   # actual count from manifest
            },
        }

        save_checkpoint(checkpoint_state, latest_path, is_best, best_path)

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Best model saved to:  {best_path}")
    print(f"{'='*60}\n")
    print("Next step: python evaluate.py")


def _write_log(log_path: str, history: list) -> None:
    """Overwrite the training log CSV with the full metrics history."""
    if not history:
        return
    fieldnames = list(history[0].keys())
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


# ===========================================================================
# Entry point
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune ECAPA-TDNN for short-duration speaker verification."
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=None,
        help="Override Config.CHANNELS (512 or 1024).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override Config.BATCH_SIZE.",
    )
    parser.add_argument(
        "--aam-margin",
        type=float,
        default=None,
        help="Override Config.AAM_MARGIN (e.g., 0.3).",
    )
    args = parser.parse_args()

    cfg = Config()

    # Apply command-line overrides.
    if args.channels   is not None: cfg.CHANNELS   = args.channels
    if args.batch_size is not None: cfg.BATCH_SIZE = args.batch_size
    if args.aam_margin is not None: cfg.AAM_MARGIN = args.aam_margin

    train(cfg)


if __name__ == "__main__":
    main()
