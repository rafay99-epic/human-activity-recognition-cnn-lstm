"""
train.py  —  fault-tolerant, mixed-precision training loop
==========================================================

Highlights
----------
*   **Resume anywhere**: on start-up the script looks for ``checkpoints/latest.pt``.
    If present it restores the model, optimizer, LR scheduler, AMP scaler,
    epoch counter, best metric and full history, then continues from the *next*
    epoch.  Interruptions (Ctrl-C, power loss, crash, GPU error) cost at most the
    in-progress epoch.
*   **Atomic checkpoints** every epoch (see ``utils.save_checkpoint``).
*   **Mixed precision** (AMP/fp16) on CUDA for ~2x throughput and ~half the VRAM.
*   **Gradient accumulation** so the *effective* batch can be large even though
    the *physical* batch fits in 5 GB.
*   **Gradient clipping**, **ReduceLROnPlateau** scheduling and **early stopping**.
*   Per-epoch train/val **loss, accuracy, precision, recall, F1** and a final
    confusion matrix, all persisted to ``checkpoints/history.json`` and plotted.

Run with::

    python train.py            # fresh run, or auto-resume if a checkpoint exists
    python train.py --fresh    # ignore any checkpoint and start over
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import CFG
from dataset import build_dataloaders
from model import build_model, count_parameters
from utils import (
    AverageMeter,
    amp_supported,
    autocast_ctx,
    compute_classification_metrics,
    describe_device,
    get_device,
    load_checkpoint,
    make_grad_scaler,
    save_checkpoint,
    save_json,
    set_seed,
)


LATEST_NAME = "latest.pt"
BEST_NAME = "best.pt"
HISTORY_NAME = "history.json"


# --------------------------------------------------------------------------- #
# One epoch of training                                                       #
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
    epoch: int,
    use_amp: bool,
) -> Tuple[float, float]:
    """Run a single training epoch; return ``(avg_loss, accuracy)``."""
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    accum = max(1, CFG.grad_accum_steps)

    optimizer.zero_grad(set_to_none=True)
    n_batches = len(loader)
    t0 = time.time()
    # non_blocking H2D copies are only correct (and only help) when the source
    # is pinned host memory going to CUDA. On MPS/CPU an async copy from
    # non-pinned memory races and yields garbage, so we gate it on CUDA.
    nb = device.type == "cuda"

    for step, (clips, labels) in enumerate(loader):
        clips = clips.to(device, non_blocking=nb)
        labels = labels.to(device, non_blocking=nb)

        with autocast_ctx(device, use_amp):
            logits = model(clips)
            # Divide by accum so accumulated grads average rather than sum.
            loss = criterion(logits, labels) / accum

        scaler.scale(loss).backward()

        # Step the optimizer every `accum` micro-batches (or on the last one).
        if (step + 1) % accum == 0 or (step + 1) == n_batches:
            if CFG.grad_clip_norm and CFG.grad_clip_norm > 0:
                # Unscale before clipping so the norm is in real (fp32) units.
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # Track metrics (multiply back the accum-scaled loss for reporting).
        bs = labels.size(0)
        loss_meter.update(loss.item() * accum, bs)
        preds = logits.detach().argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += bs

        if (step + 1) % CFG.log_interval == 0 or (step + 1) == n_batches:
            rate = (step + 1) / max(1e-6, time.time() - t0)
            print(
                f"  epoch {epoch:3d} | batch {step+1:4d}/{n_batches} "
                f"| loss {loss_meter.avg:.4f} | acc {correct/max(1,total):.4f} "
                f"| {rate:.2f} it/s",
                flush=True,
            )

    return loss_meter.avg, correct / max(1, total)


# --------------------------------------------------------------------------- #
# Evaluation (shared by validation here and by test.py)                       #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
) -> Dict[str, object]:
    """Evaluate ``model`` on ``loader``; return loss + full metric dict."""
    model.eval()
    loss_meter = AverageMeter()
    all_preds: List[int] = []
    all_labels: List[int] = []
    nb = device.type == "cuda"  # see note in train_one_epoch re: MPS/CPU races

    for clips, labels in loader:
        clips = clips.to(device, non_blocking=nb)
        labels = labels.to(device, non_blocking=nb)
        with autocast_ctx(device, use_amp):
            logits = model(clips)
            loss = criterion(logits, labels)
        loss_meter.update(loss.item(), labels.size(0))
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    metrics = compute_classification_metrics(all_labels, all_preds, num_classes)
    metrics["loss"] = loss_meter.avg
    return metrics


# --------------------------------------------------------------------------- #
# Checkpoint helpers                                                          #
# --------------------------------------------------------------------------- #
def build_state(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    best_val_loss: float,
    best_val_acc: float,
    epochs_no_improve: int,
    history: Dict[str, list],
    meta: Dict[str, object],
) -> dict:
    """Bundle everything needed to resume training into one dict."""
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "epochs_no_improve": epochs_no_improve,
        "history": history,
        "class_to_idx": meta["class_to_idx"],
        "idx_to_class": meta["idx_to_class"],
        "num_classes": meta["num_classes"],
        "config": CFG.to_dict(),
    }


# --------------------------------------------------------------------------- #
# Main training routine                                                       #
# --------------------------------------------------------------------------- #
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train HAR CNN-LSTM")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing checkpoint and start training from scratch.",
    )
    args = parser.parse_args(argv)

    CFG.ensure_dirs()
    set_seed(CFG.seed, CFG.deterministic)
    device = get_device()
    use_amp = CFG.use_amp and amp_supported(device)
    print(f"[train] device : {describe_device(device)}")
    print(f"[train] AMP    : {'on' if use_amp else 'off'}")

    # ---- data ----------------------------------------------------------- #
    train_loader, val_loader, _test_loader, meta = build_dataloaders(CFG.cache_dir)
    num_classes = meta["num_classes"]
    print(
        f"[train] batches/epoch: train={len(train_loader)} val={len(val_loader)} "
        f"| effective batch={CFG.batch_size * CFG.grad_accum_steps}"
    )

    # ---- model / optimiser / scheduler / scaler ------------------------- #
    model = build_model(num_classes).to(device)
    counts = count_parameters(model)
    print(f"[train] model params: {counts['trainable']:,} trainable")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=CFG.lr_scheduler_factor,
        patience=CFG.lr_scheduler_patience,
    )
    scaler = make_grad_scaler(enabled=use_amp)

    # ---- resume logic --------------------------------------------------- #
    start_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0
    history: Dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "lr": [],
    }

    latest_path = os.path.join(CFG.checkpoint_dir, LATEST_NAME)
    if not args.fresh:
        ckpt = load_checkpoint(latest_path, map_location=device)
        if ckpt is not None:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
            best_val_acc = float(ckpt.get("best_val_acc", best_val_acc))
            epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
            history = ckpt.get("history", history)
            print(
                f"[train] resumed from {latest_path}: continuing at epoch "
                f"{start_epoch} (best val loss so far {best_val_loss:.4f})"
            )
        else:
            print("[train] no checkpoint found – starting fresh.")
    else:
        print("[train] --fresh: ignoring any existing checkpoint.")

    if start_epoch > CFG.epochs:
        print(
            f"[train] checkpoint already at epoch {start_epoch-1} >= "
            f"target {CFG.epochs}. Nothing to do. Use --fresh or raise CFG.epochs."
        )
        return 0

    # ---- graceful Ctrl-C: finish the current batch then save & exit ----- #
    interrupted = {"flag": False}

    def _handle_sigint(signum, frame):  # noqa: ANN001, ARG001
        print("\n[train] interrupt received – will checkpoint after this epoch.")
        interrupted["flag"] = True

    signal.signal(signal.SIGINT, _handle_sigint)

    # ---- training loop -------------------------------------------------- #
    for epoch in range(start_epoch, CFG.epochs + 1):
        ep_t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, use_amp
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, num_classes, use_amp
        )
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]

        # LR scheduler reacts to validation loss.
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]

        # Record history.
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_metrics["precision_macro"])
        history["val_recall"].append(val_metrics["recall_macro"])
        history["val_f1"].append(val_metrics["f1_macro"])
        history["lr"].append(cur_lr)

        # Best-model bookkeeping + early stopping (monitor val loss).
        is_best = val_loss < best_val_loss - 1e-6
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"[epoch {epoch:3d}/{CFG.epochs}] "
            f"train_loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"P {val_metrics['precision_macro']:.3f} "
            f"R {val_metrics['recall_macro']:.3f} "
            f"F1 {val_metrics['f1_macro']:.3f} | "
            f"lr {cur_lr:.2e} | {time.time()-ep_t0:.1f}s"
            f"{'  <-- best' if is_best else ''}"
        )

        # Persist checkpoint + history every epoch (fault tolerance).
        state = build_state(
            epoch, model, optimizer, scheduler, scaler,
            best_val_loss, best_val_acc, epochs_no_improve, history, meta,
        )
        save_checkpoint(state, CFG.checkpoint_dir, is_best=is_best)
        save_json(
            {"history": history, "best_val_loss": best_val_loss,
             "best_val_acc": best_val_acc, "last_epoch": epoch},
            os.path.join(CFG.checkpoint_dir, HISTORY_NAME),
        )

        if interrupted["flag"]:
            print("[train] checkpoint saved after interrupt. Exiting cleanly.")
            return 0

        if epochs_no_improve >= CFG.early_stopping_patience:
            print(
                f"[train] early stopping: no val-loss improvement for "
                f"{CFG.early_stopping_patience} epochs. Best val loss "
                f"{best_val_loss:.4f} (acc {best_val_acc:.4f})."
            )
            break

    # ---- final plots ---------------------------------------------------- #
    try:
        from plots import plot_history, plot_confusion_matrix

        plot_history(history, CFG.plots_dir)
        # Confusion matrix from the best model on the validation set.
        best = load_checkpoint(
            os.path.join(CFG.checkpoint_dir, BEST_NAME), map_location=device
        )
        if best is not None:
            model.load_state_dict(best["model_state_dict"])
        final_val = evaluate(model, val_loader, criterion, device, num_classes, use_amp)
        idx_to_class = meta["idx_to_class"]
        class_names = [idx_to_class[i] for i in range(num_classes)]
        plot_confusion_matrix(
            np.array(final_val["confusion_matrix"]),
            class_names,
            os.path.join(CFG.plots_dir, "confusion_matrix_val.png"),
            title="Validation Confusion Matrix (best model)",
        )
        print(f"[train] plots written to {CFG.plots_dir}")
    except Exception as exc:  # noqa: BLE001 - plotting must never kill training
        print(f"[train] plotting skipped ({type(exc).__name__}: {exc})")

    print("[train] training complete.")
    print(f"[train] best val loss {best_val_loss:.4f} | best val acc {best_val_acc:.4f}")
    print(f"[train] best model: {os.path.join(CFG.checkpoint_dir, BEST_NAME)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
