"""
test.py  —  evaluate a trained checkpoint on the held-out TEST split
====================================================================

This script never trains.  It:

1.  Rebuilds the *exact* same train/val/test split (same seed → same test set).
2.  Loads a checkpoint (``best.pt`` by default, ``latest.pt`` with ``--latest``).
3.  Runs inference over the test loader.
4.  Prints loss, accuracy, macro precision/recall/F1 and a full per-class report.
5.  Saves a confusion-matrix PNG and a JSON metrics dump.

Run::

    python test.py            # uses checkpoints/best.pt
    python test.py --latest   # uses checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

import numpy as np
import torch
import torch.nn as nn

from config import CFG
from dataset import build_dataloaders
from model import build_model
from train import evaluate
from utils import (
    amp_supported,
    describe_device,
    get_device,
    load_checkpoint,
    save_json,
    set_seed,
)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate HAR model on test set")
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Use checkpoints/latest.pt instead of best.pt.",
    )
    args = parser.parse_args(argv)

    set_seed(CFG.seed, CFG.deterministic)
    device = get_device()
    use_amp = CFG.use_amp and amp_supported(device)
    print(f"[test] device: {describe_device(device)}")

    # Same seed → identical split → genuine held-out test set.
    _train, _val, test_loader, meta = build_dataloaders(CFG.cache_dir)
    num_classes = meta["num_classes"]
    idx_to_class = meta["idx_to_class"]
    class_names = [idx_to_class[i] for i in range(num_classes)]

    ckpt_name = "latest.pt" if args.latest else "best.pt"
    ckpt_path = os.path.join(CFG.checkpoint_dir, ckpt_name)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    if ckpt is None:
        print(
            f"[test] ERROR: no checkpoint at {ckpt_path}. "
            "Train a model first (python train.py)."
        )
        return 1
    print(f"[test] loaded {ckpt_path} (trained through epoch {ckpt.get('epoch','?')})")

    model = build_model(num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)
    metrics = evaluate(model, test_loader, criterion, device, num_classes, use_amp)

    # ---- report --------------------------------------------------------- #
    print("\n=============== TEST RESULTS ===============")
    print(f"  samples           : {len(test_loader.dataset)}")
    print(f"  loss              : {metrics['loss']:.4f}")
    print(f"  accuracy          : {metrics['accuracy']:.4f}")
    print(f"  precision (macro) : {metrics['precision_macro']:.4f}")
    print(f"  recall    (macro) : {metrics['recall_macro']:.4f}")
    print(f"  f1        (macro) : {metrics['f1_macro']:.4f}")

    cm = np.array(metrics["confusion_matrix"])
    print("\n  per-class precision / recall / f1 / support:")
    # Derive per-class stats directly from the confusion matrix.
    support = cm.sum(axis=1)
    pred_tot = cm.sum(axis=0)
    diag = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_prec = np.divide(diag, pred_tot, out=np.zeros_like(diag, float), where=pred_tot != 0)
        per_rec = np.divide(diag, support, out=np.zeros_like(diag, float), where=support != 0)
        per_f1 = np.divide(
            2 * per_prec * per_rec,
            per_prec + per_rec,
            out=np.zeros_like(diag, float),
            where=(per_prec + per_rec) != 0,
        )
    for c in range(num_classes):
        print(
            f"    {class_names[c]:35s} "
            f"P {per_prec[c]:.3f}  R {per_rec[c]:.3f}  "
            f"F1 {per_f1[c]:.3f}  n={int(support[c])}"
        )

    print("\n  confusion matrix (rows=true, cols=pred):")
    print(cm)
    print("============================================\n")

    # ---- persist artefacts --------------------------------------------- #
    CFG.ensure_dirs()
    out_json = os.path.join(CFG.checkpoint_dir, "test_metrics.json")
    save_json(
        {
            "checkpoint": ckpt_path,
            "loss": metrics["loss"],
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "per_class": {
                class_names[c]: {
                    "precision": float(per_prec[c]),
                    "recall": float(per_rec[c]),
                    "f1": float(per_f1[c]),
                    "support": int(support[c]),
                }
                for c in range(num_classes)
            },
            "confusion_matrix": cm,
            "class_names": class_names,
        },
        out_json,
    )
    print(f"[test] metrics saved to {out_json}")

    try:
        from plots import plot_confusion_matrix

        cm_path = os.path.join(CFG.plots_dir, "confusion_matrix_test.png")
        plot_confusion_matrix(cm, class_names, cm_path, title="Test Confusion Matrix")
        print(f"[test] confusion matrix plot saved to {cm_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[test] plotting skipped ({type(exc).__name__}: {exc})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
