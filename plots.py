"""
plots.py  —  matplotlib-only visualisations
============================================

Three plots, exactly as requested:

1.  Training loss vs. validation loss      (``plot_history`` → loss panel)
2.  Training accuracy vs. validation acc.   (``plot_history`` → accuracy panel)
3.  Confusion matrix                        (``plot_confusion_matrix``)

We use a non-interactive backend (``Agg``) so the functions work headlessly on
a training server with no display.
"""

from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: render straight to PNG, no GUI needed
import matplotlib.pyplot as plt
import numpy as np


def plot_history(history: Dict[str, list], out_dir: str) -> None:
    """Plot loss and accuracy curves (train vs val) side by side and save them.

    Produces two files in ``out_dir``:
        loss_curves.png      – train vs val loss
        accuracy_curves.png  – train vs val accuracy
    """
    os.makedirs(out_dir, exist_ok=True)
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    # --- Loss --------------------------------------------------------- #
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss", marker="o", ms=3)
    plt.plot(epochs, history["val_loss"], label="Val loss", marker="s", ms=3)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=130)
    plt.close()

    # --- Accuracy ----------------------------------------------------- #
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Train acc", marker="o", ms=3)
    plt.plot(epochs, history["val_acc"], label="Val acc", marker="s", ms=3)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy_curves.png"), dpi=130)
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> None:
    """Render a confusion matrix to ``out_path`` using matplotlib only."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate each cell, choosing readable text colour by background intensity.
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            ax.text(
                j,
                i,
                format(val if normalize else int(val), fmt),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    # Tiny self-test with synthetic data.
    demo = {
        "train_loss": [1.2, 0.9, 0.7],
        "val_loss": [1.3, 1.0, 0.85],
        "train_acc": [0.4, 0.6, 0.72],
        "val_acc": [0.35, 0.55, 0.68],
    }
    plot_history(demo, "plots")
    plot_confusion_matrix(
        np.array([[5, 1], [2, 4]]), ["A", "B"], "plots/demo_cm.png"
    )
    print("wrote demo plots to plots/")
