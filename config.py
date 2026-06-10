"""
config.py
=========
Single source of truth for every tunable knob in the project.

Everything that the preprocessing, dataset, model, training, testing and
inference scripts need is defined here as a frozen dataclass instance called
``CFG``.  Import it everywhere with::

    from config import CFG

Design notes / why a dataclass instead of a YAML file
-----------------------------------------------------
*   A dataclass gives us type hints, IDE autocompletion and a single place to
    document each field.
*   It is trivially serialisable (``dataclasses.asdict``) so we can dump the
    exact configuration that produced a checkpoint into that checkpoint for
    full reproducibility.
*   No extra dependency (PyYAML) and no risk of an untyped string sneaking in.

All paths are resolved relative to this file so the project is location
independent – you can clone it anywhere and it will still work.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Tuple

# Absolute path of the directory that contains this file (the project root).
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _abs(*parts: str) -> str:
    """Join ``parts`` onto the project root and return an absolute path."""
    return os.path.join(PROJECT_ROOT, *parts)


@dataclass(frozen=True)
class Config:
    # ------------------------------------------------------------------ #
    # Paths                                                              #
    # ------------------------------------------------------------------ #
    # Raw dataset: one sub-folder per class, each containing .mp4 files.
    # The folder name shipped with the task contains spaces, hence the quotes
    # you would use on the shell.  Override with the HAR_DATASET_DIR env var.
    dataset_dir: str = os.environ.get(
        "HAR_DATASET_DIR",
        _abs("Human Activity Recognition - Video Dataset"),
    )
    # Where the preprocessed (decoded + resized) tensors are cached.
    cache_dir: str = os.environ.get("HAR_CACHE_DIR", _abs("cache"))
    # Where checkpoints / metrics / plots are written.
    checkpoint_dir: str = os.environ.get("HAR_CHECKPOINT_DIR", _abs("checkpoints"))
    plots_dir: str = _abs("plots")

    # ------------------------------------------------------------------ #
    # Video / frame sampling                                             #
    # ------------------------------------------------------------------ #
    seq_len: int = 25                 # frames sampled uniformly per video
    image_size: int = 250             # frames resized to image_size x image_size
    channels: int = 3                 # RGB

    # Normalisation applied at *load* time (frames are cached as uint8).
    # Simple symmetric normalisation maps [0,1] -> [-1,1]; works well for a
    # from-scratch network and avoids ImageNet statistics (no pretraining!).
    norm_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    norm_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)

    # ------------------------------------------------------------------ #
    # Dataset splitting                                                  #
    # ------------------------------------------------------------------ #
    val_split: float = 0.10           # ~10 % validation
    test_split: float = 0.10          # ~10 % test  (=> ~80 % train)
    seed: int = 42                    # global reproducibility seed

    # ------------------------------------------------------------------ #
    # Model architecture (custom CNN + LSTM, NO pretrained weights)      #
    # ------------------------------------------------------------------ #
    # Output channels of each CNN block.  The stem uses cnn_channels[0]; each
    # subsequent value adds one conv+pool block.  Keep it modest for a 5 GB GPU.
    cnn_channels: Tuple[int, ...] = (32, 64, 128, 256)
    cnn_feature_dim: int = 256        # dimensionality fed into the LSTM
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    bidirectional: bool = False       # unidirectional keeps memory + params low
    dropout: float = 0.4              # used in CNN head, LSTM and classifier

    # ------------------------------------------------------------------ #
    # Training                                                           #
    # ------------------------------------------------------------------ #
    batch_size: int = 4               # safe default for 5 GB VRAM @ 250px/25f
    grad_accum_steps: int = 4         # effective batch = batch_size * this = 16
    epochs: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0       # max global grad norm (0/None disables)
    label_smoothing: float = 0.05

    # LR scheduler (ReduceLROnPlateau on validation loss).
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 3

    # Early stopping (epochs without val-loss improvement before we stop).
    early_stopping_patience: int = 10

    use_amp: bool = True              # automatic mixed precision (fp16/bf16)

    # ------------------------------------------------------------------ #
    # DataLoader                                                         #
    # ------------------------------------------------------------------ #
    # num_workers: rule of thumb = min(physical_cores, 8).  0 => main process.
    num_workers: int = min(8, (os.cpu_count() or 2))
    prefetch_factor: int = 4          # batches each worker prefetches
    pin_memory: bool = True           # faster host->GPU copies (ignored on CPU)
    persistent_workers: bool = True   # keep workers alive between epochs

    # ------------------------------------------------------------------ #
    # Preprocessing                                                      #
    # ------------------------------------------------------------------ #
    # Worker processes used by preprocessing.py.  Video decoding is CPU bound
    # so we can use all cores here.
    preprocess_workers: int = max(1, (os.cpu_count() or 2))
    valid_video_ext: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    # ------------------------------------------------------------------ #
    # Misc                                                               #
    # ------------------------------------------------------------------ #
    # Set True for fully deterministic (but slightly slower) cuDNN behaviour.
    deterministic: bool = False
    log_interval: int = 10            # batches between progress prints

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        """Create all output directories if they do not yet exist."""
        for d in (self.cache_dir, self.checkpoint_dir, self.plots_dir):
            os.makedirs(d, exist_ok=True)

    @property
    def cnn_input_shape(self) -> Tuple[int, int, int]:
        return (self.channels, self.image_size, self.image_size)

    def to_dict(self) -> dict:
        return asdict(self)


# The one global instance every other module imports.
CFG = Config()


if __name__ == "__main__":
    # `python config.py` pretty-prints the active configuration.
    import json

    print(json.dumps(CFG.to_dict(), indent=2, default=str))
