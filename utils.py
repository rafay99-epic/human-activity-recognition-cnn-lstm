"""
utils.py
========
Cross-cutting helpers shared by every stage of the pipeline:

*   Reproducibility (``set_seed``).
*   Device / hardware detection (``get_device``, ``describe_device``).
*   Mixed-precision helpers that work across PyTorch versions
    (``make_grad_scaler``, ``autocast_ctx``).
*   Frame extraction from a video file (``sample_frames``) – used by both the
    preprocessing stage *and* the single-video inference path so that training
    and inference are guaranteed to see identical pre-processing.
*   Frame normalisation (``frames_uint8_to_tensor``).
*   Robust, atomic checkpoint saving / loading
    (``save_checkpoint``, ``load_checkpoint``).
*   Metric computation (``compute_classification_metrics``).
*   An ``AverageMeter`` for running means.

Keeping these here avoids circular imports and means the "one true way" to do
something (e.g. sample frames) lives in exactly one place.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# OpenCV is only needed for video decoding.  Importing lazily inside functions
# would slow the hot path, so we import here but guard with a helpful message.
try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "OpenCV (opencv-python) is required for video decoding. "
        "Install it via `pip install opencv-python-headless`."
    ) from exc


# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG we touch so runs are reproducible.

    Parameters
    ----------
    seed:
        The integer seed applied to python ``random``, NumPy and torch (CPU &
        CUDA).
    deterministic:
        If True, force cuDNN into deterministic mode.  This makes results bit
        reproducible at the cost of some throughput.  We expose it via the
        config so the user can choose speed vs. determinism.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Opt into deterministic algorithms where available (no hard error if
        # an op has no deterministic implementation).
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:  # older torch without warn_only
            torch.use_deterministic_algorithms(True)
    else:
        # benchmark=True lets cuDNN pick the fastest conv algo for our fixed
        # input size – a real throughput win because our shapes never change.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - signature fixed by torch
    """Per-DataLoader-worker seeding so augmentation/shuffling is reproducible."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------- #
# Device / hardware                                                           #
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    """Return the best available device: CUDA > Apple MPS > CPU.

    The target hardware is an NVIDIA Quadro P2000 (CUDA), but supporting MPS
    (Apple Silicon) and CPU means the exact same code runs for local
    development on a laptop.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Human readable one-liner describing the device for logging."""
    if device.type == "cuda":
        idx = device.index or 0
        name = torch.cuda.get_device_name(idx)
        total = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        return f"CUDA: {name} ({total:.1f} GB VRAM)"
    if device.type == "mps":
        return "Apple MPS (Metal) GPU"
    return f"CPU ({os.cpu_count()} cores)"


def amp_supported(device: torch.device) -> bool:
    """AMP (fp16) is only worth using on CUDA for this project."""
    return device.type == "cuda"


def make_grad_scaler(enabled: bool) -> "torch.amp.GradScaler":
    """Create a GradScaler in a version-robust way.

    PyTorch 2.3+ moved ``GradScaler`` to ``torch.amp`` with a ``device_type``
    argument; older versions used ``torch.cuda.amp.GradScaler``.  We support
    both so the code is not pinned to a single PyTorch release.
    """
    try:  # modern API
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - legacy fallback
        return torch.cuda.amp.GradScaler(enabled=enabled)


@contextmanager
def autocast_ctx(device: torch.device, enabled: bool):
    """Mixed-precision context manager that degrades gracefully off-CUDA."""
    if enabled and device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            yield
    else:
        # No-op context so call sites stay clean.
        yield


# --------------------------------------------------------------------------- #
# Frame sampling & normalisation  (THE single source of truth)               #
# --------------------------------------------------------------------------- #
def _uniform_indices(num_frames: int, seq_len: int) -> List[int]:
    """Return ``seq_len`` indices spread uniformly across ``num_frames``.

    *   If the video has at least ``seq_len`` frames we pick evenly spaced
        indices (``np.linspace``) so the whole clip is represented.
    *   If it is *shorter* than ``seq_len`` we still produce ``seq_len`` indices
        by sampling with replacement (the last valid frame is repeated as
        needed).  This is the graceful handling of short videos.
    """
    if num_frames <= 0:
        return [0] * seq_len
    if num_frames >= seq_len:
        return np.linspace(0, num_frames - 1, seq_len).astype(int).tolist()
    # Short clip: spread what we have, repeating frames to reach seq_len.
    idx = np.linspace(0, num_frames - 1, seq_len)
    return np.clip(np.round(idx), 0, num_frames - 1).astype(int).tolist()


def sample_frames(
    video_path: str,
    seq_len: int,
    image_size: int,
) -> Optional[np.ndarray]:
    """Decode ``video_path`` and return ``seq_len`` RGB frames as uint8.

    Returns an array of shape ``(seq_len, image_size, image_size, 3)`` with
    dtype ``uint8`` (channels last, RGB order), or ``None`` if the video could
    not be opened / has no readable frames.

    This function is intentionally OpenCV-only (no torchvision video backend)
    because OpenCV is fast, ubiquitous and avoids extra runtime deps.  It is
    used by BOTH preprocessing and inference, guaranteeing identical sampling.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = _uniform_indices(total if total > 0 else seq_len, seq_len)
    wanted_set = sorted(set(wanted))

    # Decode only the frames we actually need.  For most codecs a sequential
    # read with frame-index gating is faster and far more reliable than
    # repeatedly seeking with CAP_PROP_POS_FRAMES, so we read sequentially and
    # grab frames as their index comes up.
    grabbed: Dict[int, np.ndarray] = {}
    next_target_pos = 0
    cur = 0
    max_needed = wanted_set[-1]
    while cur <= max_needed and next_target_pos < len(wanted_set):
        ok, frame = cap.read()
        if not ok:
            break
        if cur == wanted_set[next_target_pos]:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame, (image_size, image_size), interpolation=cv2.INTER_AREA
            )
            grabbed[cur] = frame
            next_target_pos += 1
        cur += 1
    cap.release()

    if not grabbed:
        return None

    # Build the final (seq_len, H, W, 3) stack honouring repeated indices.
    # Any index we failed to read falls back to the nearest successfully read
    # frame so the output is always fully populated.
    available = sorted(grabbed.keys())
    out = np.empty((seq_len, image_size, image_size, 3), dtype=np.uint8)
    for i, idx in enumerate(wanted):
        if idx in grabbed:
            out[i] = grabbed[idx]
        else:
            nearest = min(available, key=lambda a: abs(a - idx))
            out[i] = grabbed[nearest]
    return out


def frames_uint8_to_tensor(
    frames: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Convert a ``(T, H, W, C)`` uint8 array to a normalised float tensor.

    Output shape is ``(T, C, H, W)`` (channels first, what conv layers expect),
    scaled to [0,1] then standardised with ``mean``/``std``.

    We keep frames on disk as uint8 (4x smaller than fp32) and only pay the
    float conversion here, lazily, per sample.  This is the key memory win.
    """
    t = torch.from_numpy(np.ascontiguousarray(frames))      # (T,H,W,C) uint8
    t = t.permute(0, 3, 1, 2).contiguous().float().div_(255.0)  # (T,C,H,W) [0,1]
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
    t.sub_(mean_t).div_(std_t)
    return t


# --------------------------------------------------------------------------- #
# Checkpointing (atomic & robust)                                            #
# --------------------------------------------------------------------------- #
def save_checkpoint(state: dict, checkpoint_dir: str, is_best: bool) -> None:
    """Atomically persist a training checkpoint.

    We always write/replace ``latest.pt`` and, when this is the best model so
    far, ``best.pt``.  Writes go to a temp file first and are then ``os.replace``-d
    into place, which is atomic on POSIX/NTFS – so a crash mid-write can never
    corrupt an existing good checkpoint (fault tolerance requirement).
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    tmp_path = latest_path + ".tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, latest_path)  # atomic
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best.pt")
        shutil.copyfile(latest_path, best_path)


def load_checkpoint(
    path: str, map_location: Optional[torch.device] = None
) -> Optional[dict]:
    """Load a checkpoint if it exists, else return ``None``.

    ``weights_only`` is set to False because our checkpoint stores arbitrary
    python objects (history dicts, class mapping).  We only ever load our own
    checkpoints, so this is safe.
    """
    if not os.path.isfile(path):
        return None
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - older torch w/o weights_only kwarg
        return torch.load(path, map_location=map_location)


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #
def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> Dict[str, object]:
    """Compute accuracy, macro precision/recall/F1 and the confusion matrix.

    Uses scikit-learn for correctness and zero-division safety.  Returns a
    plain dict (json-friendly except for the numpy confusion matrix).
    """
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    # Defensive: an empty split (e.g. a tiny dataset where val/test got no
    # samples) would make sklearn raise. Return well-defined zeros instead of
    # crashing the training loop.
    if len(y_true) == 0:
        return {
            "accuracy": float("nan"),
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "confusion_matrix": np.zeros((num_classes, num_classes), dtype=int),
        }

    labels = list(range(num_classes))
    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": acc,
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": cm,  # numpy array (num_classes x num_classes)
    }


# --------------------------------------------------------------------------- #
# Small utilities                                                            #
# --------------------------------------------------------------------------- #
class AverageMeter:
    """Tracks a running average (e.g. of the loss) over an epoch."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(1, self.count)


def save_json(obj: dict, path: str) -> None:
    """Dump a dict to JSON, converting numpy types to native python."""

    def _default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_default)
