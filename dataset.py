"""
dataset.py  —  STAGE 2 data access
==================================

Reads the cache produced by ``preprocessing.py`` and exposes:

*   ``CachedVideoDataset`` – a ``torch.utils.data.Dataset`` that lazily loads
    one ``.npy`` sample at a time (never the whole dataset → memory safe).
*   ``load_manifest`` / ``load_class_mapping`` – read the cache metadata.
*   ``stratified_split`` – split the manifest into train/val/test preserving
    class balance.
*   ``build_dataloaders`` – construct tuned ``DataLoader``s for all three
    splits in one call.

Lazy loading is the crux of memory efficiency: ``__getitem__`` opens exactly
one small uint8 array, converts it to a normalised tensor, and returns it.  The
DataLoader's worker processes do this in parallel and prefetch ahead of the GPU.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import CFG
from preprocessing import CLASS_MAPPING_NAME, MANIFEST_NAME
from utils import frames_uint8_to_tensor, seed_worker


# --------------------------------------------------------------------------- #
# Metadata loading                                                            #
# --------------------------------------------------------------------------- #
def load_manifest(cache_dir: str) -> List[Dict[str, object]]:
    path = os.path.join(cache_dir, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Manifest not found at {path}. Run `python preprocessing.py` first."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_class_mapping(cache_dir: str) -> Dict[str, object]:
    path = os.path.join(cache_dir, CLASS_MAPPING_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Class mapping not found at {path}. Run `python preprocessing.py` first."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Stratified train / val / test split                                         #
# --------------------------------------------------------------------------- #
def stratified_split(
    manifest: List[Dict[str, object]],
    val_split: float,
    test_split: float,
    seed: int,
    num_classes: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Split manifest *indices* into train/val/test, preserving class balance.

    We use scikit-learn's ``train_test_split`` with ``stratify`` twice:
    first to peel off the test set, then to peel validation off the remainder.

    Graceful fallback
    -----------------
    Stratified splitting requires at least 2 samples per class in each split.
    If a class is too rare for that (e.g. a class with a single video), sklearn
    raises.  We catch that and fall back to a *per-class manual* split that
    guarantees every class is represented in train and degrades gracefully for
    tiny classes (a 1-sample class goes entirely to train).  The chosen path is
    printed so the behaviour is transparent.
    """
    labels = np.array([int(m["label"]) for m in manifest])
    indices = np.arange(len(manifest))

    try:
        from sklearn.model_selection import train_test_split

        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=test_split,
            random_state=seed,
            stratify=labels,
        )
        # Validation fraction is taken from the *remaining* data, so rescale it.
        rel_val = val_split / (1.0 - test_split)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=rel_val,
            random_state=seed,
            stratify=labels[train_val_idx],
        )
        return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()

    except (ValueError, ImportError) as exc:
        print(f"[split] stratified split unavailable ({exc}); using manual fallback.")
        return _manual_stratified_split(
            labels, val_split, test_split, seed, num_classes
        )


def _manual_stratified_split(
    labels: np.ndarray,
    val_split: float,
    test_split: float,
    seed: int,
    num_classes: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Per-class shuffle-and-slice split that never crashes on tiny classes."""
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for c in range(num_classes):
        cls_idx = np.where(labels == c)[0]
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_test = int(round(n * test_split))
        n_val = int(round(n * val_split))
        if n >= 3:
            # Guarantee every split gets at least one sample (and train keeps
            # at least one too) when the class is big enough to allow it.
            n_test = max(1, n_test)
            n_val = max(1, n_val)
            while n_test + n_val >= n:
                if n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
        else:
            # Tiny class (1-2 samples): keep them all in train so the model can
            # still learn the class; nothing left over to validate/test on.
            n_test = 0
            n_val = 0
        test_idx.extend(cls_idx[:n_test].tolist())
        val_idx.extend(cls_idx[n_test : n_test + n_val].tolist())
        train_idx.extend(cls_idx[n_test + n_val :].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


def print_split_stats(
    manifest: List[Dict[str, object]],
    split_indices: Dict[str, Sequence[int]],
    idx_to_class: Dict[int, str],
) -> None:
    """Pretty-print per-class counts for each split."""
    num_classes = len(idx_to_class)
    print("\n[split] per-class sample counts")
    header = f"{'class':35s} | {'train':>6s} {'val':>5s} {'test':>5s} {'total':>6s}"
    print(header)
    print("-" * len(header))
    counts = {
        name: {c: 0 for c in range(num_classes)} for name in split_indices
    }
    for name, idxs in split_indices.items():
        for i in idxs:
            counts[name][int(manifest[i]["label"])] += 1
    for c in range(num_classes):
        tr = counts["train"][c]
        va = counts["val"][c]
        te = counts["test"][c]
        print(f"{idx_to_class[c]:35s} | {tr:6d} {va:5d} {te:5d} {tr+va+te:6d}")
    print("-" * len(header))
    totals = {name: len(idxs) for name, idxs in split_indices.items()}
    print(
        f"{'TOTAL':35s} | {totals['train']:6d} {totals['val']:5d} "
        f"{totals['test']:5d} {sum(totals.values()):6d}\n"
    )


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #
class CachedVideoDataset(Dataset):
    """Lazily serves cached (25,250,250,3) uint8 clips as normalised tensors.

    Parameters
    ----------
    manifest:
        Full list of sample dicts (path/label/class_name).
    indices:
        Subset of manifest positions this dataset instance should expose.
    cache_dir:
        Root of the cache (paths in the manifest are relative to it).
    """

    def __init__(
        self,
        manifest: List[Dict[str, object]],
        indices: Sequence[int],
        cache_dir: str,
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        self.manifest = manifest
        self.indices = list(indices)
        self.cache_dir = cache_dir
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        rec = self.manifest[self.indices[i]]
        npy_path = os.path.join(self.cache_dir, str(rec["path"]))
        # Lazy load: one small array off disk (often served from the OS page
        # cache after the first epoch, so it's effectively RAM-speed without us
        # ever holding the whole dataset).
        frames = np.load(npy_path)                  # (T,H,W,C) uint8
        clip = frames_uint8_to_tensor(frames, self.mean, self.std)  # (T,C,H,W) f32
        label = int(rec["label"])
        return clip, label


# --------------------------------------------------------------------------- #
# DataLoader construction                                                     #
# --------------------------------------------------------------------------- #
def build_dataloaders(
    cache_dir: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, object]]:
    """Build train/val/test DataLoaders + return metadata.

    Returns ``(train_loader, val_loader, test_loader, meta)`` where ``meta``
    contains the class mapping, the split indices and the manifest so callers
    (train/test scripts) can compute statistics and labels.

    DataLoader tuning (see README for the reasoning):
        * num_workers       – parallel decode of cached samples
        * pin_memory        – page-locked host buffers → faster async H2D copy
        * persistent_workers– avoid re-spawning workers every epoch
        * prefetch_factor   – each worker stages this many batches ahead
        * drop_last (train) – keeps batch shapes constant (kinder to cuDNN/AMP)
    """
    cache_dir = cache_dir or CFG.cache_dir
    manifest = load_manifest(cache_dir)
    mapping = load_class_mapping(cache_dir)
    num_classes = int(mapping["num_classes"])
    idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}

    train_idx, val_idx, test_idx = stratified_split(
        manifest, CFG.val_split, CFG.test_split, CFG.seed, num_classes
    )
    split_indices = {"train": train_idx, "val": val_idx, "test": test_idx}
    print_split_stats(manifest, split_indices, idx_to_class)

    def make_ds(idxs: Sequence[int]) -> CachedVideoDataset:
        return CachedVideoDataset(
            manifest, idxs, cache_dir, CFG.norm_mean, CFG.norm_std
        )

    train_ds = make_ds(train_idx)
    val_ds = make_ds(val_idx)
    test_ds = make_ds(test_idx)

    # When num_workers == 0, persistent_workers/prefetch_factor must NOT be set.
    common = dict(
        batch_size=CFG.batch_size,
        num_workers=CFG.num_workers,
        pin_memory=CFG.pin_memory,
        worker_init_fn=seed_worker,
    )
    if CFG.num_workers > 0:
        common["persistent_workers"] = CFG.persistent_workers
        common["prefetch_factor"] = CFG.prefetch_factor

    g = torch.Generator()
    g.manual_seed(CFG.seed)

    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=True, generator=g, **common
    )
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)

    meta = {
        "num_classes": num_classes,
        "idx_to_class": idx_to_class,
        "class_to_idx": {k: int(v) for k, v in mapping["class_to_idx"].items()},
        "split_indices": split_indices,
        "manifest": manifest,
    }
    return train_loader, val_loader, test_loader, meta
