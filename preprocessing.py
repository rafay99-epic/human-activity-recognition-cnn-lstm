"""
preprocessing.py  —  STAGE 1 of the two-stage pipeline
======================================================

Why a separate preprocessing stage?
------------------------------------
Decoding MP4s and resizing frames is by far the most expensive part of a video
pipeline.  Doing it *every epoch* would waste enormous CPU time and make
training I/O bound.  Instead we decode each video exactly **once**, sample the
25 frames, resize to 250x250, and cache the result to disk.  Training then
reads these tiny, already-decoded tensors, which is dramatically faster.

Cache format — why one ``.npy`` file per video (uint8)
------------------------------------------------------
We considered the alternatives requested in the brief:

*   **One big ``.pt`` / HDF5 / LMDB file**  – great sequential throughput, but a
    single corrupt write can poison the whole dataset and resuming a partial
    preprocessing run is awkward.
*   **WebDataset shards** – excellent for *streaming from cloud storage*, overkill
    for a 15 GB local dataset and adds a dependency.
*   **One ``.npy`` per video (uint8)** ← our choice.
    - ``uint8`` keeps each sample at ``25*250*250*3 ≈ 4.7 MB`` (≈5 GB total),
      4x smaller than fp32, so the cache fits comfortably next to the raw data.
    - The OS page cache will keep hot samples in RAM automatically without us
      ever loading the whole set – memory efficient by construction.
    - Lazy per-file loads map perfectly onto a multi-worker DataLoader.
    - **Fault tolerant**: each video is independent, so we can re-run this
      script any time and it simply *skips files already cached*.  A crash
      costs you at most one video.
    - ``np.load(mmap_mode='r')`` is available if we ever want memory-mapped
      reads.

What this script produces
-------------------------
    cache/
    ├── samples/
    │   ├── Clapping__video001.npy      # (25, 250, 250, 3) uint8
    │   ├── ...
    ├── manifest.json   # list of {path, label, class_name} for every sample
    └── class_mapping.json  # {"Clapping": 0, ...} and reverse mapping + meta

Usage
-----
    python preprocessing.py            # uses paths from config.py
    python preprocessing.py --force    # re-decode even if cache exists
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import CFG
from utils import sample_frames


SAMPLES_SUBDIR = "samples"
MANIFEST_NAME = "manifest.json"
CLASS_MAPPING_NAME = "class_mapping.json"


# --------------------------------------------------------------------------- #
# 1. Dataset discovery                                                        #
# --------------------------------------------------------------------------- #
@dataclass
class VideoItem:
    """A single raw video to be processed."""
    video_path: str
    class_name: str
    label: int
    out_path: str          # where its .npy cache will live


def discover_classes(dataset_dir: str) -> List[str]:
    """Return the sorted list of class names (= immediate sub-directory names).

    Classes and videos are *discovered automatically* from the directory tree –
    nothing is hardcoded.  Sorting makes the label assignment deterministic
    across machines and runs.
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}\n"
            "Set HAR_DATASET_DIR or edit config.py to point at your dataset."
        )
    classes = [
        d
        for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d)) and not d.startswith(".")
    ]
    if not classes:
        raise RuntimeError(f"No class sub-directories found inside {dataset_dir}")
    return sorted(classes)


def discover_videos(
    dataset_dir: str,
    class_to_idx: Dict[str, int],
    samples_dir: str,
    valid_ext: Tuple[str, ...],
) -> List[VideoItem]:
    """Walk every class folder and build a VideoItem for each video file."""
    items: List[VideoItem] = []
    for class_name, label in class_to_idx.items():
        class_dir = os.path.join(dataset_dir, class_name)
        for root, _dirs, files in os.walk(class_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(valid_ext):
                    continue
                video_path = os.path.join(root, fname)
                # Unique, collision-free cache name: <class>__<relpath flattened>.
                rel = os.path.relpath(video_path, class_dir)
                stem = rel.replace(os.sep, "_")
                safe_class = class_name.replace(os.sep, "_")
                out_name = f"{safe_class}__{stem}.npy"
                out_path = os.path.join(samples_dir, out_name)
                items.append(
                    VideoItem(video_path, class_name, label, out_path)
                )
    return items


# --------------------------------------------------------------------------- #
# 2. Per-video worker                                                         #
# --------------------------------------------------------------------------- #
def _process_one(args: Tuple[str, str, int, str, bool]) -> Tuple[str, int, Optional[str]]:
    """Decode one video and write its .npy cache.

    Runs inside a worker process (CPU-bound decoding parallelises well across
    processes; threads would be throttled by OpenCV/GIL).  Returns
    ``(out_path, label, error_or_None)`` so the parent can build the manifest
    and report failures without crashing the whole run.
    """
    video_path, out_path, label, _class_name, force = args
    try:
        if (not force) and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            return out_path, label, None  # already cached – skip (resumable!)

        frames = sample_frames(video_path, CFG.seq_len, CFG.image_size)
        if frames is None:
            return out_path, label, f"unreadable/empty video: {video_path}"

        # Atomic write: tmp file then replace, so a killed worker never leaves a
        # half-written .npy that training would later choke on.
        tmp = out_path + ".tmp.npy"
        np.save(tmp, frames)
        os.replace(tmp, out_path)
        return out_path, label, None
    except Exception as exc:  # noqa: BLE001 - we want to keep going
        return out_path, label, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# 3. Orchestration                                                            #
# --------------------------------------------------------------------------- #
def run_preprocessing(force: bool = False) -> None:
    CFG.ensure_dirs()
    samples_dir = os.path.join(CFG.cache_dir, SAMPLES_SUBDIR)
    os.makedirs(samples_dir, exist_ok=True)

    print(f"[preprocess] dataset : {CFG.dataset_dir}")
    print(f"[preprocess] cache   : {CFG.cache_dir}")

    classes = discover_classes(CFG.dataset_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    print(f"[preprocess] discovered {len(classes)} classes: {classes}")

    items = discover_videos(
        CFG.dataset_dir, class_to_idx, samples_dir, CFG.valid_video_ext
    )
    if not items:
        raise RuntimeError("No video files discovered – check valid_video_ext / dataset path.")
    print(f"[preprocess] discovered {len(items)} videos total")

    # Per-class counts (sanity check that discovery worked).
    per_class: Dict[str, int] = {c: 0 for c in classes}
    for it in items:
        per_class[it.class_name] += 1
    for c in classes:
        print(f"    {c:35s}: {per_class[c]} videos")

    # ---- parallel processing -------------------------------------------- #
    task_args = [
        (it.video_path, it.out_path, it.label, it.class_name, force) for it in items
    ]
    manifest: List[Dict[str, object]] = []
    failures: List[str] = []

    workers = max(1, CFG.preprocess_workers)
    t0 = time.time()
    done = 0
    total = len(task_args)

    def _record(out_path: str, label: int, err: Optional[str]) -> None:
        nonlocal done
        done += 1
        if err is None:
            manifest.append(
                {
                    "path": os.path.relpath(out_path, CFG.cache_dir),
                    "label": int(label),
                    "class_name": idx_to_class[label],
                }
            )
        else:
            failures.append(err)
        if done % 25 == 0 or done == total:
            rate = done / max(1e-6, time.time() - t0)
            print(f"    {done}/{total} processed ({rate:.1f} vids/s)", flush=True)

    if workers <= 1:
        # Sequential, in-process path: no spawn overhead, and it respects any
        # runtime config overrides (handy for tiny datasets / debugging).
        print("[preprocess] decoding sequentially (1 worker)...")
        for a in task_args:
            _record(*_process_one(a))
    else:
        print(f"[preprocess] decoding with {workers} worker process(es)...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process_one, a): a for a in task_args}
            for fut in as_completed(futures):
                _record(*fut.result())

    # Stable ordering so splits are reproducible regardless of completion order.
    manifest.sort(key=lambda m: m["path"])

    # ---- persist manifest + class mapping -------------------------------- #
    with open(os.path.join(CFG.cache_dir, MANIFEST_NAME), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    mapping = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        "num_classes": len(classes),
        "seq_len": CFG.seq_len,
        "image_size": CFG.image_size,
        "num_samples": len(manifest),
    }
    with open(os.path.join(CFG.cache_dir, CLASS_MAPPING_NAME), "w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2)

    dt = time.time() - t0
    print(f"\n[preprocess] DONE: {len(manifest)} samples cached in {dt:.1f}s")
    if failures:
        print(f"[preprocess] {len(failures)} video(s) FAILED (skipped):")
        for f in failures[:20]:
            print(f"    - {f}")
        if len(failures) > 20:
            print(f"    ... and {len(failures) - 20} more")
    print(f"[preprocess] manifest      : {os.path.join(CFG.cache_dir, MANIFEST_NAME)}")
    print(f"[preprocess] class mapping : {os.path.join(CFG.cache_dir, CLASS_MAPPING_NAME)}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HAR video preprocessing / caching")
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-decode and overwrite even if a cached .npy already exists.",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_preprocessing(force=args.force)
    sys.exit(0)
