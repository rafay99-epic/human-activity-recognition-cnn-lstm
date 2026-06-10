"""
inference.py  —  predict the activity in a single unseen video
==============================================================

Exposes the required convenience function::

    predict_video(video_path) -> {
        "predicted_class": str,
        "confidence": float,
        "probabilities": {class_name: float, ...},
    }

Crucially, inference reuses the **same** ``sample_frames`` and
``frames_uint8_to_tensor`` helpers from ``utils.py`` that preprocessing/training
use, so a video is sampled and normalised identically at train and inference
time – no train/serve skew.

The model + class mapping are loaded from a checkpoint (``best.pt`` by default).
A module-level cache means repeated calls to ``predict_video`` don't reload the
checkpoint every time.

CLI::

    python inference.py /path/to/clip.mp4
    python inference.py /path/to/clip.mp4 --latest --topk 3
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from config import CFG
from model import build_model
from utils import (
    frames_uint8_to_tensor,
    get_device,
    load_checkpoint,
    sample_frames,
)


# Module-level cache: (model, idx_to_class, device) so we load the heavy
# checkpoint only once per process.
_CACHE: Dict[str, object] = {}


def _load_model(checkpoint_name: str = "best.pt"):
    """Load (and cache) the model + class mapping from a checkpoint."""
    cache_key = f"model::{checkpoint_name}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    device = get_device()
    ckpt_path = os.path.join(CFG.checkpoint_dir, checkpoint_name)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    if ckpt is None:
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Train a model first (python train.py)."
        )

    num_classes = int(ckpt["num_classes"])
    # idx_to_class keys may be strings (from JSON) or ints – normalise to int.
    raw_map = ckpt["idx_to_class"]
    idx_to_class = {int(k): v for k, v in raw_map.items()}

    model = build_model(num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bundle = {"model": model, "idx_to_class": idx_to_class, "device": device}
    _CACHE[cache_key] = bundle
    return bundle


@torch.no_grad()
def predict_video(
    video_path: str,
    checkpoint_name: str = "best.pt",
) -> Dict[str, object]:
    """Predict the activity class of one video.

    Returns a dict::

        {
          "predicted_class": <str>,
          "confidence":      <float in [0,1]>,
          "probabilities":   {class_name: prob, ...},  # sums to 1
        }

    Raises ``FileNotFoundError`` if the video or checkpoint is missing, and
    ``ValueError`` if the video could not be decoded.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    bundle = _load_model(checkpoint_name)
    model = bundle["model"]
    idx_to_class = bundle["idx_to_class"]
    device = bundle["device"]

    # ---- identical preprocessing to training --------------------------- #
    frames = sample_frames(video_path, CFG.seq_len, CFG.image_size)
    if frames is None:
        raise ValueError(f"Could not decode any frames from: {video_path}")
    clip = frames_uint8_to_tensor(frames, CFG.norm_mean, CFG.norm_std)  # (T,C,H,W)
    clip = clip.unsqueeze(0).to(device)  # add batch dim -> (1,T,C,H,W)

    # ---- forward pass --------------------------------------------------- #
    logits = model(clip)
    probs = F.softmax(logits, dim=1).squeeze(0).cpu()  # (num_classes,)

    conf, pred_idx = torch.max(probs, dim=0)
    predicted_class = idx_to_class[int(pred_idx)]
    probabilities = {
        idx_to_class[i]: float(probs[i]) for i in range(len(idx_to_class))
    }

    return {
        "predicted_class": predicted_class,
        "confidence": float(conf),
        "probabilities": probabilities,
    }


def _pretty_print(result: Dict[str, object], topk: Optional[int]) -> None:
    print("\n=============== PREDICTION ===============")
    print(f"  predicted class : {result['predicted_class']}")
    print(f"  confidence      : {result['confidence']:.4f}")
    print("  class probabilities:")
    items = sorted(
        result["probabilities"].items(), key=lambda kv: kv[1], reverse=True
    )
    if topk:
        items = items[:topk]
    for name, p in items:
        bar = "█" * int(round(p * 30))
        print(f"    {name:35s} {p:6.4f}  {bar}")
    print("=========================================\n")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Predict activity for one video")
    parser.add_argument("video_path", help="Path to the .mp4 (or other) video file")
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Use checkpoints/latest.pt instead of best.pt.",
    )
    parser.add_argument(
        "--topk", type=int, default=None, help="Only print the top-k classes."
    )
    args = parser.parse_args(argv)

    checkpoint_name = "latest.pt" if args.latest else "best.pt"
    result = predict_video(args.video_path, checkpoint_name=checkpoint_name)
    _pretty_print(result, args.topk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
