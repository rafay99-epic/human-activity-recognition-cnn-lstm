# Human Activity Recognition (HAR) — Custom CNN + LSTM (from scratch, PyTorch)

A production-quality, **memory-efficient**, **fault-tolerant** video-classification
pipeline that recognises human activities from short MP4 clips. It trains a
**custom CNN feature extractor + LSTM built entirely from scratch** — no
pretrained backbones, no transfer learning, no ImageNet weights — and is tuned
to train on a low-resource machine (e.g. **NVIDIA Quadro P2000 / 5 GB VRAM,
16 GB RAM**). It also runs on a CPU or an Apple-Silicon (MPS) Mac for local
development.

The 7 activity classes:

```
Clapping · Meet and Split · Sitting · Standing Still ·
Walking · Walking While Reading Book · Walking While Using Phone
```

---

## Table of contents
1. [The assignment (original prompt)](#1-the-assignment-original-prompt)
2. [What you need before you start](#2-what-you-need-before-you-start)
3. [Get the code](#3-get-the-code)
4. [Put the dataset in place](#4-put-the-dataset-in-place)
5. [Run it — the easy way (one script)](#5-run-it--the-easy-way-one-script)
6. [Run it — the manual way (understand each step)](#6-run-it--the-manual-way-understand-each-step)
7. [Predict a single video](#7-predict-a-single-video)
8. [Project structure — what each file does](#8-project-structure--what-each-file-does)
9. [The model architecture](#9-the-model-architecture)
10. [How the data pipeline works (and why it's fast)](#10-how-the-data-pipeline-works-and-why-its-fast)
11. [Performance & memory choices](#11-performance--memory-choices)
12. [Outputs you get](#12-outputs-you-get)
13. [Resuming after a crash / interruption](#13-resuming-after-a-crash--interruption)
14. [Tuning for your hardware](#14-tuning-for-your-hardware)
15. [Troubleshooting](#15-troubleshooting)

---

## 1. The assignment (original prompt)

> **Build a complete Human Activity Recognition (HAR) video classification
> project in PyTorch for a custom video dataset.** Produce a production-quality,
> memory-efficient, fault-tolerant training pipeline that uses the full dataset
> and trains fast on a low-resource machine.
>
> **Dataset:** one folder per activity class, each containing MP4 videos
> (~1,100+ videos, ~15 GB, exactly 7 classes). Discover classes and videos
> automatically — never hardcode counts. Never load the whole dataset into RAM
> or GPU memory.
>
> **Hardware target:** NVIDIA Quadro P2000 (5 GB VRAM), 16 GB RAM, multi-core CPU.
> Optimise for speed and throughput, not just correctness.
>
> **Model:** a *custom* CNN + LSTM. Build the CNN feature extractor from scratch
> — **no pretrained model, no transfer learning, no ImageNet weights, no
> ResNet/EfficientNet/MobileNet/ConvNeXt/ViT/Swin or any pretrained backbone.**
> Sample exactly 25 frames per video, resize to 250×250, normalise, pass each
> frame through the custom CNN, feed the sequence into a native `nn.LSTM`, use
> the final LSTM output to classify into the 7 classes.
>
> **Two-stage data pipeline:** (1) a preprocessing/caching script that decodes
> each video once, uniformly samples 25 frames (handling short videos
> gracefully), resizes, and caches to disk in an efficient format — processing
> one video at a time with parallel CPU workers, saving labels/class-mapping/
> metadata. (2) a training pipeline that reads from the cache instead of
> re-decoding MP4s every epoch.
>
> **DataLoader:** batch loading, multiple workers, `pin_memory`,
> `persistent_workers`, prefetching — configurable, tuned for throughput, with
> recommendations for `num_workers`, `prefetch_factor`, and batch size.
>
> **Splitting:** stratified train/val/test at ~80/10/10, preserving class
> balance, printing per-class statistics, with a graceful fallback. Use the full
> dataset; don't hardcode sample counts.
>
> **Fault tolerance & resume:** robust checkpointing of model/optimizer/
> scheduler/AMP-scaler states, current epoch, best metric, loss & accuracy
> history, class mapping and metadata. Automatically detect the latest
> checkpoint and resume from the next epoch after any interruption (Ctrl-C,
> power loss, crash, GPU issue).
>
> **Training:** device selection, CPU/GPU detection, mixed precision, loss,
> optimizer, LR scheduler, gradient clipping, early stopping, best + latest
> checkpoint saving, training & validation loops, metric computation
> (loss, accuracy, precision, recall, F1, confusion matrix).
>
> **Testing:** a separate script that loads the best/latest checkpoint,
> evaluates on the test set and prints all metrics without retraining.
>
> **Visualisation (matplotlib only):** train-vs-val loss, train-vs-val accuracy,
> confusion matrix.
>
> **Inference:** predict a single unseen video using identical preprocessing,
> exposing `predict_video(video_path)` that returns
> `{"predicted_class", "confidence", "probabilities"}`.
>
> **Code quality:** modern PyTorch, detailed comments, type hints,
> reproducibility (seeds), modular & maintainable, no deprecated APIs.
> Provide a configuration file for batch size, image size, sequence length,
> learning rate, epochs, hidden size, LSTM layers, CNN channels, dropout,
> workers, cache path, checkpoint path, test/val split ratios and seed.
> Optimise for speed **without** using a pretrained backbone.

This repository implements all of the above.

---

## 2. What you need before you start

- **Python 3.10, 3.11, or 3.12** (PyTorch does not yet ship wheels for 3.14).
  Check what you have: `python3 --version`. If your default is 3.13/3.14, also
  install one of the supported versions — on macOS: `brew install python@3.12`.
  The run script auto-picks a compatible interpreter, or you can force one with
  `--python python3.12`.
- **git** and the **GitHub CLI** (`gh`) — only needed to clone.
- **~25 GB free disk**: ~15 GB raw dataset + ~5 GB cache + the virtual
  environment (~3–4 GB for PyTorch).
- A GPU is optional. With an NVIDIA GPU (CUDA) training is fastest; the code
  also runs on Apple-Silicon (MPS) and plain CPU (slower, but works).

> **macOS note:** everything below was tested on macOS (Apple Silicon). On the
> Quadro P2000 (Linux/Windows + CUDA) use `--cuda cu121` when setting up so pip
> installs the CUDA build of PyTorch (see step 5).

---

## 3. Get the code

```bash
git clone https://github.com/rafay99-epic/human-activity-recognition-cnn-lstm.git
cd human-activity-recognition-cnn-lstm
```

---

## 4. Put the dataset in place

The code expects **one sub-folder per class**, each containing that class's
`.mp4` files:

```
Human Activity Recognition - Video Dataset/
├── Clapping/                       ├── *.mp4
├── Meet and Split/                 ├── *.mp4
├── Sitting/                        ├── *.mp4
├── Standing Still/                 ├── *.mp4
├── Walking/                        ├── *.mp4
├── Walking While Reading Book/     ├── *.mp4
└── Walking While Using Phone/      └── *.mp4
```

You have two options:

**Option A — default location:** put the dataset folder named exactly
`Human Activity Recognition - Video Dataset` inside the project directory (next
to `config.py`). It's git-ignored, so it won't be committed.

**Option B — anywhere on disk:** keep it wherever you like and point the code at
it with an environment variable:

```bash
export HAR_DATASET_DIR="/full/path/to/Human Activity Recognition - Video Dataset"
```

> Classes and videos are discovered automatically — you don't edit any code or
> counts when the dataset changes.

---

## 5. Run it — the easy way (one script)

`setup_and_run.sh` creates a **named** Python virtual environment under
`./.venvs/<name>`, installs dependencies once, and runs whatever stage you ask
for. Named environments let you keep, say, a CPU env and a CUDA env side by side
without conflicts.

```bash
# Run the whole pipeline: build venv -> preprocess -> train -> test
./setup_and_run.sh all
```

That single command:
1. Creates the venv `./.venvs/har` and installs PyTorch + deps.
2. **Stage 1** — decodes every video once, samples 25 frames, resizes to
   250×250, caches to `./cache/`.
3. **Stage 2** — trains the CNN-LSTM, saving checkpoints to `./checkpoints/`.
4. Evaluates the best model on the test set and writes plots to `./plots/`.

### On the Quadro P2000 box (CUDA)
Install the CUDA build of PyTorch by passing a CUDA tag (use the one matching
the machine's driver, e.g. `cu121` or `cu118`):

```bash
./setup_and_run.sh --env cuda --cuda cu121 all
```

### Other useful invocations
```bash
./setup_and_run.sh setup                       # only create the venv + install deps
./setup_and_run.sh preprocess                  # only Stage 1 (run once)
./setup_and_run.sh train                        # only train (auto-resumes if interrupted)
./setup_and_run.sh test                         # only evaluate on the test set
./setup_and_run.sh infer path/to/clip.mp4       # predict one video
./setup_and_run.sh --env cpu --python python3.12 all   # force a specific interpreter / env name
./setup_and_run.sh --force-reinstall setup      # reinstall deps
```

Flags (must come **before** the command): `--env <name>`, `--python <bin>`,
`--cuda <tag>`, `--force-reinstall`.

---

## 6. Run it — the manual way (understand each step)

If you'd rather drive Python directly:

```bash
# 1. Create + activate a virtual environment (use a 3.10–3.12 interpreter)
python3.12 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
#   On a CUDA machine, install the matching torch build first, e.g.:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Point at the dataset (if not in the default location)
export HAR_DATASET_DIR="/path/to/Human Activity Recognition - Video Dataset"

# 4. Stage 1: preprocess + cache (run once; safe to re-run, it skips done videos)
python preprocessing.py

# 5. Stage 2: train (re-run anytime to resume from the last checkpoint)
python train.py

# 6. Evaluate on the held-out test set
python test.py

# 7. Inspect the active configuration at any time
python config.py
```

---

## 7. Predict a single video

```bash
# CLI
python inference.py /path/to/some_clip.mp4
python inference.py /path/to/some_clip.mp4 --topk 3        # show only top-3 classes
python inference.py /path/to/some_clip.mp4 --latest        # use latest.pt instead of best.pt
```

```python
# From Python
from inference import predict_video

result = predict_video("some_clip.mp4")
print(result)
# {
#   "predicted_class": "Walking",
#   "confidence": 0.97,
#   "probabilities": {"Clapping": 0.001, "Sitting": 0.004, ... }
# }
```

The video is sampled and normalised exactly the way training data is, so there's
no train/inference mismatch.

---

## 8. Project structure — what each file does

```
.
├── config.py          # ALL settings in one place (a typed dataclass `CFG`)
├── utils.py           # Seeding, device detection, AMP helpers, the ONE frame
│                      #   sampler+normaliser (shared by preprocess & inference),
│                      #   atomic checkpoint save/load, metric computation
├── preprocessing.py   # STAGE 1: discover dataset, sample 25 frames, resize,
│                      #   cache one uint8 .npy per video (parallel, resumable)
├── dataset.py         # STAGE 2: lazy Dataset over the cache, stratified
│                      #   train/val/test split, tuned DataLoaders
├── model.py           # Custom ConvBlock -> CNNFeatureExtractor -> CNN-LSTM
├── train.py           # AMP training loop: grad accumulation/clipping, scheduler,
│                      #   early stopping, auto-resume, per-epoch metrics
├── test.py            # Evaluate best/latest checkpoint on the test split
├── inference.py       # predict_video(path) -> {class, confidence, probabilities}
├── plots.py           # matplotlib: loss curves, accuracy curves, confusion matrix
├── setup_and_run.sh   # Create/activate a named venv and run any stage
├── requirements.txt   # Dependencies
├── README.md          # This file
├── cache/             # (generated) preprocessed .npy + manifest + class mapping
├── checkpoints/       # (generated) latest.pt, best.pt, history.json, test_metrics.json
└── plots/             # (generated) PNG charts
```

---

## 9. The model architecture

A clip `(B, 25, 3, 250, 250)` flows through:

1. **Fold time into batch** → the CNN processes all `B×25` frames at once
   (much faster than looping over 25 timesteps).
2. **Custom CNN** (standard PyTorch layers, our own design — no pretrained
   backbone) → a 256-d feature per frame:

   | stage | output (C×H×W) | note |
   |---|---|---|
   | input | 3 × 250 × 250 | |
   | stem: stride-2 conv + pool | 32 × 62 × 62 | 4× downsample up front → big VRAM saving |
   | conv block | 64 × 31 × 31 | conv → BN → ReLU → maxpool |
   | conv block | 128 × 15 × 15 | |
   | conv block | 256 × 7 × 7 | |
   | adaptive avg-pool | 256 × 1 × 1 | → 256-d vector |

3. **`nn.LSTM`** over the 25 frame-features → final hidden state.
4. **Classifier head** → 7 logits. Probabilities come from softmax
   (`predict_proba` / `predict_video`).

The whole model is **~1.5M parameters** — small enough to train under 5 GB with
mixed precision.

---

## 10. How the data pipeline works (and why it's fast)

Decoding MP4s is the slowest part of any video pipeline, so we do it **once**:

- **Stage 1 (`preprocessing.py`)** decodes each video, uniformly samples 25
  frames (repeating frames for clips shorter than 25), resizes to 250×250 and
  saves **one `uint8` `.npy` per video** (~4.7 MB each, ~5 GB total). It runs
  with parallel CPU workers, processes one video at a time, and is **resumable**
  — re-running skips already-cached videos and writes are atomic, so a crash
  costs at most one video.
- **Stage 2 (`dataset.py`)** lazily loads one small `.npy` per sample and
  converts it to a normalised float tensor on the fly. The full dataset is never
  held in RAM or on the GPU.

**Why `.npy` (not one big `.pt`/HDF5/LMDB/WebDataset):** independent per-video
files give crash-safe, resumable caching, perfectly parallel lazy loads, and the
OS page-cache keeps hot samples in RAM for free — all without an extra
dependency.

---

## 11. Performance & memory choices

| Technique | Why |
|---|---|
| **Two-stage caching** | decode each MP4 once, not every epoch — the biggest single speedup |
| **uint8 cache + lazy float** | 4× smaller on disk and in transit; convert per sample |
| **Strided stem (250→62 early)** | keeps the largest activation maps small → fits in 5 GB |
| **Mixed precision (AMP/fp16)** | ~2× throughput, ~½ VRAM on CUDA |
| **Gradient accumulation** | physical batch 4 → effective batch 16 without more VRAM |
| **Gradient clipping** | stabilises LSTM training |
| **`num_workers` + `persistent_workers`** | parallel cache reads, no per-epoch respawn |
| **`pin_memory` + `non_blocking` (CUDA)** | overlapped async host→GPU copies |
| **`prefetch_factor`** | workers stage batches ahead of the GPU |
| **`cudnn.benchmark`** | fixed input shape → cuDNN picks the fastest conv algo |

**Recommended settings for 5 GB VRAM** (already the defaults in `config.py`):
`batch_size=4`, `grad_accum_steps=4` (effective batch 16), `num_workers=min(8,
cores)`, `prefetch_factor=4`, `persistent_workers=True`, `pin_memory=True`,
`use_amp=True`. Speed comes from caching + AMP + pipeline tuning — **never** from
a pretrained backbone.

---

## 12. Outputs you get

After training/testing you'll find:

```
checkpoints/
├── latest.pt           # most recent epoch (used to resume)
├── best.pt             # best validation loss so far
├── history.json        # per-epoch loss/accuracy/precision/recall/F1/LR
└── test_metrics.json   # final test metrics + per-class report + confusion matrix
plots/
├── loss_curves.png         # train vs val loss
├── accuracy_curves.png     # train vs val accuracy
├── confusion_matrix_val.png
└── confusion_matrix_test.png
```

The console prints per-epoch train/val loss & accuracy, macro precision/recall/
F1, and a full per-class report at test time.

---

## 13. Resuming after a crash / interruption

Training is fault tolerant. Every epoch it atomically writes `checkpoints/
latest.pt` containing the model, optimizer, scheduler, AMP scaler, epoch
counter, best metric, full history and the class mapping.

If training stops for **any** reason — `Ctrl-C`, power loss, a crash, a GPU
hiccup — just run the same command again:

```bash
python train.py            # or ./setup_and_run.sh train
```

It detects `latest.pt` and continues from the **next** epoch automatically,
restoring optimizer/scheduler/scaler state. Stopped at epoch 30/50? It resumes
at 31. To ignore the checkpoint and start over, use `python train.py --fresh`.

---

## 14. Tuning for your hardware

Everything is in **`config.py`**. Common adjustments:

- **Out of GPU memory?** Lower `batch_size` to 2 and raise `grad_accum_steps` to
  8 (keeps the effective batch at 16). You can also reduce `image_size` or
  `seq_len`.
- **More VRAM available?** Raise `batch_size` first.
- **CPU bound (GPU underused)?** Raise `num_workers` and `prefetch_factor`.
- **Fewer/more epochs, different LR, dropout, LSTM size, CNN channels, etc.** —
  all live in `config.py` with comments.

You can also override paths via env vars without editing code:
`HAR_DATASET_DIR`, `HAR_CACHE_DIR`, `HAR_CHECKPOINT_DIR`.

---

## 15. Troubleshooting

- **`Dataset directory not found`** — set `HAR_DATASET_DIR` to the folder that
  contains the 7 class sub-folders, or place that folder next to `config.py`.
- **`Manifest not found ... Run preprocessing.py first`** — you tried to train
  before caching. Run `python preprocessing.py` (or `./setup_and_run.sh
  preprocess`) once.
- **pip can't find a PyTorch wheel** — your Python is too new (e.g. 3.14). Use
  3.10–3.12: `./setup_and_run.sh --python python3.12 setup`.
- **`pin_memory not supported on MPS` warning (Mac)** — harmless; it's a no-op
  on Apple GPUs and correct on the CUDA target.
- **Some videos fail to decode** — they're reported and skipped; the manifest
  only includes successfully cached clips, so training is unaffected.
- **Want full determinism?** Set `deterministic = True` in `config.py` (slightly
  slower).

---

### Dependencies
PyTorch, torchvision, OpenCV (headless), NumPy, scikit-learn (splitting +
metrics), matplotlib (plots), tqdm. See `requirements.txt`.
