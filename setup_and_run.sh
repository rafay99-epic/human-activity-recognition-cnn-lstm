#!/usr/bin/env bash
#
# setup_and_run.sh — one entry point for the whole HAR pipeline
# =============================================================
#
# What it does
# ------------
#   * Creates (or reuses) a named Python virtual environment.
#   * Activates it and installs requirements (once).
#   * Runs the stage you ask for: preprocess / train / test / infer / all.
#
# Why a NAMED venv
# ----------------
#   You asked to be able to keep several environments side by side.  Pass
#   --env <name> (or set HAR_ENV) and the venv lives in ./.venvs/<name>, so you
#   can have e.g. a CPU env and a CUDA env without them clobbering each other.
#
# Usage
# -----
#   ./setup_and_run.sh setup                 # just create env + install deps
#   ./setup_and_run.sh preprocess            # stage 1: decode + cache videos
#   ./setup_and_run.sh train                 # stage 2: train (auto-resumes)
#   ./setup_and_run.sh test                  # evaluate best checkpoint
#   ./setup_and_run.sh infer path/to/clip.mp4
#   ./setup_and_run.sh all                   # setup -> preprocess -> train -> test
#
#   # options (must come BEFORE the command):
#   ./setup_and_run.sh --env cuda --cuda cu121 all
#   ./setup_and_run.sh --env cpu  --python python3.10 train
#
# Flags
#   --env <name>      venv name under ./.venvs   (default: "har" or $HAR_ENV)
#   --python <bin>    interpreter to build the venv (default: autodetect)
#   --cuda <tag>      install torch from the CUDA wheel index, e.g. cu121, cu118
#                     (omit for CPU/MPS auto wheels)
#   --force-reinstall reinstall dependencies even if already present
#
set -euo pipefail

# ----------------------------------------------------------------------------- #
# Resolve project root (so the script works from any cwd).                      #
# ----------------------------------------------------------------------------- #
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ----------------------------------------------------------------------------- #
# Defaults / arg parsing                                                        #
# ----------------------------------------------------------------------------- #
ENV_NAME="${HAR_ENV:-har}"
PYTHON_BIN=""
CUDA_TAG=""
FORCE_REINSTALL=0

print_usage() { sed -n '2,40p' "$0"; }

# Parse leading --flags, then the command + its args.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)             ENV_NAME="$2"; shift 2 ;;
    --python)          PYTHON_BIN="$2"; shift 2 ;;
    --cuda)            CUDA_TAG="$2"; shift 2 ;;
    --force-reinstall) FORCE_REINSTALL=1; shift ;;
    -h|--help)         print_usage; exit 0 ;;
    --) shift; break ;;
    -*) echo "Unknown option: $1" >&2; print_usage; exit 1 ;;
    *) break ;;  # first non-flag token is the command
  esac
done

COMMAND="${1:-all}"; [[ $# -gt 0 ]] && shift || true

VENV_DIR="$SCRIPT_DIR/.venvs/$ENV_NAME"

# ----------------------------------------------------------------------------- #
# Pick a Python interpreter with good wheel support.                            #
# PyTorch has no wheels for very new Pythons (e.g. 3.14) yet, so prefer a       #
# 3.10–3.12 interpreter when the user didn't pin one.                           #
# ----------------------------------------------------------------------------- #
detect_python() {
  if [[ -n "$PYTHON_BIN" ]]; then echo "$PYTHON_BIN"; return; fi
  for cand in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then echo "$cand"; return; fi
  done
  echo "python3"
}

# ----------------------------------------------------------------------------- #
# Create + activate venv, install deps.                                         #
# ----------------------------------------------------------------------------- #
setup_env() {
  local py; py="$(detect_python)"
  echo "==> Using interpreter: $py ($($py --version 2>&1))"
  echo "==> Virtual environment: $VENV_DIR"

  if [[ ! -d "$VENV_DIR" ]]; then
    echo "==> Creating venv..."
    "$py" -m venv "$VENV_DIR"
  else
    echo "==> Reusing existing venv."
  fi

  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"

  python -m pip install --upgrade pip setuptools wheel >/dev/null

  # Marker file lets us skip reinstall on subsequent runs.
  local marker="$VENV_DIR/.deps_installed"
  if [[ "$FORCE_REINSTALL" -eq 1 || ! -f "$marker" ]]; then
    echo "==> Installing dependencies (this can take a few minutes)..."
    if [[ -n "$CUDA_TAG" ]]; then
      echo "==> Installing CUDA build of torch ($CUDA_TAG)"
      python -m pip install torch torchvision \
        --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
    fi
    python -m pip install -r requirements.txt
    touch "$marker"
  else
    echo "==> Dependencies already installed (use --force-reinstall to redo)."
  fi
}

# Activate an already-created env (used by run-only commands).
activate_env() {
  if [[ ! -d "$VENV_DIR" ]]; then
    echo "==> venv '$ENV_NAME' not found; setting it up first."
    setup_env
  else
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
  fi
}

# ----------------------------------------------------------------------------- #
# Stage runners                                                                 #
# ----------------------------------------------------------------------------- #
run_preprocess() { echo "==> [stage 1] preprocessing..."; python preprocessing.py "$@"; }
run_train()      { echo "==> [stage 2] training...";      python train.py "$@"; }
run_test()       { echo "==> evaluating on test set...";  python test.py "$@"; }
run_infer() {
  if [[ $# -lt 1 ]]; then echo "infer needs a video path" >&2; exit 1; fi
  echo "==> running inference on: $1"
  python inference.py "$@"
}

# ----------------------------------------------------------------------------- #
# Dispatch                                                                      #
# ----------------------------------------------------------------------------- #
case "$COMMAND" in
  setup)      setup_env ;;
  preprocess) activate_env; run_preprocess "$@" ;;
  train)      activate_env; run_train "$@" ;;
  test)       activate_env; run_test "$@" ;;
  infer)      activate_env; run_infer "$@" ;;
  all)
    setup_env
    run_preprocess
    run_train
    run_test
    ;;
  *) echo "Unknown command: $COMMAND" >&2; print_usage; exit 1 ;;
esac

echo "==> Done."
