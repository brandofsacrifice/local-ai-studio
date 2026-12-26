#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

UNATTENDED=0
PACK_ARG=""
CUDA_ARG="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --unattended)
      UNATTENDED=1
      [[ -z "$PACK_ARG" ]] && PACK_ARG="auto"
      shift
      ;;
    --pack)
      PACK_ARG="${2:-recommended}"
      UNATTENDED=1
      shift 2
      ;;
    --cuda)
      CUDA_ARG="${2:-auto}"
      shift 2
      ;;
    --help|-h)
      echo "Usage: ./install.sh [--unattended] [--pack auto|recommended|recommended-illustrious|light|image-only|image-illustrious|video-14b|video-5b|skip] [--cuda auto|cu130|cu128|cu126|cu124|cpu]"
      exit 0
      ;;
    *)
      shift
      ;;
  esac
done

echo "============================================================================"
echo "  GRAPHLESS - LINUX / WSL2 / MACOS INSTALLER (FREE, LOCAL & UNCENSORED)"
echo "  Image Gen (SDXL / Illustrious) + Pose/Depth ControlNet + Video Gen (Wan 2.2)"
echo "============================================================================"
echo

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v git >/dev/null 2>&1; then
  echo "[ERROR] git is required. Install it via your package manager (e.g. sudo apt install git / brew install git)."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[INFO] Installing uv Python package manager..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "[Step 1/3] Setting up pinned ComfyUI engine + isolated Python 3.12 venv (--cuda $CUDA_ARG)..."
uv run --python 3.12 scripts/install_engine.py --cuda "$CUDA_ARG"

VENV_PY="./engine/ComfyUI/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "[ERROR] Python virtual environment was not created at $VENV_PY"
  exit 1
fi

if [[ -z "$PACK_ARG" && "$UNATTENDED" -eq 0 ]]; then
  echo
  echo "[Step 2/3] Detecting your GPU, VRAM, System RAM, and free disk space..."
  "$VENV_PY" scripts/download_models.py --recommend || true
  DEF_CHOICE="$("$VENV_PY" scripts/download_models.py --recommend-choice 2>/dev/null || echo 6)"
  [[ -z "$DEF_CHOICE" ]] && DEF_CHOICE="6"
  echo
  echo "Choose which model pack to download from HuggingFace:"
  echo "  [1] Recommended Full Pack (SDXL Base + ControlNet Pose/Depth + Wan 2.2 14B I2V) [~44.7 GB, 16GB+ VRAM & 32GB+ RAM]"
  echo "  [2] Uncensored Anime Full Pack (Illustrious-XL + ControlNet + Wan 2.2 14B I2V) [~44.7 GB, 16GB+ VRAM & 32GB+ RAM]"
  echo "  [3] Video Upgrade Only (Wan 2.2 14B I2V + LightX2V 4-Step) [~35.4 GB, 16GB+ VRAM & 32GB+ RAM]"
  echo "  [4] Lightweight / 12GB VRAM Pack (SDXL Base + ControlNet + Wan 2.2 5B TI2V) [~26.1 GB, 12GB+ VRAM & 16GB+ RAM]"
  echo "  [5] Image + ControlNet Only (No Video Models) [~9.2 GB, 8GB+ VRAM]"
  echo "  [6] Skip downloads for now (bring or link your own checkpoints / LoRAs)"
  echo
  while [[ -z "$PACK_ARG" ]]; do
    read -r -p "Enter choice [1-6] (hardware default $DEF_CHOICE): " CHOICE
    CHOICE="${CHOICE:-$DEF_CHOICE}"
    case "$CHOICE" in
      1) PACK_ARG="recommended" ;;
      2) PACK_ARG="recommended-illustrious" ;;
      3) PACK_ARG="video-14b" ;;
      4) PACK_ARG="light" ;;
      5) PACK_ARG="image-only" ;;
      6) PACK_ARG="skip" ;;
      *) echo "[WARN] Invalid selection '$CHOICE'. Please enter a number from 1 to 6." ;;
    esac
  done
fi

if [[ "$PACK_ARG" == "skip" ]]; then
  echo "[Step 2/3] Skipping model downloads (--pack skip)."
else
  echo "[Step 2/3] Downloading & SHA-256 verifying model pack: $PACK_ARG ..."
  "$VENV_PY" scripts/download_models.py --pack "$PACK_ARG"
fi

echo
echo "[Step 3/3] Running post-install self-test..."
"$VENV_PY" app/server.py --self-test

echo
echo "[SUCCESS] Setup complete! Run ./launch.sh anytime to open http://127.0.0.1:7865."
