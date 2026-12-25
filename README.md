# Free, Local & Uncensored AI Studio — Image Gen & Video Gen

[![CI](https://github.com/brandofsacrifice/local-ai-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/brandofsacrifice/local-ai-studio/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.2.0-f5c86b)](CHANGELOG.md)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-38bdf8.svg)](LICENSE)

**100% Free, 100% Local, and 100% Uncensored Image Generation, ControlNet Pose/Depth Locking, Img2Img Remixing, and Wan 2.2 Video Generation Web UI** — zero spaghetti nodes, zero cloud content filters or prompt blocks, zero subscriptions, and zero telemetry. Powered by a pinned ComfyUI engine under the hood with plain-English prompt parsing, live per-step progress, automatic single-GPU VRAM swapping, and drop-in Checkpoint & LoRA pickers.

Everything runs privately offline on your own GPU (`$0` API cost). Bring **any** uncensored community SDXL / Illustrious checkpoint and **any** SDXL or Wan 2.2 Motion LoRA from Civitai or Hugging Face.

![Free, Local & Uncensored AI Studio Web UI](docs/studio_ui_showcase.jpg)

### End-to-End Local Workflow: SDXL → CPU Pose Lock → Img2Img Remix → Wan 2.2 14B Video

| 4-Stage Image, Pose Lock & Img2Img Remix Pipeline | 1-Click Wan 2.2 14B Image-to-Video |
| :---: | :---: |
| ![SDXL to DWPose to Pose-Locked Character and Img2Img Remix](docs/workflow_showcase.jpg) | ![Wan 2.2 14B Local Animation Demo](docs/wan22_animation_demo.gif) |

---

## Features

- **Uncensored & 100% Offline by Design:** No cloud accounts, no API keys, no silent prompt rewriting, and no external moderation filters — your prompts, reference images, and generated media never leave your machine.
- **Natural-Language Prompt Bar (`Ctrl+Enter` to run):** Type *"generate me 3 cinematic portraits in neon rain"* and it auto-detects batch count (`1–8`), aspect ratio (`portrait`, `landscape`, `wide`, `square`), and style preset tags (`Anime`, `Hero Portrait`, `Photorealistic / Cinematic`, `Scenery`, `Sprite`, or `Raw`).
- **Drag-and-Drop Pose / Structure Reference (ControlNet Union SDXL ProMax):**
  - **Pose Skeleton (DWPose ONNX):** Extracts only body/hand/face joints on CPU (`0` GPU VRAM) — copies exact poses while ignoring clothes, hair, backgrounds, or UI text.
  - **3D Depth Silhouette (`Depth-Anything-V2-Small`):** Locks full 3D contours even on extreme angles (pinned & cached locally for 100% offline execution).
  - **Outline Edges (`Canny`):** Transfers composition and line structure cleanly.
  - Live side-by-side preview + lock strength slider (`0.25–0.95`) + 1-click **Pose Ref** button on every gallery image.
- **Zero-Clutter Pro Studio Controls (Collapsible Drawer):**
  - **1-Click Img2Img / Remix Variations:** Click **Remix** on any gallery image (or drop any picture from your PC) with the **Variation Denoise (`0.20–0.95`)** slider to polish details, swap outfits, or restyle — works solo or combined with ControlNet Pose Lock.
  - **Embedded PNG Recipe Metadata (`1-Click Reuse`):** Every generated `.png` embeds its exact prompt, seed, sampler, steps, CFG, checkpoint, and LoRAs inside a PNG metadata chunk (`0` extra sidecar files). Click **Reuse** in the gallery to restore any creation's exact recipe in one click.
  - **Pro Samplers, Steps/CFG & Dual LoRA Stacking:** Includes `DPM++ 2M SDE Karras`, `DPM++ 2M Karras`, `Euler Ancestral`, `Euler Simple`, and `UniPC`, custom Steps (`8–60`) & CFG (`1.0–15.0`), **2 stacked LoRAs**, fixed Video Seed, and custom Negative Prompts.
- **Dual Video Engine (`Wan 2.2 14B I2V FP8 + LightX2V` & `Wan 2.2 5B TI2V`):**
  - **Wan 2.2 14B I2V (High Noise -> Low Noise Experts + LightX2V 4/8-Step LoRAs):** Runs cleanly on **16 GB VRAM** by offloading between Stage 1 and Stage 2, yielding crisp body coherence and motion.
  - **Smart Split Motion LoRA Auto-Pairing:** Drop either a single Wan 2.2 LoRA or a split `*_high_noise` + `*_low_noise` pair into `models/loras/` — selecting either file automatically pairs High-Noise on Stage 1 and Low-Noise on Stage 2.
  - **Live Per-Step Progress, Instant Stop/Cancel & Auto-Chain Long Videos (Up to ~60s):** Streams real-time diffusion step progress + elapsed seconds, supports mid-step **Stop / Cancel**, chains `1–12` segments (`5s` to `60s` @ `16fps`) with `||` multi-beat prompts, and includes a 1-click **Extend** button on every gallery video.
- **Reproducible, Cryptographically Pinned Supply Chain:**
  - `engine-manifest.json` pins the exact tested ComfyUI commit, immutable Hugging Face model `revision` SHAs, exact `size_bytes`, and **SHA-256** digests, while `requirements-lock.txt` locks cross-platform Python package versions.
  - Hardlinks Hugging Face cache blobs on the same volume so a 44 GB pack uses **44 GB instead of 88 GB**, and auto-matches your NVIDIA driver's CUDA level (`cu130` / `cu128` / `cu126` / `cu124`) via `nvidia-smi`.
- **Self-Diagnosing Doctor & Hardened Localhost Security:**
  - Built-in **Doctor** button & `scripts/doctor.py` CLI diagnose GPU/driver mismatches, missing/corrupt weights, low disk space, and port conflicts with copy-pasteable fixes, plus a runtime **Licenses** modal surfacing active code & model licenses.
  - Enforces loopback `Host` validation, `Origin` / `Sec-Fetch-Site` / JSON CSRF guards, strict no-`unsafe-inline` `Content-Security-Policy`, Output Folder confinement, and optional `--require-auth` / `STUDIO_API_TOKEN` authentication (see [SECURITY.md](SECURITY.md)).

---

## Hardware Requirements

| Tier | VRAM | What Runs Smoothly |
| :--- | :--- | :--- |
| **Image + ControlNet + Remix Only** | 8–12 GB | SDXL Checkpoints + ControlNet Union ProMax + Img2Img (`~4s/img` on modern RTX GPUs) |
| **Wan 2.2 5B Video** | 12 GB+ | SDXL + ControlNet + Wan 2.2 5B TI2V (`480×832` / `832×480`) |
| **Wan 2.2 14B I2V Video (Recommended)** | 16 GB+ (32 GB+ system RAM recommended) | Full two-stage Wan 2.2 14B FP8 + LightX2V 4/8-Step + automatic SDXL offload |

*(Note: Primary GPU verification is on Windows 11 + NVIDIA RTX CUDA. Linux/WSL2 NVIDIA CUDA uses the identical PyTorch/ComfyUI pipeline via `./install.sh` & `./launch.sh`; Apple Silicon MPS and CPU fallback work for basic SDXL testing but are not recommended for Wan 2.2 14B FP8 video.)*

---

## Option A: 1-Click Install (Windows, Linux, WSL2 & macOS)

### Windows — Interactive Double-Click or Unattended CLI
1. Double-click **`INSTALL_1CLICK.bat`** (auto-installs `Git` and `uv` via `winget` if missing, auto-detects your NVIDIA CUDA version, and lets you pick your model pack `1–5`).
2. Double-click **`LAUNCH_STUDIO.bat`** -> opens **`http://127.0.0.1:7865`**.

For a zero-prompt **1-shot install** (ideal for power users & AI coding agents):
```bat
INSTALL_1CLICK.bat --unattended --pack recommended
```

### Linux / WSL2 / macOS — 1-Click Shell Scripts
```bash
chmod +x install.sh launch.sh
./install.sh                     # Interactive model pack menu
# OR unattended 1-shot install:
./install.sh --unattended --pack recommended

./launch.sh                      # Opens http://127.0.0.1:7865
```
*(Other `--pack` presets: `light` for 12 GB VRAM, `image-only` for SDXL + ControlNet only, or `skip` if bringing your own models.)*

---

## Option B: Piece-by-Piece Manual Install

### Step 1 — Install the Pinned Engine (`ComfyUI` + Locked Python 3.12 `.venv`)
```bash
uv run --python 3.12 scripts/install_engine.py --cuda auto
```
*(Auto-detects `cu130` / `cu128` / `cu126` / `cu124` from `nvidia-smi`. Pass `--update-comfyui` only if you deliberately want latest unpinned upstream ComfyUI.)*

### Step 2 — Check What's Installed & Pick Your Model Packs
**Windows (PowerShell):**
```powershell
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --list

# Pick individual packs (or --pack recommended / --pack light / --pack image-only):
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack image
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack controlnet
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack video-14b
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack video-5b
```
**Linux / WSL2 / macOS:**
```bash
./engine/ComfyUI/.venv/bin/python scripts/download_models.py --pack recommended
```

### Step 3 — Drop In Custom Uncensored Checkpoints or Motion LoRAs (Optional)
- **Checkpoints (`.safetensors` recommended):** `engine/ComfyUI/models/checkpoints/`
  *(Note: `--pack image` installs `SDXL Base 1.0` as an open starter checkpoint. For glossy anime art like the showcase images above, drop any Illustrious-XL or SDXL community `.safetensors` checkpoint into `models/checkpoints/` and select it in the Checkpoint dropdown.)*
- **SDXL Style / Wan 2.2 Motion LoRAs (`.safetensors`):** `engine/ComfyUI/models/loras/`

### Step 4 — Diagnose, Verify & Launch
```bash
# Run self-diagnosis doctor anytime:
./engine/ComfyUI/.venv/bin/python scripts/doctor.py

# Launch web studio (add --require-auth on shared/multi-user machines):
./engine/ComfyUI/.venv/bin/python app/server.py --open-browser
```

---

## Self-Serve Troubleshooting & Common Failure Modes

Run **`python scripts/doctor.py`** (or click **Doctor** in the top bar of the Web UI) first — it checks every item below automatically.

| Symptom / Failure Mode | Root Cause | Fix |
| :--- | :--- | :--- |
| **`Out of GPU VRAM` during Wan 2.2 14B video** | <16 GB VRAM, or browser/game using 3–4 GB of VRAM, or <24 GB system RAM/pagefile for stage offload. | Close heavy GPU apps, choose **49 frames** or **Wan 2.2 5B TI2V** in Video Engine, and ensure Windows System-Managed Pagefile (or 32 GB RAM) is enabled. |
| **GPU Pill says `CPU Fallback` on an NVIDIA PC** | Old NVIDIA driver or CPU-only PyTorch wheel installed. | Update your NVIDIA driver from nvidia.com, then re-run `uv run --python 3.12 scripts/install_engine.py --cuda auto`. |
| **`Corrupted or Truncated Model File` / `SafetensorError`** | Interrupted download or disk ran out of space mid-download. | Run `python scripts/download_models.py --verify` (add `--checksum` for full SHA-256 check), then re-run `--pack <name>` to auto-repair ONLY the broken file. |
| **`Port 7865 is unavailable`** | Another app is bound to `7865` (note: if Studio itself is already running, `LAUNCH_STUDIO` simply opens the browser to it). | Launch with `--port 7866` or set `STUDIO_PORT=7866`. |
| **`Output Folder Permission Blocked` on Windows** | Windows Defender *Controlled Folder Access* blocking writes to `Pictures`. | Pick a folder outside `Pictures` (e.g. `C:\LocalAIStudio\Outputs` or secondary drive) in the Output Folder bar. |
| **Multi-user machine / SSH tunnel security** | Other local OS users could reach `127.0.0.1:7865` without a token. | Pass `--require-auth` (or set `STUDIO_API_TOKEN`) so every API/media call requires Bearer or `HttpOnly` session auth. |

---

## Repository Layout

```text
local-ai-studio/
├── INSTALL_1CLICK.bat          # 1-Click Windows installer (interactive & --unattended modes)
├── LAUNCH_STUDIO.bat           # 1-Click Windows launcher
├── install.sh / launch.sh      # 1-Click Linux / WSL2 / macOS installer & launcher
├── engine-manifest.json        # Pinned ComfyUI commit + model revisions, sizes, SHA-256s & licenses
├── requirements-lock.txt       # Pinned cross-platform Python dependency versions
├── SECURITY.md                 # Explicit localhost threat model & --require-auth guide
├── CONTRIBUTING.md             # Module guide, invariants & headless test instructions
├── CHANGELOG.md                # Release history
├── LICENSE                     # GNU GPL-3.0
├── app/
│   ├── server.py               # Hardened HTTP server, strict CSP, auth & CLI entrypoint
│   ├── config.py               # Manifest/settings loader, presets, safety & runtime licenses
│   ├── prompt_parser.py        # Natural-language prompt parser
│   ├── diagnostics.py          # Doctor health checks & actionable exception translator
│   ├── worker.py               # Single-GPU SDXL / ControlNet / Remix / Wan 2.2 worker
│   ├── preprocessors.py        # Offline-first CPU DWPose ONNX, Depth-Anything-V2 & Canny
│   ├── index.html              # Semantic HTML shell (zero inline JS/CSS)
│   └── static/                 # External app.css & app.js (strict CSP compliant)
├── docs/                       # UI screenshot, 4-stage workflow strip & Wan 2.2 demo GIF
├── scripts/
│   ├── install_engine.py       # Pinned ComfyUI + uv CUDA auto-detect installer
│   ├── download_models.py      # SHA-256 + safetensors header-verifying HF pack downloader
│   └── doctor.py               # Standalone environment & model diagnostic CLI
└── tests/                      # Automated unit, supply-chain & HTTP security test suite
```

---

## Credits, Licenses & Responsible Use

- **Repository Code:** Licensed under **GNU GPL-3.0** ([LICENSE](LICENSE)), matching [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0). Runtime license details for all active components and user-added checkpoints/LoRAs are also viewable anytime via the **Licenses** button inside the Web UI (`GET /api/licenses`).
- **Upstream Model & Preprocessor Licenses** *(downloaded on demand from Hugging Face — zero weights are redistributed in this repo)*:
  - [Wan 2.2](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) & [LightX2V](https://github.com/ModelTC/lightx2v) — Apache-2.0
  - [ControlNet Union SDXL 1.0 ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) — Apache-2.0
  - [DWPose ONNX](https://huggingface.co/yzd-v/DWPose) & [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) — Apache-2.0
  - [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M
- **Responsible Use:** This repository provides local execution software only and distributes no bundled model weights or media datasets. Users are solely responsible for complying with applicable laws and the license terms of any third-party checkpoints, LoRAs, or reference images they load, and must never use this software to create unlawful, non-consensual, or harmful content.
