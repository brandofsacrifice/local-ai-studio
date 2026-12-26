# Free, Local & Uncensored AI Studio — Image Gen & Video Gen

[![CI](https://github.com/brandofsacrifice/local-ai-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/brandofsacrifice/local-ai-studio/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.2.1-f5c86b)](CHANGELOG.md)
[![Status](https://img.shields.io/badge/status-active%20early%20release-22c55e)](CHANGELOG.md)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-38bdf8.svg)](LICENSE)

> **Project Status:** `v0.2.1` — **Active Early Release** (actively maintained; verified on Windows 11 + NVIDIA RTX CUDA and cross-OS Ubuntu/Windows CI).

**100% Free, 100% Local, and Uncensored Image Generation, ControlNet Pose/Depth Locking, Img2Img Remixing, and Wan 2.2 Video Generation Web UI** — zero spaghetti node graphs, zero subscriptions, and `$0` API cost on your own GPU. **What "uncensored" means here has two halves:** **(1) The App & Engine Layer** enforces zero moderation filters, zero silent prompt rewriting or blocklists, zero cloud calls, and zero telemetry — your prompts and files never leave your machine; **(2) The Checkpoint Layer** determines both what a model knows how to render and its license terms. The general `--pack image` starter installs **SDXL Base 1.0** (`CreativeML Open RAIL++-M`), whose conservative base training and RAIL use restrictions still constrain some content. For an open-weight uncensored anime/illustration starter out of the box, install **`--pack image-illustrious`** (or `--pack recommended-illustrious`), which pins **[Illustrious-XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0)** (`Fair AI Public License 1.0-SD`), or drop any `.safetensors` SDXL / Illustrious checkpoint and Wan 2.2 Motion LoRA from Civitai or Hugging Face into `engine/ComfyUI/models/`.

![Free, Local & Uncensored AI Studio Web UI](docs/studio_ui_showcase.jpg)

### End-to-End Local Workflow: SDXL → CPU Pose Lock → Img2Img Remix → Wan 2.2 14B Video

| 4-Stage Image, Pose Lock & Img2Img Remix Pipeline | 1-Click Wan 2.2 14B Image-to-Video |
| :---: | :---: |
| ![SDXL to DWPose to Pose-Locked Character and Img2Img Remix](docs/workflow_showcase.jpg) | ![Wan 2.2 14B Local Animation Demo](docs/wan22_animation_demo.gif) |

---

## Why This vs. ComfyUI / Fooocus / SwarmUI?

| Tool | Setup Effort | Node Graph Exposure | Pose / Depth ControlNet | Local Video Gen | Content Filters | UI Focus |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Local AI Studio (This Repo)** | **1 command** (`INSTALL_1CLICK.bat` / `./install.sh`) with pinned SHA-256 packs & CUDA auto-detect | **Hidden** (pinned ComfyUI runs in-process behind clean tabs) | **Built-in 1-drop** (CPU DWPose ONNX + Depth-Anything-V2 + Canny) | **Built-in Wan 2.2 14B & 5B** (16 GB offload, split-LoRA auto-pairing, Extend/chaining) | **None in app** (checkpoint-dependent; ships Illustrious-XL & SDXL pack options) | **Single-page prompt bar + gallery** (`Reuse`, `Pose Ref`, `Remix`, `Animate`) |
| **ComfyUI** | Medium–High (manual custom nodes, JSON workflows, & model wiring) | **Full node graph** (maximum power & steepest learning curve) | Manual node + preprocessor installation | Supports Wan, Hunyuan, LTX, Mochi, etc. via node graphs | None in app | Infinite node-graph canvas |
| **Fooocus** | Very Low (1-click SDXL launcher) | Hidden | Built-in PyraCanny / CPDS / ImagePrompt | **No video generation** (maintenance-only / frozen) | None in app | Minimalist SDXL image prompt box |
| **SwarmUI** | Medium (.NET + ComfyUI backend installer) | Optional (tabbed UI + raw Comfy workflow tab) | Supported via ControlNet parameter panels | Supported via ComfyUI backend setup | None in app | Dense multi-tab power-user dashboard |

**Where raw ComfyUI beats this repo:** Pick raw **ComfyUI** (or **SwarmUI**'s workflow tab) if you want custom multi-node pipelines, Flux / SD3.5 / Hunyuan / LTX architectures, regional prompting, FaceDetailer/IP-Adapter node chains, or thousands of community custom nodes. Pick **Local AI Studio** when you want SDXL/Illustrious image gen + CPU pose lock + Img2Img remix + 16 GB Wan 2.2 14B video working together in one lightweight page without wiring nodes.

---

## Features

- **Uncensored & 100% Offline Execution:** No accounts, no API keys, no prompt censorship, and offline-cached preprocessors after setup.
- **Natural-Language Prompt Bar (`Ctrl+Enter` to run):** Type *"generate me 3 cinematic portraits in neon rain"* and it auto-detects batch count (`1–8`), aspect ratio (`portrait`, `landscape`, `wide`, `square`), and style preset tags (`Anime`, `Hero Portrait`, `Photorealistic / Cinematic`, `Scenery`, `Sprite`, or `Raw`).
- **Drag-and-Drop Pose / Structure Reference (ControlNet Union SDXL ProMax):**
  - **Pose Skeleton (DWPose ONNX):** Extracts body/hand/face joints on CPU (`0` GPU VRAM) — copies exact poses while ignoring clothes, hair, backgrounds, or UI text.
  - **3D Depth Silhouette (`Depth-Anything-V2-Small`):** Locks full 3D contours on foreshortened or extreme angles.
  - **Outline Edges (`Canny`):** Transfers composition and line art cleanly.
  - Live side-by-side preview + lock strength slider (`0.25–0.95`) + 1-click **Pose Ref** button on every gallery image.
- **Zero-Clutter Pro Studio Controls (Collapsible Drawer):**
  - **1-Click Img2Img / Remix Variations:** Click **Remix** on any gallery card (or drop any image) with **Variation Denoise (`0.20–0.95`)** — works solo or combined with ControlNet Pose Lock.
  - **Embedded PNG Recipe Metadata (`1-Click Reuse`):** Every generated `.png` embeds its prompt, seed, sampler, steps, CFG, checkpoint, and LoRAs inside a PNG metadata chunk (`0` sidecar files).
  - **Pro Samplers, Steps/CFG & Dual LoRA Stacking:** `Euler Ancestral`, `DPM++ 2M SDE Karras`, `DPM++ 2M Karras`, `Euler Simple`, and `UniPC`, custom Steps (`8–60`) & CFG (`1.0–15.0`), **2 stacked LoRAs**, fixed Video Seed, and custom Negative Prompts.
- **Dual Video Engine (`Wan 2.2 14B I2V FP8 + LightX2V` & `Wan 2.2 5B TI2V`):**
  - **Wan 2.2 14B I2V (High-Noise -> Low-Noise Experts + LightX2V 4/8-Step LoRAs):** Fits cleanly in **16 GB VRAM** via automatic between-stage offload.
  - **Smart Split Motion LoRA Auto-Pairing:** Selecting either half of a `*_high_noise` / `*_low_noise` Wan 2.2 LoRA pair automatically applies High-Noise on Stage 1 and Low-Noise on Stage 2.
  - **Live Per-Step Progress, Instant Stop/Cancel & Auto-Chain Long Videos:** Real-time diffusion progress, mid-step **Stop / Cancel**, `1–12` chained segments (`||` multi-beat prompts), and 1-click **Extend** on any gallery MP4.
- **Cryptographically Pinned Supply Chain & Self-Diagnosing Doctor:**
  - `engine-manifest.json` pins the exact ComfyUI commit, immutable Hugging Face `revision` SHAs, `size_bytes`, **SHA-256** digests, and upstream licenses; `requirements-lock.txt` locks cross-platform Python dependencies.
  - Built-in **Doctor** UI modal & `scripts/doctor.py` CLI diagnose driver/CUDA mismatches, corrupt weights, low disk space, and port conflicts with copy-pasteable fixes.

---

## Hardware Requirements

| Tier | VRAM | What Runs Smoothly |
| :--- | :--- | :--- |
| **Image + ControlNet + Remix Only** | 8–12 GB | SDXL / Illustrious Checkpoints + ControlNet Union ProMax + Img2Img (`~4s/img` on modern RTX GPUs) |
| **Wan 2.2 5B Video** | 12 GB+ | SDXL / Illustrious + ControlNet + Wan 2.2 5B TI2V (`480×832` / `832×480`) |
| **Wan 2.2 14B I2V Video (Recommended)** | 16 GB+ (32 GB+ system RAM recommended) | Full two-stage Wan 2.2 14B FP8 + LightX2V 4/8-Step + automatic SDXL offload |

*(Primary GPU verification is on Windows 11 + NVIDIA RTX CUDA. Linux/WSL2 NVIDIA CUDA uses the identical PyTorch/ComfyUI pipeline via `./install.sh` & `./launch.sh`; Apple Silicon MPS and CPU fallback work for basic SDXL smoke tests only.)*

---

## What This Downloads & Disk Footprint (Read Before Installing)

All model weights are **$0 / open-weight downloads from Hugging Face** (`0` bytes of model weights are stored in this Git repo). Plus `~3.5 GB` for the isolated Python 3.12 `.venv` and pinned ComfyUI engine under `engine/ComfyUI/`.

| Pack / Preset Flag | Download Size | License(s) | What It Installs into `engine/ComfyUI/models/` |
| :--- | :--- | :--- | :--- |
| `--pack image` | **~6.5 GB** | CreativeML Open RAIL++-M | `SDXL Base 1.0` general starter checkpoint *(skipped automatically if you already have a checkpoint)* |
| `--pack image-illustrious` | **~6.5 GB** | Fair AI Public License 1.0-SD | `Illustrious-XL v0.1` uncensored anime/illustration checkpoint |
| `--pack controlnet` | **~2.8 GB** | Apache-2.0 | `ControlNet Union SDXL ProMax` + `DWPose ONNX` (`yolox_l` + `dw-ll_ucoco_384`) + `Depth-Anything-V2-Small` |
| `--pack video-5b` | **~16.9 GB** | Apache-2.0 | `Wan 2.2 TI2V 5B FP16` + `Wan 2.2 VAE` + `UMT5-XXL FP8` text encoder (12 GB+ VRAM) |
| `--pack video-14b` | **~35.4 GB** | Apache-2.0 | `Wan 2.2 I2V 14B High & Low Noise FP8` + `LightX2V 4-Step LoRAs` + `Wan 2.1 VAE` + `UMT5-XXL FP8` (16 GB+ VRAM) |
| **Preset:** `--pack image-only` | **~9.2 GB** | OpenRAIL++-M + Apache-2.0 | `image` + `controlnet` (no video models) |
| **Preset:** `--pack light` | **~26.1 GB** | OpenRAIL++-M + Apache-2.0 | `image` + `controlnet` + `video-5b` (best for 12 GB VRAM / smaller SSDs) |
| **Preset:** `--pack recommended` | **~44.7 GB** | OpenRAIL++-M + Apache-2.0 | `image` + `controlnet` + `video-14b` |
| **Preset:** `--pack recommended-illustrious` | **~44.7 GB** | FAIPL-1.0-SD + Apache-2.0 | `image-illustrious` + `controlnet` + `video-14b` *(recommended uncensored anime full stack)* |
| **Worst Case (`--pack all` + `image-illustrious`)** | **~61.7 GB** | Mixed above | Every pack above (`UMT5-XXL FP8` is shared once across `video-5b` and `video-14b`) |

### Where Files Go & What ~45 GB Means on a Laptop SSD
- **Storage Paths:** Weights are placed in `engine/ComfyUI/models/` and **hardlinked** (`os.link`) from your Hugging Face cache (`~/.cache/huggingface/hub/`, or `%USERPROFILE%\.cache\huggingface\hub\` on Windows) whenever both folders sit on the same drive — so a **44.7 GB** pack uses **44.7 GB on disk, not 89.4 GB**.
- **Laptop SSD Warning:** On a 256 GB or 512 GB laptop SSD, `~48 GB` (models + `.venv`) is 10–19% of your drive, and Windows still needs 20–32 GB free for its virtual memory pagefile during Wan 2.2 14B stage offloading. Keep **60+ GB free** before running `recommended`, or choose `--pack light` (`26.1 GB`) / `--pack image-only` (`9.2 GB`). *(If you set `HF_HOME` on a different drive letter/mount than this repo, OS hardlinking cannot cross filesystems and falls back to copying until you prune `hf-cache`.)*
- **Reclaiming Disk Space (`--prune`):** Because files are hardlinked to `~/.cache/huggingface/hub/`, deleting a file inside `engine/ComfyUI/models/` alone frees `0` bytes until its cached blob is also removed. Use `--prune` to remove both cleanly **without ever touching custom checkpoints or LoRAs you added yourself**:
  ```bash
  python scripts/download_models.py --prune video-14b --dry-run   # Preview exact GB to reclaim
  python scripts/download_models.py --prune video-14b             # Delete Wan 14B + its HF cache blobs
  python scripts/download_models.py --prune all                   # Remove all managed packs (keeps custom user models)
  ```

---

## Option A: 1-Click Install (Windows, Linux, WSL2 & macOS)

### Windows — Interactive Double-Click or Unattended CLI
1. Double-click **`INSTALL_1CLICK.bat`** (auto-installs `Git` and `uv` via `winget` if missing, auto-detects your NVIDIA CUDA version, and lets you pick your model pack `1–6`, including `[1] Recommended SDXL` or `[2] Uncensored Anime Illustrious-XL`).
2. Double-click **`LAUNCH_STUDIO.bat`** -> opens **`http://127.0.0.1:7865`**.

For a zero-prompt **1-shot install** (ideal for power users & AI coding agents):
```bat
INSTALL_1CLICK.bat --unattended --pack recommended-illustrious
```
*(Or `--pack recommended` for standard SDXL Base 1.0, `--pack light` for 12 GB GPUs, `--pack image-only`, or `--pack skip`.)*

### Linux / WSL2 / macOS — 1-Click Shell Scripts
```bash
chmod +x install.sh launch.sh
./install.sh                     # Interactive model pack menu [1-6]
# OR unattended 1-shot install:
./install.sh --unattended --pack recommended-illustrious

./launch.sh                      # Opens http://127.0.0.1:7865
```

---

## Option B: Piece-by-Piece Manual Install

### Step 1 — Install the Pinned Engine (`ComfyUI` + Locked Python 3.12 `.venv`)
```bash
uv run --python 3.12 scripts/install_engine.py --cuda auto
```
*(Auto-detects `cu130` / `cu128` / `cu126` / `cu124` from `nvidia-smi`. Pass `--update-comfyui` only if you deliberately want unpinned upstream ComfyUI.)*

### Step 2 — Check What's Installed & Pick Your Model Packs
**Windows (PowerShell):**
```powershell
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --list

# Choose your starter checkpoint (pick one or both) + ControlNet + Video pack:
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack image-illustrious
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack controlnet
.\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --pack video-14b
```
**Linux / WSL2 / macOS:**
```bash
./engine/ComfyUI/.venv/bin/python scripts/download_models.py --pack recommended-illustrious
```

### Step 3 — Drop In Any Custom Checkpoints or Motion LoRAs (Optional)
- **Checkpoints (`.safetensors` recommended):** `engine/ComfyUI/models/checkpoints/`
- **SDXL Style / Wan 2.2 Motion LoRAs (`.safetensors`):** `engine/ComfyUI/models/loras/`

### Step 4 — Diagnose, Verify & Launch
```bash
./engine/ComfyUI/.venv/bin/python scripts/doctor.py
./engine/ComfyUI/.venv/bin/python app/server.py --open-browser
```

---

## Programmatic HTTP API (For AI Coding Agents & Local Scripts)

Agents that run `--unattended` install can also drive image and video generation directly over localhost JSON HTTP (`http://127.0.0.1:7865`). All `POST` endpoints require `Content-Type: application/json` (omit browser `Origin` headers from CLI scripts; if launched with `--require-auth` or `STUDIO_API_TOKEN`, pass `Authorization: Bearer <token>`).

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/status` | `GET` | GPU readiness, installed checkpoints & LoRAs, active `output_dir`, recent jobs, and gallery list. |
| `/api/generate-image` | `POST` | Enqueue SDXL / Illustrious / ControlNet / Img2Img generation -> returns `{"ok": true, "job": {"id": "..."}}`. |
| `/api/generate-video` | `POST` | Enqueue Wan 2.2 14B/5B animation (`source_image_path`, `source_image_b64`, or `extend_video_path`) -> returns `job`. |
| `/api/job?id=<job_id>` | `GET` | Poll a single job (`status`: `queued` \| `running` \| `done` \| `error` \| `cancelled`, `step`, `total_steps`, `outputs`). |
| `/api/file?path=<abs_path>` | `GET` | Download/stream a generated `.png` or `.mp4` inside `output_dir` (supports HTTP `Range`). |
| `/api/cancel-job` | `POST` | Cancel a running or queued job (`{"job_id": "<job_id>"}`). |

```bash
# 1. Submit an image job
curl -s http://127.0.0.1:7865/api/generate-image \
  -H "Content-Type: application/json" \
  -d '{"prompt":"2 anime knights under neon rain","preset":"anime_illustration","aspect":"portrait","seed":42}'

# 2. Poll job status until "status": "done" (outputs contains absolute file paths in output_dir)
curl -s "http://127.0.0.1:7865/api/job?id=<JOB_ID>"

# 3. Fetch the generated PNG (or pass its path as source_image_path to /api/generate-video)
curl -s "http://127.0.0.1:7865/api/file?path=<URL_ENCODED_OUTPUT_PATH>" --output result.png
```

---

## Security & Threat Model Summary

Full details live in **[SECURITY.md](SECURITY.md)**. By default the server binds strictly to loopback (`127.0.0.1:7865`) with zero-config convenience for single-user desktops:

| Layer / Boundary | What Is Protected (Blocked) | What Is NOT Protected in Default Mode (Limits) | How to Lock Down Shared / Remote Hosts |
| :--- | :--- | :--- | :--- |
| **Network & Local Process Boundary** (`127.0.0.1:7865`, no auth by default) | Off-machine LAN/WAN traffic cannot connect directly to `127.0.0.1`. | **Any local process, local container on host networking, or other OS user on the same machine** can call the HTTP API and drive GPU jobs. | Launch with **`--require-auth`** (or set `STUDIO_API_TOKEN`) so every API & media call requires Bearer or `HttpOnly; SameSite=Strict` session auth. |
| **Browser & Web Guards** (`Host`, `Origin`, `Sec-Fetch-Site`, strict CSP) | Blocks malicious websites open in your browser from CSRF-driving `POST` endpoints, blocks **DNS rebinding** via loopback `Host` allowlisting, and blocks inline XSS via `default-src 'none'; script-src 'self'; style-src 'self'`. | Does **not** authenticate non-browser local processes (which send no `Origin` header), and **never** makes it safe to expose port `7865` raw on `0.0.0.0` or an unauthenticated reverse proxy. | **Never expose raw port 7865 publicly.** If tunneling remotely, enable `--require-auth` and place behind an authenticated TLS proxy (Tailscale / Caddy / Nginx). |
| **Filesystem & Model Weights** (`output_dir` confinement + SHA-256 `.safetensors`) | `/api/file`, `/api/delete-file`, `/api/recipe`, and `/api/extract-last-frame` cannot read or delete outside `output_dir`; system/repo roots are rejected; pinned packs use safe `.safetensors`. | Manually dropping an untrusted legacy **`.ckpt`** file into `models/checkpoints/` executes Python `pickle` on load. | Only load **`.safetensors`** community checkpoints and LoRAs. |

---

## Known Limitations

- **Wan 2.2 14B Offload Speed & RAM Peaks on 16 GB GPUs:** Running a 14B-parameter High-Noise + Low-Noise video model in 16 GB VRAM works by offloading Stage 1 to system RAM before loading Stage 2. Expect **~45–65s** (4 steps) or **~80–115s** (8 steps) per 5-second `480×832` clip on an RTX 4080/5080, and ensure **32 GB system RAM** (or a Windows System-Managed Pagefile with 25+ GB free disk) so stage swaps do not hit host-RAM OOM.
- **Initial Download Duration:** `--pack recommended` / `recommended-illustrious` downloads **~44.7 GB**. On gigabit fiber that takes ~6–15 minutes; on 100 Mbps broadband expect ~60–75 minutes. Downloads verify SHA-256 per file and resume cleanly if interrupted.
- **Long Chained Video Drift (`>15–20s`):** Multi-segment chaining (`2–12` segments) feeds the final RGB frame of segment $N$ into segment $N+1$. Across 6–12 segments (`30–60s`), progressive contrast/saturation and facial-detail drift accumulate — `1–3` segments (`5–15s`) produce the cleanest quality.
- **VRAM Peaks During Stacked Pro Modes:** Combining high batch counts (`4–8`) + `ControlNet Union` + `Img2Img Remix` simultaneously can peak near `11–12 GB` VRAM. On 8–10 GB cards, generate `1–2` images per batch.
- **WSL2 Virtual Disk & `/mnt/c` I/O Caveats:** In WSL2, clone the repo inside the native Linux filesystem (`~/local-ai-studio`), **not** `/mnt/c/...` (9P cross-OS mount slows 14 GB `.safetensors` loads by 5–10×), and ensure your WSL2 `ext4.vhdx` virtual disk cap has headroom for 45+ GB packs.
- **Seed Reproducibility Across Different CUDA / GPU Hardware:** Fixing `seed` is deterministic on the same GPU, driver, and PyTorch CUDA build, but floating-point atomic ordering differs across GPU architectures (e.g., Ada vs. Blackwell) and CUDA versions.

---

## Self-Serve Troubleshooting & Common Failure Modes

Run **`python scripts/doctor.py`** (or click **Doctor** in the top bar of the Web UI) first — it checks every item below automatically.

| Symptom / Failure Mode | Root Cause | Fix |
| :--- | :--- | :--- |
| **`Out of GPU VRAM` during Wan 2.2 14B video** | <16 GB VRAM, browser/game holding 3–4 GB VRAM, or <24 GB system RAM/pagefile. | Close heavy GPU apps, choose **49 frames** or **Wan 2.2 5B TI2V**, and enable Windows System-Managed Pagefile. |
| **GPU Pill says `CPU Fallback` on an NVIDIA PC** | Old NVIDIA driver or CPU-only PyTorch wheel installed. | Update your NVIDIA driver, then re-run `uv run --python 3.12 scripts/install_engine.py --cuda auto`. |
| **`Corrupted or Truncated Model File` / `SafetensorError`** | Interrupted download or full disk mid-download. | Run `python scripts/download_models.py --verify` (`--checksum` for full SHA-256), then re-run `--pack <name>` to repair. |
| **`Port 7865 is unavailable`** | Another app is using `7865` (if Studio is already running, `LAUNCH_STUDIO` opens it). | Launch with `--port 7866` or `STUDIO_PORT=7866`. |
| **`Output Folder Permission Blocked` on Windows** | Windows Defender *Controlled Folder Access* blocking `Pictures`. | Pick a folder outside `Pictures` (e.g. `C:\LocalAIStudio\Outputs`) in the Output Folder bar. |

---

## Repository Layout

```text
local-ai-studio/
├── INSTALL_1CLICK.bat          # 1-Click Windows installer (interactive & --unattended modes)
├── LAUNCH_STUDIO.bat           # 1-Click Windows launcher
├── install.sh / launch.sh      # 1-Click Linux / WSL2 / macOS installer & launcher
├── engine-manifest.json        # Pinned ComfyUI commit + model revisions, sizes, SHA-256s & licenses
├── requirements-lock.txt       # Pinned cross-platform Python dependency versions
├── pyproject.toml              # Ruff linter & pytest project configuration
├── SECURITY.md                 # Full localhost threat model & --require-auth guide
├── CONTRIBUTING.md             # Module guide, invariants & headless test instructions
├── CHANGELOG.md                # Release history
├── LICENSE                     # GNU GPL-3.0
├── app/
│   ├── server.py               # Hardened HTTP server, strict CSP, auth, /api/job & CLI entrypoint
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
│   ├── download_models.py      # SHA-256 pack downloader, verifier & --prune disk reclaimer
│   └── doctor.py               # Standalone environment & model diagnostic CLI
└── tests/                      # Automated unit, supply-chain & HTTP security test suite (pytest)
```

---

## Credits, Licenses & Responsible Use

- **Repository Code:** Licensed under **GNU GPL-3.0** ([LICENSE](LICENSE)), matching [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0). Runtime license details for all active components and user-added checkpoints/LoRAs are also viewable anytime via the **Licenses** button inside the Web UI (`GET /api/licenses`).
- **Upstream Model & Preprocessor Licenses** *(downloaded on demand from Hugging Face — zero weights are redistributed in this repo)*:
  - [Wan 2.2](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) & [LightX2V](https://github.com/ModelTC/lightx2v) — Apache-2.0
  - [ControlNet Union SDXL 1.0 ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) — Apache-2.0
  - [DWPose ONNX](https://huggingface.co/yzd-v/DWPose) & [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) — Apache-2.0
  - [Illustrious-XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) — Fair AI Public License 1.0-SD
  - [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M
- **Responsible Use:** This repository provides local execution software only and distributes no bundled model weights or media datasets. Users are solely responsible for complying with applicable laws and the license terms of any third-party checkpoints, LoRAs, or reference images they load, and must never use this software to create unlawful, non-consensual, or harmful content.
