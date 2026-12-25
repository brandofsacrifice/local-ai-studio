# Free, Local & Uncensored AI Studio — Image Gen & Video Gen

**100% Free, 100% Local, and 100% Uncensored Image Generation, ControlNet Pose/Depth Locking, Img2Img Remixing, and Wan 2.2 Video Generation Web UI** — zero spaghetti nodes, zero cloud content filters or prompt blocks, zero subscriptions, and zero telemetry. Powered by ComfyUI under the hood with plain-English prompt parsing, live per-step progress, automatic single-GPU VRAM swapping, and drop-in Checkpoint & LoRA pickers.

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
  - **3D Depth Silhouette (`Depth-Anything-V2-Small`):** Locks full 3D contours even on extreme angles (cached locally for 100% offline execution).
  - **Outline Edges (`Canny`):** Transfers composition and line structure cleanly.
  - Live side-by-side preview + lock strength slider (`0.25–0.95`) + 1-click **Pose Ref** button on every gallery image.
- **Zero-Clutter Pro Studio Controls (Collapsible Drawer):**
  - **1-Click Img2Img / Remix Variations:** Click **Remix** on any gallery image (or drop any picture from your PC) with the **Variation Denoise (`0.20–0.95`)** slider to polish details, swap outfits, or restyle — works solo or combined with ControlNet Pose Lock.
  - **Embedded PNG Recipe Metadata (`1-Click Reuse`):** Every generated `.png` embeds its exact prompt, seed, sampler, steps, CFG, checkpoint, and LoRAs inside a PNG metadata chunk (`0` extra sidecar files). Click **Reuse** in the gallery to restore any creation's exact recipe in one click.
  - **Pro Samplers, Steps/CFG & Dual LoRA Stacking:** Includes `DPM++ 2M SDE Karras`, `DPM++ 2M Karras`, `Euler Ancestral`, `Euler Simple`, and `UniPC`, custom Steps (`8–60`) & CFG (`1.0–15.0`), **2 stacked LoRAs** (e.g. Character LoRA + Style LoRA, or dual Wan Motion LoRAs), fixed Video Seed, and custom Negative Prompts.
- **Dual Video Engine (`Wan 2.2 14B I2V FP8 + LightX2V` & `Wan 2.2 5B TI2V`):**
  - **Wan 2.2 14B I2V (High Noise -> Low Noise Experts + LightX2V 4/8-Step LoRAs):** Runs cleanly on **16 GB VRAM** by offloading between Stage 1 and Stage 2, yielding crisp body coherence and motion.
  - **Smart Split Motion LoRA Auto-Pairing:** Drop either a single Wan 2.2 LoRA or a split `*_high_noise` + `*_low_noise` pair into `models/loras/` — selecting either file automatically pairs High-Noise on Stage 1 and Low-Noise on Stage 2.
  - **Wan 2.2 5B TI2V:** Faster lighter fallback (`12 GB+` VRAM).
  - **Live Per-Step Progress, Instant Stop/Cancel & Auto-Chain Long Videos (Up to ~60s):** Streams real-time diffusion step progress + elapsed seconds, supports mid-step **Stop / Cancel**, chains `1–12` segments (`5s` to `60s` @ `16fps`) with `||` multi-beat prompts, and includes a 1-click **Extend** button on every gallery video.
- **Zero-Waste, Verified Model Installer:**
  - Automatically matches your NVIDIA driver's CUDA level (`cu130` / `cu128` / `cu126` / `cu124`) via `nvidia-smi`.
  - Hardlinks Hugging Face cache blobs on the same volume so a 44 GB pack uses **44 GB instead of 88 GB**, and verifies exact `.safetensors` binary tensor-offset headers (`<1ms` per file) to catch and repair truncated downloads automatically.
- **Hardened Localhost Security:** Loopback `Host` validation (DNS-rebinding protection), `Origin` / `Sec-Fetch-Site` / JSON `Content-Type` CSRF guards, strict `Content-Security-Policy`, atomic `.tmp` media writes, and strict Output Folder path confinement.

---

## Hardware Requirements

| Tier | VRAM | What Runs Smoothly |
| :--- | :--- | :--- |
| **Image + ControlNet + Remix Only** | 8–12 GB | SDXL Checkpoints + ControlNet Union ProMax + Img2Img (`~4s/img` on modern RTX GPUs) |
| **Wan 2.2 5B Video** | 12 GB+ | SDXL + ControlNet + Wan 2.2 5B TI2V (`480×832` / `832×480`) |
| **Wan 2.2 14B I2V Video (Recommended)** | 16 GB+ (32 GB+ system RAM recommended) | Full two-stage Wan 2.2 14B FP8 + LightX2V 4/8-Step + automatic SDXL offload |

---

## Option A: 1-Click Windows Install (Interactive or Unattended)

### Interactive (Double-Click)
1. Double-click **`INSTALL_1CLICK.bat`** (auto-installs `Git` and `uv` via `winget` if missing, auto-detects your NVIDIA CUDA version, and lets you pick your model pack `1–5`).
2. Double-click **`LAUNCH_STUDIO.bat`** -> opens **`http://127.0.0.1:7865`**.

### Unattended 1-Shot CLI (For Power Users & AI Coding Agents)
Run a zero-prompt, non-blocking install + automated self-test in one command:
```bat
INSTALL_1CLICK.bat --unattended --pack recommended
```
*(Other `--pack` presets: `light` for 12 GB VRAM, `image-only` for SDXL + ControlNet only, or `skip` if bringing your own models.)*

---

## Option B: Piece-by-Piece Manual Install (Windows, Linux & WSL2)

Want full control over every component? Install each piece individually:

### Step 1 — Install the Engine (`ComfyUI` + Isolated Python 3.12 CUDA `.venv`)
```bash
uv run --python 3.12 scripts/install_engine.py --cuda auto
```
*(Auto-detects `cu130` / `cu128` / `cu126` / `cu124` from `nvidia-smi`; pass `--cuda cu130` or `--cuda cu128` to override.)*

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
**Linux / WSL2:**
```bash
./engine/ComfyUI/.venv/bin/python scripts/download_models.py --pack recommended
```

### Step 3 — Drop In Custom Uncensored Checkpoints or Motion LoRAs (Optional)
- **Checkpoints (`.safetensors` / `.ckpt`):** `engine/ComfyUI/models/checkpoints/`
  *(Note: `--pack image` installs `SDXL Base 1.0` as an open starter checkpoint. For glossy anime art like the showcase images above, drop any Illustrious-XL or SDXL community checkpoint into `models/checkpoints/` and select it in the Checkpoint dropdown.)*
- **SDXL Style / Wan 2.2 Motion LoRAs (`.safetensors`):** `engine/ComfyUI/models/loras/`

### Step 4 — Verify & Launch
Run **`LAUNCH_STUDIO.bat`** (Windows) or directly from terminal:
```bash
# Optional 2-second health, model-integrity & security check:
./engine/ComfyUI/.venv/bin/python app/server.py --self-test

# Launch web studio (Windows: .\engine\ComfyUI\.venv\Scripts\python.exe app\server.py --open-browser):
./engine/ComfyUI/.venv/bin/python app/server.py --open-browser
```
Opens **`http://127.0.0.1:7865`** (pass `--port 7866` or set `STUDIO_PORT=7866` to change ports).

---

## Troubleshooting & Integrity Check

- **Verify downloaded `.safetensors` files aren't truncated:**
  ```powershell
  .\engine\ComfyUI\.venv\Scripts\python.exe scripts/download_models.py --verify
  ```
  *(Re-running `--pack <name>` automatically removes and repairs any corrupted file while skipping verified ones.)*
- **Run full system & security self-test:**
  ```powershell
  .\engine\ComfyUI\.venv\Scripts\python.exe app/server.py --self-test
  ```

---

## Repository Layout

```text
local-ai-studio/
├── INSTALL_1CLICK.bat          # 1-Click Windows installer (interactive & --unattended modes)
├── LAUNCH_STUDIO.bat           # 1-Click Windows launcher (opens http://127.0.0.1:7865)
├── README.md
├── LICENSE                     # GPL-3.0
├── app/
│   ├── server.py               # Hardened HTTP server + single-GPU SDXL/ControlNet/Remix/Wan worker
│   ├── index.html              # Zero-dependency single-page Web UI
│   └── preprocessors.py        # Offline-first CPU DWPose ONNX, Depth-Anything-V2 & Canny
├── docs/                       # README UI screenshot, workflow showcase & Wan 2.2 animated GIF
├── scripts/
│   ├── install_engine.py       # Cross-platform ComfyUI + uv CUDA auto-detect installer
│   └── download_models.py      # Hardlink-aware HuggingFace downloader + safetensors verifier
└── engine/                     # Gitignored local ComfyUI install & model weights
```

## Credits, Licenses & Responsible Use

- **Repository Code:** Licensed under **GNU GPL-3.0** ([LICENSE](LICENSE)), matching [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0).
- **Upstream Model & Preprocessor Licenses** *(downloaded on demand from Hugging Face — zero weights are redistributed in this repo)*:
  - [Wan 2.2](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) & [LightX2V](https://github.com/ModelTC/lightx2v) — Apache-2.0
  - [ControlNet Union SDXL 1.0 ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) — Apache-2.0
  - [DWPose ONNX](https://huggingface.co/yzd-v/DWPose) & [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) — Apache-2.0
  - [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M
- **Responsible Use:** This repository provides local execution software only and distributes no bundled model weights or media datasets. Users are solely responsible for complying with applicable laws and the license terms of any third-party checkpoints, LoRAs, or reference images they load, and must never use this software to create unlawful, non-consensual, or harmful content.
