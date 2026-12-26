# Graphless — Free, Local & Uncensored Image + Video Gen

[![CI](https://github.com/brandofsacrifice/graphless/actions/workflows/ci.yml/badge.svg)](https://github.com/brandofsacrifice/graphless/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.3.0-f5c86b)](CHANGELOG.md)
[![Status](https://img.shields.io/badge/status-active%20release-22c55e)](CHANGELOG.md)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-38bdf8.svg)](LICENSE)

> **Project Status:** `v0.3.0` — Active release (verified on Windows 11 + NVIDIA RTX CUDA and cross-OS Ubuntu/Windows CI).

I originally built this for myself while prototyping an indie game. I wanted a self-sufficient, free setup on my own GPU where I could generate character art until I liked it, lock exact poses from reference pictures, remix or brush-repair details, upscale keepers, and animate clips with Wan 2.2 — without burning money on API tokens, hitting cloud content filters, or wiring ComfyUI node graphs. Once the end-to-end loop (`Generate → Pose Ref → Remix → Inpaint Repair → 2× Upscale → Animate → Extend`) felt good in a single page, I packaged it into an open-source installer so anyone else can run it too.

### Download Graphless (No Git Required)

**[⬇ Download Graphless v0.3.0 — ZIP](https://github.com/brandofsacrifice/graphless/archive/refs/tags/v0.3.0.zip)** &nbsp;·&nbsp; [Latest Release](https://github.com/brandofsacrifice/graphless/releases/latest) &nbsp;·&nbsp; [Hardware Benchmarks](BENCHMARKS.md) &nbsp;·&nbsp; [Installation Guide](#quick-install-windows-linux-wsl2--macos)

**Windows (First-Time Users):**
1. Click **[Download Graphless v0.3.0 — ZIP](https://github.com/brandofsacrifice/graphless/archive/refs/tags/v0.3.0.zip)** and extract the folder anywhere on your PC.
2. Double-click **`INSTALL_1CLICK.bat`** and press Enter to install your hardware-recommended model pack.
3. Double-click **`LAUNCH_STUDIO.bat`** — opens **`http://127.0.0.1:7865`** in your browser.

**How "uncensored" works here:**
- **The app itself filters nothing:** No cloud calls, no accounts, no telemetry, and no prompt blocklists. Style presets add quality tags for convenience, or you can select `Raw Prompt` to pass your exact text to the model untouched.
- **Your checkpoint decides the rest:** What a model knows how to draw — and its license — depends on the weights you load. `--pack image` installs standard **SDXL Base 1.0** (`CreativeML Open RAIL++-M`, more conservative base training), while `--pack image-illustrious` (or `--pack recommended-illustrious`) installs **[Illustrious-XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0)** (`Fair AI Public License 1.0-SD`) out of the box. You can also drop in or link any `.safetensors` checkpoint and Wan 2.2 Motion LoRA from Civitai or Hugging Face.

![Graphless Web UI](docs/studio_ui_showcase.jpg)

| 4-Stage Image, Pose Lock & Img2Img Remix Pipeline | Local Wan 2.2 14B Image-to-Video |
| :---: | :---: |
| ![SDXL to DWPose to Pose-Locked Character and Img2Img Remix](docs/workflow_showcase.jpg) | ![Wan 2.2 14B Local Animation Demo](docs/wan22_animation_demo.gif) |

---

## Quick Install (Windows, Linux, WSL2 & macOS)

### Windows
1. Double-click **`INSTALL_1CLICK.bat`** — installs `Git` and `uv` via `winget` if missing, detects your GPU VRAM and free disk space, and suggests the matching model pack (`[1]` SDXL full stack, `[2]` uncensored Illustrious-XL anime full stack, `[4]` 12 GB lightweight stack, `[5]` images only, or `[6]` skip downloads and link your existing models).
2. Double-click **`LAUNCH_STUDIO.bat`** — opens **`http://127.0.0.1:7865`**.

For a zero-prompt unattended install (power users & AI coding agents):
```bat
INSTALL_1CLICK.bat --unattended --pack recommended-illustrious
```

### Linux / WSL2 / macOS
```bash
chmod +x install.sh launch.sh
./install.sh                     # Detects GPU/VRAM/disk and opens interactive pack menu
# OR unattended install:
./install.sh --unattended --pack recommended-illustrious

./launch.sh                      # Opens http://127.0.0.1:7865
```

### Already Have ComfyUI or Forge Installed? (Zero Duplicate Downloads)
Install with `--pack skip` (or `--pack controlnet` if you only need DWPose + ControlNet Union), launch the studio, open **Pro Studio Controls → External Models**, and point it at your existing `ComfyUI`, `Forge`, or checkpoints/LoRAs folder (or pass `--extra-models-dir <path>`). Your existing `.safetensors` checkpoints and LoRAs show up immediately without copying files.

---

## Hardware & Disk Footprint (Read Before Downloading)

All weights download directly from Hugging Face (`$0`, no account required; zero weights are stored in this Git repository). The isolated Python 3.12 `.venv` and pinned ComfyUI backend use an additional `~3.5 GB` under `engine/ComfyUI/`.

| Hardware Tier | VRAM & Host RAM | Recommended Preset | Download Size (Free Disk Req.) | What Runs Smoothly |
| :--- | :--- | :--- | :--- | :--- |
| **Image + Pose + Remix** | 8–12 GB VRAM · 12 GB+ RAM | `--pack image-only` | **~9.2 GB** (`15 GB+` free) | SDXL / Illustrious + ControlNet Union + Img2Img + Inpaint + 2× Upscale |
| **12 GB Video Stack** | 12 GB+ VRAM · 16 GB+ RAM | `--pack light` | **~26.1 GB** (`35 GB+` free) | Above + Wan 2.2 5B TI2V (`480×832` / `832×480`) |
| **16 GB Full Stack** | 16 GB+ VRAM · **32 GB+ RAM** | `--pack recommended` or `--pack recommended-illustrious` | **~44.7 GB** (`60 GB+` free) | Above + Wan 2.2 14B I2V FP8 + LightX2V 4/8-Step with between-stage offload |

> **Verified Benchmark Evidence ([BENCHMARKS.md](BENCHMARKS.md)):** Measured via `python app/server.py --benchmark` on an **RTX 5080 (16 GB VRAM / 32 GB RAM, Windows 11, PyTorch 2.11+cu128)**:
> - **SDXL / Illustrious (`864×1152`, 24 steps):** `4.36s` warm (`17.11s` cold w/ disk load) • `8.58 GB` peak VRAM
> - **ControlNet Pose + CPU DWPose (`864×1152`, 24 steps):** `9.66s` • `10.96 GB` peak VRAM
> - **Wan 2.2 5B TI2V (`480×832`, 49f / 3.1s @ 16fps, 20 steps):** `61.18s` (incl. cold load; `26s` pure sampling) • `11.53 GB` peak VRAM
> - **Wan 2.2 14B I2V FP8 (`480×832`, 81f / 5.1s @ 16fps, 4 steps + stage-offload):** `171.46s` end-to-end (`85s` pure sampling + disk/RAM stage swaps) • **`11.81 GB` peak allocated VRAM** (`14.17 GB` reserved) • **`22.08 GB` peak process RAM**
>
> Run `python app/server.py --benchmark --benchmark-out benchmark-report.md` to benchmark your own GPU and contribute a sanitized report!

<details>
<summary><strong>Per-pack breakdown, laptop SSD notes &amp; <code>--prune</code> disk cleanup commands</strong></summary>

| Individual Pack | Size | License | Files Installed Under `engine/ComfyUI/models/` |
| :--- | :--- | :--- | :--- |
| `--pack image` | ~6.5 GB | CreativeML Open RAIL++-M | `SDXL Base 1.0` *(skipped automatically if you already have a checkpoint)* |
| `--pack image-illustrious` | ~6.5 GB | Fair AI Public License 1.0-SD | `Illustrious-XL v0.1` uncensored anime/illustration checkpoint |
| `--pack controlnet` | ~2.8 GB | Apache-2.0 | `ControlNet Union SDXL ProMax` + `DWPose ONNX` + `Depth-Anything-V2-Small` |
| `--pack video-5b` | ~16.9 GB | Apache-2.0 | `Wan 2.2 TI2V 5B FP16` + `Wan 2.2 VAE` + `UMT5-XXL FP8` |
| `--pack video-14b` | ~35.4 GB | Apache-2.0 | `Wan 2.2 I2V 14B High & Low FP8` + `LightX2V 4-Step LoRAs` + `Wan 2.1 VAE` + `UMT5-XXL FP8` |
| **Worst case (every pack above)** | **~61.7 GB** | Mixed above | All packs (`UMT5-XXL FP8` is shared once across `video-5b` and `video-14b`) |

- **No double disk usage on the same drive:** Downloads are cached in `~/.cache/huggingface/hub/` and hardlinked (`os.link`) into `engine/ComfyUI/models/`, so a `44.7 GB` pack takes `44.7 GB` on disk rather than `89.4 GB` (unless `HF_HOME` sits on a different drive letter/mount).
- **Laptop SSD headroom:** On a 256–512 GB laptop SSD, keep **60+ GB free** before installing `recommended` so Windows still has room for its virtual memory pagefile during Wan 14B stage swaps — or pick `--pack light` (`26.1 GB`) / `--pack image-only` (`9.2 GB`).
- **Reclaiming disk space (`--prune`):** Because of hardlinking, deleting a file inside `engine/ComfyUI/models/` alone won't free disk blocks until its cached Hugging Face blob is also removed. `--prune` removes both at the per-file level and verifies OS link counts (`st_nlink`) without touching custom checkpoints or LoRAs you added yourself:
  ```bash
  python scripts/download_models.py --prune video-14b --dry-run   # Preview confirmed GB to reclaim
  python scripts/download_models.py --prune video-14b             # Remove Wan 14B + its HF cache blobs
  python scripts/download_models.py --prune all                   # Remove all managed packs (keeps custom user models)
  ```
</details>

---

## What's Built In

- **Smart Prompt Bar + Literal `Raw` Mode:** Type `"generate me 3 fantasy heroines"` or `"2 images of 3 knights"` to auto-set batch count and aspect ratio while preserving subject counts (`"2 knights fighting"` generates 1 image of 2 knights). Switch to `Raw Prompt` anytime for 100% literal, unmodified prompts.
- **CPU Pose & Depth Reference (`ControlNet Union SDXL ProMax`):** Drag in any pose image to extract body/hand/face skeletons via **DWPose ONNX** on CPU (`0` extra GPU VRAM), **3D Depth** via `Depth-Anything-V2-Small`, or **Canny** line edges, with live side-by-side preview.
- **Brush-Based Inpainting (`Inpaint` Modal):** Click **Inpaint** on any gallery image (or inside Remix) to paint a brush/eraser mask directly in the browser with 15-step Undo and adjustable strength (`0.30–1.00`). Feathered latent masking + soft pixel compositing repairs hands, faces, or outfits while keeping every unpainted pixel 100% untouched.
- **1-Click `2×` Tiled Hi-Res Upscaling (`2×` Button):** Upscales any image `2×` (e.g. `864×1152 → 1728×2304`) out of the box using Tiled VAE + a 12-step SDXL/Illustrious detail pass (`<2 GB` VAE overhead, restoring the image's embedded checkpoint/LoRA recipe automatically), and auto-uses ESRGAN weights if present in `models/upscale_models/`.
- **Gallery `★` Favorites, Filter Pills & Prompt Search:** Star keepers (`★` locks files against accidental deletion), filter by `All | ★ Favorites | Images | Videos`, and search instantly across both filenames and embedded PNG prompts.
- **Img2Img Remix, Pro Samplers & Dual LoRA Stacking:** Collapsible drawer with `Remix` (`0.20–0.95` denoise), 5 sampler presets (`Euler a`, `DPM++ 2M SDE Karras`, `DPM++ 2M Karras`, `Euler`, `UniPC`), custom Steps/CFG, 2 stacked LoRAs, and external ComfyUI/Forge folder linking.
- **PNG Recipe Reuse + Clean Export Toggle:** Generated PNGs embed their prompt, seed, sampler, and LoRA recipe for 1-click **Reuse** (`0` sidecar files). Uncheck *Embed prompt & seed recipe* in Pro Controls whenever you want metadata-free PNGs for public sharing.
- **Wan 2.2 14B & 5B Video Engine:** Runs two-stage Wan 2.2 14B I2V FP8 + LightX2V 4/8-Step on **16 GB VRAM** via automatic between-stage offload, auto-pairs `*_high_noise` / `*_low_noise` split Motion LoRAs, streams live per-step progress with mid-step **Stop**, chains multi-beat `||` segments, and extends any gallery MP4 from its final frame.
- **Pinned Supply Chain & Built-In Doctor:** [engine-manifest.json](engine-manifest.json) pins the tested ComfyUI commit, Hugging Face `revision` SHAs, byte sizes, SHA-256 digests (tracked in a persistent receipt ledger distinguishing `SHA-256 verified` vs `header-valid` vs `user-supplied`), and licenses; [requirements-lock.txt](requirements-lock.txt) enforces `--require-hashes` PyPI wheel verification; `Doctor` diagnoses driver, VRAM, RAM, model, disk, and port issues into copy-pasteable fixes.

---

## How This Compares to ComfyUI / Fooocus / SwarmUI

| Tool | Setup Effort | Node Graph Exposure | Pose / Depth ControlNet | Local Video Gen | Content Filters | UI Focus |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Graphless (This Repo)** | 1-click ZIP or script (`INSTALL_1CLICK.bat` / `./install.sh`) with hardware-aware pack advice & SHA-256 checks | Hidden (pinned ComfyUI runs in-process) | Built-in dropzone (CPU DWPose + Depth + Canny) | Built-in Wan 2.2 14B & 5B (16 GB offload, split-LoRA pairing, Extend) | None in app (ships Illustrious-XL & SDXL pack options) | Single-page creative loop (`Pose Ref`, `Remix`, `Inpaint`, `2× Upscale`, `Animate`) |
| **ComfyUI** | Medium–High (custom nodes, workflows, manual wiring) | Full node graph (maximum flexibility, steepest learning curve) | Manual node + preprocessor setup | Supports Wan, Hunyuan, LTX, Mochi, etc. via node graphs | None in app | Infinite node-graph canvas |
| **Fooocus** | Very Low (1-click SDXL launcher) | Hidden | Built-in PyraCanny / CPDS / ImagePrompt | No video generation (frozen / maintenance-only) | None in app | Minimalist SDXL image prompt box |
| **SwarmUI** | Medium (.NET + ComfyUI backend installer) | Optional (tabs + raw Comfy workflow tab) | Supported via ControlNet parameter panels | Supported via ComfyUI backend setup | None in app | Dense multi-tab power-user dashboard |

**When raw ComfyUI is the better pick:** Choose raw **ComfyUI** (or **SwarmUI**) if you want custom multi-node pipelines, Flux / SD3.5 / Hunyuan / LTX architectures, regional prompting, IP-Adapter chains, or thousands of community custom nodes. Choose **Graphless** when you want SDXL/Illustrious images, pose locking, remixing, and 16 GB Wan 2.2 video working together out of one window without node wiring.

---

## Piece-by-Piece Manual Install

```bash
# 1. Install pinned ComfyUI + locked Python 3.12 venv (auto-detects cu130 / cu128 / cu126 / cu124)
uv run --python 3.12 scripts/install_engine.py --cuda auto

# 2. Inspect hardware recommendation & download packs (Windows: .\engine\ComfyUI\.venv\Scripts\python.exe)
./engine/ComfyUI/.venv/bin/python scripts/download_models.py --recommend
./engine/ComfyUI/.venv/bin/python scripts/download_models.py --pack recommended-illustrious

# 3. Run diagnostics, smoke test, or full hardware benchmark, then launch
./engine/ComfyUI/.venv/bin/python scripts/doctor.py
./engine/ComfyUI/.venv/bin/python app/server.py --smoke-test
./engine/ComfyUI/.venv/bin/python app/server.py --benchmark --benchmark-out benchmark-report.md
./engine/ComfyUI/.venv/bin/python app/server.py --open-browser
```

Drop custom `.safetensors` checkpoints into `engine/ComfyUI/models/checkpoints/` and SDXL or Wan 2.2 Motion LoRAs into `engine/ComfyUI/models/loras/` (or link an external folder via `--extra-models-dir <path>`).

---

## Programmatic HTTP API (For AI Coding Agents & Scripts)

Agents that run `--unattended` setup can drive generation over localhost JSON HTTP (`http://127.0.0.1:7865`). All `POST` calls require `Content-Type: application/json` (omit browser `Origin` headers from CLI scripts; pass `Authorization: Bearer <STUDIO_API_TOKEN>` when `--require-auth` is enabled).

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/status` | `GET` | GPU readiness, checkpoints, LoRAs, active `output_dir`, `extra_model_dir`, recent jobs, and gallery. |
| `/api/generate-image` | `POST` | Enqueue SDXL / Illustrious / ControlNet / Img2Img / Inpaint (`inpaint_mask_b64`) job -> returns `job`. |
| `/api/upscale-image` | `POST` | Enqueue 1-click `2×` Tiled Hi-Res Upscale (`image_path` or `image_b64`, `scale: 2.0`) -> returns `job`. |
| `/api/generate-video` | `POST` | Enqueue Wan 2.2 14B/5B video job (`source_image_path`, `source_image_b64`, or `extend_video_path`) -> returns `job`. |
| `/api/toggle-favorite` | `POST` | Star/unstar a gallery file (`{"path": "<abs_path>"}`; starred files are locked against `/api/delete-file`). |
| `/api/job?id=<job_id>` | `GET` | Poll single job (`status`: `queued` \| `running` \| `done` \| `error` \| `cancelled`, `progress`, `outputs`). |
| `/api/file?path=<abs_path>` | `GET` | Stream/download generated `.png` or `.mp4` inside `output_dir` (supports HTTP `Range`). |
| `/api/cancel-job` | `POST` | Cancel running or queued job (`{"job_id": "<job_id>"}`). |

```bash
# 1. Submit an image job (explicit count: 1 generates one image containing two knights)
curl -s http://127.0.0.1:7865/api/generate-image \
  -H "Content-Type: application/json" \
  -d '{"prompt":"2 anime knights clashing under neon rain","preset":"anime_illustration","count":1,"aspect":"portrait","seed":42}'

# 2. Poll until "status": "done"
curl -s "http://127.0.0.1:7865/api/job?id=<JOB_ID>"

# 3. Fetch the generated PNG
curl -s "http://127.0.0.1:7865/api/file?path=<URL_ENCODED_OUTPUT_PATH>" --output result.png
```

---

## Security & Threat Model Summary

Full details are in **[SECURITY.md](SECURITY.md)**. By default the server binds only to loopback (`127.0.0.1:7865`) with zero-config convenience for single-user PCs:

| Boundary | Protected Against | Not Protected in Default Mode | How to Lock Down Shared / Remote Hosts |
| :--- | :--- | :--- | :--- |
| **Localhost Network** (`127.0.0.1:7865`, no auth by default) | Direct LAN/WAN connections cannot reach `127.0.0.1`. | Any local process, host-network container, or other OS user on the same machine can call the API (up to 64 pending jobs). | Pass **`--require-auth`** (or set `STUDIO_API_TOKEN`) to require Bearer or `HttpOnly; SameSite=Strict` cookie auth. |
| **Browser Guards** (`Host`, `Origin`, `Sec-Fetch-Site`, strict CSP) | Blocks cross-site browser CSRF `POST` abuse, DNS rebinding (`Host` allowlist), and inline XSS (`script-src 'self'; style-src 'self'`). | Does not authenticate non-browser local CLI processes and does not make port `7865` safe to expose raw on `0.0.0.0`. | Never expose port `7865` raw publicly; combine `--require-auth` with an authenticated TLS proxy (Tailscale / Caddy / Nginx). |
| **Filesystem & Weights** (`output_dir` authorization + `.safetensors`) | `/api/file`, `/api/delete-file`, `/api/recipe`, and `/api/extract-last-frame` are confined strictly to `output_dir`; designating new Output or External Model folders requires the native OS folder dialog, CLI startup flags, or `--require-auth`; external model folders expose `.safetensors`-only by default. | Loading an untrusted legacy **`.ckpt`** file placed directly inside `models/checkpoints/` (or via `--allow-pickle-models`) executes Python `pickle`. | Only load **`.safetensors`** community checkpoints and LoRAs. |

---

## Known Limitations

- **Wan 2.2 14B 16 GB offload speed & system RAM:** Fitting High-Noise + Low-Noise 14B experts inside 16 GB VRAM (`11.81 GB` allocated / `14.17 GB` reserved peak) unloads and swaps 14 GB stage weights through host RAM/SSD between Stage 1 and Stage 2. On an RTX 5080 (16 GB VRAM / 32 GB RAM), an 81-frame (`5.1s`, `480×832`) 4-step clip takes `~85s` of pure GPU sampling and `~150–175s` end-to-end wall-clock including model swaps and VAE decode, peaking around **`22 GB` process RAM** — so **32 GB system RAM** (or a Windows System-Managed Pagefile with 25+ GB free disk) is strongly recommended. (Shorter `49`-frame clips run roughly ~40% faster.)
- **Initial download size:** `--pack recommended` / `recommended-illustrious` is **~44.7 GB** (~6–15 min on gigabit fiber, ~60–75 min on 100 Mbps broadband; resumable on interrupt).
- **Long chained video drift (`>15–20s`):** Multi-segment chaining feeds the last RGB frame of segment $N$ into segment $N+1$, so color/detail drift builds up across 6–12 segments; 1–3 segments (`5–15s`) stay sharpest.
- **8–10 GB VRAM peaks:** Stacking batch counts `4–8` + `ControlNet Union` + `Img2Img Remix` simultaneously can peak around `11–12 GB` VRAM; keep batch size at `1–2` on 8–10 GB GPUs.
- **WSL2 disk & `/mnt/c` I/O:** Clone inside native Linux ext4 (`~/graphless`), not `/mnt/c/...` (slow 9P mount), and check your WSL2 `ext4.vhdx` size cap before downloading 45 GB packs.
- **Cross-GPU seed variance:** Fixed seeds reproduce on the same GPU + CUDA build, not bit-for-bit across different GPU architectures.

---

## Self-Serve Troubleshooting

Run **`python scripts/doctor.py`** (or click **Doctor** in the top bar) first — it checks all items below automatically.

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| **`Out of GPU VRAM` during Wan 14B** | <16 GB VRAM, browser/game holding VRAM, or <24 GB RAM/pagefile. | Close GPU apps, pick **49 frames** or **Wan 2.2 5B**, and enable Windows System-Managed Pagefile. |
| **GPU Pill says `CPU Fallback` on NVIDIA PC** | Old NVIDIA driver or CPU-only PyTorch wheel. | Update NVIDIA driver, then re-run `uv run --python 3.12 scripts/install_engine.py --cuda auto`. |
| **`Corrupted Model File` / `SafetensorError`** | Interrupted download or full disk. | Run `python scripts/download_models.py --verify`, then re-run `--pack <name>` to repair. |
| **`Port 7865 is unavailable`** | Another app owns `7865`. | Launch with `--port 7866` or `STUDIO_PORT=7866`. |
| **`Output Folder Permission Blocked` (Windows)** | Controlled Folder Access blocking `Pictures`. | Pick a folder outside `Pictures` (e.g. `C:\Graphless\Outputs`) in the Output Folder bar. |

---

## Repository Layout

```text
graphless/
├── INSTALL_1CLICK.bat / LAUNCH_STUDIO.bat   # Windows 1-click installer & launcher
├── install.sh / launch.sh                   # Linux / WSL2 / macOS installer & launcher
├── engine-manifest.json                     # Pinned ComfyUI commit + model revisions, sizes, SHA-256s & licenses
├── requirements.in / requirements-lock.txt  # SHA-256 hashed cross-platform Python lockfile (--require-hashes)
├── pyproject.toml / BENCHMARKS.md           # Ruff & Pytest config + verified GPU/VRAM/RAM benchmarks
├── SECURITY.md / CONTRIBUTING.md            # Threat model, module guide & test instructions
├── CHANGELOG.md / LICENSE                   # Release history & GNU GPL-3.0
├── app/
│   ├── server.py                            # HTTP server, strict CSP, auth, /api/job, --self-test & --benchmark
│   ├── worker.py                            # Single-GPU queue coordinator, cancellation & VRAM model cache
│   ├── pipelines_image.py                   # SDXL / Illustrious, ControlNet, Remix, Brush Inpaint & 2x Upscale
│   ├── pipelines_video.py                   # Wan 2.2 14B/5B stage-offload, split-LoRA pairing, chaining & Extend
│   ├── media_io.py                          # Safe Pillow/PyAV image & mask I/O, PNG recipes & atomic writers
│   ├── preprocessors.py                     # Offline CPU DWPose ONNX, Depth-Anything-V2 & Canny
│   ├── config.py / prompt_parser.py         # Manifest/settings, privileged dir auth, licenses & prompt parser
│   ├── diagnostics.py / benchmark.py        # Doctor checks, error translator & sanitized benchmark harness
│   └── index.html + static/                 # Zero-build strict-CSP UI (app.css, state.js, inpaint.js, gallery.js, app.js)
├── docs/                                    # UI screenshot, 4-stage workflow strip & Wan 2.2 demo GIF
├── scripts/                                 # install_engine.py, download_models.py (--recommend / --prune), doctor.py
└── tests/                                   # Automated unit, queue, supply-chain & security test suite
```

---

## Credits, Licenses & Responsible Use

- **Repository Code:** Licensed under **GNU GPL-3.0** ([LICENSE](LICENSE)), matching [ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0). Runtime licenses for all active components and linked checkpoints/LoRAs are also viewable anytime via the **Licenses** button in the Web UI (`GET /api/licenses`).
- **Upstream Model & Preprocessor Licenses** *(downloaded on demand from Hugging Face — zero weights are redistributed in this repo)*:
  - [Wan 2.2](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) & [LightX2V](https://github.com/ModelTC/lightx2v) — Apache-2.0
  - [ControlNet Union SDXL 1.0 ProMax](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) — Apache-2.0
  - [DWPose ONNX](https://huggingface.co/yzd-v/DWPose) & [Depth-Anything-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) — Apache-2.0
  - [Illustrious-XL v0.1](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) — Fair AI Public License 1.0-SD
  - [Stable Diffusion XL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) — CreativeML Open RAIL++-M
- **Responsible Use:** This repository provides local execution software only and distributes no bundled model weights or media datasets. Users are solely responsible for complying with applicable laws and the license terms of any third-party checkpoints, LoRAs, or reference images they load, and must never use this software to create unlawful, non-consensual, or harmful content.
