# Changelog

All notable changes to **Graphless** (formerly *Local AI Studio*) are documented in this file.

## [0.3.0] - 2026-12-26 — Edit & Enhance

### Creative Workflow Additions (`Generate → Pose → Remix → Inpaint → Upscale → Animate → Extend`)
- **Brush-Based Inpainting (`app/worker.py`, `app/server.py`, `app/static/app.js`):** Interactive HTML5 `<canvas>` brush & eraser modal (`Inpaint` on any gallery card or inside Remix) with adjustable brush size, 15-step Undo, Clear Mask, and strength slider (`0.30–1.00`). Uses dilated Gaussian-feathered `SetLatentNoiseMask` (and `VAEEncodeForInpaint` at `0.94+` denoise) plus feathered RGB alpha compositing so unpainted pixels stay 100% untouched.
- **1-Click `2×` Tiled Hi-Res Image Upscaling (`POST /api/upscale-image`, `2×` gallery button):** Upscales images `2×` out of the box using `VAEEncodeTiled` / `VAEDecodeTiled` + a 12-step `DPM++ 2M Karras` detail refinement pass (automatically restoring the image's embedded checkpoint/LoRAs/prompt recipe), and auto-runs neural ESRGAN upscalers first when present in `models/upscale_models/` or linked external ComfyUI/Forge folders.
- **Gallery `★` Favorites, Filter Pills & Instant Prompt Search (`app/config.py`, `app/server.py`, `app/static/app.js`):** Added per-folder `.graphless_favorites.json` persistence, accidental-delete lock (`HTTP 409`) on starred keepers, `All | ★ Favorites | Images | Videos` filter pills, and `<0.1ms` PNG `tEXt` header indexing for instant filename + prompt search.
- **Beginner ZIP Onboarding (`README.md`):** Added a direct **Download Graphless v0.3.0 — ZIP** link and 3-step no-Git Windows walkthrough right below the README introduction.

## [0.2.4] - 2026-12-26

### Project Rebrand to Graphless
- Renamed project and GitHub repository to **Graphless** (`brandofsacrifice/graphless`) — *"Graphless — Free, Local & Uncensored Image + Video Gen"* — across the Web UI, CLI tools, installers, `pyproject.toml`, and documentation.
- Preserved backwards compatibility for PNG recipes generated under `v0.1.0`–`v0.2.3` (`graphless_recipe` with automatic fallback to `local_ai_studio_recipe`).

## [0.2.3] - 2026-12-26

### Reproducible Hardware Benchmark Suite (`--benchmark`)
- Added **`app/benchmark.py`** and CLI flags **`python app/server.py --benchmark`** (`--benchmark-out <path>`, `--benchmark-stages`, `--benchmark-json`, `--include-model-names`) measuring cold & warm SDXL (`864×1152`, 24 steps), CPU DWPose + ControlNet Union ProMax (`864×1152`, 24 steps), Wan 2.2 5B (`480×832`, 49 frames), and Wan 2.2 14B FP8 stage-offload (`480×832`, 81 frames) alongside PyTorch CUDA Peak Allocated/Reserved VRAM and OS-level Peak Process RAM (`PeakWorkingSetSize` / `VmHWM` / `ru_maxrss`).
- Automatic privacy sanitization strips user home paths, OS usernames, machine hostnames, and custom checkpoint filenames from exported Markdown/JSON benchmark reports.
- Added **[`BENCHMARKS.md`](BENCHMARKS.md)** with verified end-to-end **NVIDIA GeForce RTX 5080 (16 GB VRAM / 32 GB RAM)** measurements and `.github/ISSUE_TEMPLATE/benchmark_report.yml` for community hardware submissions.

## [0.2.2] - 2026-12-25

### Core Fixes (Queue, Prompt Parser & Hardlink Disk Reclamation)
- **Pending Job Queue Protection (`app/worker.py`, `app/server.py`):** History eviction (`MAX_JOB_HISTORY = 30`) now evicts **terminal jobs only** (`done`, `error`, `cancelled`) and never drops `queued` or `running` jobs, with an explicit `MAX_PENDING_JOBS = 64` capacity guard returning HTTP `429`.
- **Smarter Prompt Parser + Literal `Raw` Mode (`app/prompt_parser.py`):** Subject quantities (`"2 knights fighting each other"`, `"3 girls sitting on a bench"`) are preserved as `1` image rather than hijacked as batch counts; explicit `"portrait"` beats `"cinematic"` / `"background"` keywords (`"A cinematic portrait"` -> `portrait`); and `Raw Prompt` mode now passes prompts through 100% literally with zero rewriting.
- **Per-File Hardlink-Aware `--prune` (`scripts/download_models.py`):** Upgraded `--prune` to remove per-file Hugging Face snapshot symlinks + blobs and verify OS link counts (`st_nlink`) so shared repositories (such as `Wan 2.2 5B` + `14B`) actually free disk blocks and report confirmed vs. still-linked bytes accurately.

### Onboarding, Privacy & Verification
- **Hardware-Aware Installer Defaults:** Added `scripts/download_models.py --recommend` / `--recommend-choice` and updated `INSTALL_1CLICK.bat` and `install.sh` to suggest safe defaults from detected GPU VRAM, RAM, and free disk space (and reject invalid menu typos).
- **Existing ComfyUI / Forge Model Library Linking:** Link any existing `ComfyUI`, `Forge`, or external checkpoints/LoRAs directory via `--extra-models-dir`, `STUDIO_EXTRA_MODELS_DIR`, `/api/set-extra-models`, or the **Pro Studio Controls** drawer without copying weights.
- **Metadata-Free Clean PNG Export & `--smoke-test`:** Added a toggle (`embed_recipe: false`) to export clean PNGs without embedded prompt/seed metadata, added `app/server.py --smoke-test` for real 8-step GPU inference verification, and fixed split `bash -n` syntax checks in CI.
- **README Overhaul:** Rewrote the opening and hierarchy in plain developer language with Quick Install and external model linking up front.

## [0.2.1] - 2026-12-25

### Models, Disk Reclamation & Agent HTTP API
- Added pinned uncensored anime/illustration checkpoint pack **`--pack image-illustrious`** and full-stack preset **`--pack recommended-illustrious`** (`OnomaAIResearch/Illustrious-xl-early-release-v0` `Illustrious-XL-v0.1.safetensors`, pinned revision + SHA-256, Fair AI Public License 1.0-SD) to `engine-manifest.json`, `INSTALL_1CLICK.bat`, and `install.sh`.
- Added **`scripts/download_models.py --prune <pack|all|hf-cache> [--dry-run]`** to remove managed model weights *and* their hardlinked Hugging Face cache blobs so disk space is genuinely reclaimed while preserving user-supplied custom checkpoints and LoRAs.
- Added **`GET /api/job?id=<job_id>`** single-job status endpoint and documented the programmatic JSON HTTP workflow (`submit -> poll -> fetch -> cancel`) for AI coding agents and local automation scripts.

### Documentation, CI & Quality
- Expanded `README.md` with:
  - Explicit two-layer explanation of what **uncensored** means (zero app/cloud filtering vs. checkpoint capability & RAIL/FAIPL license terms).
  - Honest 4-way comparison table (**Local AI Studio vs. ComfyUI vs. Fooocus vs. SwarmUI**) including where raw ComfyUI wins.
  - Up-front **What This Downloads & Disk Footprint** table (before install instructions) with laptop SSD headroom guidance and `--prune` usage.
  - Single-table **Threat Model Summary**, **Known Limitations**, and **Project Status (`Active Early Release`)** badge.
- Added `pyproject.toml` and upgraded GitHub Actions CI (`.github/workflows/ci.yml`) to run **`ruff check app scripts tests`** and **`pytest -v`** across Ubuntu and Windows alongside unit tests for `--prune` and `/api/job`.

## [0.2.0] - 2026-12-25

### Supply Chain & Reproducibility
- Added `engine-manifest.json` pinning the exact tested ComfyUI commit (`934c2c68a64a`), immutable Hugging Face model `revision` SHAs, exact `size_bytes`, cryptographic `sha256` digests, and upstream licenses for every pack.
- Added cross-platform `requirements-lock.txt` so fresh installs reproduce identical Python dependency versions across Windows, Linux, and macOS while auto-selecting the matching PyTorch CUDA wheel (`cu130` / `cu128` / `cu126` / `cu124` / `cpu`).
- Added `--update-comfyui` and `--unlocked` opt-in upgrade flags to `scripts/install_engine.py`, and `--checksum` full SHA-256 verification to `scripts/download_models.py`.

### Security
- Eliminated `'unsafe-inline'` from `Content-Security-Policy` (`default-src 'none'; script-src 'self'; style-src 'self'`) by extracting styles and scripts to `/static/app.css` and `/static/app.js` and removing all inline DOM event/style attributes.
- Added opt-in local process authentication via `--require-auth` and `STUDIO_API_TOKEN` (`Authorization: Bearer`, `X-Studio-Token`, and `HttpOnly; SameSite=Strict` session cookies).
- Added `SECURITY.md` documenting the explicit localhost threat model, opt-in multi-user lock-down, and out-of-scope boundaries (such as untrusted `.ckpt` pickle files).

### Diagnostics, Maintainability & Cross-Platform Readiness
- Split monolithic `app/server.py` into `app/config.py`, `app/prompt_parser.py`, `app/diagnostics.py`, `app/worker.py`, `app/preprocessors.py`, and `app/server.py`.
- Added `scripts/doctor.py` (`--redact`, `--json`), `app/server.py --doctor`, `/api/diagnostics`, and an in-UI **Doctor** modal + actionable error translator (`classify_exception`) with copy-pasteable remediation commands.
- Added runtime license visibility via `/api/licenses` and the in-UI **Licenses • v0.2.0** modal covering Studio code, ComfyUI, pinned model packs, and user-supplied checkpoints/LoRAs.
- Added first-class POSIX `./install.sh` and `./launch.sh` entrypoints alongside `INSTALL_1CLICK.bat` and `LAUNCH_STUDIO.bat`.
- Added headless `unittest` suite (`tests/`) and cross-OS GitHub Actions CI (`.github/workflows/ci.yml` on Ubuntu & Windows).

## [0.1.0] - 2026-12-25

### Initial Public Release
- Natural-language SDXL Image Generation, CPU ControlNet Union Pose/Depth/Canny reference locking, collapsible Img2Img Remix + Pro Sampler/LoRA controls, embedded PNG recipe metadata (`Reuse`), and dual Wan 2.2 (14B I2V FP8 + LightX2V / 5B TI2V) video generation with live per-step progress, Stop/Cancel, multi-segment chaining, and 1-click Video Extend.
