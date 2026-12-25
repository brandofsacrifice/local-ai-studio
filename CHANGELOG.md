# Changelog

All notable changes to **Free, Local & Uncensored AI Studio** are documented in this file.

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
