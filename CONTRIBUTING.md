# Contributing to Graphless

Contributions that improve reliability, cross-platform support, model quality, or security — without turning the UI into a complicated node cockpit — are welcome.

---

## Architecture Overview

The codebase is intentionally small, dependency-light, and split into focused modules:

- `engine-manifest.json` — Single source of truth for the Graphless version, pinned ComfyUI commit, and pinned Hugging Face model `revision` SHAs, byte sizes, SHA-256 digests, and licenses.
- `requirements.in` / `requirements-lock.txt` — Universal cross-platform Python lockfile with PyPI wheel/sdist SHA-256 digests enforced via `--require-hashes` (hardware-specific PyTorch wheels are selected per GPU/driver by `scripts/install_engine.py`).
- `app/config.py` — Paths, presets, sampler configs, strict CSP header, privileged Output Folder & External Model authorization boundaries (`DirectoryAuthorizationError`), `.safetensors`-only external model policy, and runtime license discovery.
- `app/prompt_parser.py` — Pure natural-language prompt parser (batch count, aspect ratio, style presets, literal `Raw` mode); zero ML imports.
- `app/diagnostics.py` — Self-diagnosis checks (`doctor`) distinguishing `SHA-256 verified` vs `Header-valid (SHA-256 unverified)` vs `User-supplied (unpinned)` weights, plus actionable error translator (`classify_exception`).
- `app/media_io.py` — Lazy Pillow/PyAV RGB & mask decoders, embedded PNG recipe reader, and atomic PNG / H.264 MP4 writers.
- `app/preprocessors.py` — Offline-first CPU DWPose ONNX, Depth-Anything-V2, and Canny ControlNet extractors.
- `app/pipelines_image.py` — SDXL / Illustrious image generation, ControlNet Union, Img2Img Remix, feathered Brush Inpainting, and `2×` Tiled Hi-Res Upscaling.
- `app/pipelines_video.py` — Wan 2.2 5B TI2V and two-stage Wan 2.2 14B I2V FP8 stage-offload, split Motion LoRA pairing, multi-segment chaining, and Video Extend.
- `app/worker.py` — Thread-safe single-GPU queue coordinator managing terminal history eviction, mid-step cancellation, progress hooks, and VRAM model caching.
- `app/benchmark.py` — Reproducible, privacy-sanitized GPU/VRAM/RAM benchmark harness (`--benchmark`).
- `app/server.py` — Loopback HTTP server, security/auth guards, chunked media streaming, and CLI flags (`--open-browser`, `--require-auth`, `--output-dir`, `--extra-models-dir`, `--doctor`, `--self-test`, `--smoke-test`, `--benchmark`).
- `app/index.html`, `app/static/app.css`, `app/static/{state,inpaint,gallery,app}.js` — Zero-build single-page Web UI adhering to strict `Content-Security-Policy` (no inline scripts, styles, or `on*=` attributes) with locally calibrated per-GPU speed estimates.
- `scripts/validate_release.py` — Tiered release validator (`--level integration` for headless CI and `--level hardware` for full end-to-end GPU workflow verification).

---

## Four-Tier Validation Checklist

1. **Lightweight CI & Integration (`~3s`, no GPU or model weights required — runs on every push/PR):**
   ```bash
   ruff check app scripts tests
   pytest -v
   python scripts/validate_release.py --level integration
   ```
2. **Environment Self-Test (requires installed `.venv` & models, no inference run):**
   ```bash
   python app/server.py --self-test
   ```
3. **Hardware Workflow Matrix (runs all creative pipelines + cancellation recovery + non-destructive preservation on a live GPU):**
   ```bash
   python scripts/validate_release.py --level hardware --include-wan14b
   ```
4. **Release Benchmark & Packaging Checklist (before tagging a release):**
   - Confirm `validate_release.py --level integration` verifies synchronized version strings across `engine-manifest.json`, `pyproject.toml`, `app/index.html`, `README.md`, and `CHANGELOG.md`.
   - Record which hardware workflows were executed on physical GPU hardware vs. headless CI in the release notes.

---

## Non-Negotiable Invariants for Pull Requests

1. **Strict CSP Compliance:** Never add inline `<script>`, inline `<style>`, `style="..."`, or `onclick="..."` / `on*=` attributes in `app/index.html` or `app/static/*.js` templates (`tests/test_security_and_api.py` scans every JS module automatically).
2. **Simplicity First:** Keep the primary Image and Video tabs approachable for first-time users; tuck advanced/tweaker knobs inside the collapsible `Pro Studio Controls` drawers.
3. **Pinned Supply Chain:** Any change to default models or ComfyUI commit must update `engine-manifest.json` with immutable 40-char commit `revision` SHAs, exact `size_bytes`, `sha256` digests, and upstream `license` metadata.
4. **Honest Verification Scope:** In your PR description, state explicitly what you tested on real GPU hardware vs. headless/unit tests (for example, Windows CUDA vs. Linux/macOS shell paths).
