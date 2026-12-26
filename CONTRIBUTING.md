# Contributing to Graphless

Contributions that improve reliability, cross-platform support, model quality, or security — without turning the UI into a complicated node cockpit — are welcome.

---

## Architecture Overview

The codebase is intentionally small, dependency-light, and split into focused modules:

- `engine-manifest.json` — Single source of truth for the Graphless version, pinned ComfyUI commit, and pinned Hugging Face model `revision` SHAs, byte sizes, SHA-256 digests, and licenses.
- `requirements-lock.txt` — Pinned cross-platform Python package versions (hardware-specific PyTorch wheels are selected per GPU/driver by `scripts/install_engine.py`).
- `app/config.py` — Paths, presets, sampler configs, strict CSP header, safe Output Folder & path-confinement validators, and runtime license discovery.
- `app/prompt_parser.py` — Pure natural-language prompt parser (batch count, aspect ratio, style presets); zero ML imports.
- `app/diagnostics.py` — Self-diagnosis checks (`doctor`) and actionable runtime error translator (`classify_exception`).
- `app/preprocessors.py` — Offline-first CPU DWPose ONNX, Depth-Anything-V2, and Canny ControlNet extractors.
- `app/worker.py` — Thread-safe single-GPU queue managing VRAM transitions across SDXL, ControlNet Union, Img2Img Remix, and Wan 2.2 (14B / 5B).
- `app/benchmark.py` — Reproducible, privacy-sanitized GPU/VRAM/RAM benchmark harness (`--benchmark`).
- `app/server.py` — Loopback HTTP server, security/auth guards, chunked media streaming, and CLI flags (`--open-browser`, `--require-auth`, `--doctor`, `--self-test`, `--smoke-test`, `--benchmark`).
- `app/index.html`, `app/static/app.css`, `app/static/app.js` — Zero-build single-page Web UI adhering to strict `Content-Security-Policy` (no inline scripts, styles, or `on*=` attributes).

---

## Running Tests Locally (No GPU or 44 GB Models Required)

All unit, supply-chain, diagnostic, and HTTP security tests run in ~2 seconds on any Python 3.12+ machine:

```bash
python -m unittest discover -s tests -v
python scripts/doctor.py --redact
```

If you have the local ComfyUI `.venv` and models installed, also run the full GPU/model self-test:

```bash
# Windows
.\engine\ComfyUI\.venv\Scripts\python.exe app/server.py --self-test

# Linux / macOS / WSL2
./engine/ComfyUI/.venv/bin/python app/server.py --self-test
```

---

## Non-Negotiable Invariants for Pull Requests

1. **Strict CSP Compliance:** Never add inline `<script>`, inline `<style>`, `style="..."`, or `onclick="..."` / `on*=` attributes in `app/index.html` or `app/static/app.js` templates (`tests/test_security_and_api.py` enforces this automatically).
2. **Simplicity First:** Keep the primary Image and Video tabs approachable for first-time users; tuck advanced/tweaker knobs inside the collapsible `Pro Studio Controls` drawers.
3. **Pinned Supply Chain:** Any change to default models or ComfyUI commit must update `engine-manifest.json` with immutable 40-char commit `revision` SHAs, exact `size_bytes`, `sha256` digests, and upstream `license` metadata.
4. **Honest Verification Scope:** In your PR description, state explicitly what you tested on real GPU hardware vs. headless/unit tests (for example, Windows CUDA vs. Linux/macOS shell paths).
