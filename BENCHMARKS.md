# Reproducible Hardware Benchmarks (`--benchmark`)

Every row in this file comes from running the built-in, deterministic benchmark harness (`python app/server.py --benchmark`). No synthetic estimates or unverified claims are listed here.

---

## Verified Hardware Results

| GPU | VRAM | System RAM | OS | PyTorch | SDXL (`864×1152`, 24s) | + ControlNet Pose | Wan 2.2 5B (`480×832`, 49f) | Wan 2.2 14B (`480×832`, 81f) | Peak VRAM | Peak Process RAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA GeForce RTX 5080 | 16 GB | 31 GB | Windows 11 (AMD64) | 2.11.0+cu128 | **4.36s** warm (17.1s cold) | **9.66s** | **61.18s** | **171.46s** | 11.81 GB | 22.08 GB |

### Full Reference Run Output (RTX 5080 16 GB)

```text
Local AI Studio Benchmark (v0.2.3 • ComfyUI 934c2c68a64a)
────────────────────────────────────────────────────────────────────
OS:                     Windows 11 (AMD64)
GPU:                    NVIDIA GeForce RTX 5080
VRAM:                   15.9 GB
System RAM:             31.1 GB
PyTorch:                2.11.0+cu128
CUDA:                   12.8 (Driver 13.3)

SDXL generation:        4.36s warm / 17.11s cold (864x1152, 24 steps, peak VRAM 8.58 GB)
ControlNet generation:  9.66s (864x1152, DWPose CPU + Union ProMax, peak VRAM 10.96 GB)
Wan 5B generation:      61.18s (480x832, 49f / 3.1s @ 16fps, 20 steps, peak VRAM 11.53 GB)
Wan 14B generation:     171.46s (480x832, 81f / 5.1s @ 16fps, 4 steps FP8 stage-offload, peak VRAM 11.81 GB)

Peak VRAM:              11.81 GB allocated (14.17 GB reserved)
Peak Process RAM:       22.08 GB
Total generation time:  265.32s
```

### What These Numbers Show
- **Steady-state SDXL / Illustrious speed (`4.36s` warm vs `17.11s` cold):** Once the 6.5 GB `.safetensors` checkpoint is resident in VRAM, 24-step `864×1152` Euler Ancestral generation takes ~4.4s and peaks at `8.58 GB` allocated VRAM.
- **Zero-VRAM-overhead DWPose + ControlNet Union (`9.66s`):** YOLOX + DWPose skeleton extraction runs on CPU via ONNXRuntime while `ControlNet Union SDXL ProMax` runs on GPU (`10.96 GB` peak VRAM, including initial ControlNet weight load).
- **Wan 2.2 14B genuinely fits in 16 GB VRAM (`11.81 GB` allocated / `14.17 GB` reserved):** Unloading UMT5-XXL, running the 14B FP8 High-Noise expert (2 steps), offloading before loading the 14B FP8 Low-Noise expert (2 steps), and decoding 81 frames (`5.1s` @ `16fps`, `480×832`) keeps GPU memory ~1.7 GB below a 16 GB card's ceiling.
- **Why 32 GB System RAM (or Windows Pagefile) matters (`22.08 GB` Peak Process RAM):** Between-stage offloading moves 14B expert weights through host RAM/SSD, which accounts for roughly half of the `171.5s` end-to-end wall-clock time (`~85s` pure GPU sampling + `~86s` model loads, offload swaps, VAE decode, and H.264 muxing).

---

## Run & Contribute Your Own Hardware Benchmark

The benchmark runs entirely inside an auto-deleted temporary folder (it never modifies your `Output Folder` or gallery) and **automatically strips usernames, machine hostnames, local paths, and custom checkpoint filenames**.

### 1. Run the Full Suite (or Specific Stages)

**Windows (PowerShell / CMD):**
```powershell
.\engine\ComfyUI\.venv\Scripts\python.exe app/server.py --benchmark --benchmark-out benchmark-report.md
```

**Linux / WSL2 / macOS:**
```bash
./engine/ComfyUI/.venv/bin/python app/server.py --benchmark --benchmark-out benchmark-report.md
```

*(Any pack you haven't installed is skipped automatically. You can also target specific stages, e.g. `--benchmark-stages image,controlnet` or `--benchmark-stages wan5b`.)*

### 2. Share Your Sanitized Report
Open **`benchmark-report.md`** (verify you're happy with the sanitized text) and either:
- Open a **[Hardware Benchmark Report](https://github.com/brandofsacrifice/local-ai-studio/issues/new?template=benchmark_report.yml)** issue on GitHub and paste the file contents, or
- Open a Pull Request adding the generated `Ready-to-Paste BENCHMARKS.md Row` line to the table at the top of this file.
