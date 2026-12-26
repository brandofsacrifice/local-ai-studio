"""
Structured system diagnostics (`doctor`) and actionable runtime error translator.
Turns raw exceptions and environment misconfigurations into human-readable causes + copy-pasteable fixes.
"""
import errno
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    COMFY_DIR,
    REPO_ROOT,
    SCRIPTS_DIR,
    STUDIO_VERSION,
    get_output_dir,
    list_checkpoints,
    load_manifest,
)


def _redact_home(text: str, redact: bool) -> str:
    if not redact or not text:
        return text
    home = str(Path.home())
    out = text.replace(home, "~")
    if os.name == "nt":
        out = out.replace(home.replace("\\", "/"), "~")
    return out


def _py_cmd_hint() -> str:
    if os.name == "nt":
        return r".\engine\ComfyUI\.venv\Scripts\python.exe"
    return "./engine/ComfyUI/.venv/bin/python"


def classify_exception(exc: BaseException) -> Dict[str, str]:
    """Translate raw Python/PyTorch/ComfyUI exceptions into actionable user guidance."""
    raw = str(exc) or exc.__class__.__name__
    lower = raw.lower()
    cls_name = exc.__class__.__name__
    py = _py_cmd_hint()

    if cls_name == "OutOfMemoryError" or "out of memory" in lower or "cuda error: out of memory" in lower:
        return {
            "code": "GPU_OOM",
            "title": "Out of GPU VRAM",
            "message": "Your GPU ran out of video memory during generation.",
            "remediation": (
                "Close other GPU-heavy apps/browsers, reduce image Count, or switch Video Engine to "
                "'Wan 2.2 5B TI2V (Fast / Low VRAM)' / '49 frames' in the Video tab."
            ),
        }

    if "no sdxl checkpoint installed" in lower or ("checkpoints" in lower and "not in []" in lower):
        return {
            "code": "MISSING_CHECKPOINT",
            "title": "No Image Checkpoint Installed",
            "message": "No SDXL checkpoint (.safetensors) was found in engine/ComfyUI/models/checkpoints/.",
            "remediation": f"Run `{py} scripts/download_models.py --pack image` or drop any SDXL .safetensors checkpoint into engine/ComfyUI/models/checkpoints/.",
        }

    if "dwpose onnx models missing" in lower or "controlnet model" in lower and "not installed" in lower:
        return {
            "code": "MISSING_CONTROLNET",
            "title": "ControlNet / Pose Models Not Installed",
            "message": raw,
            "remediation": f"Run `{py} scripts/download_models.py --pack controlnet` to install ControlNet Union SDXL + DWPose + Depth.",
        }

    if "no wan 2.2 video models installed" in lower:
        return {
            "code": "MISSING_VIDEO_MODEL",
            "title": "Wan 2.2 Video Models Not Installed",
            "message": raw,
            "remediation": f"Run `{py} scripts/download_models.py --pack video-14b` (16 GB+ VRAM) or `--pack video-5b` (12 GB+ VRAM).",
        }

    if "safetensor" in lower or "headertoo" in lower or "incomplete metadata" in lower or "eof" in lower:
        return {
            "code": "CORRUPT_WEIGHTS",
            "title": "Corrupted or Truncated Model File",
            "message": f"A model weight file appears incomplete or corrupted ({raw}).",
            "remediation": f"Run `{py} scripts/download_models.py --verify` to identify the broken file, then re-run `--pack <name>` to repair it automatically.",
        }

    if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENOSPC or "no space left on device" in lower:
        return {
            "code": "DISK_FULL",
            "title": "Disk Full",
            "message": "Your storage drive ran out of free space while writing media or loading weights.",
            "remediation": "Free disk space or switch the Output Folder bar at the top of the UI to another drive.",
        }

    if isinstance(exc, PermissionError) or "access is denied" in lower or "permission denied" in lower:
        return {
            "code": "PERMISSION_DENIED",
            "title": "Output Folder Permission Blocked",
            "message": f"The OS blocked writing to the folder ({raw}).",
            "remediation": (
                "Choose a writable user folder in the Output Folder bar (e.g. a folder on Desktop or secondary drive). "
                "On Windows, check if Controlled Folder Access is blocking Pictures."
            ),
        }

    if "decompressionbomb" in lower or "cannot identify image file" in lower:
        return {
            "code": "INVALID_IMAGE",
            "title": "Unsupported or Corrupted Input Image",
            "message": "The uploaded reference/source image could not be decoded safely (or exceeds 64 MP).",
            "remediation": "Use a standard PNG, JPG, or WebP image under 8000×8000 resolution.",
        }

    return {
        "code": "RUNTIME_ERROR",
        "title": "Generation Failed",
        "message": raw,
        "remediation": f"Run `{py} scripts/doctor.py` to inspect GPU, driver, disk space, and model file integrity.",
    }


def _query_nvidia_smi() -> Optional[str]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi and os.name == "nt":
        for cand in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if cand.is_file():
                nvsmi = str(cand)
                break
    if not nvsmi:
        return None
    try:
        proc = subprocess.run([nvsmi], capture_output=True, text=True, timeout=6)
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        pass
    return None


def _probe_port(port: int) -> Dict[str, str]:
    host = "127.0.0.1"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        in_use = s.connect_ex((host, port)) == 0
    if not in_use:
        return {
            "id": "port",
            "status": "ok",
            "summary": f"Port {port} on 127.0.0.1 is available.",
            "remediation": "",
        }
    try:
        req = urllib.request.Request(f"http://{host}:{port}/api/status", headers={"Host": f"{host}:{port}"})
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if resp.status == 200 and data.get("ok"):
                return {
                    "id": "port",
                    "status": "ok",
                    "summary": f"Graphless is already running on http://{host}:{port}.",
                    "remediation": "",
                }
    except Exception:
        pass
    return {
        "id": "port",
        "status": "warn",
        "summary": f"Port {port} is currently occupied by another local program.",
        "remediation": f"Launch with `{_py_cmd_hint()} app/server.py --port 7866` or set `STUDIO_PORT=7866`.",
    }


def collect_diagnostics(port: int = 7865, redact_paths: bool = False) -> Dict[str, Any]:
    manifest = load_manifest()
    py = _py_cmd_hint()
    checks: List[Dict[str, str]] = []

    # 1. Python & venv check
    venv_py = COMFY_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv_py.is_file():
        checks.append({
            "id": "venv",
            "status": "ok",
            "summary": f"Engine Python {platform.python_version()} ready ({_redact_home(str(venv_py), redact_paths)}).",
            "remediation": "",
        })
    else:
        checks.append({
            "id": "venv",
            "status": "error",
            "summary": "Engine virtual environment is not installed yet.",
            "remediation": "Run `INSTALL_1CLICK.bat` (Windows) or `./install.sh` (Linux/macOS), or `uv run --python 3.12 scripts/install_engine.py`.",
        })

    # 2. GPU / CUDA / Driver check
    smi_out = _query_nvidia_smi()
    driver_cuda = None
    if smi_out:
        m = re.search(r"CUDA(?:\s+\w+)?\s+Version:\s*(\d+\.\d+)", smi_out)
        if m:
            driver_cuda = m.group(1)
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            drv_note = f", driver CUDA {driver_cuda}" if driver_cuda else ""
            status = "ok" if vram_gb >= 8.0 else "warn"
            rem = "" if vram_gb >= 8.0 else "Less than 8 GB VRAM detected — stick to single SDXL images or Wan 2.2 5B."
            checks.append({
                "id": "gpu",
                "status": status,
                "summary": f"{gpu_name} ({vram_gb:.1f} GB VRAM, PyTorch {torch.__version__}{drv_note}).",
                "remediation": rem,
            })
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            checks.append({
                "id": "gpu",
                "status": "warn",
                "summary": f"Apple Silicon MPS detected (PyTorch {torch.__version__}). Image gen works; Wan 2.2 FP8 video targets NVIDIA CUDA.",
                "remediation": "",
            })
        else:
            if driver_cuda:
                checks.append({
                    "id": "gpu",
                    "status": "error",
                    "summary": f"NVIDIA driver detected (CUDA {driver_cuda}), but PyTorch ({torch.__version__}) does not have CUDA enabled.",
                    "remediation": "Re-run `uv run --python 3.12 scripts/install_engine.py --cuda auto` to install the matching CUDA PyTorch wheel.",
                })
            else:
                checks.append({
                    "id": "gpu",
                    "status": "warn",
                    "summary": f"No CUDA GPU detected (PyTorch {torch.__version__} running in CPU fallback — generation will be very slow).",
                    "remediation": "Install/update your NVIDIA Game Ready or Studio driver from nvidia.com, then re-run `scripts/install_engine.py --cuda auto`.",
                })
    except ImportError:
        checks.append({
            "id": "gpu",
            "status": "error",
            "summary": "PyTorch is not installed in the current Python environment.",
            "remediation": f"Run via `{py} scripts/doctor.py` or install the engine first (`scripts/install_engine.py`).",
        })

    # 3. Pinned ComfyUI commit check
    pinned_commit = str(manifest.get("comfyui", {}).get("commit", ""))
    if not (COMFY_DIR / "nodes.py").is_file():
        checks.append({
            "id": "comfyui",
            "status": "error",
            "summary": "ComfyUI backend is missing from engine/ComfyUI.",
            "remediation": "Run `uv run --python 3.12 scripts/install_engine.py`.",
        })
    else:
        head_commit = ""
        if (COMFY_DIR / ".git").is_dir() and shutil.which("git"):
            try:
                head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(COMFY_DIR)).decode().strip()
            except Exception:
                pass
        if head_commit and pinned_commit and head_commit == pinned_commit:
            checks.append({
                "id": "comfyui",
                "status": "ok",
                "summary": f"ComfyUI matches pinned manifest commit ({head_commit[:12]}).",
                "remediation": "",
            })
        elif head_commit and pinned_commit:
            checks.append({
                "id": "comfyui",
                "status": "warn",
                "summary": f"ComfyUI is at {head_commit[:12]} (manifest pins {pinned_commit[:12]}).",
                "remediation": "Run `uv run --python 3.12 scripts/install_engine.py` to restore the tested pinned commit.",
            })
        else:
            checks.append({
                "id": "comfyui",
                "status": "ok",
                "summary": "ComfyUI files present in engine/ComfyUI.",
                "remediation": "",
            })

    # 4. Model pack, safetensors header, and cryptographic SHA-256 verification ledger check
    sys.path.insert(0, str(SCRIPTS_DIR))
    corrupt_files: List[str] = []
    installed_packs: List[str] = []
    missing_packs: List[str] = []
    sha256_verified_files: set = set()
    header_only_files: set = set()
    ckpts = list_checkpoints()
    manifest_ckpt_names = {
        Path(f["local"]).name
        for pinfo in manifest.get("packs", {}).values()
        for f in pinfo.get("files", [])
        if str(f.get("local", "")).startswith("checkpoints/")
    }
    user_ckpts = [c for c in ckpts if c not in manifest_ckpt_names]
    ram_gb = 0.0
    try:
        import download_models

        ram_gb = download_models._detect_system_ram_gb()
        models_dir = COMFY_DIR / "models"
        for pack_id, pinfo in manifest.get("packs", {}).items():
            pack_ok = True
            for f in pinfo.get("files", []):
                dst = models_dir / f["local"]
                if f.get("skip_if_any_checkpoint") and ckpts and not dst.is_file():
                    continue
                state, reason = download_models.inspect_model_file(
                    dst,
                    expected_bytes=f.get("size_bytes"),
                    expected_sha256=f.get("sha256"),
                    check_sha256=False,
                    models_dir=models_dir,
                )
                if state == "sha256_verified":
                    sha256_verified_files.add(f["local"])
                elif state == "header_valid_unhashed":
                    header_only_files.add(f["local"])
                else:
                    pack_ok = False
                    if state == "corrupt":
                        corrupt_files.append(f"{f['local']} ({reason})")
            if pack_ok:
                installed_packs.append(pack_id)
            else:
                missing_packs.append(pack_id)
    except Exception as exc:
        checks.append({
            "id": "models",
            "status": "warn",
            "summary": f"Could not verify model manifest: {exc}",
            "remediation": "",
        })
    else:
        if corrupt_files:
            checks.append({
                "id": "models",
                "status": "error",
                "summary": f"Corrupt/mismatched model file(s): {', '.join(corrupt_files)}",
                "remediation": f"Run `{py} scripts/download_models.py --pack recommended` to automatically replace corrupt files.",
            })
        elif not ckpts and "video-14b" not in installed_packs and "video-5b" not in installed_packs:
            checks.append({
                "id": "models",
                "status": "warn",
                "summary": "No image checkpoints or video models installed yet.",
                "remediation": f"Run `{py} scripts/download_models.py --pack auto` (or drop a .safetensors checkpoint into engine/ComfyUI/models/checkpoints/).",
            })
        else:
            ver_parts = [f"SHA-256 verified: {len(sha256_verified_files)}"]
            if header_only_files:
                ver_parts.append(f"Header-valid (SHA-256 unverified): {len(header_only_files)}")
            if user_ckpts:
                ver_parts.append(f"User checkpoints (unpinned): {len(user_ckpts)}")
            rem_hint = (
                f"Optional: run `{py} scripts/download_models.py --verify --checksum` once to compute & cache full SHA-256 receipts."
                if header_only_files
                else ""
            )
            checks.append({
                "id": "models",
                "status": "ok",
                "summary": (
                    f"Installed packs: {', '.join(installed_packs) or 'custom checkpoint'} | "
                    + " | ".join(ver_parts)
                    + (f" (uninstalled optional packs: {', '.join(missing_packs)})" if missing_packs else "")
                ),
                "remediation": rem_hint,
            })
            if "video-14b" in installed_packs and 0 < ram_gb < 27.0:
                checks.append({
                    "id": "system_ram",
                    "status": "warn",
                    "summary": f"System RAM is {ram_gb:.1f} GB while Wan 2.2 14B is installed (stage-offload peaks around ~22 GB RAM).",
                    "remediation": "Enable an OS system-managed pagefile/swap (25+ GB free disk), or use 49 frames / Wan 2.2 5B in the Video tab.",
                })

    # 5. Legacy .ckpt pickle safety check
    pickle_ckpts = [c for c in ckpts if c.lower().endswith(".ckpt")]
    if pickle_ckpts:
        checks.append({
            "id": "pickle_safety",
            "status": "warn",
            "summary": f"Legacy pickle checkpoint(s) detected: {', '.join(pickle_ckpts)}.",
            "remediation": "Prefer `.safetensors` weights over `.ckpt` pickle archives whenever possible; only load `.ckpt` files from sources you completely trust.",
        })

    # 6. Disk headroom check
    out_dir = get_output_dir()
    try:
        out_free_gb = shutil.disk_usage(str(out_dir)).free / (1024**3)
        repo_free_gb = shutil.disk_usage(str(REPO_ROOT)).free / (1024**3)
        min_free = min(out_free_gb, repo_free_gb)
        d_status = "error" if min_free < 1.0 else ("warn" if min_free < 5.0 else "ok")
        d_rem = "Free disk space or move your Output Folder to a drive with more room." if d_status != "ok" else ""
        checks.append({
            "id": "disk",
            "status": d_status,
            "summary": f"Free space — Engine drive: {repo_free_gb:.1f} GB | Output drive ({_redact_home(str(out_dir), redact_paths)}): {out_free_gb:.1f} GB.",
            "remediation": d_rem,
        })
    except Exception:
        pass

    # 7. Port check
    checks.append(_probe_port(port))

    overall = "ok"
    if any(c["status"] == "error" for c in checks):
        overall = "error"
    elif any(c["status"] == "warn" for c in checks):
        overall = "warn"

    return {
        "version": STUDIO_VERSION,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "overall": overall,
        "checks": checks,
    }


def format_doctor_report(diag: Dict[str, Any]) -> str:
    icons = {"ok": "[OK]  ", "warn": "[WARN]", "error": "[FAIL]"}
    lines = [
        f"=== Graphless Doctor (v{diag['version']}) ===",
        f"Platform : {diag['os']}",
        f"Overall  : {diag['overall'].upper()}",
        "",
    ]
    for c in diag["checks"]:
        lines.append(f"{icons.get(c['status'], '[INFO]')} {c['id']}: {c['summary']}")
        if c.get("remediation"):
            lines.append(f"       Fix -> {c['remediation']}")
    return "\n".join(lines)
