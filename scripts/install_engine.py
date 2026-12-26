"""
Deterministic Engine Installer for Graphless.
- Clones ComfyUI and checks out the exact tested commit pinned in `engine-manifest.json`
  (or deliberately upgrades via `--update-comfyui`)
- Creates an isolated Python 3.12 virtual environment via `uv` (Windows, Linux, WSL2, macOS)
- Auto-detects the optimal PyTorch CUDA wheel (cu130 / cu128 / cu126 / cu124 / cpu / pypi) from `nvidia-smi`
- Installs cross-platform SHA-256 verified packages (`--require-hashes`) from `requirements-lock.txt` for reproducible builds
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "engine-manifest.json"
LOCKFILE_PATH = REPO_ROOT / "requirements-lock.txt"
ENGINE_DIR = REPO_ROOT / "engine"
COMFY_DIR = ENGINE_DIR / "ComfyUI"

FALLBACK_EXTRA_PACKAGES = [
    "opencv-python-headless",
    "onnxruntime",
    "transformers",
    "huggingface_hub",
    "safetensors",
    "av",
    "pillow",
    "numpy",
    "scipy",
]


def load_manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _run(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print(f">>> {' '.join(str(x) for x in cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _find_tool(name: str, fallbacks: List[Path]) -> str:
    found = shutil.which(name)
    if found:
        return found
    for cand in fallbacks:
        if cand.is_file():
            return str(cand)
    return ""


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _detect_driver_cuda_version() -> Optional[Tuple[int, int]]:
    """Parse maximum supported CUDA version from `nvidia-smi` (handles both 'CUDA Version' and 'CUDA UMD Version')."""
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
        proc = subprocess.run([nvsmi], capture_output=True, text=True, timeout=8)
        m = re.search(r"CUDA(?:\s+\w+)?\s+Version:\s*(\d+)\.(\d+)", proc.stdout or "")
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None


def _resolve_cuda_candidates(requested: str) -> List[str]:
    req = (requested or "auto").strip().lower()
    if req != "auto":
        return [req]

    if platform.system() == "Darwin":
        return ["pypi"]

    ver = _detect_driver_cuda_version()
    if ver is None:
        print("[INFO] Could not query `nvidia-smi`; defaulting to cu130 (with cu128/cpu fallback).", flush=True)
        return ["cu130", "cu128", "cpu"]

    print(f"[INFO] Detected NVIDIA driver supporting up to CUDA {ver[0]}.{ver[1]}", flush=True)
    if ver >= (13, 0):
        return ["cu130", "cu128"]
    if ver >= (12, 8):
        return ["cu128", "cu126"]
    if ver >= (12, 6):
        return ["cu126", "cu124"]
    if ver >= (12, 4):
        return ["cu124"]
    print("[WARN] NVIDIA driver is older than CUDA 12.4; update your NVIDIA driver for GPU acceleration.", flush=True)
    return ["cu124", "cpu"]


def _install_pytorch(uv_exe: str, py_exe: Path, candidates: List[str], version_spec: str) -> str:
    torch_req = f"torch{version_spec}" if version_spec else "torch"
    last_err: Optional[Exception] = None
    for tag in candidates:
        try:
            if tag == "pypi":
                _run([uv_exe, "pip", "install", "--python", str(py_exe), torch_req, "torchvision", "torchaudio"])
            else:
                idx = f"https://download.pytorch.org/whl/{tag}"
                _run([uv_exe, "pip", "install", "--python", str(py_exe), torch_req, "torchvision", "torchaudio", "--index-url", idx])
            return tag
        except subprocess.CalledProcessError as exc:
            last_err = exc
            print(f"[WARN] PyTorch install for '{tag}' did not succeed; trying next compatible wheel...", flush=True)
    raise RuntimeError(f"Failed to install PyTorch for candidates {candidates}: {last_err}")


def _sync_comfyui_checkout(git_exe: str, repo_url: str, pinned_commit: str, update_latest: bool) -> str:
    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    if not (COMFY_DIR / ".git").is_dir():
        if COMFY_DIR.exists() and not any(COMFY_DIR.iterdir()):
            COMFY_DIR.rmdir()
        if not COMFY_DIR.exists():
            _run([git_exe, "clone", "--filter=blob:none", repo_url, str(COMFY_DIR)])

    if (COMFY_DIR / ".git").is_dir():
        if update_latest:
            print("[INFO] --update-comfyui requested: fetching latest upstream ComfyUI...", flush=True)
            _run([git_exe, "fetch", "origin"], cwd=COMFY_DIR)
            _run([git_exe, "checkout", "origin/master"], cwd=COMFY_DIR)
        else:
            cur = subprocess.check_output([git_exe, "rev-parse", "HEAD"], cwd=str(COMFY_DIR)).decode().strip()
            if cur != pinned_commit:
                print(f"[INFO] Checking out pinned ComfyUI commit {pinned_commit[:12]}...", flush=True)
                try:
                    _run([git_exe, "checkout", pinned_commit], cwd=COMFY_DIR)
                except subprocess.CalledProcessError:
                    _run([git_exe, "fetch", "--depth", "1", "origin", pinned_commit], cwd=COMFY_DIR)
                    _run([git_exe, "checkout", pinned_commit], cwd=COMFY_DIR)
        return subprocess.check_output([git_exe, "rev-parse", "HEAD"], cwd=str(COMFY_DIR)).decode().strip()
    return "untracked-local-copy"


def _verify_environment(py_exe: Path) -> None:
    check_code = (
        "import json, torch, cv2, onnxruntime, transformers, huggingface_hub, safetensors, av, PIL, numpy, scipy; "
        "info = {"
        "'torch': torch.__version__, "
        "'cuda_available': bool(torch.cuda.is_available()), "
        "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU / MPS'"
        "}; "
        "print('[VERIFY]', json.dumps(info))"
    )
    _run([str(py_exe), "-c", check_code])


def main() -> None:
    parser = argparse.ArgumentParser(description="Install pinned ComfyUI engine & Python venv for Graphless.")
    parser.add_argument(
        "--cuda",
        default="auto",
        help="PyTorch CUDA wheel tag: auto (default, reads nvidia-smi), cu130, cu128, cu126, cu124, or cpu.",
    )
    parser.add_argument("--python", default="3.12", help="Python version managed by uv (default 3.12).")
    parser.add_argument("--update-comfyui", action="store_true", help="Deliberately update ComfyUI to latest upstream master instead of pinned commit.")
    parser.add_argument("--unlocked", action="store_true", help="Install floating upstream requirements instead of requirements-lock.txt.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing installation.")
    args = parser.parse_args()

    manifest = load_manifest()
    venv_dir = COMFY_DIR / ".venv"
    py_exe = _venv_python(venv_dir)
    if args.verify_only:
        if not py_exe.is_file():
            raise FileNotFoundError(f"Virtual environment not found at {py_exe}")
        _verify_environment(py_exe)
        return

    uv_fallbacks = [
        Path.home() / ".local" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
        Path.home() / ".cargo" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
    ]
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        uv_fallbacks.extend([
            local_app / "uv" / "uv.exe",
            local_app / "Microsoft" / "WinGet" / "Links" / "uv.exe",
        ])
    uv_exe = _find_tool("uv", uv_fallbacks)

    git_fallbacks = []
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        git_fallbacks.extend([
            Path(r"C:\Program Files\Git\cmd\git.exe"),
            local_app / "Programs" / "Git" / "cmd" / "git.exe",
            local_app / "Microsoft" / "WinGet" / "Links" / "git.exe",
        ])
    git_exe = _find_tool("git", git_fallbacks)

    if not uv_exe:
        hint = "winget install --id astral-sh.uv -e" if os.name == "nt" else "curl -LsSf https://astral.sh/uv/install.sh | sh"
        raise RuntimeError(f"`uv` was not found. Install via: {hint}")
    if not git_exe:
        hint = "winget install --id Git.Git -e" if os.name == "nt" else "your system package manager (apt/brew install git)"
        raise RuntimeError(f"`git` was not found. Install via: {hint}")

    comfy_cfg = manifest["comfyui"]
    checked_out = _sync_comfyui_checkout(
        git_exe,
        comfy_cfg["repo"],
        comfy_cfg["commit"],
        update_latest=args.update_comfyui,
    )
    print(f"[OK] ComfyUI commit: {checked_out}", flush=True)

    if not py_exe.is_file():
        _run([uv_exe, "venv", "--python", args.python, str(venv_dir)])
    else:
        print(f"[OK] Python venv already present at {venv_dir}", flush=True)

    candidates = _resolve_cuda_candidates(args.cuda)
    version_spec = manifest.get("pytorch", {}).get("version_spec", ">=2.7,<2.13")
    chosen_tag = _install_pytorch(uv_exe, py_exe, candidates, version_spec=version_spec)
    index_url = None if chosen_tag == "pypi" else f"https://download.pytorch.org/whl/{chosen_tag}"

    use_lock = LOCKFILE_PATH.is_file() and not args.unlocked and not args.update_comfyui
    if use_lock:
        print(f"[INFO] Installing SHA-256 verified dependencies (--require-hashes) from {LOCKFILE_PATH.name}...", flush=True)
        lock_cmd = [
            uv_exe,
            "pip",
            "install",
            "--python",
            str(py_exe),
            "--require-hashes",
            "--no-deps",
            "-r",
            str(LOCKFILE_PATH),
        ]
        _run(lock_cmd)
        _run([uv_exe, "pip", "check", "--python", str(py_exe)])
    else:
        req_file = COMFY_DIR / "requirements.txt"
        if req_file.is_file():
            req_cmd = [uv_exe, "pip", "install", "--python", str(py_exe)]
            if index_url:
                req_cmd.extend(["--extra-index-url", index_url])
            req_cmd.extend(["-r", str(req_file)])
            _run(req_cmd)
        _run([uv_exe, "pip", "install", "--python", str(py_exe)] + FALLBACK_EXTRA_PACKAGES)

    for sub in ("checkpoints", "controlnet", "diffusion_models", "loras", "text_encoders", "upscale_models", "vae"):
        (COMFY_DIR / "models" / sub).mkdir(parents=True, exist_ok=True)

    _verify_environment(py_exe)
    print(f"\n[SUCCESS] Engine installed & verified at {COMFY_DIR} (ComfyUI {checked_out[:10]}, PyTorch backend: {chosen_tag})", flush=True)
    print(f"Next step: {py_exe} scripts/download_models.py --pack recommended", flush=True)


if __name__ == "__main__":
    main()
