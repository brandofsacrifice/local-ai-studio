"""
Reproducible, privacy-sanitized hardware & generation benchmark runner (`python app/server.py --benchmark`).
Measures cold/warm SDXL image generation, CPU DWPose + ControlNet Union, Wan 2.2 5B, and Wan 2.2 14B FP8 offload
alongside PyTorch CUDA Peak VRAM and OS-level Peak Process RAM (RSS), with zero personal paths or hostnames in reports.
"""
import ctypes
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import STUDIO_VERSION, find_model_file, list_checkpoints, load_manifest

VALID_STAGES = ("image", "controlnet", "wan5b", "wan14b")


def get_total_system_ram_gb() -> float:
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            pass
    elif Path("/proc/meminfo").is_file():
        try:
            txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
            if m:
                return round(int(m.group(1)) / (1024**2), 1)
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            pass
    return 0.0


def get_process_memory_gb() -> Tuple[float, float]:
    """Return (current_rss_gb, os_peak_rss_gb) for the running Python process without requiring psutil."""
    if os.name == "nt":
        try:
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            get_proc = k32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            handle = get_proc()
            fn = getattr(k32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                cur = pmc.WorkingSetSize / (1024**3)
                peak = pmc.PeakWorkingSetSize / (1024**3)
                return round(cur, 2), round(max(cur, peak), 2)
        except Exception:
            pass
    elif Path("/proc/self/status").is_file():
        try:
            txt = Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore")
            m_cur = re.search(r"VmRSS:\s+(\d+)\s+kB", txt)
            m_hwm = re.search(r"VmHWM:\s+(\d+)\s+kB", txt)
            cur = (int(m_cur.group(1)) / (1024**2)) if m_cur else 0.0
            peak = (int(m_hwm.group(1)) / (1024**2)) if m_hwm else cur
            return round(cur, 2), round(max(cur, peak), 2)
        except Exception:
            pass
    else:
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            div = float(1024**3) if sys.platform == "darwin" else float(1024**2)
            peak = ru / div
            return round(peak, 2), round(peak, 2)
        except Exception:
            pass
    return 0.0, 0.0


def sanitize_benchmark_text(text: str) -> str:
    """Strip user home paths, OS usernames, and machine hostnames from exported benchmark reports."""
    if not text:
        return ""
    out = text
    candidates = set()
    try:
        home = str(Path.home())
        if home and len(home) > 3:
            candidates.add(home)
            candidates.add(home.replace("\\", "/"))
    except Exception:
        pass
    for getter in (getpass.getuser, socket.gethostname):
        try:
            val = getter()
            if val and len(val) >= 3 and val.lower() not in {"user", "root", "admin", "localhost", "windows", "linux"}:
                candidates.add(val)
        except Exception:
            pass

    for token in sorted(candidates, key=len, reverse=True):
        out = re.sub(re.escape(token), "<REDACTED>", out, flags=re.IGNORECASE)

    out = re.sub(r"(?i)\b[A-Z]:\\Users\\[^\\/\s\"']+", "<USER_HOME>", out)
    out = re.sub(r"(?i)\b[A-Z]:/Users/[^\\/\s\"']+", "<USER_HOME>", out)
    out = re.sub(r"/(?:home|Users)/[^/\s\"']+", "<USER_HOME>", out)
    return out


def describe_checkpoint_publicly(ckpt_name: str, include_names: bool = False) -> str:
    manifest = load_manifest()
    manifest_ckpts = {
        Path(f["local"]).name
        for p in manifest.get("packs", {}).values()
        for f in p.get("files", [])
        if str(f.get("local", "")).startswith("checkpoints/")
    }
    if include_names or ckpt_name in manifest_ckpts:
        return ckpt_name
    fp = find_model_file("checkpoints", ckpt_name)
    gb_note = ""
    if fp and fp.is_file():
        gb_note = f", {fp.stat().st_size / (1024**3):.1f} GB"
    ext = Path(ckpt_name).suffix.lower() or ".safetensors"
    return f"Custom SDXL/Illustrious checkpoint ({ext}{gb_note})"


def _detect_driver_cuda() -> str:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi and os.name == "nt":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            nvsmi = str(cand)
    if not nvsmi:
        return ""
    try:
        proc = subprocess.run([nvsmi], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0:
            m = re.search(r"CUDA(?:\s+\w+)?\s+Version:\s*(\d+\.\d+)", proc.stdout)
            if m:
                return m.group(1)
    except Exception:
        pass
    return ""


def parse_requested_stages(raw: str) -> List[str]:
    cleaned = (raw or "all").strip().lower()
    if cleaned in ("", "all"):
        return list(VALID_STAGES)
    chosen: List[str] = []
    for part in cleaned.split(","):
        p = part.strip()
        if not p:
            continue
        if p not in VALID_STAGES:
            raise ValueError(f"Unknown benchmark stage '{p}'. Choose from: all, {', '.join(VALID_STAGES)}")
        if p not in chosen:
            chosen.append(p)
    return chosen or list(VALID_STAGES)


def _create_fallback_portrait(dst: Path) -> Path:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (864, 1152), (24, 30, 52))
    dr = ImageDraw.Draw(im)
    dr.ellipse((362, 180, 502, 320), fill=(230, 200, 185))
    dr.rectangle((330, 330, 534, 720), fill=(90, 120, 190))
    dr.line((330, 360, 230, 620), fill=(220, 190, 175), width=28)
    dr.line((534, 360, 634, 620), fill=(220, 190, 175), width=28)
    dr.line((380, 720, 350, 1060), fill=(70, 85, 140), width=34)
    dr.line((484, 720, 514, 1060), fill=(70, 85, 140), width=34)
    im.save(dst, format="PNG")
    return dst


def _wait_and_profile_job(worker: Any, jid: str, timeout_sec: float = 900.0) -> Tuple[Dict[str, Any], Dict[str, float]]:
    import torch

    has_cuda = torch.cuda.is_available()
    peak_driver_vram = 0.0
    peak_sampled_rss = 0.0
    t0 = time.perf_counter()
    deadline = time.time() + timeout_sec

    while time.time() < deadline:
        if has_cuda:
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                used_gb = (total_b - free_b) / (1024**3)
                if used_gb > peak_driver_vram:
                    peak_driver_vram = used_gb
            except Exception:
                pass
        cur_rss, os_peak_rss = get_process_memory_gb()
        if max(cur_rss, os_peak_rss) > peak_sampled_rss:
            peak_sampled_rss = max(cur_rss, os_peak_rss)

        cur = worker.get_job(jid)
        if cur and cur["status"] in ("done", "error", "cancelled"):
            wall_sec = round(time.perf_counter() - t0, 2)
            alloc_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2) if has_cuda else 0.0
            res_gb = round(torch.cuda.max_memory_reserved(0) / (1024**3), 2) if has_cuda else 0.0
            _, final_peak_rss = get_process_memory_gb()
            return cur, {
                "wall_sec": wall_sec,
                "peak_alloc_vram_gb": alloc_gb,
                "peak_reserved_vram_gb": res_gb,
                "peak_driver_vram_gb": round(peak_driver_vram, 2),
                "peak_ram_gb": round(max(peak_sampled_rss, final_peak_rss), 2),
            }
        time.sleep(0.15)

    raise TimeoutError(f"Benchmark stage job '{jid}' timed out after {timeout_sec:.0f}s.")


def run_benchmark(stages_csv: str = "all", include_model_names: bool = False) -> Dict[str, Any]:
    import torch
    from worker import get_worker

    requested = parse_requested_stages(stages_csv)
    manifest = load_manifest()
    comfy_commit = str(manifest.get("comfyui", {}).get("commit", ""))[:12]

    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        torch_cuda = str(torch.version.cuda or "unknown")
        drv_cuda = _detect_driver_cuda()
        cuda_label = f"{torch_cuda} (Driver {drv_cuda})" if drv_cuda else torch_cuda
    elif has_mps:
        gpu_name = "Apple Silicon (MPS)"
        vram_gb = 0.0
        cuda_label = "MPS (Non-CUDA)"
    else:
        gpu_name = "CPU Fallback"
        vram_gb = 0.0
        cuda_label = "None (CPU)"

    worker = get_worker()
    gpu_info = worker.get_gpu_info()
    ckpts = list_checkpoints()

    system_info = {
        "studio_version": STUDIO_VERSION,
        "comfyui_commit": comfy_commit,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "system_ram_gb": get_total_system_ram_gb(),
        "pytorch": torch.__version__,
        "cuda": cuda_label,
    }

    print(f"\n[Benchmark] Local AI Studio v{STUDIO_VERSION} — starting stages: {', '.join(requested)}", flush=True)
    print(f"[Benchmark] GPU: {gpu_name} ({vram_gb} GB VRAM) | PyTorch {torch.__version__} | CUDA {cuda_label}", flush=True)

    stage_results: Dict[str, Dict[str, Any]] = {}
    t_suite_start = time.perf_counter()
    overall_peak_alloc_vram = 0.0
    overall_peak_reserved_vram = 0.0
    overall_peak_driver_vram = 0.0
    overall_peak_ram = 0.0

    def _record_peaks(metrics: Dict[str, float]) -> None:
        nonlocal overall_peak_alloc_vram, overall_peak_reserved_vram, overall_peak_driver_vram, overall_peak_ram
        overall_peak_alloc_vram = max(overall_peak_alloc_vram, metrics["peak_alloc_vram_gb"])
        overall_peak_reserved_vram = max(overall_peak_reserved_vram, metrics["peak_reserved_vram_gb"])
        overall_peak_driver_vram = max(overall_peak_driver_vram, metrics["peak_driver_vram_gb"])
        overall_peak_ram = max(overall_peak_ram, metrics["peak_ram_gb"])

    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td)
        ref_image_path: Optional[Path] = None

        # 1. SDXL / Illustrious Image Generation (Cold + Warm, 864x1152, 24 steps)
        if "image" in requested:
            if not ckpts:
                stage_results["image"] = {"status": "skipped", "reason": "No SDXL/Illustrious checkpoint installed"}
            else:
                active_ckpt = ckpts[0]
                ckpt_label = describe_checkpoint_publicly(active_ckpt, include_names=include_model_names)
                print(f"[Benchmark 1/4] SDXL Image Gen (864x1152, 24 steps, cold + warm) [{ckpt_label}]...", flush=True)
                worker._unload_all()
                if has_cuda:
                    torch.cuda.reset_peak_memory_stats(0)

                base_img_spec = {
                    "kind": "image",
                    "output_dir": str(tmp_out),
                    "raw_prompt": "silver-haired fantasy knight standing on a sunlit balcony, full body",
                    "preset": "anime_illustration",
                    "aspect": "portrait",
                    "cleaned_subject": "silver-haired fantasy knight standing on a sunlit balcony, full body",
                    "compiled_prompt": (
                        "masterpiece, best quality, vibrant anime illustration, 1girl, solo, "
                        "silver-haired fantasy knight standing on a sunlit balcony, full body, dynamic pose"
                    ),
                    "custom_negative_prompt": "lowres, blurry, bad anatomy",
                    "negative_prompt": "lowres, blurry, bad anatomy",
                    "count": 1,
                    "width": 864,
                    "height": 1152,
                    "steps": 24,
                    "cfg": 6.0,
                    "sampler_preset": "euler_a",
                    "seed": 424242,
                    "checkpoint": active_ckpt,
                    "embed_recipe": False,
                }
                j_cold = worker.enqueue_job(dict(base_img_spec))
                res_cold, m_cold = _wait_and_profile_job(worker, j_cold["id"])
                _record_peaks(m_cold)

                if res_cold["status"] != "done":
                    stage_results["image"] = {"status": "error", "reason": sanitize_benchmark_text(res_cold.get("message", "failed"))}
                else:
                    ref_image_path = Path(res_cold["outputs"][0]["path"])
                    if has_cuda:
                        torch.cuda.reset_peak_memory_stats(0)
                    warm_spec = dict(base_img_spec, seed=424243)
                    j_warm = worker.enqueue_job(warm_spec)
                    res_warm, m_warm = _wait_and_profile_job(worker, j_warm["id"])
                    _record_peaks(m_warm)
                    if res_warm["status"] != "done":
                        stage_results["image"] = {"status": "error", "reason": sanitize_benchmark_text(res_warm.get("message", "failed"))}
                    else:
                        peak_v = max(m_cold["peak_alloc_vram_gb"], m_warm["peak_alloc_vram_gb"])
                        stage_results["image"] = {
                            "status": "ok",
                            "checkpoint": ckpt_label,
                            "resolution": "864x1152",
                            "steps": 24,
                            "sampler": "euler_a",
                            "cold_sec": m_cold["wall_sec"],
                            "warm_sec": m_warm["wall_sec"],
                            "peak_alloc_vram_gb": peak_v,
                            "peak_reserved_vram_gb": max(m_cold["peak_reserved_vram_gb"], m_warm["peak_reserved_vram_gb"]),
                            "peak_ram_gb": max(m_cold["peak_ram_gb"], m_warm["peak_ram_gb"]),
                        }
                        print(
                            f"  -> Done: {m_warm['wall_sec']:.2f}s warm ({m_cold['wall_sec']:.2f}s cold) | Peak VRAM: {peak_v:.2f} GB",
                            flush=True,
                        )

        # Ensure a valid 864x1152 source image exists for downstream stages even if `image` wasn't run
        if ref_image_path is None or not ref_image_path.is_file():
            ref_image_path = _create_fallback_portrait(tmp_out / "fallback_ref.png")

        # 2. ControlNet Union ProMax + CPU DWPose (864x1152, 24 steps)
        if "controlnet" in requested:
            if not ckpts or not gpu_info.get("controlnet_ready"):
                stage_results["controlnet"] = {"status": "skipped", "reason": "ControlNet pack or checkpoint not installed"}
            else:
                print("[Benchmark 2/4] ControlNet Union Pose + CPU DWPose (864x1152, 24 steps)...", flush=True)
                if has_cuda:
                    torch.cuda.reset_peak_memory_stats(0)
                cn_spec = {
                    "kind": "image",
                    "output_dir": str(tmp_out),
                    "raw_prompt": "crimson valkyrie in ornate armor on a castle terrace",
                    "preset": "anime_illustration",
                    "aspect": "portrait",
                    "cleaned_subject": "crimson valkyrie in ornate armor on a castle terrace",
                    "compiled_prompt": "masterpiece, best quality, 1girl, solo, crimson valkyrie in ornate armor on a castle terrace",
                    "custom_negative_prompt": "lowres, blurry",
                    "negative_prompt": "lowres, blurry",
                    "count": 1,
                    "width": 864,
                    "height": 1152,
                    "steps": 24,
                    "cfg": 6.0,
                    "sampler_preset": "euler_a",
                    "seed": 424244,
                    "checkpoint": ckpts[0],
                    "embed_recipe": False,
                    "control_image_path": str(ref_image_path),
                    "control_mode": "pose",
                    "control_strength": 0.80,
                    "control_end_percent": 0.85,
                }
                j_cn = worker.enqueue_job(cn_spec)
                res_cn, m_cn = _wait_and_profile_job(worker, j_cn["id"])
                _record_peaks(m_cn)
                if res_cn["status"] != "done":
                    stage_results["controlnet"] = {"status": "error", "reason": sanitize_benchmark_text(res_cn.get("message", "failed"))}
                else:
                    stage_results["controlnet"] = {
                        "status": "ok",
                        "resolution": "864x1152",
                        "steps": 24,
                        "mode": "DWPose CPU + Union ProMax",
                        "elapsed_sec": m_cn["wall_sec"],
                        "peak_alloc_vram_gb": m_cn["peak_alloc_vram_gb"],
                        "peak_reserved_vram_gb": m_cn["peak_reserved_vram_gb"],
                        "peak_ram_gb": m_cn["peak_ram_gb"],
                    }
                    print(f"  -> Done: {m_cn['wall_sec']:.2f}s | Peak VRAM: {m_cn['peak_alloc_vram_gb']:.2f} GB", flush=True)

        # 3. Wan 2.2 5B TI2V (480x832, 49 frames @ 16fps, 20 steps)
        if "wan5b" in requested:
            if not gpu_info.get("wan5b_ready"):
                stage_results["wan5b"] = {"status": "skipped", "reason": "Wan 2.2 5B pack ('video-5b') not installed"}
            else:
                print("[Benchmark 3/4] Wan 2.2 5B TI2V Video Gen (480x832, 49 frames, 20 steps)...", flush=True)
                if has_cuda:
                    torch.cuda.reset_peak_memory_stats(0)
                v5_spec = {
                    "kind": "video",
                    "output_dir": str(tmp_out),
                    "raw_prompt": "gentle breeze moving hair and cape, subtle breathing motion",
                    "compiled_prompt": "gentle breeze moving hair and cape, subtle breathing motion",
                    "motion_prompt": "gentle breeze moving hair and cape, subtle breathing motion",
                    "negative_prompt": "",
                    "source_image_path": str(ref_image_path),
                    "frames": 49,
                    "fps": 16,
                    "segments": 1,
                    "orientation": "portrait",
                    "video_engine": "wan_5b",
                    "quality_steps": 4,
                    "seed": 424245,
                }
                j_v5 = worker.enqueue_job(v5_spec)
                res_v5, m_v5 = _wait_and_profile_job(worker, j_v5["id"])
                _record_peaks(m_v5)
                if res_v5["status"] != "done":
                    stage_results["wan5b"] = {"status": "error", "reason": sanitize_benchmark_text(res_v5.get("message", "failed"))}
                else:
                    stage_results["wan5b"] = {
                        "status": "ok",
                        "resolution": "480x832",
                        "frames": 49,
                        "fps": 16,
                        "steps": 20,
                        "elapsed_sec": m_v5["wall_sec"],
                        "peak_alloc_vram_gb": m_v5["peak_alloc_vram_gb"],
                        "peak_reserved_vram_gb": m_v5["peak_reserved_vram_gb"],
                        "peak_ram_gb": m_v5["peak_ram_gb"],
                    }
                    print(f"  -> Done: {m_v5['wall_sec']:.2f}s | Peak VRAM: {m_v5['peak_alloc_vram_gb']:.2f} GB", flush=True)

        # 4. Wan 2.2 14B I2V FP8 + LightX2V 4-Step (480x832, 81 frames @ 16fps, 4 steps)
        if "wan14b" in requested:
            if not gpu_info.get("wan14b_ready"):
                stage_results["wan14b"] = {"status": "skipped", "reason": "Wan 2.2 14B pack ('video-14b') not installed"}
            else:
                print("[Benchmark 4/4] Wan 2.2 14B I2V FP8 + LightX2V 4-Step (480x832, 81 frames / 5.1s)...", flush=True)
                if has_cuda:
                    torch.cuda.reset_peak_memory_stats(0)
                v14_spec = {
                    "kind": "video",
                    "output_dir": str(tmp_out),
                    "raw_prompt": "smooth cinematic camera push-in, wind blowing silver hair and cape",
                    "compiled_prompt": "smooth cinematic camera push-in, wind blowing silver hair and cape",
                    "motion_prompt": "smooth cinematic camera push-in, wind blowing silver hair and cape",
                    "negative_prompt": "",
                    "source_image_path": str(ref_image_path),
                    "frames": 81,
                    "fps": 16,
                    "segments": 1,
                    "orientation": "portrait",
                    "video_engine": "wan_14b",
                    "quality_steps": 4,
                    "seed": 424246,
                }
                j_v14 = worker.enqueue_job(v14_spec)
                res_v14, m_v14 = _wait_and_profile_job(worker, j_v14["id"])
                _record_peaks(m_v14)
                if res_v14["status"] != "done":
                    stage_results["wan14b"] = {"status": "error", "reason": sanitize_benchmark_text(res_v14.get("message", "failed"))}
                else:
                    stage_results["wan14b"] = {
                        "status": "ok",
                        "resolution": "480x832",
                        "frames": 81,
                        "fps": 16,
                        "steps": 4,
                        "elapsed_sec": m_v14["wall_sec"],
                        "peak_alloc_vram_gb": m_v14["peak_alloc_vram_gb"],
                        "peak_reserved_vram_gb": m_v14["peak_reserved_vram_gb"],
                        "peak_ram_gb": m_v14["peak_ram_gb"],
                    }
                    print(f"  -> Done: {m_v14['wall_sec']:.2f}s | Peak VRAM: {m_v14['peak_alloc_vram_gb']:.2f} GB", flush=True)

        worker._unload_all()

    total_sec = round(time.perf_counter() - t_suite_start, 2)
    _, final_os_peak_ram = get_process_memory_gb()
    overall_peak_ram = round(max(overall_peak_ram, final_os_peak_ram), 2)

    return {
        "system": system_info,
        "stages": stage_results,
        "summary": {
            "peak_alloc_vram_gb": round(overall_peak_alloc_vram, 2),
            "peak_reserved_vram_gb": round(overall_peak_reserved_vram, 2),
            "peak_driver_vram_gb": round(overall_peak_driver_vram, 2),
            "peak_ram_gb": overall_peak_ram,
            "total_time_sec": total_sec,
        },
    }


def _fmt_stage_line(stage_id: str, st: Optional[Dict[str, Any]]) -> str:
    if not st:
        return "not run"
    status = st.get("status", "skipped")
    if status != "ok":
        return f"{status.upper()} ({st.get('reason', 'n/a')})"
    if stage_id == "image":
        return (
            f"{st['warm_sec']:.2f}s warm / {st['cold_sec']:.2f}s cold "
            f"({st['resolution']}, {st['steps']} steps, peak VRAM {st['peak_alloc_vram_gb']:.2f} GB)"
        )
    if stage_id == "controlnet":
        return (
            f"{st['elapsed_sec']:.2f}s "
            f"({st['resolution']}, {st['mode']}, peak VRAM {st['peak_alloc_vram_gb']:.2f} GB)"
        )
    if stage_id in ("wan5b", "wan14b"):
        dur_s = st["frames"] / float(st.get("fps", 16))
        extra = " FP8 stage-offload" if stage_id == "wan14b" else ""
        return (
            f"{st['elapsed_sec']:.2f}s "
            f"({st['resolution']}, {st['frames']}f / {dur_s:.1f}s @ {st['fps']}fps, {st['steps']} steps{extra}, "
            f"peak VRAM {st['peak_alloc_vram_gb']:.2f} GB)"
        )
    return "ok"


def format_benchmark_console(report: Dict[str, Any]) -> str:
    sys_info = report["system"]
    stages = report["stages"]
    summ = report["summary"]

    vram_str = f"{sys_info['vram_gb']:.1f} GB" if sys_info["vram_gb"] > 0 else "Shared / CPU"
    ram_str = f"{sys_info['system_ram_gb']:.1f} GB" if sys_info["system_ram_gb"] > 0 else "Unknown"
    peak_vram_str = f"{summ['peak_alloc_vram_gb']:.2f} GB allocated ({summ['peak_reserved_vram_gb']:.2f} GB reserved)"

    lines = [
        f"Local AI Studio Benchmark (v{sys_info['studio_version']} • ComfyUI {sys_info['comfyui_commit']})",
        "─" * 68,
        f"OS:                     {sys_info['os']}",
        f"GPU:                    {sys_info['gpu']}",
        f"VRAM:                   {vram_str}",
        f"System RAM:             {ram_str}",
        f"PyTorch:                {sys_info['pytorch']}",
        f"CUDA:                   {sys_info['cuda']}",
        "",
        f"SDXL generation:        {_fmt_stage_line('image', stages.get('image'))}",
        f"ControlNet generation:  {_fmt_stage_line('controlnet', stages.get('controlnet'))}",
        f"Wan 5B generation:      {_fmt_stage_line('wan5b', stages.get('wan5b'))}",
        f"Wan 14B generation:     {_fmt_stage_line('wan14b', stages.get('wan14b'))}",
        "",
        f"Peak VRAM:              {peak_vram_str}",
        f"Peak Process RAM:       {summ['peak_ram_gb']:.2f} GB",
        f"Total generation time:  {summ['total_time_sec']:.2f}s",
    ]
    return sanitize_benchmark_text("\n".join(lines))


def format_benchmark_markdown(report: Dict[str, Any]) -> str:
    sys_info = report["system"]
    stages = report["stages"]
    summ = report["summary"]

    def _cell(sid: str) -> str:
        st = stages.get(sid)
        if not st or st.get("status") != "ok":
            return "—"
        if sid == "image":
            return f"**{st['warm_sec']:.2f}s** warm ({st['cold_sec']:.1f}s cold)"
        return f"**{st['elapsed_sec']:.2f}s**"

    vram_cell = f"{sys_info['vram_gb']:.0f} GB" if sys_info["vram_gb"] > 0 else "Shared"
    ram_cell = f"{sys_info['system_ram_gb']:.0f} GB" if sys_info["system_ram_gb"] > 0 else "—"
    table_row = (
        f"| {sys_info['gpu']} | {vram_cell} | {ram_cell} | {sys_info['os']} | {sys_info['pytorch']} | "
        f"{_cell('image')} | {_cell('controlnet')} | {_cell('wan5b')} | {_cell('wan14b')} | "
        f"{summ['peak_alloc_vram_gb']:.2f} GB | {summ['peak_ram_gb']:.2f} GB |"
    )

    md = [
        f"## Local AI Studio Benchmark Report (`v{sys_info['studio_version']}`)",
        "",
        f"- **Generated (UTC):** `{sys_info['timestamp_utc']}` (sanitized — zero local paths or usernames)",
        f"- **ComfyUI Pin:** `{sys_info['comfyui_commit']}`",
        "",
        "```text",
        format_benchmark_console(report),
        "```",
        "",
        "### Ready-to-Paste `BENCHMARKS.md` Row",
        "",
        "| GPU | VRAM | System RAM | OS | PyTorch | SDXL (`864×1152`, 24s) | + ControlNet Pose | Wan 2.2 5B (`480×832`, 49f) | Wan 2.2 14B (`480×832`, 81f) | Peak VRAM | Peak Process RAM |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        table_row,
        "",
    ]
    return sanitize_benchmark_text("\n".join(md))


def format_benchmark_json(report: Dict[str, Any]) -> str:
    return sanitize_benchmark_text(json.dumps(report, indent=2))
