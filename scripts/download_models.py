"""
Modular HuggingFace Model Pack Downloader & Integrity Verifier for Free & Local AI Studio.
- Supports all-in-one setup (--pack recommended / --pack all) and piece-by-piece downloads:
    --pack image       : Default SDXL Base 1.0 checkpoint (skipped if any SDXL checkpoint is already present)
    --pack controlnet  : ControlNet Union SDXL ProMax + DWPose ONNX + Depth-Anything-V2-Small
    --pack video-5b    : Wan 2.2 TI2V 5B (~17 GB total, 12 GB+ VRAM) + UMT5 XXL + Wan 2.2 VAE
    --pack video-14b   : Wan 2.2 I2V 14B FP8 High+Low Noise + LightX2V 4-Step LoRAs + Wan 2.1 VAE + UMT5 XXL
- Verifies exact `.safetensors` binary tensor-offset headers (<1ms per file) so truncated downloads are detected and repaired
- Uses zero-copy NTFS/POSIX hardlinks from the Hugging Face cache when on the same volume (saving up to ~44 GB of duplicate disk usage)
"""
import argparse
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_DIR = REPO_ROOT / "engine" / "ComfyUI"
MODELS_DIR = COMFY_DIR / "models"
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MB sanity cap on JSON metadata header


def verify_safetensors_integrity(path: Path) -> Tuple[bool, str]:
    """Validate that a .safetensors file on disk matches the exact byte size declared in its tensor header."""
    try:
        total_size = path.stat().st_size
        if total_size < 16:
            return False, "file smaller than 16 bytes"
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER or (8 + hdr_len) > total_size:
                return False, f"invalid header length ({hdr_len})"
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        if not isinstance(header, dict):
            return False, "header is not a JSON object"
        max_end = 0
        for key, info in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(info, dict) or "data_offsets" not in info:
                return False, f"malformed tensor entry '{key}'"
            offsets = info["data_offsets"]
            if not isinstance(offsets, list) or len(offsets) != 2:
                return False, f"invalid offsets on '{key}'"
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end < start:
                return False, f"negative offset span on '{key}'"
            if end > max_end:
                max_end = end
        expected_size = 8 + hdr_len + max_end
        if total_size != expected_size:
            return False, f"truncated/corrupt size ({total_size} bytes != expected {expected_size} bytes)"
        return True, "valid safetensors"
    except Exception as exc:
        return False, f"header parse error: {exc}"


def is_valid_model_file(path: Path, min_bytes: int = 1) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    size = path.stat().st_size
    if size < min_bytes:
        return False, f"too small ({size} < {min_bytes} bytes)"
    if path.suffix.lower() == ".safetensors":
        return verify_safetensors_integrity(path)
    return True, "valid"


def _has_any_valid_checkpoint() -> List[str]:
    ckpt_dir = MODELS_DIR / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    valid: List[str] = []
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".safetensors", ".ckpt"}:
            ok, _ = is_valid_model_file(p, min_bytes=100_000_000)
            if ok:
                valid.append(p.name)
    return valid


PACKS: Dict[str, Dict[str, Any]] = {
    "image": {
        "title": "SDXL Image Checkpoint (~6.5 GB if none installed)",
        "approx_gb": 6.5,
        "files": [
            {
                "repo": "stabilityai/stable-diffusion-xl-base-1.0",
                "remote": "sd_xl_base_1.0.safetensors",
                "local": "checkpoints/sd_xl_base_1.0.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 6.5,
                "skip_if_any_checkpoint": True,
            }
        ],
    },
    "controlnet": {
        "title": "ControlNet Union SDXL ProMax + DWPose ONNX + Depth-Anything-V2 (~2.7 GB)",
        "approx_gb": 2.7,
        "files": [
            {
                "repo": "xinsir/controlnet-union-sdxl-1.0",
                "remote": "diffusion_pytorch_model_promax.safetensors",
                "local": "controlnet/controlnet-union-sdxl-promax.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 2.35,
            },
            {
                "repo": "yzd-v/DWPose",
                "remote": "yolox_l.onnx",
                "local": "controlnet/preprocessors/dwpose/yolox_l.onnx",
                "min_bytes": 10_000_000,
                "approx_gb": 0.21,
            },
            {
                "repo": "yzd-v/DWPose",
                "remote": "dw-ll_ucoco_384.onnx",
                "local": "controlnet/preprocessors/dwpose/dw-ll_ucoco_384.onnx",
                "min_bytes": 10_000_000,
                "approx_gb": 0.13,
            },
        ],
        "hf_transformers_depth": "depth-anything/Depth-Anything-V2-Small-hf",
    },
    "video-5b": {
        "title": "Wan 2.2 TI2V 5B Video Engine (~17 GB total, 12 GB+ VRAM)",
        "approx_gb": 17.0,
        "files": [
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
                "local": "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 9.35,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/vae/wan2.2_vae.safetensors",
                "local": "vae/wan2.2_vae.safetensors",
                "min_bytes": 100_000_000,
                "approx_gb": 1.32,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "local": "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 6.30,
            },
        ],
    },
    "video-14b": {
        "title": "Wan 2.2 I2V 14B FP8 High+Low Noise + LightX2V 4-Step LoRAs (~35 GB total, 16 GB+ VRAM)",
        "approx_gb": 35.0,
        "files": [
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "local": "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 13.8,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "local": "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 13.8,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/vae/wan_2.1_vae.safetensors",
                "local": "vae/wan_2.1_vae.safetensors",
                "min_bytes": 100_000_000,
                "approx_gb": 0.24,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "local": "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "min_bytes": 50_000_000,
                "approx_gb": 1.14,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "local": "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
                "min_bytes": 50_000_000,
                "approx_gb": 1.14,
            },
            {
                "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                "remote": "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "local": "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                "min_bytes": 1_000_000_000,
                "approx_gb": 6.30,
            },
        ],
    },
}


def _place_from_cache_atomic(cached_path: Path, dst: Path) -> str:
    """Link cached HF blob into ComfyUI models dir (0 extra disk space if same drive), with atomic .part fallback."""
    real_src = cached_path.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".part_{dst.name}"
    if tmp_dst.exists():
        tmp_dst.unlink()
    method = "linked"
    try:
        os.link(str(real_src), str(tmp_dst))
    except OSError:
        shutil.copy2(str(real_src), str(tmp_dst))
        method = "copied"
    try:
        os.replace(str(tmp_dst), str(dst))
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink()
        raise
    return method


def print_status(verify_only: bool = False) -> bool:
    print(f"Models directory: {MODELS_DIR}")
    ckpts = _has_any_valid_checkpoint()
    print(f"Valid Checkpoints ({len(ckpts)}): {', '.join(ckpts) if ckpts else 'None'}")
    any_corrupt = False
    for pack_id, info in PACKS.items():
        all_ok = True
        lines = []
        for f in info["files"]:
            dst = MODELS_DIR / f["local"]
            if f.get("skip_if_any_checkpoint") and ckpts and not dst.is_file():
                lines.append(f"  [OK] {f['local']} (satisfied by installed checkpoint)")
                continue
            ok, reason = is_valid_model_file(dst, f["min_bytes"])
            if ok:
                gb = dst.stat().st_size / (1024**3)
                lines.append(f"  [OK] {f['local']} ({gb:.2f} GB, {reason})")
            else:
                all_ok = False
                if dst.is_file():
                    any_corrupt = True
                    lines.append(f"  [CORRUPT] {f['local']} ({reason})")
                else:
                    lines.append(f"  [--] {f['local']} (not installed)")
        tag = "INSTALLED" if all_ok else "MISSING/PARTIAL"
        print(f"\n[{pack_id}] {info['title']} -> {tag}")
        for ln in lines:
            print(ln)
    if verify_only and any_corrupt:
        print("\n[ERROR] Corrupt/truncated model files detected. Re-run with --pack <name> to repair.", flush=True)
        return False
    return True


def _check_disk_headroom(pack_ids: List[str], force: bool) -> None:
    existing_ckpts = _has_any_valid_checkpoint()
    needed_gb = 0.0
    seen_locals = set()
    for pid in pack_ids:
        for f in PACKS[pid]["files"]:
            if f["local"] in seen_locals:
                continue
            seen_locals.add(f["local"])
            if not force and f.get("skip_if_any_checkpoint") and existing_ckpts:
                continue
            dst = MODELS_DIR / f["local"]
            ok, _ = is_valid_model_file(dst, f["min_bytes"])
            if force or not ok:
                needed_gb += float(f.get("approx_gb", 1.0))
    if needed_gb <= 0:
        return
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(str(MODELS_DIR)).free / (1024**3)
        print(f"[DISK] Estimated missing downloads: ~{needed_gb:.1f} GB  |  Free disk space: {free_gb:.1f} GB", flush=True)
        if free_gb < needed_gb + 2.0:
            print(
                f"[WARN] Low free disk space ({free_gb:.1f} GB free vs ~{needed_gb:.1f} GB needed). "
                "Consider freeing space or choosing a lighter pack (--pack image / --pack video-5b).",
                flush=True,
            )
    except Exception:
        pass


def install_pack(pack_id: str, force: bool = False) -> None:
    info = PACKS[pack_id]
    print(f"\n=== Installing Pack: {pack_id} ({info['title']}) ===", flush=True)
    existing_ckpts = _has_any_valid_checkpoint()
    for f in info["files"]:
        if not force and f.get("skip_if_any_checkpoint") and existing_ckpts:
            print(f"  [SKIP] Valid checkpoint(s) already present: {', '.join(existing_ckpts)}", flush=True)
            continue
        dst = MODELS_DIR / f["local"]
        ok, reason = is_valid_model_file(dst, f["min_bytes"])
        if not force and ok:
            print(f"  [VERIFIED] {dst.name} ({dst.stat().st_size / (1024**3):.2f} GB)", flush=True)
            continue
        if dst.is_file() and not ok:
            print(f"  [REPAIR] Removing corrupt/incomplete {dst.name} ({reason})...", flush=True)
            dst.unlink()
        print(f"  [DOWNLOAD] {f['repo']} :: {f['remote']} -> {dst}", flush=True)
        cached = Path(hf_hub_download(repo_id=f["repo"], filename=f["remote"], force_download=force))
        method = _place_from_cache_atomic(cached, dst)
        ok_after, reason_after = is_valid_model_file(dst, f["min_bytes"])
        if not ok_after:
            raise RuntimeError(f"Downloaded file failed integrity verification ({dst.name}): {reason_after}")
        print(f"  [SAVED] {dst.name} ({dst.stat().st_size / (1024**3):.2f} GB, {method}, {reason_after})", flush=True)

    if "hf_transformers_depth" in info:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        mid = info["hf_transformers_depth"]
        print(f"  [CACHING] {mid} ...", flush=True)
        AutoImageProcessor.from_pretrained(mid)
        AutoModelForDepthEstimation.from_pretrained(mid)
        print(f"  [OK] {mid} cached for offline use.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & verify modular model packs for Local AI Studio.")
    parser.add_argument("--list", action="store_true", help="Show installed vs missing model packs (with header integrity check).")
    parser.add_argument("--verify", action="store_true", help="Verify integrity of installed model files and exit non-zero if any are corrupt.")
    parser.add_argument(
        "--pack",
        action="append",
        choices=list(PACKS.keys()) + ["all", "recommended", "light", "image-only"],
        help="Model pack to download (repeatable).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if valid files already exist.")
    args = parser.parse_args()

    if not COMFY_DIR.is_dir():
        raise FileNotFoundError(f"ComfyUI engine not found at {COMFY_DIR}. Run scripts/install_engine.py first.")

    if args.verify:
        ok = print_status(verify_only=True)
        sys.exit(0 if ok else 1)

    if args.list or not args.pack:
        print_status()
        if not args.pack:
            return

    chosen: List[str] = []
    for p in args.pack:
        if p == "all":
            chosen.extend(["image", "controlnet", "video-5b", "video-14b"])
        elif p == "recommended":
            chosen.extend(["image", "controlnet", "video-14b"])
        elif p == "light":
            chosen.extend(["image", "controlnet", "video-5b"])
        elif p == "image-only":
            chosen.extend(["image", "controlnet"])
        else:
            chosen.append(p)

    deduped: List[str] = []
    for p in chosen:
        if p not in deduped:
            deduped.append(p)

    _check_disk_headroom(deduped, force=args.force)
    for p in deduped:
        install_pack(p, force=args.force)

    print("\n[SUCCESS] All requested model packs are downloaded and integrity-verified!", flush=True)


if __name__ == "__main__":
    main()
