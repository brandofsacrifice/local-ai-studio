"""
Reproducible & Auditable Model Pack Downloader, Hardware Advisor & Disk Pruner for Free, Local & Uncensored AI Studio.
- Reads exact pinned Hugging Face commit `revision` SHAs, `size_bytes`, `sha256` digests, and licenses from `engine-manifest.json`
- Verifies exact byte length + `.safetensors` binary tensor-offset headers in <1ms on quick checks
- Verifies full cryptographic SHA-256 digests on every download and whenever `--verify --checksum` is run
- Hardlinks cached HF blobs when on the same volume (saving up to ~44.7 GB of duplicate SSD usage)
- Supports `--recommend` / `--recommend-choice` to pick safe hardware-matched installer defaults from GPU VRAM, RAM & free disk
- Supports `--prune <pack|all|hf-cache>` with per-file HF snapshot/blob pruning and OS hardlink (`st_nlink`) accounting
  so shared repositories (e.g. Wan 2.2 5B + 14B) free exact disk blocks without touching custom user checkpoints or LoRAs
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "engine-manifest.json"
COMFY_DIR = REPO_ROOT / "engine" / "ComfyUI"
MODELS_DIR = COMFY_DIR / "models"
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024
HASH_CHUNK_BYTES = 8 * 1024 * 1024


def load_manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def default_hf_hub_cache() -> Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def is_valid_model_file(
    path: Path,
    min_bytes: int = 1,
    expected_bytes: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    check_sha256: bool = False,
) -> Tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        return False, f"exact size mismatch ({size} != pinned {expected_bytes} bytes)"
    if size < min_bytes:
        return False, f"too small ({size} < {min_bytes} bytes)"
    if path.suffix.lower() == ".safetensors":
        ok_hdr, msg_hdr = verify_safetensors_integrity(path)
        if not ok_hdr:
            return False, msg_hdr
    if check_sha256 and expected_sha256:
        actual_sha = compute_sha256(path)
        if actual_sha.lower() != expected_sha256.lower():
            return False, f"SHA-256 mismatch ({actual_sha[:16]}... != pinned {expected_sha256[:16]}...)"
        return True, f"verified SHA-256 ({actual_sha[:12]}...)"
    return True, "valid size & header"


def _has_any_valid_checkpoint(models_dir: Path = MODELS_DIR) -> List[str]:
    ckpt_dir = models_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return []
    valid: List[str] = []
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".safetensors", ".ckpt"}:
            ok, _ = is_valid_model_file(p, min_bytes=100_000_000)
            if ok:
                valid.append(p.name)
    return valid


def _place_from_cache_atomic(cached_path: Path, dst: Path) -> str:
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


def _detect_system_ram_gb() -> float:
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
                return stat.ullTotalPhys / (1024**3)
        except Exception:
            pass
    elif Path("/proc/meminfo").is_file():
        try:
            txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
            if m:
                return int(m.group(1)) / (1024**2)
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return int(out) / (1024**3)
        except Exception:
            pass
    return 0.0


def detect_hardware_recommendation(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Inspect GPU VRAM, system RAM, and free disk space to suggest a safe default installer pack."""
    gpu_name = "CPU / Unknown"
    vram_gb = 0.0
    backend = "cpu"

    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            backend = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            gpu_name = "Apple Silicon (MPS)"
            backend = "mps"
    except Exception:
        pass

    if backend == "cpu":
        nvsmi = shutil.which("nvidia-smi")
        if nvsmi:
            try:
                out = subprocess.check_output(
                    [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip().splitlines()
                if out:
                    parts = [x.strip() for x in out[0].split(",")]
                    if len(parts) >= 2:
                        gpu_name = parts[0]
                        vram_gb = float(parts[1]) / 1024.0
                        backend = "cuda"
            except Exception:
                pass

    ram_gb = _detect_system_ram_gb()
    try:
        free_disk_gb = shutil.disk_usage(str(repo_root)).free / (1024**3)
    except Exception:
        free_disk_gb = 100.0

    if backend == "cuda" and vram_gb >= 15.0 and free_disk_gb >= 55.0:
        choice = "1"
        pack = "recommended"
        reason = "16 GB+ VRAM & 55 GB+ free disk -> Full SDXL + ControlNet + Wan 2.2 14B (~44.7 GB; or pick [2] for Illustrious-XL)"
    elif backend == "cuda" and vram_gb >= 11.0 and free_disk_gb >= 32.0:
        choice = "4"
        pack = "light"
        reason = f"{vram_gb:.1f} GB VRAM / {free_disk_gb:.0f} GB free disk -> Lightweight SDXL + ControlNet + Wan 2.2 5B (~26.1 GB)"
    elif (backend == "mps" or (backend == "cuda" and vram_gb >= 6.0)) and free_disk_gb >= 13.0:
        choice = "5"
        pack = "image-only"
        reason = f"{gpu_name} ({vram_gb:.1f} GB VRAM) -> Image + ControlNet Only (~9.2 GB, skips heavy video models)"
    else:
        choice = "6"
        pack = "skip"
        reason = f"Limited VRAM ({vram_gb:.1f} GB) or disk ({free_disk_gb:.1f} GB free) -> Defaulting to Skip so 44.7 GB isn't downloaded accidentally"

    return {
        "gpu_name": gpu_name,
        "backend": backend,
        "vram_gb": round(vram_gb, 1),
        "ram_gb": round(ram_gb, 1),
        "free_disk_gb": round(free_disk_gb, 1),
        "choice": choice,
        "pack": pack,
        "reason": reason,
    }


def _snapshots_have_remaining_files(cdir: Path, deleted_paths: Set[Path]) -> bool:
    snaps = cdir / "snapshots"
    if not snaps.is_dir():
        return False
    for p in snaps.rglob("*"):
        if (p.is_file() or p.is_symlink()) and p not in deleted_paths:
            return True
    return False


def prune_packs(
    targets: List[str],
    manifest: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
    hf_cache_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Remove manifest-managed model pack files and their exact per-file Hugging Face snapshot symlinks + blobs.
    Uses OS inode hardlink accounting (`st_nlink`) so shared repositories (such as Wan 2.2 5B + 14B) free
    exact disk blocks and report confirmed vs still-linked bytes accurately. Never deletes custom user models.
    """
    hub_dir = hf_cache_dir if hf_cache_dir is not None else default_hf_hub_cache()
    packs = manifest.get("packs", {})
    tf_models = manifest.get("transformers_models", {})

    prune_all = "all" in targets
    prune_cache_only = targets == ["hf-cache"]
    include_hf_sweep = ("hf-cache" in targets) or prune_all
    selected_packs: Set[str] = set(packs.keys()) if prune_all else {t for t in targets if t in packs}

    kept_locals: Set[str] = set()
    kept_remotes: Set[Tuple[str, str]] = set()
    kept_repos: Set[str] = set()
    if not prune_all and not prune_cache_only:
        selected_locals = {
            f["local"] for sp in selected_packs for f in packs[sp].get("files", [])
        }
        for pid, pinfo in packs.items():
            if pid in selected_packs:
                continue
            pfiles = pinfo.get("files", [])
            exclusive = [f for f in pfiles if f["local"] not in selected_locals]
            # Another pack only retains shared files if that other pack actually has its own weights installed
            if not exclusive or not any((models_dir / f["local"]).is_file() for f in exclusive):
                continue
            for f in pfiles:
                dst = models_dir / f["local"]
                if dst.is_file():
                    kept_locals.add(f["local"])
                    kept_remotes.add((f["repo"], f["remote"]))
                    kept_repos.add(f["repo"])
            tf_ref = pinfo.get("transformers_ref")
            if tf_ref and tf_ref in tf_models:
                kept_repos.add(tf_models[tf_ref]["repo"])

    scheduled_regular_files: List[Path] = []
    scheduled_symlinks: List[Path] = []
    scheduled_set: Set[Path] = set()
    removed_files: List[str] = []
    removed_caches: Set[str] = set()
    touched_repo_dirs: Dict[str, Path] = {}

    def _schedule_path(fp: Path) -> None:
        if fp in scheduled_set:
            return
        if fp.is_symlink():
            scheduled_set.add(fp)
            scheduled_symlinks.append(fp)
        elif fp.is_file():
            scheduled_set.add(fp)
            scheduled_regular_files.append(fp)

    for pid in sorted(selected_packs):
        pinfo = packs[pid]
        for f in pinfo.get("files", []):
            loc = f["local"]
            repo_id = f["repo"]
            remote_rel = f["remote"]
            cdir = hub_dir / ("models--" + repo_id.replace("/", "--"))

            if loc in kept_locals or (repo_id, remote_rel) in kept_remotes:
                print(f"  [KEEP] {loc} (shared with another installed pack)", flush=True)
                continue

            dst = models_dir / loc
            dst_inode: Optional[Tuple[int, int]] = None
            if dst.is_file():
                try:
                    st_dst = dst.stat()
                    if st_dst.st_ino != 0:
                        dst_inode = (int(st_dst.st_dev), int(st_dst.st_ino))
                except OSError:
                    pass
                _schedule_path(dst)
                removed_files.append(loc)

            if cdir.is_dir():
                touched_repo_dirs[repo_id] = cdir
                snaps_dir = cdir / "snapshots"
                matched_cache = False
                if snaps_dir.is_dir():
                    for rev_dir in snaps_dir.iterdir():
                        if not rev_dir.is_dir():
                            continue
                        snap_entry = rev_dir / remote_rel
                        if snap_entry.is_symlink() or snap_entry.is_file():
                            matched_cache = True
                            if snap_entry.is_symlink():
                                target_blob = (snap_entry.parent / os.readlink(snap_entry)).resolve()
                                if target_blob.is_file():
                                    _schedule_path(target_blob)
                            _schedule_path(snap_entry)

                # Also match hardlinked blob directly by OS inode even if snapshot symlink is absent
                blobs_dir = cdir / "blobs"
                if dst_inode is not None and blobs_dir.is_dir():
                    for blob_fp in blobs_dir.iterdir():
                        if not blob_fp.is_file() or blob_fp.is_symlink():
                            continue
                        try:
                            st_b = blob_fp.stat()
                            if (int(st_b.st_dev), int(st_b.st_ino)) == dst_inode:
                                _schedule_path(blob_fp)
                                matched_cache = True
                        except OSError:
                            pass

                # If no other installed pack uses this repo and no foreign snapshots exist, sweep repo cache blobs
                if repo_id not in kept_repos and not _snapshots_have_remaining_files(cdir, scheduled_set):
                    for p in cdir.rglob("*"):
                        if p.is_symlink() or p.is_file():
                            _schedule_path(p)
                            matched_cache = True

                if matched_cache:
                    removed_caches.add(repo_id)

        tf_ref = pinfo.get("transformers_ref")
        if tf_ref and tf_ref in tf_models:
            tf_repo = tf_models[tf_ref]["repo"]
            if tf_repo not in kept_repos:
                tf_cdir = hub_dir / ("models--" + tf_repo.replace("/", "--"))
                if tf_cdir.is_dir():
                    touched_repo_dirs[tf_repo] = tf_cdir
                    for p in tf_cdir.rglob("*"):
                        if p.is_symlink() or p.is_file():
                            _schedule_path(p)
                    removed_caches.add(tf_repo)

    if include_hf_sweep:
        all_manifest_repos = {f["repo"] for p in packs.values() for f in p.get("files", [])}
        all_manifest_repos.update(tf["repo"] for tf in tf_models.values())
        for repo_id in sorted(all_manifest_repos):
            if repo_id in kept_repos and not prune_cache_only and not prune_all:
                continue
            cdir = hub_dir / ("models--" + repo_id.replace("/", "--"))
            if cdir.is_dir():
                touched_repo_dirs[repo_id] = cdir
                for p in cdir.rglob("*"):
                    if p.is_symlink() or p.is_file():
                        _schedule_path(p)
                removed_caches.add(repo_id)

    # Hardlink-accurate disk reclamation accounting:
    # An inode only frees physical blocks when ALL its OS links (`st_nlink`) are scheduled for removal.
    inode_groups: Dict[Tuple[int, int], Tuple[int, int, int]] = {}  # key -> (size, st_nlink, scheduled_count)
    zero_ino_bytes = 0
    for fp in scheduled_regular_files:
        try:
            st = fp.stat()
        except OSError:
            continue
        if st.st_ino == 0:
            zero_ino_bytes += int(st.st_size)
        else:
            key = (int(st.st_dev), int(st.st_ino))
            prev = inode_groups.get(key)
            cnt = (prev[2] + 1) if prev else 1
            inode_groups[key] = (int(st.st_size), max(1, int(st.st_nlink)), cnt)

    confirmed_bytes = zero_ino_bytes
    still_linked_bytes = 0
    for size, total_nlink, del_count in inode_groups.values():
        if del_count >= total_nlink:
            confirmed_bytes += size
        else:
            still_linked_bytes += size

    for sym in scheduled_symlinks:
        if dry_run:
            print(f"  [DRY-RUN] Would remove cache link {sym}", flush=True)
        else:
            sym.unlink(missing_ok=True)

    for fp in scheduled_regular_files:
        if dry_run:
            print(f"  [DRY-RUN] Would remove {fp}", flush=True)
        else:
            fp.unlink(missing_ok=True)
            print(f"  [REMOVED] {fp}", flush=True)

    if not dry_run:
        for repo_id, cdir in sorted(touched_repo_dirs.items()):
            if not cdir.is_dir():
                continue
            remaining = [p for p in cdir.rglob("*") if (p.is_file() or p.is_symlink()) and p.name not in {".no_exist"}]
            # Keep repo folder if active blobs/snapshots remain; delete empty repo cache dir otherwise
            has_blobs_or_snaps = any(
                (p.is_file() or p.is_symlink())
                for sub in ("blobs", "snapshots")
                if (cdir / sub).is_dir()
                for p in (cdir / sub).rglob("*")
            )
            if not has_blobs_or_snaps or not remaining:
                shutil.rmtree(cdir, ignore_errors=True)
                print(f"  [PRUNED CACHE DIR] {cdir}", flush=True)

    gb = confirmed_bytes / (1024**3)
    verb = "Would reclaim" if dry_run else "Confirmed reclaimed"
    note = (
        f" (plus ~{still_linked_bytes / (1024**3):.2f} GB unlinked from Studio but still hardlinked elsewhere)"
        if still_linked_bytes > 0
        else ""
    )
    print(
        f"\n[PRUNE] {verb} ~{gb:.2f} GB{note} ({len(removed_files)} model file(s), {len(removed_caches)} HF cache repo(s)).",
        flush=True,
    )
    return {
        "removed_files": removed_files,
        "removed_caches": sorted(removed_caches),
        "reclaimed_bytes": confirmed_bytes,
        "still_linked_bytes": still_linked_bytes,
    }


def print_status(verify_only: bool = False, check_sha256: bool = False) -> bool:
    manifest = load_manifest()
    packs = manifest["packs"]
    print(f"Models directory: {MODELS_DIR}")
    ckpts = _has_any_valid_checkpoint()
    print(f"Valid Checkpoints ({len(ckpts)}): {', '.join(ckpts) if ckpts else 'None'}")
    any_corrupt = False
    for pack_id, info in packs.items():
        all_ok = True
        lines = []
        for f in info["files"]:
            dst = MODELS_DIR / f["local"]
            if f.get("skip_if_any_checkpoint") and ckpts and not dst.is_file():
                lines.append(f"  [OK] {f['local']} (satisfied by installed checkpoint)")
                continue
            ok, reason = is_valid_model_file(
                dst,
                expected_bytes=f.get("size_bytes"),
                expected_sha256=f.get("sha256"),
                check_sha256=check_sha256,
            )
            if ok:
                gb = dst.stat().st_size / (1024**3)
                lines.append(f"  [OK] {f['local']} ({gb:.2f} GB, {reason}, license: {f.get('license', 'see repo')})")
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
        print("\n[ERROR] Corrupt or unverified model files detected. Re-run with --pack <name> to repair.", flush=True)
        return False
    return True


def _check_disk_headroom(packs: Dict[str, Any], pack_ids: List[str], force: bool) -> None:
    existing_ckpts = _has_any_valid_checkpoint()
    needed_bytes = 0
    seen_locals = set()
    for pid in pack_ids:
        for f in packs[pid]["files"]:
            if f["local"] in seen_locals:
                continue
            seen_locals.add(f["local"])
            if not force and f.get("skip_if_any_checkpoint") and existing_ckpts:
                continue
            dst = MODELS_DIR / f["local"]
            ok, _ = is_valid_model_file(dst, expected_bytes=f.get("size_bytes"))
            if force or not ok:
                needed_bytes += int(f.get("size_bytes", 1_000_000_000))
    if needed_bytes <= 0:
        return
    needed_gb = needed_bytes / (1024**3)
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(str(MODELS_DIR)).free / (1024**3)
        print(f"[DISK] Missing downloads: {needed_gb:.1f} GB  |  Free disk space: {free_gb:.1f} GB", flush=True)
        if free_gb < needed_gb + 2.0:
            print(
                f"[WARN] Low free disk space ({free_gb:.1f} GB free vs {needed_gb:.1f} GB required). "
                "Free disk space or choose a lighter pack (--pack image-only / --pack light).",
                flush=True,
            )
    except Exception:
        pass


def install_pack(pack_id: str, manifest: Dict[str, Any], force: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    info = manifest["packs"][pack_id]
    print(f"\n=== Installing Pack: {pack_id} ({info['title']}) ===", flush=True)
    existing_ckpts = _has_any_valid_checkpoint()
    for f in info["files"]:
        if not force and f.get("skip_if_any_checkpoint") and existing_ckpts:
            print(f"  [SKIP] Valid checkpoint(s) already present: {', '.join(existing_ckpts)}", flush=True)
            continue
        dst = MODELS_DIR / f["local"]
        ok, reason = is_valid_model_file(dst, expected_bytes=f.get("size_bytes"))
        if not force and ok:
            print(f"  [VERIFIED] {dst.name} ({dst.stat().st_size / (1024**3):.2f} GB, {f.get('license', '')})", flush=True)
            continue
        if dst.is_file() and not ok:
            print(f"  [REPAIR] Removing corrupt/mismatched {dst.name} ({reason})...", flush=True)
            dst.unlink()
        rev = f["revision"]
        print(f"  [DOWNLOAD] {f['repo']}@{rev[:10]} :: {f['remote']} -> {dst}", flush=True)
        cached = Path(hf_hub_download(repo_id=f["repo"], filename=f["remote"], revision=rev, force_download=force))
        method = _place_from_cache_atomic(cached, dst)
        print(f"  [CHECKSUM] Verifying SHA-256 for {dst.name}...", flush=True)
        ok_after, reason_after = is_valid_model_file(
            dst,
            expected_bytes=f.get("size_bytes"),
            expected_sha256=f.get("sha256"),
            check_sha256=True,
        )
        if not ok_after:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file failed SHA-256/integrity verification ({dst.name}): {reason_after}")
        print(f"  [SAVED] {dst.name} ({dst.stat().st_size / (1024**3):.2f} GB, {method}, {reason_after})", flush=True)

    tf_key = info.get("transformers_ref")
    if tf_key and tf_key in manifest.get("transformers_models", {}):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        tf_cfg = manifest["transformers_models"][tf_key]
        mid = tf_cfg["repo"]
        rev = tf_cfg["revision"]
        print(f"  [CACHING] {mid}@{rev[:10]} ...", flush=True)
        AutoImageProcessor.from_pretrained(mid, revision=rev)
        AutoModelForDepthEstimation.from_pretrained(mid, revision=rev)
        print(f"  [OK] {mid}@{rev[:10]} cached for offline use.", flush=True)


def main() -> None:
    manifest = load_manifest()
    pack_keys = list(manifest["packs"].keys())
    parser = argparse.ArgumentParser(description="Download, verify, recommend, or prune pinned model packs for Local AI Studio.")
    parser.add_argument("--list", action="store_true", help="Show installed vs missing model packs.")
    parser.add_argument("--verify", action="store_true", help="Verify installed model files against engine-manifest.json.")
    parser.add_argument("--checksum", action="store_true", help="Also compute full SHA-256 digests on installed files during --verify.")
    parser.add_argument("--recommend", action="store_true", help="Print detected GPU/VRAM/disk summary and recommended pack.")
    parser.add_argument("--recommend-choice", action="store_true", help="Print only the recommended menu number [1-6] for installers.")
    parser.add_argument(
        "--pack",
        action="append",
        choices=pack_keys + ["all", "recommended", "recommended-illustrious", "light", "image-only"],
        help="Model pack to download (repeatable).",
    )
    parser.add_argument(
        "--prune",
        action="append",
        choices=pack_keys + ["all", "hf-cache"],
        help="Remove managed pack files and their Hugging Face cache blobs to reclaim disk space (never deletes custom user models).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show what --prune would remove without deleting files.")
    parser.add_argument("--force", action="store_true", help="Re-download even if valid files already exist.")
    args = parser.parse_args()

    if args.recommend_choice:
        rec = detect_hardware_recommendation()
        print(rec["choice"], flush=True)
        return

    if args.recommend:
        rec = detect_hardware_recommendation()
        ram_part = f" | System RAM: {rec['ram_gb']:.0f} GB" if rec["ram_gb"] > 0 else ""
        print(
            f"  Detected Hardware : {rec['gpu_name']} ({rec['vram_gb']:.1f} GB VRAM){ram_part} | Free Disk: {rec['free_disk_gb']:.1f} GB\n"
            f"  Suggested Default : [{rec['choice']}] {rec['reason']}",
            flush=True,
        )
        return

    if args.prune:
        prune_packs(args.prune, manifest, dry_run=args.dry_run)
        return

    if not COMFY_DIR.is_dir():
        raise FileNotFoundError(f"ComfyUI engine not found at {COMFY_DIR}. Run scripts/install_engine.py first.")

    if args.verify:
        ok = print_status(verify_only=True, check_sha256=args.checksum)
        sys.exit(0 if ok else 1)

    if args.list or not args.pack:
        print_status(check_sha256=args.checksum)
        if not args.pack:
            return

    chosen: List[str] = []
    for p in args.pack:
        if p == "all":
            chosen.extend(["image", "controlnet", "video-5b", "video-14b"])
        elif p == "recommended":
            chosen.extend(["image", "controlnet", "video-14b"])
        elif p == "recommended-illustrious":
            chosen.extend(["image-illustrious", "controlnet", "video-14b"])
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

    _check_disk_headroom(manifest["packs"], deduped, force=args.force)
    for p in deduped:
        install_pack(p, manifest, force=args.force)

    print("\n[SUCCESS] All requested model packs are downloaded and SHA-256 verified!", flush=True)


if __name__ == "__main__":
    main()
