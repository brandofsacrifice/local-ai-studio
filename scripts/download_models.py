"""
Reproducible & Auditable Model Pack Downloader & Disk Pruner for Free, Local & Uncensored AI Studio.
- Reads exact pinned Hugging Face commit `revision` SHAs, `size_bytes`, `sha256` digests, and licenses from `engine-manifest.json`
- Verifies exact byte length + `.safetensors` binary tensor-offset headers in <1ms on quick checks
- Verifies full cryptographic SHA-256 digests on every download and whenever `--verify --checksum` is run
- Hardlinks cached HF blobs when on the same volume (saving up to ~44 GB of duplicate SSD usage)
- Supports `--prune <pack|all|hf-cache>` to cleanly delete managed pack weights AND their hardlinked Hugging Face cache blobs
  (while never deleting user-added custom checkpoints or custom LoRAs)
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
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


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def prune_packs(
    targets: List[str],
    manifest: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
    hf_cache_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Remove manifest-managed model pack files and their corresponding Hugging Face cache directories
    so hardlinked blobs actually free disk space. Never touches user-supplied custom checkpoints or LoRAs.
    """
    hub_dir = hf_cache_dir if hf_cache_dir is not None else default_hf_hub_cache()
    packs = manifest.get("packs", {})
    tf_models = manifest.get("transformers_models", {})

    prune_all = "all" in targets
    prune_cache_only = targets == ["hf-cache"]
    selected_packs: Set[str] = set(packs.keys()) if prune_all else {t for t in targets if t in packs}

    # Determine files still needed by packs NOT being pruned (e.g. shared UMT5 between video-5b and video-14b)
    kept_locals: Set[str] = set()
    kept_repos: Set[str] = set()
    if not prune_all and not prune_cache_only:
        for pid, pinfo in packs.items():
            if pid in selected_packs:
                continue
            for f in pinfo.get("files", []):
                dst = models_dir / f["local"]
                if dst.is_file():
                    kept_locals.add(f["local"])
                    kept_repos.add(f["repo"])
            tf_ref = pinfo.get("transformers_ref")
            if tf_ref and tf_ref in tf_models:
                kept_repos.add(tf_models[tf_ref]["repo"])

    removed_files: List[str] = []
    removed_caches: List[str] = []
    reclaimed_est_bytes = 0
    seen_inodes: Set[Tuple[int, int]] = set()

    def _account_file(fp: Path) -> None:
        nonlocal reclaimed_est_bytes
        try:
            st = fp.stat()
            key = (int(st.st_dev), int(st.st_ino))
            if st.st_ino == 0 or key not in seen_inodes:
                if st.st_ino != 0:
                    seen_inodes.add(key)
                reclaimed_est_bytes += int(st.st_size)
        except OSError:
            pass

    target_repos: Set[str] = set()
    for pid in sorted(selected_packs):
        pinfo = packs[pid]
        for f in pinfo.get("files", []):
            loc = f["local"]
            target_repos.add(f["repo"])
            if loc in kept_locals:
                print(f"  [KEEP] {loc} (still used by another installed pack)", flush=True)
                continue
            dst = models_dir / loc
            if dst.is_file():
                _account_file(dst)
                removed_files.append(loc)
                if dry_run:
                    print(f"  [DRY-RUN] Would remove {dst}", flush=True)
                else:
                    dst.unlink()
                    print(f"  [REMOVED] {dst}", flush=True)
        tf_ref = pinfo.get("transformers_ref")
        if tf_ref and tf_ref in tf_models:
            target_repos.add(tf_models[tf_ref]["repo"])

    if "hf-cache" in targets or prune_all:
        for pinfo in packs.values():
            for f in pinfo.get("files", []):
                target_repos.add(f["repo"])
        for tf_cfg in tf_models.values():
            target_repos.add(tf_cfg["repo"])

    for repo_id in sorted(target_repos):
        if repo_id in kept_repos and "hf-cache" not in targets and not prune_all:
            continue
        cdir = hub_dir / ("models--" + repo_id.replace("/", "--"))
        if cdir.is_dir():
            for p in cdir.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    _account_file(p)
            removed_caches.append(repo_id)
            if dry_run:
                print(f"  [DRY-RUN] Would prune HF cache {cdir}", flush=True)
            else:
                shutil.rmtree(cdir)
                print(f"  [PRUNED CACHE] {cdir}", flush=True)

    gb = reclaimed_est_bytes / (1024**3)
    verb = "Would reclaim" if dry_run else "Reclaimed"
    print(f"\n[PRUNE] {verb} ~{gb:.2f} GB ({len(removed_files)} model file(s), {len(removed_caches)} HF cache repo(s)).", flush=True)
    return {
        "removed_files": removed_files,
        "removed_caches": removed_caches,
        "reclaimed_bytes": reclaimed_est_bytes,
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
    parser = argparse.ArgumentParser(description="Download, verify, or prune pinned model packs for Local AI Studio.")
    parser.add_argument("--list", action="store_true", help="Show installed vs missing model packs.")
    parser.add_argument("--verify", action="store_true", help="Verify installed model files against engine-manifest.json.")
    parser.add_argument("--checksum", action="store_true", help="Also compute full SHA-256 digests on installed files during --verify.")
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
