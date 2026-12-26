import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import config  # noqa: E402
import benchmark  # noqa: E402
import diagnostics  # noqa: E402
import download_models  # noqa: E402


class SupplyChainAndDiagnosticsTests(unittest.TestCase):
    def test_engine_manifest_pins_commits_and_sha256(self):
        manifest = config.load_manifest()
        self.assertRegex(manifest["comfyui"]["commit"], r"^[0-9a-f]{40}$")
        self.assertTrue(len(manifest["packs"]) >= 4)

        for pack_id, pack in manifest["packs"].items():
            for entry in pack["files"]:
                self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$", f"Unpinned revision in {pack_id}")
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$", f"Missing SHA-256 in {pack_id}")
                self.assertGreater(int(entry["size_bytes"]), 1000, f"Invalid size_bytes in {pack_id}")
                self.assertTrue(entry.get("license"), f"Missing license in {pack_id}")

        depth_cfg = manifest["transformers_models"]["depth"]
        self.assertRegex(depth_cfg["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(depth_cfg["sha256"], r"^[0-9a-f]{64}$")

    def test_requirements_lock_is_strictly_pinned(self):
        import re

        lock_path = REPO_ROOT / "requirements-lock.txt"
        req_in_path = REPO_ROOT / "requirements.in"
        self.assertTrue(lock_path.is_file())
        self.assertTrue(req_in_path.is_file())

        raw_lines = lock_path.read_text(encoding="utf-8").splitlines()
        packages = []
        cur_pkg = None
        cur_hashes = []
        for raw in raw_lines:
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            cleaned = ln.rstrip("\\").strip()
            if cleaned.startswith("--hash="):
                self.assertRegex(cleaned, r"^--hash=sha256:[0-9a-f]{64}$", f"Malformed hash line: {ln}")
                cur_hashes.append(cleaned)
            else:
                if cur_pkg is not None:
                    self.assertGreaterEqual(len(cur_hashes), 1, f"Missing --hash=sha256 for {cur_pkg}")
                    packages.append((cur_pkg, list(cur_hashes)))
                cur_pkg = cleaned
                cur_hashes = []
                spec_head = cleaned.split(";")[0].strip()
                self.assertTrue(
                    re.match(r"^[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-+]+$", spec_head),
                    f"Unpinned dependency line in requirements-lock.txt: {ln}",
                )
                self.assertFalse(
                    spec_head.lower().startswith(("torch==", "torchvision==", "torchaudio==", "nvidia-", "pywin32==")),
                    f"Non-portable hardware wheel in cross-platform lockfile: {ln}",
                )
        if cur_pkg is not None:
            self.assertGreaterEqual(len(cur_hashes), 1, f"Missing --hash=sha256 for {cur_pkg}")
            packages.append((cur_pkg, list(cur_hashes)))

        self.assertGreaterEqual(len(packages), 85)

    def test_sha256_receipt_ledger_and_verification_states(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td) / "models"
            (models_dir / "controlnet").mkdir(parents=True)
            (models_dir / "checkpoints").mkdir(parents=True)

            hdr = json.dumps({"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
            raw_good = struct.pack("<Q", len(hdr)) + hdr + (b"\x02" * 16)
            expected_sha = hashlib.sha256(raw_good).hexdigest()

            managed = models_dir / "controlnet" / "managed.safetensors"
            managed.write_bytes(raw_good)

            # 1. Without a ledger receipt and check_sha256=False, state MUST be header_valid_unhashed (never sha256_verified)
            st0, msg0 = download_models.inspect_model_file(
                managed,
                expected_bytes=len(raw_good),
                expected_sha256=expected_sha,
                check_sha256=False,
                models_dir=models_dir,
            )
            self.assertEqual(st0, "header_valid_unhashed")
            self.assertIn("SHA-256 unverified", msg0)

            # 2. Running check_sha256=True verifies SHA-256 and records a receipt in .verified_sha256.json
            st1, _ = download_models.inspect_model_file(
                managed,
                expected_bytes=len(raw_good),
                expected_sha256=expected_sha,
                check_sha256=True,
                models_dir=models_dir,
            )
            self.assertEqual(st1, "sha256_verified")
            self.assertTrue((models_dir / download_models.SHA256_LEDGER_FILENAME).is_file())

            # 3. Subsequent fast check (check_sha256=False) uses the size+mtime receipt without re-hashing
            st2, _ = download_models.inspect_model_file(
                managed,
                expected_bytes=len(raw_good),
                expected_sha256=expected_sha,
                check_sha256=False,
                models_dir=models_dir,
            )
            self.assertEqual(st2, "sha256_verified")

            # 4. Touching mtime invalidates the cached receipt -> falls back honestly to header_valid_unhashed
            st_cur = managed.stat()
            os.utime(managed, ns=(st_cur.st_atime_ns, st_cur.st_mtime_ns + 1_000_000_000))
            st3, _ = download_models.inspect_model_file(
                managed,
                expected_bytes=len(raw_good),
                expected_sha256=expected_sha,
                check_sha256=False,
                models_dir=models_dir,
            )
            self.assertEqual(st3, "header_valid_unhashed")

            # 5. User-supplied custom checkpoint (no expected_sha256) reports user_unpinned
            custom = models_dir / "checkpoints" / "user_custom.safetensors"
            custom.write_bytes(raw_good)
            st_user, _ = download_models.inspect_model_file(custom, models_dir=models_dir)
            self.assertEqual(st_user, "user_unpinned")

    def test_hardware_recommendation_evaluates_vram_ram_and_disk(self):
        # 16 GB VRAM + 32 GB RAM + 100 GB disk -> Tier 1 recommended (Wan 14B)
        r_full = download_models.evaluate_hardware_tier("cuda", "RTX 5080", 15.9, 31.1, 120.0)
        self.assertEqual(r_full["choice"], "1")
        self.assertEqual(r_full["pack"], "recommended")

        # 16 GB VRAM + only 16 GB system RAM -> must NOT recommend Wan 14B (peaks ~22 GB RAM); falls back to light (Wan 5B)
        r_low_ram = download_models.evaluate_hardware_tier("cuda", "RTX 4080", 16.0, 15.8, 120.0)
        self.assertEqual(r_low_ram["choice"], "4")
        self.assertEqual(r_low_ram["pack"], "light")
        self.assertIn("22 GB RAM", r_low_ram["reason"])

        # 16 GB VRAM + unknown RAM (0.0) -> conservative fallback to light (Wan 5B)
        r_unk_ram = download_models.evaluate_hardware_tier("cuda", "RTX 4090", 24.0, 0.0, 150.0)
        self.assertEqual(r_unk_ram["choice"], "4")
        self.assertEqual(r_unk_ram["pack"], "light")

        # 16 GB VRAM + 32 GB RAM + only 48 GB free disk (<60 GB headroom) -> falls back to light
        r_tight_disk = download_models.evaluate_hardware_tier("cuda", "RTX 5080", 15.9, 31.1, 48.0)
        self.assertEqual(r_tight_disk["choice"], "4")
        self.assertEqual(r_tight_disk["pack"], "light")

        # 8 GB VRAM + 16 GB RAM + 25 GB disk -> image-only
        r_img = download_models.evaluate_hardware_tier("cuda", "RTX 4060", 8.0, 15.9, 25.0)
        self.assertEqual(r_img["choice"], "5")
        self.assertEqual(r_img["pack"], "image-only")

        # Unknown/zero disk or insufficient resources -> conservative skip
        r_no_disk = download_models.evaluate_hardware_tier("cuda", "RTX 5080", 15.9, 31.1, 0.0)
        self.assertEqual(r_no_disk["choice"], "6")
        self.assertEqual(r_no_disk["pack"], "skip")

    def test_safetensors_and_sha256_verifier(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            hdr = json.dumps({"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
            payload = b"\x01" * 16
            raw_good = struct.pack("<Q", len(hdr)) + hdr + payload
            good = tp / "valid.safetensors"
            good.write_bytes(raw_good)
            expected_sha = hashlib.sha256(raw_good).hexdigest()

            ok, msg = download_models.is_valid_model_file(
                good, expected_bytes=len(raw_good), expected_sha256=expected_sha, check_sha256=True
            )
            self.assertTrue(ok, msg)

            # Wrong SHA-256 must fail
            ok_bad_sha, _ = download_models.is_valid_model_file(
                good, expected_bytes=len(raw_good), expected_sha256="0" * 64, check_sha256=True
            )
            self.assertFalse(ok_bad_sha)

            # 1-byte truncated file must fail header check
            truncated = tp / "truncated.safetensors"
            truncated.write_bytes(raw_good[:-1])
            ok_trunc, msg_trunc = download_models.verify_safetensors_integrity(truncated)
            self.assertFalse(ok_trunc)
            self.assertIn("truncated", msg_trunc)

    def test_lora_pairing_and_wan_frame_snapping(self):
        loras = ["dance_v2_high_noise.safetensors", "dance_v2_low_noise.safetensors", "universal.safetensors"]
        self.assertEqual(
            config.resolve_wan14b_lora_pair("dance_v2_high_noise.safetensors", loras),
            ("dance_v2_high_noise.safetensors", "dance_v2_low_noise.safetensors", True),
        )
        self.assertEqual(
            config.resolve_wan14b_lora_pair("dance_v2_low_noise.safetensors", loras),
            ("dance_v2_high_noise.safetensors", "dance_v2_low_noise.safetensors", True),
        )
        self.assertEqual(
            config.resolve_wan14b_lora_pair("universal.safetensors", loras),
            ("universal.safetensors", "universal.safetensors", False),
        )
        self.assertEqual(config.snap_wan_frames(50), 49)
        self.assertEqual(config.snap_wan_frames(81), 81)
        self.assertEqual(config.snap_wan_frames(None), 81)

    def test_output_dir_safety_and_actionable_errors(self):
        root_dir = Path("C:\\") if sys.platform.startswith("win") else Path("/")
        with self.assertRaises(ValueError):
            config.validate_safe_output_dir(root_dir)
        with self.assertRaises(ValueError):
            config.validate_safe_output_dir(REPO_ROOT / ".git")
        with self.assertRaises(ValueError):
            config.validate_safe_output_dir(REPO_ROOT / "engine" / "ComfyUI")
        with self.assertRaises(ValueError):
            config.validate_safe_output_dir(Path.home() / ".ssh")

        oom = diagnostics.classify_exception(RuntimeError("CUDA error: out of memory"))
        self.assertEqual(oom["code"], "GPU_OOM")
        self.assertIn("Wan 2.2 5B", oom["remediation"])

        no_ckpt = diagnostics.classify_exception(RuntimeError("No SDXL checkpoint installed in models/checkpoints"))
        self.assertEqual(no_ckpt["code"], "MISSING_CHECKPOINT")
        self.assertIn("--pack image", no_ckpt["remediation"])

        diag = diagnostics.collect_diagnostics(port=65530, redact_paths=True)
        report = diagnostics.format_doctor_report(diag)
        self.assertIn("Graphless Doctor", report)
        self.assertNotIn(str(Path.home()), report)

    def test_prune_packs_reclaims_managed_and_preserves_custom_models(self):
        manifest = config.load_manifest()
        self.assertIn("image-illustrious", manifest["packs"])
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            models_dir = tp / "models"
            hf_cache = tp / "hf_hub"
            ckpt_dir = models_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            managed_sdxl = ckpt_dir / "sd_xl_base_1.0.safetensors"
            custom_ckpt = ckpt_dir / "my_custom_anime_v3.safetensors"
            managed_sdxl.write_bytes(b"managed-sdxl-weights")
            custom_ckpt.write_bytes(b"user-custom-weights")

            cache_repo_dir = hf_cache / "models--stabilityai--stable-diffusion-xl-base-1.0" / "blobs"
            cache_repo_dir.mkdir(parents=True, exist_ok=True)
            (cache_repo_dir / "blob_sha").write_bytes(b"cached-sdxl-blob")

            # Dry run must not delete anything
            dry_res = download_models.prune_packs(
                ["image"], manifest, models_dir=models_dir, hf_cache_dir=hf_cache, dry_run=True
            )
            self.assertIn("checkpoints/sd_xl_base_1.0.safetensors", dry_res["removed_files"])
            self.assertTrue(managed_sdxl.is_file())
            self.assertTrue(cache_repo_dir.is_dir())
            self.assertTrue(custom_ckpt.is_file())

            # Real prune deletes managed weight + HF cache repo, but never touches user's custom checkpoint
            real_res = download_models.prune_packs(
                ["image"], manifest, models_dir=models_dir, hf_cache_dir=hf_cache, dry_run=False
            )
            self.assertIn("checkpoints/sd_xl_base_1.0.safetensors", real_res["removed_files"])
            self.assertIn("stabilityai/stable-diffusion-xl-base-1.0", real_res["removed_caches"])
            self.assertGreater(real_res["reclaimed_bytes"], 0)
            self.assertFalse(managed_sdxl.exists())
            self.assertFalse((hf_cache / "models--stabilityai--stable-diffusion-xl-base-1.0").exists())
            self.assertTrue(custom_ckpt.is_file())

    def test_shared_repo_hardlink_prune_and_external_link_accounting(self):
        import os

        synthetic_manifest = {
            "packs": {
                "pack-5b": {
                    "files": [
                        {"repo": "org/shared-wan", "remote": "shared_umt5.safetensors", "local": "text_encoders/shared_umt5.safetensors"},
                        {"repo": "org/shared-wan", "remote": "wan_5b.safetensors", "local": "diffusion_models/wan_5b.safetensors"},
                    ]
                },
                "pack-14b": {
                    "files": [
                        {"repo": "org/shared-wan", "remote": "shared_umt5.safetensors", "local": "text_encoders/shared_umt5.safetensors"},
                        {"repo": "org/shared-wan", "remote": "wan_14b.safetensors", "local": "diffusion_models/wan_14b.safetensors"},
                    ]
                },
            },
            "transformers_models": {},
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            models_dir = tp / "models"
            (models_dir / "text_encoders").mkdir(parents=True)
            (models_dir / "diffusion_models").mkdir(parents=True)
            blobs_dir = tp / "hf_hub" / "models--org--shared-wan" / "blobs"
            blobs_dir.mkdir(parents=True)

            b_shared = blobs_dir / "blob_shared"
            b_5b = blobs_dir / "blob_5b"
            b_14b = blobs_dir / "blob_14b"
            b_shared.write_bytes(b"S" * 4096)
            b_5b.write_bytes(b"F" * 2048)
            b_14b.write_bytes(b"X" * 8192)

            os.link(str(b_shared), str(models_dir / "text_encoders" / "shared_umt5.safetensors"))
            os.link(str(b_5b), str(models_dir / "diffusion_models" / "wan_5b.safetensors"))
            os.link(str(b_14b), str(models_dir / "diffusion_models" / "wan_14b.safetensors"))

            # Prune pack-14b while pack-5b stays installed:
            # wan_14b + its hardlinked blob_14b must BOTH be deleted (8192 confirmed bytes freed),
            # while shared_umt5 and wan_5b remain untouched!
            res = download_models.prune_packs(
                ["pack-14b"], synthetic_manifest, models_dir=models_dir, hf_cache_dir=tp / "hf_hub", dry_run=False
            )
            self.assertEqual(res["reclaimed_bytes"], 8192)
            self.assertEqual(res["still_linked_bytes"], 0)
            self.assertFalse((models_dir / "diffusion_models" / "wan_14b.safetensors").exists())
            self.assertFalse(b_14b.exists())
            self.assertTrue((models_dir / "text_encoders" / "shared_umt5.safetensors").is_file())
            self.assertTrue(b_shared.is_file())
            self.assertTrue((models_dir / "diffusion_models" / "wan_5b.safetensors").is_file())
            self.assertTrue(b_5b.is_file())

            # Now test external 3rd hardlink: confirmed reclaimed bytes must be 0, still_linked_bytes == 2048
            ext_link = tp / "external_copy_5b.safetensors"
            os.link(str(b_5b), str(ext_link))
            res_ext = download_models.prune_packs(
                ["pack-5b"], synthetic_manifest, models_dir=models_dir, hf_cache_dir=tp / "hf_hub", dry_run=False
            )
            self.assertEqual(res_ext["reclaimed_bytes"], 4096)  # shared_umt5 freed completely
            self.assertEqual(res_ext["still_linked_bytes"], 2048)  # wan_5b still held by ext_link
            self.assertTrue(ext_link.is_file())

    def test_benchmark_sanitization_and_report_formatters(self):
        self.assertEqual(benchmark.parse_requested_stages("all"), ["image", "controlnet", "wan5b", "wan14b"])
        self.assertEqual(benchmark.parse_requested_stages("image,wan14b"), ["image", "wan14b"])
        with self.assertRaises(ValueError):
            benchmark.parse_requested_stages("invalid_stage")

        # Verify PII/path sanitizer strips home paths, Windows/Linux user dirs, and custom checkpoint filenames
        dirty = f"Loaded from {Path.home()}\\secret\\model.safetensors and /home/alice/models and C:\\Users\\AliceDev\\test"
        cleaned = benchmark.sanitize_benchmark_text(dirty)
        self.assertNotIn(str(Path.home()), cleaned)
        self.assertNotIn("AliceDev", cleaned)
        self.assertNotIn("/home/alice", cleaned)

        self.assertEqual(
            benchmark.describe_checkpoint_publicly("Illustrious-XL-v0.1.safetensors", include_names=False),
            "Illustrious-XL-v0.1.safetensors",
        )
        redacted_ckpt = benchmark.describe_checkpoint_publicly("my_private_custom_merge.safetensors", include_names=False)
        self.assertNotIn("my_private_custom_merge", redacted_ckpt)

        cur_rss, peak_rss = benchmark.get_process_memory_gb()
        self.assertGreater(peak_rss, 0.005, "Expected non-zero process peak RSS on active OS")
        self.assertGreaterEqual(peak_rss, cur_rss)

        fake_report = {
            "system": {
                "studio_version": "0.2.3",
                "comfyui_commit": "934c2c68a64a",
                "timestamp_utc": "2026-12-26T00:00:00Z",
                "os": "Windows 11 (AMD64)",
                "python": "3.12.16",
                "gpu": "NVIDIA GeForce RTX 5080",
                "vram_gb": 15.9,
                "system_ram_gb": 63.9,
                "pytorch": "2.11.0+cu128",
                "cuda": "12.8 (Driver 13.3)",
            },
            "stages": {
                "image": {
                    "status": "ok",
                    "checkpoint": "Custom SDXL/Illustrious checkpoint (.safetensors, 6.5 GB)",
                    "resolution": "864x1152",
                    "steps": 24,
                    "sampler": "euler_a",
                    "cold_sec": 14.2,
                    "warm_sec": 3.6,
                    "peak_alloc_vram_gb": 7.4,
                    "peak_reserved_vram_gb": 8.1,
                    "peak_ram_gb": 4.2,
                },
                "controlnet": {"status": "skipped", "reason": "not installed"},
                "wan5b": {"status": "skipped", "reason": "not installed"},
                "wan14b": {
                    "status": "ok",
                    "resolution": "480x832",
                    "frames": 81,
                    "fps": 16,
                    "steps": 4,
                    "elapsed_sec": 54.1,
                    "peak_alloc_vram_gb": 14.8,
                    "peak_reserved_vram_gb": 15.3,
                    "peak_ram_gb": 18.5,
                },
            },
            "summary": {
                "peak_alloc_vram_gb": 14.8,
                "peak_reserved_vram_gb": 15.3,
                "peak_driver_vram_gb": 15.6,
                "peak_ram_gb": 18.5,
                "total_time_sec": 71.9,
            },
        }
        console_txt = benchmark.format_benchmark_console(fake_report)
        self.assertIn("Graphless Benchmark", console_txt)
        self.assertIn("3.60s warm / 14.20s cold", console_txt)
        self.assertIn("54.10s", console_txt)
        md_txt = benchmark.format_benchmark_markdown(fake_report)
        self.assertIn("Ready-to-Paste `BENCHMARKS.md` Row", md_txt)
        self.assertIn("| NVIDIA GeForce RTX 5080 |", md_txt)


if __name__ == "__main__":
    unittest.main()
