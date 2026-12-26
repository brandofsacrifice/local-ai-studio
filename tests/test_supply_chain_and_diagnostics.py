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
        lock_path = REPO_ROOT / "requirements-lock.txt"
        self.assertTrue(lock_path.is_file())
        lines = [
            ln.strip()
            for ln in lock_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertGreaterEqual(len(lines), 15)
        for ln in lines:
            self.assertRegex(ln, r"^[A-Za-z0-9_.\-]+==[A-Za-z0-9_.\-+]+$", f"Unpinned dependency line: {ln}")
            self.assertFalse(ln.lower().startswith(("torch==", "nvidia-", "pywin32==")), f"Non-portable pin: {ln}")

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
        self.assertIn("Studio Doctor", report)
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


if __name__ == "__main__":
    unittest.main()
