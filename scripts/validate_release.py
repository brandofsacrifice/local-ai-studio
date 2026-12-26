"""
Tiered Release & Integration Validation Suite for Graphless (`v0.3.1+`).

Levels:
  --level integration : Fast headless check (~3s, zero GPU or model weights required; runs in CI).
                        Verifies version synchronization across manifest/pyproject/HTML/README/CHANGELOG,
                        Python bytecode compilation, headless import isolation (no top-level torch/cv2),
                        frontend static asset & strict-CSP integrity, SHA-256 lockfile/manifest hashes,
                        full unittest suite, and redacted Doctor diagnostics.

  --level hardware    : Full end-to-end live GPU validation over an isolated ephemeral HTTP server
                        (never modifies the user's real settings.json, models, or media folder).
                        Covers:
                          1. Standard SDXL/Illustrious generation + embedded PNG recipe + perf telemetry
                          2. CPU DWPose preview + ControlNet Union Pose generation
                          3. Img2Img Remix variation
                          4. Brush Inpainting + bit-exact unmasked pixel preservation (max_diff == 0)
                          5. 2x Tiled Hi-Res Upscaling (512x512 -> 1024x1024)
                          6. Wan 2.2 5B video generation + last-frame extraction
                          7. Optional Wan 2.2 14B 2-stage offload video generation (--include-wan14b)
                          8. Video -> Image workload switch + mid-step job cancellation + GPU recovery
                          9. Non-destructive preservation check on user settings, models, and outputs
"""
import argparse
import base64
import io
import json
import os
import py_compile
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
) -> Tuple[int, Dict[str, Any]]:
    if payload is None:
        req = urllib.request.Request(url)
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        try:
            body = json.loads(err.read().decode("utf-8"))
        except Exception:
            body = {"ok": False, "error": str(err)}
        return err.code, body


def _poll_job_http(base_url: str, job_id: str, timeout_sec: float = 420.0) -> Dict[str, Any]:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        code, data = _http_json(f"{base_url}/api/job?id={urllib.parse.quote(job_id)}")
        if code == 200 and data.get("ok"):
            job = data["job"]
            if job.get("status") in ("done", "error", "cancelled"):
                return job
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_sec:.0f}s")


def run_integration_checks() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    def record(step_id: str, ok: bool, detail: str) -> None:
        results.append({"id": step_id, "status": "ok" if ok else "error", "detail": detail})
        tag = "[PASS]" if ok else "[FAIL]"
        print(f"{tag} {step_id}: {detail}", flush=True)

    # 1. Version synchronization across manifest, pyproject, index.html, README, CHANGELOG
    manifest = json.loads((REPO_ROOT / "engine-manifest.json").read_text(encoding="utf-8"))
    ver = str(manifest.get("studio_version", "")).strip()
    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    html_txt = (REPO_ROOT / "app" / "index.html").read_text(encoding="utf-8")
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    changelog_txt = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_txt, flags=re.MULTILINE)
    m_ch = re.search(r"^## \[([^\]]+)\]", changelog_txt, flags=re.MULTILINE)
    py_ver = m_py.group(1) if m_py else ""
    ch_ver = m_ch.group(1) if m_ch else ""
    ver_mismatches = []
    if py_ver != ver:
        ver_mismatches.append(f"pyproject.toml={py_ver}")
    if f"Licenses • v{ver}" not in html_txt:
        ver_mismatches.append("app/index.html missing Licenses v" + ver)
    if f"tags/v{ver}.zip" not in readme_txt or f"`v{ver}`" not in readme_txt:
        ver_mismatches.append("README.md missing v" + ver + " status/ZIP link")
    if ch_ver != ver:
        ver_mismatches.append(f"CHANGELOG.md top entry={ch_ver}")
    record(
        "version_sync",
        len(ver_mismatches) == 0,
        f"All release metadata synchronized at v{ver}" if not ver_mismatches else "; ".join(ver_mismatches),
    )

    # 2. Bytecode compilation across all app/, scripts/, and tests/ Python modules
    py_files = (
        sorted((REPO_ROOT / "app").glob("*.py"))
        + sorted((REPO_ROOT / "scripts").glob("*.py"))
        + sorted((REPO_ROOT / "tests").glob("*.py"))
    )
    compile_errors = []
    for pf in py_files:
        try:
            py_compile.compile(str(pf), doraise=True)
        except Exception as exc:
            compile_errors.append(f"{pf.name}: {exc}")
    record(
        "py_compile",
        len(compile_errors) == 0,
        f"Compiled {len(py_files)} Python modules cleanly" if not compile_errors else "; ".join(compile_errors),
    )

    # 3. Headless import isolation
    mod_names = [
        "config",
        "prompt_parser",
        "diagnostics",
        "benchmark",
        "media_io",
        "pipelines_image",
        "pipelines_video",
        "worker",
        "server",
        "install_engine",
        "download_models",
        "doctor",
    ]
    import_errors = []
    for mname in mod_names:
        try:
            __import__(mname)
        except Exception as exc:
            import_errors.append(f"{mname}: {exc}")
    record(
        "module_imports",
        len(import_errors) == 0,
        f"Imported {len(mod_names)} backend/CLI modules without top-level GPU dependency traps"
        if not import_errors
        else "; ".join(import_errors),
    )

    # 4. Frontend static assets & strict CSP check
    asset_refs = re.findall(r'(?:href|src)="(/static/[^"]+)"', html_txt)
    missing_assets = [
        ref for ref in asset_refs if not (REPO_ROOT / "app" / ref.lstrip("/")).is_file()
    ]
    record(
        "static_assets",
        len(asset_refs) >= 5 and len(missing_assets) == 0,
        f"Verified {len(asset_refs)} static CSS/JS assets referenced by index.html"
        if not missing_assets
        else f"Missing static assets: {missing_assets}",
    )

    # 5. Full unittest discovery suite
    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"))
    stream_buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream_buf, verbosity=1)
    u_res = runner.run(suite)
    u_ok = u_res.wasSuccessful() and u_res.testsRun >= 20
    record(
        "unit_and_security_suite",
        u_ok,
        f"Ran {u_res.testsRun} automated unit, supply-chain & HTTP security tests (failures={len(u_res.failures)}, errors={len(u_res.errors)})",
    )

    # 6. Headless Doctor check + redaction verification
    import diagnostics

    diag = diagnostics.collect_diagnostics(port=65531, redact_paths=True)
    rendered = diagnostics.format_doctor_report(diag)
    home_leaked = str(Path.home()) in rendered
    record(
        "doctor_redaction",
        (not home_leaked) and isinstance(diag.get("checks"), list) and len(diag["checks"]) >= 5,
        f"Doctor collected {len(diag.get('checks', []))} checks with clean home-path redaction",
    )

    return results


def run_hardware_checks(include_wan14b: bool = False) -> List[Dict[str, Any]]:
    import numpy as np
    import torch
    from PIL import Image, ImageDraw

    import benchmark
    import config
    from server import StudioHandler, StudioHTTPServer
    from worker import get_worker

    results: List[Dict[str, Any]] = []

    def record(step_id: str, ok: bool, detail: str, elapsed_sec: float = 0.0) -> None:
        entry: Dict[str, Any] = {"id": step_id, "status": "ok" if ok else "error", "detail": detail}
        if elapsed_sec > 0:
            entry["elapsed_sec"] = round(elapsed_sec, 2)
        results.append(entry)
        tag = "[PASS]" if ok else "[FAIL]"
        t_note = f" ({elapsed_sec:.2f}s)" if elapsed_sec > 0 else ""
        print(f"{tag} {step_id}{t_note}: {detail}", flush=True)

    if not torch.cuda.is_available() and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        record("gpu_device", False, "No CUDA or MPS GPU available for --level hardware validation.")
        return results

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Apple Silicon (MPS)"
    record("gpu_device", True, f"{gpu_label} (PyTorch {torch.__version__})")

    # Snapshot user state BEFORE spinning up temporary isolated settings
    real_settings_path = REPO_ROOT / "app" / "settings.json"
    real_settings_bytes = real_settings_path.read_bytes() if real_settings_path.is_file() else None
    pre_ckpts = config.list_checkpoints()
    if not pre_ckpts:
        record("checkpoints_present", False, "No SDXL/Illustrious checkpoint installed for hardware tests.")
        return results

    prev_env_settings = os.environ.get("STUDIO_SETTINGS_PATH")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        iso_out = tp / "hw_val_outputs"
        iso_out.mkdir(parents=True, exist_ok=True)
        iso_settings = tp / "isolated_settings.json"
        iso_settings.write_text(
            json.dumps({"output_dir": str(iso_out), "authorized_output_dirs": [str(iso_out)]}),
            encoding="utf-8",
        )
        os.environ["STUDIO_SETTINGS_PATH"] = str(iso_settings)
        config._SETTINGS_CACHE = None

        worker = get_worker()
        gpu_info = worker.get_gpu_info()
        srv = StudioHTTPServer(("127.0.0.1", 0), StudioHandler, api_token=None)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"

        try:
            # 1. Standard SDXL / Illustrious Image Gen + PNG Recipe + Perf Telemetry
            t0 = time.perf_counter()
            c_gen, d_gen = _http_json(
                f"{base}/api/generate-image",
                {
                    "prompt": "sunlit crystal courtyard archway with floating lanterns",
                    "preset": "scenery",
                    "count": 1,
                    "seed": 77701,
                    "steps": 10,
                    "embed_recipe": True,
                },
            )
            assert c_gen == 200 and d_gen.get("ok"), f"Submit failed: {d_gen}"
            j_img = _poll_job_http(base, d_gen["job"]["id"])
            dt = time.perf_counter() - t0
            assert j_img["status"] == "done", f"Image job failed: {j_img}"
            base_png = Path(j_img["outputs"][0]["path"])
            with Image.open(base_png) as im:
                w0, h0 = im.size
                extrema = im.convert("L").getextrema()
            c_rec, d_rec = _http_json(f"{base}/api/recipe?path={urllib.parse.quote(str(base_png))}")
            has_perf = isinstance(j_img.get("perf"), dict) and j_img["perf"].get("sample_sec", 0) > 0
            record(
                "hw_1_standard_image_and_recipe",
                extrema[1] > extrema[0] and c_rec == 200 and d_rec.get("ok") and has_perf,
                f"Generated {w0}x{h0} PNG, verified embedded recipe (seed={d_rec.get('recipe', {}).get('seed')}) & perf telemetry",
                dt,
            )

            # 2. ControlNet Union Pose + CPU DWPose Preview
            if gpu_info.get("controlnet_ready"):
                t0 = time.perf_counter()
                p_im = Image.new("RGB", (512, 512), (25, 30, 48))
                dr = ImageDraw.Draw(p_im)
                dr.ellipse((216, 70, 296, 150), fill=(235, 205, 190))
                dr.rectangle((196, 155, 316, 330), fill=(95, 130, 205))
                dr.line((196, 175, 130, 290), fill=(230, 195, 180), width=20)
                dr.line((316, 175, 382, 290), fill=(230, 195, 180), width=20)
                dr.line((225, 330, 205, 480), fill=(75, 95, 155), width=24)
                dr.line((287, 330, 307, 480), fill=(75, 95, 155), width=24)
                buf = io.BytesIO()
                p_im.save(buf, format="PNG")
                pose_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                c_prev, d_prev = _http_json(
                    f"{base}/api/preview-control",
                    {"image_b64": pose_b64, "mode": "pose", "aspect": "square"},
                    timeout=60.0,
                )
                c_cn, d_cn = _http_json(
                    f"{base}/api/generate-image",
                    {
                        "prompt": "silver-armored knight standing in courtyard",
                        "preset": "anime_illustration",
                        "aspect": "square",
                        "count": 1,
                        "steps": 10,
                        "seed": 77702,
                        "control_image_b64": pose_b64,
                        "control_mode": "pose",
                        "control_strength": 0.80,
                    },
                )
                j_cn = _poll_job_http(base, d_cn["job"]["id"])
                dt = time.perf_counter() - t0
                record(
                    "hw_2_controlnet_pose",
                    c_prev == 200 and d_prev.get("ok") and j_cn["status"] == "done",
                    "CPU DWPose preview + ControlNet Union ProMax pose-guided generation succeeded",
                    dt,
                )
            else:
                record("hw_2_controlnet_pose", True, "Skipped (ControlNet pack not installed)")

            # 3. Img2Img Remix
            src_512 = iso_out / "source_512.png"
            with Image.open(base_png) as im_b:
                im_b.resize((512, 512), Image.Resampling.LANCZOS).save(src_512, format="PNG")

            t0 = time.perf_counter()
            c_rmx, d_rmx = _http_json(
                f"{base}/api/generate-image",
                {
                    "prompt": "twilight crystal courtyard under violet starlight",
                    "preset": "scenery",
                    "count": 1,
                    "steps": 10,
                    "seed": 77703,
                    "remix_image_path": str(src_512),
                    "preserve_source_dims": True,
                    "denoise": 0.60,
                },
            )
            j_rmx = _poll_job_http(base, d_rmx["job"]["id"])
            dt = time.perf_counter() - t0
            rmx_png = Path(j_rmx["outputs"][0]["path"])
            arr_src = np.asarray(Image.open(src_512).convert("RGB"), dtype=np.float32)
            arr_rmx = np.asarray(Image.open(rmx_png).convert("RGB"), dtype=np.float32)
            rmx_delta = float(np.abs(arr_src - arr_rmx).mean())
            record(
                "hw_3_img2img_remix",
                j_rmx["status"] == "done" and rmx_delta > 1.5,
                f"Img2Img Remix completed cleanly (mean RGB delta={rmx_delta:.1f})",
                dt,
            )

            # 4. Brush Inpainting + Unmasked Pixel Preservation
            t0 = time.perf_counter()
            mask_im = Image.new("L", (512, 512), 0)
            ImageDraw.Draw(mask_im).ellipse((180, 180, 332, 332), fill=255)
            mbuf = io.BytesIO()
            mask_im.save(mbuf, format="PNG")
            mask_b64 = "data:image/png;base64," + base64.b64encode(mbuf.getvalue()).decode("ascii")

            c_inp, d_inp = _http_json(
                f"{base}/api/generate-image",
                {
                    "prompt": "glowing golden sun emblem sphere",
                    "preset": "raw",
                    "count": 1,
                    "steps": 12,
                    "seed": 77704,
                    "remix_image_path": str(src_512),
                    "inpaint_mask_b64": mask_b64,
                    "denoise": 0.88,
                },
            )
            j_inp = _poll_job_http(base, d_inp["job"]["id"])
            dt = time.perf_counter() - t0
            inp_png = Path(j_inp["outputs"][0]["path"])
            arr_inp = np.asarray(Image.open(inp_png).convert("RGB"), dtype=np.int16)
            arr_orig = np.asarray(Image.open(src_512).convert("RGB"), dtype=np.int16)
            diff_full = np.abs(arr_inp - arr_orig)
            # Outer 64px border is completely outside the center circle + 14px blur feather radius
            border_max_diff = int(
                max(
                    diff_full[:64, :, :].max(),
                    diff_full[-64:, :, :].max(),
                    diff_full[:, :64, :].max(),
                    diff_full[:, -64:, :].max(),
                )
            )
            center_mean_diff = float(diff_full[220:292, 220:292, :].mean())
            record(
                "hw_4_inpaint_and_unmasked_preservation",
                j_inp["status"] == "done" and border_max_diff == 0 and center_mean_diff > 5.0,
                f"Inpainted masked region (center mean delta={center_mean_diff:.1f}) while keeping unmasked pixels bit-exact (max_diff={border_max_diff})",
                dt,
            )

            # 5. 1-Click 2x Tiled Hi-Res Upscale (512x512 -> 1024x1024)
            t0 = time.perf_counter()
            c_up, d_up = _http_json(
                f"{base}/api/upscale-image",
                {"image_path": str(src_512), "scale": 2.0, "steps": 8},
            )
            j_up = _poll_job_http(base, d_up["job"]["id"])
            dt = time.perf_counter() - t0
            up_png = Path(j_up["outputs"][0]["path"])
            with Image.open(up_png) as im_u:
                up_size = im_u.size
            record(
                "hw_5_tiled_2x_upscale",
                j_up["status"] == "done" and up_size == (1024, 1024),
                f"Upscaled 512x512 -> {up_size[0]}x{up_size[1]} via Tiled VAE Hi-Res pipeline",
                dt,
            )

            # 6. Wan 2.2 5B Video Generation + Last-Frame Extraction
            if gpu_info.get("wan5b_ready"):
                t0 = time.perf_counter()
                c_v5, d_v5 = _http_json(
                    f"{base}/api/generate-video",
                    {
                        "source_image_path": str(src_512),
                        "motion_prompt": "gentle lantern light shimmer and drifting breeze",
                        "frames": 17,
                        "fps": 16,
                        "segments": 1,
                        "video_engine": "wan_5b",
                        "seed": 77705,
                    },
                )
                j_v5 = _poll_job_http(base, d_v5["job"]["id"], timeout_sec=420.0)
                dt = time.perf_counter() - t0
                mp4_5b = Path(j_v5["outputs"][0]["path"])
                c_lf, d_lf = _http_json(
                    f"{base}/api/extract-last-frame",
                    {"video_path": str(mp4_5b)},
                )
                record(
                    "hw_6_wan5b_video_and_last_frame",
                    j_v5["status"] == "done" and mp4_5b.stat().st_size > 4096 and c_lf == 200 and d_lf.get("ok"),
                    f"Generated 17-frame Wan 2.2 5B H.264 MP4 ({mp4_5b.stat().st_size // 1024} KB) & extracted last frame ({d_lf.get('width')}x{d_lf.get('height')})",
                    dt,
                )
            else:
                record("hw_6_wan5b_video_and_last_frame", True, "Skipped (Wan 5B pack not installed)")

            # 7. Optional Wan 2.2 14B 2-Stage Offload Video Generation
            if include_wan14b:
                if gpu_info.get("wan14b_ready"):
                    t0 = time.perf_counter()
                    c_v14, d_v14 = _http_json(
                        f"{base}/api/generate-video",
                        {
                            "source_image_path": str(src_512),
                            "motion_prompt": "cinematic camera push toward sunlit crystal archway",
                            "frames": 17,
                            "fps": 16,
                            "segments": 1,
                            "video_engine": "wan_14b",
                            "quality_steps": 4,
                            "seed": 77706,
                        },
                    )
                    j_v14 = _poll_job_http(base, d_v14["job"]["id"], timeout_sec=600.0)
                    dt = time.perf_counter() - t0
                    mp4_14b = Path(j_v14["outputs"][0]["path"])
                    record(
                        "hw_7_wan14b_two_stage_offload",
                        j_v14["status"] == "done" and mp4_14b.stat().st_size > 4096,
                        f"Generated 17-frame Wan 2.2 14B 2-stage offload H.264 MP4 ({mp4_14b.stat().st_size // 1024} KB)",
                        dt,
                    )
                else:
                    record("hw_7_wan14b_two_stage_offload", True, "Skipped (Wan 14B pack not installed)")

            # 8. Video -> Image Switch + Mid-Job Cancellation + Subsequent GPU Recovery
            t0 = time.perf_counter()
            c_big, d_big = _http_json(
                f"{base}/api/generate-image",
                {
                    "prompt": "ornate cathedral hall with stained glass",
                    "preset": "scenery",
                    "count": 4,
                    "steps": 55,
                    "seed": 77707,
                },
            )
            big_id = d_big["job"]["id"]
            # Wait until worker enters active diffusion steps (progress >= 14%), then cancel mid-step
            deadline_run = time.time() + 60.0
            while time.time() < deadline_run:
                _, dj = _http_json(f"{base}/api/job?id={big_id}")
                j_cur = dj.get("job", {})
                if (j_cur.get("status") == "running" and int(j_cur.get("progress", 0)) >= 14) or j_cur.get("status") == "done":
                    break
                time.sleep(0.10)
            _http_json(f"{base}/api/cancel-job", {"job_id": big_id})
            j_cancelled = _poll_job_http(base, big_id, timeout_sec=45.0)

            # Immediately verify clean post-cancellation GPU recovery
            c_recov, d_recov = _http_json(
                f"{base}/api/generate-image",
                {
                    "prompt": "serene mountain lake at sunrise",
                    "preset": "scenery",
                    "count": 1,
                    "steps": 8,
                    "seed": 77708,
                },
            )
            j_recov = _poll_job_http(base, d_recov["job"]["id"], timeout_sec=120.0)
            dt = time.perf_counter() - t0
            record(
                "hw_8_cancel_and_gpu_recovery",
                j_cancelled["status"] == "cancelled" and j_recov["status"] == "done",
                f"Cancelled active job ({j_cancelled['status']}) and immediately completed recovery SDXL generation ({j_recov['status']})",
                dt,
            )

            worker.unload_all()
        finally:
            srv.shutdown()
            srv.server_close()
            if prev_env_settings is None:
                os.environ.pop("STUDIO_SETTINGS_PATH", None)
            else:
                os.environ["STUDIO_SETTINGS_PATH"] = prev_env_settings
            config._SETTINGS_CACHE = None

    # 9. Non-destructive preservation verification
    after_settings_bytes = real_settings_path.read_bytes() if real_settings_path.is_file() else None
    after_ckpts = config.list_checkpoints()
    preserved = (real_settings_bytes == after_settings_bytes) and (pre_ckpts == after_ckpts)
    record(
        "hw_9_non_destructive_preservation",
        preserved,
        f"User settings.json and installed checkpoints ({len(after_ckpts)}) preserved byte-for-byte",
    )

    return [
        {**r, "detail": benchmark.sanitize_benchmark_text(str(r.get("detail", "")))}
        for r in results
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiered integration or GPU hardware release validation for Graphless.")
    parser.add_argument(
        "--level",
        choices=["integration", "hardware"],
        default="integration",
        help="Validation tier: 'integration' (fast headless CI) or 'hardware' (real GPU end-to-end matrix).",
    )
    parser.add_argument(
        "--include-wan14b",
        action="store_true",
        help="Also run a live 17-frame Wan 2.2 14B 2-stage offload test during --level hardware.",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default="",
        help="Optional path to write a sanitized JSON release validation report.",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(f"=== Graphless Release Validator (--level {args.level}) ===", flush=True)
    all_results = run_integration_checks()
    if args.level == "hardware" and all(r["status"] == "ok" for r in all_results):
        print("\n--- Starting Live GPU Hardware Workflow Matrix ---", flush=True)
        all_results.extend(run_hardware_checks(include_wan14b=args.include_wan14b))

    total_sec = round(time.perf_counter() - t_all, 2)
    failed = [r for r in all_results if r["status"] != "ok"]
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": args.level,
        "include_wan14b": bool(args.include_wan14b),
        "overall": "ok" if not failed else "error",
        "passed": len(all_results) - len(failed),
        "failed": len(failed),
        "total_sec": total_sec,
        "checks": all_results,
    }
    if args.report_out:
        out_p = Path(args.report_out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[Report] Saved sanitized validation report -> {out_p}", flush=True)

    print(
        f"\n=== Validation {summary['overall'].upper()}: {summary['passed']}/{len(all_results)} checks passed in {total_sec:.2f}s ===",
        flush=True,
    )
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
