"""
Single-GPU execution worker for SDXL, ControlNet Union Pose/Depth/Canny, Img2Img Remix, and Wan 2.2 (14B / 5B).
"""
import base64
import gc
import io
import json
import os
import queue
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from config import (
    COMFY_DIR,
    CONTROLNET_NAME,
    DEFAULT_IMAGE_CKPT,
    LEGACY_PNG_RECIPE_KEY,
    MAX_DECODED_IMAGE_PIXELS,
    MAX_JOB_HISTORY,
    MAX_PENDING_JOBS,
    PNG_RECIPE_KEY,
    SAMPLER_PRESETS,
    STUDIO_DIR,
    UNION_TYPE_MAP,
    WAN_5B_UNET,
    WAN_5B_VAE,
    WAN_14B_HIGH,
    WAN_14B_LORA_HIGH,
    WAN_14B_LORA_LOW,
    WAN_14B_LOW,
    WAN_14B_VAE,
    WAN_CLIP,
    get_extra_model_dir,
    list_checkpoints,
    list_upscale_models,
    list_user_loras,
    resolve_extra_model_subdirs,
    resolve_wan14b_lora_pair,
    safe_float,
    safe_int,
    snap_wan_frames,
)
from diagnostics import classify_exception
from prompt_parser import parse_natural_request, slugify

sys.path.insert(0, str(STUDIO_DIR))
sys.path.insert(0, str(COMFY_DIR))


def load_pil_from_inputs(img_path: str, img_b64: str):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    if img_path:
        with Image.open(img_path) as im:
            return im.convert("RGB")
    raw_b64 = img_b64.split(",")[-1]
    with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as im:
        return im.convert("RGB")


def load_mask_pil_from_b64(mask_b64: str):
    """Decode an inpaint mask (white = modify, black = keep; also supports RGBA alpha-stroke masks)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    raw_b64 = mask_b64.split(",")[-1]
    with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as im:
        if im.mode == "RGBA":
            alpha = im.getchannel("A")
            a_min, a_max = alpha.getextrema()
            if a_min < 250 and a_max > 0:
                return alpha.copy()
        return im.convert("L")


def read_png_recipe(fpath: Path) -> Optional[Dict[str, Any]]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    with Image.open(fpath) as im:
        raw = im.info.get(PNG_RECIPE_KEY) or im.info.get(LEGACY_PNG_RECIPE_KEY)
    if not raw:
        return None
    data = json.loads(raw)
    return data if isinstance(data, dict) else None


def read_video_frames_rgb(video_path: str) -> Tuple[List[Any], int]:
    import av

    container = av.open(str(video_path))
    try:
        vstream = container.streams.video[0]
        avg_rate = int(round(float(vstream.average_rate or 16)))
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    finally:
        container.close()
    if not frames:
        raise ValueError(f"Video contains no frames: {video_path}")
    return frames, max(8, min(30, avg_rate))


def extract_last_frame_pil(video_path: str):
    from PIL import Image

    frames, _fps = read_video_frames_rgb(video_path)
    return Image.fromarray(frames[-1], mode="RGB")


def _apply_sd3_shift(model: Any, shift: float = 5.0) -> Any:
    from comfy_extras import nodes_model_advanced

    cls = nodes_model_advanced.ModelSamplingSD3
    if hasattr(cls, "execute"):
        out = cls.execute(model=model, shift=shift)
        return out[0] if isinstance(out, (tuple, list)) else out.result[0]
    return cls().patch(model, shift)[0]


class JobCancelledError(Exception):
    """Raised when the user stops a queued or active GPU job."""


class QueueFullError(Exception):
    """Raised when pending GPU jobs exceed MAX_PENDING_JOBS."""


class _StepProgressContext:
    """Hooks ComfyUI's global ProgressBar so every diffusion step streams smooth progress updates."""

    def __init__(
        self,
        worker: "LocalGPUWorker",
        jid: str,
        start_pct: float,
        end_pct: float,
        prefix: str,
        step_offset: int = 0,
        total_override: Optional[int] = None,
    ) -> None:
        self.worker = worker
        self.jid = jid
        self.start_pct = float(start_pct)
        self.end_pct = float(end_pct)
        self.prefix = prefix
        self.step_offset = step_offset
        self.total_override = total_override
        self._prev_hook = None

    def __enter__(self) -> "_StepProgressContext":
        import comfy.utils

        self._prev_hook = comfy.utils.PROGRESS_BAR_HOOK

        def _hook(value: int, total: int, preview: Any = None, node_id: Any = None, **kwargs: Any) -> None:
            if total and total > 0:
                frac = max(0.0, min(1.0, float(value) / float(total)))
                pct = int(round(self.start_pct + frac * (self.end_pct - self.start_pct)))
                shown_step = min(self.total_override or total, self.step_offset + int(value))
                shown_total = self.total_override or int(total)
                self.worker._update(self.jid, progress=pct, message=f"{self.prefix} • Step {shown_step}/{shown_total}")

        comfy.utils.set_progress_bar_global_hook(_hook)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            import comfy.utils

            comfy.utils.set_progress_bar_global_hook(self._prev_hook)
        except Exception:
            pass
        return False


class LocalGPUWorker:
    """Thread-safe single-GPU execution engine sharing VRAM cleanly between SDXL, ControlNet, and Wan 2.2 (14B / 5B)."""

    def __init__(self, start_worker_thread: bool = True) -> None:
        self._q: "queue.Queue[str]" = queue.Queue()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.job_order: List[str] = []
        self._lock = threading.Lock()
        self._cancelled_ids: Set[str] = set()
        self._active_job_id: Optional[str] = None
        self._loaded_mode: Optional[str] = None
        self._loaded_ckpt: Optional[str] = None
        self._sdxl: Optional[Tuple[Any, Any, Any]] = None
        self._controlnet: Any = None
        self._wan5b: Optional[Tuple[Any, Any, Any]] = None
        self._gpu_name: str = "Checking GPU..."
        self._thread: Optional[threading.Thread] = None
        if start_worker_thread:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _prune_terminal_history_locked(self) -> None:
        """Evict only finished jobs (done/error/cancelled) beyond MAX_JOB_HISTORY; never drop queued or running jobs."""
        terminal_ids = [
            jid for jid in self.job_order
            if jid in self.jobs
            and jid != self._active_job_id
            and self.jobs[jid].get("status") in ("done", "error", "cancelled")
        ]
        while len(terminal_ids) > MAX_JOB_HISTORY:
            evicted = terminal_ids.pop()
            if evicted in self.job_order:
                self.job_order.remove(evicted)
            self.jobs.pop(evicted, None)
            self._cancelled_ids.discard(evicted)

    def _sync_comfy_extra_paths(self) -> None:
        extra = resolve_extra_model_subdirs(get_extra_model_dir())
        if not extra["checkpoints"] and not extra["loras"] and not extra["upscale_models"]:
            return
        try:
            import folder_paths

            for cp in extra["checkpoints"]:
                folder_paths.add_model_folder_path("checkpoints", str(cp))
            for lp in extra["loras"]:
                folder_paths.add_model_folder_path("loras", str(lp))
            for up in extra["upscale_models"]:
                folder_paths.add_model_folder_path("upscale_models", str(up))
            if hasattr(folder_paths, "filename_list_cache"):
                folder_paths.filename_list_cache.clear()
        except Exception:
            pass

    def _is_cancelled(self, jid: str) -> bool:
        with self._lock:
            return jid in self._cancelled_ids

    def _check_cancelled(self, jid: str) -> None:
        if self._is_cancelled(jid):
            raise JobCancelledError("Stopped by user.")

    def _set_comfy_interrupt(self, flag: bool) -> None:
        try:
            import comfy.model_management as mm

            mm.interrupt_current_processing(flag)
        except Exception:
            pass

    def _release_job_blobs(self, jid: str) -> None:
        with self._lock:
            job = self.jobs.get(jid)
            if job and isinstance(job.get("spec"), dict):
                job["spec"].pop("source_image_b64", None)
                job["spec"].pop("control_image_b64", None)
                job["spec"].pop("remix_image_b64", None)
                job["spec"].pop("inpaint_mask_b64", None)

    def cancel_job(self, jid: Optional[str] = None) -> List[str]:
        need_interrupt = False
        affected: List[str] = []
        with self._lock:
            target_ids = [jid] if (jid and jid in self.jobs) else [
                j_id for j_id in self.job_order
                if j_id in self.jobs and self.jobs[j_id].get("status") in ("queued", "running")
            ]
            for tid in target_ids:
                job = self.jobs.get(tid)
                if not job:
                    continue
                st = job.get("status")
                if st == "queued":
                    self._cancelled_ids.add(tid)
                    job["status"] = "cancelled"
                    job["message"] = "Cancelled before starting."
                    if isinstance(job.get("spec"), dict):
                        job["spec"].pop("source_image_b64", None)
                        job["spec"].pop("control_image_b64", None)
                        job["spec"].pop("remix_image_b64", None)
                        job["spec"].pop("inpaint_mask_b64", None)
                    affected.append(tid)
                elif st == "running":
                    self._cancelled_ids.add(tid)
                    job["message"] = "Stopping current GPU step..."
                    need_interrupt = True
                    affected.append(tid)
            self._prune_terminal_history_locked()
        if need_interrupt:
            self._set_comfy_interrupt(True)
        return affected

    def get_gpu_info(self) -> Dict[str, Any]:
        models_dir = COMFY_DIR / "models"
        dwpose_dir = models_dir / "controlnet" / "preprocessors" / "dwpose"
        cn_ready = (
            (models_dir / "controlnet" / CONTROLNET_NAME).is_file()
            and (dwpose_dir / "yolox_l.onnx").is_file()
            and (dwpose_dir / "dw-ll_ucoco_384.onnx").is_file()
        )
        wan14b_ready = all([
            (models_dir / "diffusion_models" / WAN_14B_HIGH).is_file(),
            (models_dir / "diffusion_models" / WAN_14B_LOW).is_file(),
            (models_dir / "vae" / WAN_14B_VAE).is_file(),
            (models_dir / "loras" / WAN_14B_LORA_HIGH).is_file(),
            (models_dir / "loras" / WAN_14B_LORA_LOW).is_file(),
            (models_dir / "text_encoders" / WAN_CLIP).is_file(),
        ])
        wan5b_ready = all([
            (models_dir / "diffusion_models" / WAN_5B_UNET).is_file(),
            (models_dir / "vae" / WAN_5B_VAE).is_file(),
            (models_dir / "text_encoders" / WAN_CLIP).is_file(),
        ])
        avail_ckpts = list_checkpoints()
        default_ckpt = avail_ckpts[0] if avail_ckpts else DEFAULT_IMAGE_CKPT
        return {
            "gpu_name": self._gpu_name,
            "loaded_model": self._loaded_mode or "idle",
            "image_model": self._loaded_ckpt or default_ckpt,
            "video_model": WAN_14B_HIGH if wan14b_ready else WAN_5B_UNET,
            "controlnet_ready": cn_ready,
            "wan14b_ready": wan14b_ready,
            "wan5b_ready": wan5b_ready,
            "checkpoints": avail_ckpts,
            "loras": list_user_loras(),
            "upscalers": list_upscale_models(),
        }

    def enqueue_job(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        jid = uuid.uuid4().hex[:10]
        job = {
            "id": jid,
            "kind": job_spec["kind"],
            "status": "queued",
            "progress": 0,
            "message": "Queued on local GPU...",
            "remediation": "",
            "created_at": datetime.now().strftime("%H:%M:%S"),
            "started_ts": 0.0,
            "elapsed_sec": 0.0,
            "output_dir": job_spec["output_dir"],
            "raw_prompt": job_spec.get("raw_prompt", ""),
            "compiled_prompt": job_spec.get("compiled_prompt", ""),
            "outputs": [],
            "error": "",
            "spec": job_spec,
        }
        with self._lock:
            pending_count = sum(
                1 for j in self.jobs.values() if j.get("status") in ("queued", "running")
            )
            if pending_count >= MAX_PENDING_JOBS:
                raise QueueFullError(
                    f"GPU queue is full ({MAX_PENDING_JOBS} pending jobs). Wait for active jobs to finish or call /api/cancel-job."
                )
            self.jobs[jid] = job
            self.job_order.insert(0, jid)
            self._prune_terminal_history_locked()
        self._q.put(jid)
        return self._public_job(job)

    def list_jobs(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            return [self._public_job(self.jobs[jid], now=now) for jid in self.job_order if jid in self.jobs]

    def get_job(self, jid: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            job = self.jobs.get(jid)
            return self._public_job(job, now=now) if job else None

    def _public_job(self, job: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        out = {k: v for k, v in job.items() if k not in ("spec", "started_ts")}
        if job.get("status") == "running" and job.get("started_ts", 0.0) > 0:
            ts_now = now if now is not None else time.time()
            out["elapsed_sec"] = round(max(0.0, ts_now - float(job["started_ts"])), 1)
        return out

    def _update(self, jid: str, **kwargs: Any) -> None:
        with self._lock:
            if jid in self.jobs:
                self.jobs[jid].update(kwargs)

    def _unload_all(self) -> None:
        import comfy.model_management as mm
        import torch

        self._sdxl = None
        self._controlnet = None
        self._wan5b = None
        self._loaded_mode = None
        self._loaded_ckpt = None
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_sdxl(self, jid: str, ckpt_name: str = "") -> Tuple[Any, Any, Any, str]:
        self._sync_comfy_extra_paths()
        avail = list_checkpoints()
        if not avail:
            raise RuntimeError(
                "No SDXL checkpoint installed in engine/ComfyUI/models/checkpoints/. "
                "Run `scripts/download_models.py --pack image` or drop any .safetensors checkpoint into models/checkpoints/."
            )
        if ckpt_name and ckpt_name in avail:
            target = ckpt_name
        else:
            non_base = [c for c in avail if c != DEFAULT_IMAGE_CKPT]
            target = non_base[0] if non_base else avail[0]

        if self._loaded_mode == "sdxl" and self._sdxl is not None and self._loaded_ckpt == target:
            m, c, v = self._sdxl
            return m, c, v, target
        self._update(jid, message=f"Loading {target} into VRAM...", progress=6)
        self._unload_all()
        import nodes

        loader = nodes.CheckpointLoaderSimple()
        self._sdxl = loader.load_checkpoint(target)
        self._loaded_mode = "sdxl"
        self._loaded_ckpt = target
        m, c, v = self._sdxl
        return m, c, v, target

    def _ensure_controlnet(self, jid: str) -> Any:
        if self._controlnet is not None:
            return self._controlnet
        cn_path = COMFY_DIR / "models" / "controlnet" / CONTROLNET_NAME
        if not cn_path.is_file():
            raise RuntimeError(
                f"ControlNet model ({CONTROLNET_NAME}) is not installed. "
                "Run `scripts/download_models.py --pack controlnet`."
            )
        self._update(jid, message=f"Loading ControlNet Union SDXL ({CONTROLNET_NAME})...", progress=10)
        import nodes

        loader = nodes.ControlNetLoader()
        cn_out = loader.load_controlnet(CONTROLNET_NAME)
        self._controlnet = cn_out[0] if isinstance(cn_out, (tuple, list)) else cn_out
        return self._controlnet

    def _ensure_wan_5b(self, jid: str) -> Tuple[Any, Any, Any]:
        if self._loaded_mode == "wan5b" and self._wan5b is not None:
            return self._wan5b
        self._update(jid, message="Unloading previous models & loading Wan 2.2 5B video engine...", progress=10)
        self._unload_all()
        import nodes

        wan_model = nodes.UNETLoader().load_unet(WAN_5B_UNET, "default")[0]
        wan_model = _apply_sd3_shift(wan_model, shift=5.0)
        wan_clip = nodes.CLIPLoader().load_clip(WAN_CLIP, "wan", "default")[0]
        wan_vae = nodes.VAELoader().load_vae(WAN_5B_VAE)[0]
        self._wan5b = (wan_model, wan_clip, wan_vae)
        self._loaded_mode = "wan5b"
        return self._wan5b

    def _loop(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                self._gpu_name = torch.cuda.get_device_name(0)
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._gpu_name = "Apple Silicon (MPS)"
            else:
                self._gpu_name = "CPU Fallback"
        except Exception as exc:
            self._gpu_name = f"Init Error: {exc}"

        while True:
            jid = self._q.get()
            with self._lock:
                job_status = self.jobs[jid]["status"] if jid in self.jobs else "cancelled"
                spec = dict(self.jobs[jid]["spec"]) if jid in self.jobs else {}
            if self._is_cancelled(jid) or job_status == "cancelled":
                self._release_job_blobs(jid)
                self._q.task_done()
                continue
            self._active_job_id = jid
            t_start = time.time()
            self._update(jid, started_ts=t_start)
            self._set_comfy_interrupt(False)
            try:
                if spec["kind"] == "image":
                    self._run_image_job(jid, spec)
                elif spec["kind"] == "upscale":
                    self._run_upscale_job(jid, spec)
                elif spec["kind"] == "video":
                    self._run_video_job(jid, spec)
            except Exception as exc:
                elapsed = round(max(0.0, time.time() - t_start), 1)
                if isinstance(exc, JobCancelledError) or exc.__class__.__name__ == "InterruptProcessingException" or self._is_cancelled(jid):
                    self._set_comfy_interrupt(False)
                    try:
                        import comfy.model_management as mm
                        import torch

                        mm.soft_empty_cache()
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    self._update(jid, status="cancelled", elapsed_sec=elapsed, error="", remediation="", message=f"Stopped by user ({elapsed:.1f}s).")
                else:
                    info = classify_exception(exc)
                    self._update(
                        jid,
                        status="error",
                        elapsed_sec=elapsed,
                        error=info["code"],
                        remediation=info["remediation"],
                        message=f"{info['title']}: {info['message']}",
                    )
            finally:
                self._set_comfy_interrupt(False)
                self._release_job_blobs(jid)
                self._active_job_id = None
                with self._lock:
                    self._prune_terminal_history_locked()
                self._q.task_done()

    def _run_image_job(self, jid: str, spec: Dict[str, Any]) -> None:
        import numpy as np
        import torch
        from PIL import Image, ImageFilter
        from PIL.PngImagePlugin import PngInfo
        import nodes
        import preprocessors

        t0 = time.time()
        self._update(jid, status="running", progress=4, message="Preparing GPU image pipeline...")
        model, clip, vae, active_ckpt = self._ensure_sdxl(jid, str(spec.get("checkpoint", "") or ""))
        avail_loras = list_user_loras()
        lora_loader = nodes.LoraLoader()

        lora_name = str(spec.get("lora_name", "") or "").strip()
        lora_str = safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
        if lora_name and lora_name in avail_loras:
            self._update(jid, progress=8, message=f"Applying LoRA {lora_name} ({lora_str:.2f})...")
            model, clip = lora_loader.load_lora(model, clip, lora_name, lora_str, lora_str)

        lora2_name = str(spec.get("lora2_name", "") or "").strip()
        lora2_str = safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
        if lora2_name and lora2_name != lora_name and lora2_name in avail_loras:
            self._update(jid, progress=9, message=f"Stacking 2nd LoRA {lora2_name} ({lora2_str:.2f})...")
            model, clip = lora_loader.load_lora(model, clip, lora2_name, lora2_str, lora2_str)

        clip_enc = nodes.CLIPTextEncode()
        latent_gen = nodes.EmptyLatentImage()
        sampler = nodes.KSampler()
        decoder = nodes.VAEDecode()

        out_dir = Path(spec["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        count = int(spec["count"])
        w = int(spec["width"])
        h = int(spec["height"])
        steps = safe_int(spec.get("steps"), 24, 8, 60)
        cfg = safe_float(spec.get("cfg"), 6.0, 1.0, 15.0)
        sampler_key = str(spec.get("sampler_preset", "euler_a") or "euler_a")
        if sampler_key not in SAMPLER_PRESETS:
            sampler_key = "euler_a"
        sampler_name, scheduler_name, _sampler_label = SAMPLER_PRESETS[sampler_key]

        base_seed = safe_int(spec.get("seed"), 0, 0, 2_000_000_000)
        if base_seed <= 0:
            base_seed = int(time.time() * 1000) % 2_000_000_000
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = slugify(spec.get("cleaned_subject", "image"))

        remix_path = str(spec.get("remix_image_path", "") or "").strip()
        remix_b64 = str(spec.get("remix_image_b64", "") or "").strip()
        inpaint_mask_b64 = str(spec.get("inpaint_mask_b64", "") or "").strip()
        has_remix = bool(remix_path or remix_b64)
        has_inpaint = bool(has_remix and inpaint_mask_b64)
        default_dn = 0.85 if has_inpaint else 0.55
        denoise = safe_float(spec.get("denoise"), default_dn, 0.15, 1.0) if has_remix else 1.0

        outputs: List[Dict[str, Any]] = []
        with torch.inference_mode():
            pos_c = clip_enc.encode(clip, spec["compiled_prompt"])[0]
            neg_c = clip_enc.encode(clip, spec["negative_prompt"])[0]

            base_remix_latent = None
            remix_fitted = None
            comp_alpha_pil = None
            remix_label = ""
            if has_remix:
                remix_pil = load_pil_from_inputs(remix_path, remix_b64)
                if has_inpaint or bool(spec.get("preserve_source_dims", False)):
                    tw, th = remix_pil.width, remix_pil.height
                    if max(tw, th) > 2048:
                        scale_down = 2048.0 / float(max(tw, th))
                        tw = int(round(tw * scale_down))
                        th = int(round(th * scale_down))
                    w = max(256, int(round(tw / 8.0)) * 8)
                    h = max(256, int(round(th / 8.0)) * 8)
                    remix_fitted = remix_pil.resize((w, h), Image.Resampling.LANCZOS) if (remix_pil.size != (w, h)) else remix_pil.copy()
                else:
                    remix_fitted = preprocessors._smart_cover_rgb(remix_pil, w, h)

                remix_np = np.asarray(remix_fitted, dtype=np.float32) / 255.0
                remix_tensor = torch.from_numpy(remix_np).unsqueeze(0)

                if has_inpaint:
                    self._update(jid, progress=10, message=f"Preparing feathered Inpaint mask ({w}×{h}, denoise {denoise:.2f})...")
                    raw_mask_l = load_mask_pil_from_b64(inpaint_mask_b64)
                    if raw_mask_l.size != (w, h):
                        raw_mask_l = raw_mask_l.resize((w, h), Image.Resampling.BILINEAR)
                    if raw_mask_l.getextrema()[1] < 12:
                        raise ValueError("Inpaint mask is empty — paint over the area you want to repair or change first.")

                    latent_mask_pil = raw_mask_l.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(radius=6))
                    comp_alpha_pil = raw_mask_l.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(radius=5))
                    mask_np = np.asarray(latent_mask_pil, dtype=np.float32) / 255.0
                    mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)

                    if denoise >= 0.94:
                        base_remix_latent = nodes.VAEEncodeForInpaint().encode(vae, remix_tensor, mask_tensor, grow_mask_by=6)[0]
                        denoise = 1.0
                    else:
                        # In SDXL Euler/DPM schedules, sigma drops rapidly after the first 25% of steps.
                        # Smoothly neutralize masked RGB toward 0.5 above 0.55 strength and remap latent denoise
                        # so 0.75-0.90 genuinely redraws hands/faces/outfits while preserving local color harmony.
                        neutral_mix = max(0.0, min(0.92, (denoise - 0.55) / 0.40))
                        inpaint_rgb = remix_tensor.clone()
                        if neutral_mix > 0.0:
                            m3 = mask_tensor.unsqueeze(-1) * neutral_mix
                            inpaint_rgb = inpaint_rgb * (1.0 - m3) + 0.5 * m3
                        enc_lat = nodes.VAEEncode().encode(vae, inpaint_rgb)[0]
                        base_remix_latent = nodes.SetLatentNoiseMask().set_mask(enc_lat, mask_tensor)[0]
                        if denoise > 0.55:
                            denoise = min(1.0, 0.55 + (denoise - 0.55) * 1.15)
                    remix_label = f" [inpaint {safe_float(spec.get('denoise'), default_dn, 0.15, 1.0):.2f}]"
                else:
                    self._update(jid, progress=10, message=f"Encoding source image for Img2Img Remix (denoise {denoise:.2f})...")
                    base_remix_latent = nodes.VAEEncode().encode(vae, remix_tensor)[0]
                    remix_label = f" [remix {denoise:.2f}]"
                self._check_cancelled(jid)

            ctrl_path = str(spec.get("control_image_path", "") or "").strip()
            ctrl_b64 = str(spec.get("control_image_b64", "") or "").strip()
            ctrl_label = ""
            if ctrl_path or ctrl_b64:
                from comfy_extras import nodes_controlnet

                ctrl_mode = str(spec.get("control_mode", "pose")).lower()
                if ctrl_mode not in UNION_TYPE_MAP:
                    ctrl_mode = "pose"
                ctrl_strength = float(spec.get("control_strength", 0.80))
                ctrl_end_pct = float(spec.get("control_end_percent", 0.85))
                self._update(jid, progress=12, message=f"Extracting {ctrl_mode} map from reference image...")
                ref_pil = load_pil_from_inputs(ctrl_path, ctrl_b64)
                ctrl_pil, _meta = preprocessors.extract_control_image(ref_pil, ctrl_mode, w, h)
                ctrl_np = np.asarray(ctrl_pil, dtype=np.float32) / 255.0
                ctrl_tensor = torch.from_numpy(ctrl_np).unsqueeze(0)

                cn = self._ensure_controlnet(jid)
                union_type = UNION_TYPE_MAP[ctrl_mode]
                cn_out = nodes_controlnet.SetUnionControlNetType.execute(control_net=cn, type=union_type)
                cn_typed = cn_out[0] if isinstance(cn_out, (tuple, list)) else cn_out.result[0]
                cn_applied = nodes.ControlNetApplyAdvanced().apply_controlnet(
                    pos_c,
                    neg_c,
                    cn_typed,
                    ctrl_tensor,
                    strength=ctrl_strength,
                    start_percent=0.0,
                    end_percent=ctrl_end_pct,
                    vae=vae,
                )
                pos_c, neg_c = cn_applied[0], cn_applied[1]
                ctrl_label = f" [{ctrl_mode} {ctrl_strength:.2f}]"
                self._check_cancelled(jid)

            for i in range(count):
                self._check_cancelled(jid)
                seed_i = base_seed + i * 7919
                span_start = 14.0 + (float(i) / float(count)) * 82.0
                span_end = 14.0 + ((float(i) + 0.90) / float(count)) * 82.0
                step_prefix = f"Image {i + 1}/{count} ({w}×{h}){remix_label}{ctrl_label}"
                self._update(jid, progress=int(span_start), message=f"{step_prefix} • Starting...")

                if base_remix_latent is not None:
                    lat = {"samples": base_remix_latent["samples"].clone()}
                    if "noise_mask" in base_remix_latent:
                        lat["noise_mask"] = base_remix_latent["noise_mask"].clone()
                else:
                    lat = latent_gen.generate(w, h, 1)[0]

                with _StepProgressContext(self, jid, span_start, span_end, step_prefix):
                    smp = sampler.sample(
                        model=model,
                        seed=seed_i,
                        steps=steps,
                        cfg=cfg,
                        sampler_name=sampler_name,
                        scheduler=scheduler_name,
                        positive=pos_c,
                        negative=neg_c,
                        latent_image=lat,
                        denoise=denoise,
                    )[0]

                self._update(jid, progress=int(span_end) + 1, message=f"{step_prefix} • Decoding PNG...")
                dec = decoder.decode(vae, smp)[0]
                arr = (dec[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(arr)
                if comp_alpha_pil is not None and remix_fitted is not None:
                    img = Image.composite(img, remix_fitted, comp_alpha_pil)

                embed_recipe = bool(spec.get("embed_recipe", True))
                png_meta = None
                if embed_recipe:
                    recipe_payload = {
                        "prompt": spec.get("raw_prompt", ""),
                        "preset": spec.get("preset", "anime_illustration"),
                        "negative_prompt": spec.get("custom_negative_prompt", ""),
                        "aspect": spec.get("aspect", ""),
                        "seed": seed_i,
                        "steps": steps,
                        "cfg": cfg,
                        "sampler_preset": sampler_key,
                        "checkpoint": active_ckpt,
                        "lora_name": lora_name if lora_name in avail_loras else "",
                        "lora_strength": lora_str,
                        "lora2_name": lora2_name if (lora2_name != lora_name and lora2_name in avail_loras) else "",
                        "lora2_strength": lora2_str,
                        "denoise": round(denoise, 2),
                    }
                    png_meta = PngInfo()
                    png_meta.add_text(PNG_RECIPE_KEY, json.dumps(recipe_payload))

                fname = f"{stamp}_{slug}_{i + 1:02d}_s{seed_i}.png"
                fpath = out_dir / fname
                tmp_fpath = out_dir / f".tmp_{fname}"
                try:
                    if png_meta is not None:
                        img.save(tmp_fpath, format="PNG", pnginfo=png_meta)
                    else:
                        img.save(tmp_fpath, format="PNG")
                    os.replace(str(tmp_fpath), str(fpath))
                finally:
                    if tmp_fpath.exists():
                        tmp_fpath.unlink()
                outputs.append({
                    "kind": "image",
                    "filename": fname,
                    "path": str(fpath),
                    "seed": seed_i,
                    "width": w,
                    "height": h,
                })
                self._update(jid, outputs=list(outputs))

        elapsed = round(max(0.0, time.time() - t0), 1)
        self._update(
            jid,
            status="done",
            progress=100,
            elapsed_sec=elapsed,
            remediation="",
            message=f"Done! Generated {count} image(s) in {elapsed:.1f}s -> {out_dir}",
            outputs=outputs,
        )

    def _run_upscale_job(self, jid: str, spec: Dict[str, Any]) -> None:
        """One-click 2x crisp image upscaler (uses ESRGAN if installed + Tiled VAE SDXL/Illustrious Hi-Res detail pass)."""
        import numpy as np
        import torch
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        import nodes

        t0 = time.time()
        src_path = str(spec.get("source_image_path", "") or "").strip()
        src_b64 = str(spec.get("source_image_b64", "") or "").strip()
        src_pil = load_pil_from_inputs(src_path, src_b64)
        recipe = read_png_recipe(Path(src_path)) if (src_path and src_path.lower().endswith(".png")) else None

        scale = safe_float(spec.get("scale"), 2.0, 1.25, 4.0)
        raw_w = src_pil.width * scale
        raw_h = src_pil.height * scale
        max_edge = 3072 if max(src_pil.width, src_pil.height) >= 2000 else 2560
        if max(raw_w, raw_h) > max_edge:
            ratio = float(max_edge) / float(max(raw_w, raw_h))
            raw_w *= ratio
            raw_h *= ratio
        up_w = max(256, int(round(raw_w / 8.0)) * 8)
        up_h = max(256, int(round(raw_h / 8.0)) * 8)

        ckpt_hint = str(spec.get("checkpoint", "") or "").strip() or str((recipe or {}).get("checkpoint", "") or "")
        self._update(jid, status="running", progress=5, message=f"Preparing 2× Hi-Res Upscale ({src_pil.width}×{src_pil.height} -> {up_w}×{up_h})...")
        self._sync_comfy_extra_paths()
        model, clip, vae, active_ckpt = self._ensure_sdxl(jid, ckpt_hint)

        avail_loras = list_user_loras()
        lora_loader = nodes.LoraLoader()
        lora_name = str((recipe or {}).get("lora_name", "") or "")
        lora_str = safe_float((recipe or {}).get("lora_strength"), 0.80, 0.0, 1.5)
        if lora_name and lora_name in avail_loras:
            model, clip = lora_loader.load_lora(model, clip, lora_name, lora_str, lora_str)
        lora2_name = str((recipe or {}).get("lora2_name", "") or "")
        lora2_str = safe_float((recipe or {}).get("lora2_strength"), 0.70, 0.0, 1.5)
        if lora2_name and lora2_name != lora_name and lora2_name in avail_loras:
            model, clip = lora_loader.load_lora(model, clip, lora2_name, lora2_str, lora2_str)

        avail_upscalers = list_upscale_models()
        used_esrgan = ""
        with torch.inference_mode():
            if avail_upscalers:
                try:
                    from comfy_extras import nodes_upscale_model

                    used_esrgan = avail_upscalers[0]
                    self._update(jid, progress=10, message=f"Running neural upscaler ({used_esrgan})...")
                    src_np = np.asarray(src_pil, dtype=np.float32) / 255.0
                    src_tensor = torch.from_numpy(src_np).unsqueeze(0)
                    up_loader_out = nodes_upscale_model.UpscaleModelLoader.execute(used_esrgan)
                    up_model = up_loader_out[0] if isinstance(up_loader_out, (tuple, list)) else up_loader_out.result[0]
                    up_img_out = nodes_upscale_model.ImageUpscaleWithModel.execute(up_model, src_tensor)
                    up_tensor_raw = up_img_out[0] if isinstance(up_img_out, (tuple, list)) else up_img_out.result[0]
                    up_arr = (up_tensor_raw[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    del up_model, up_tensor_raw
                    pre_pil = Image.fromarray(up_arr)
                    upscaled_pil = pre_pil.resize((up_w, up_h), Image.Resampling.LANCZOS) if pre_pil.size != (up_w, up_h) else pre_pil
                except Exception:
                    used_esrgan = ""
                    upscaled_pil = src_pil.resize((up_w, up_h), Image.Resampling.LANCZOS)
            else:
                upscaled_pil = src_pil.resize((up_w, up_h), Image.Resampling.LANCZOS)

            self._check_cancelled(jid)
            default_dn = 0.22 if used_esrgan else 0.28
            denoise = safe_float(spec.get("denoise"), default_dn, 0.0, 0.60)
            steps = safe_int(spec.get("steps"), 12, 6, 30)
            seed = safe_int(spec.get("seed") or (recipe or {}).get("seed"), 0, 0, 2_000_000_000)
            if seed <= 0:
                seed = int(time.time() * 1000) % 2_000_000_000

            if denoise > 0.02:
                rec_prompt = str((recipe or {}).get("prompt", "") or "").strip()
                rec_preset = str((recipe or {}).get("preset", "anime_illustration") or "anime_illustration")
                if rec_prompt:
                    parsed = parse_natural_request(rec_prompt, rec_preset)
                    compiled_pos = parsed["compiled_prompt"]
                    compiled_neg = str((recipe or {}).get("negative_prompt", "") or "").strip() or parsed["default_negative"]
                else:
                    compiled_pos = "masterpiece, best quality, absurdres, highres, ultra-detailed, crisp clean linework, sharp focus"
                    compiled_neg = "lowres, blurry, jpeg artifacts, worst quality, oversmoothed, watermark, text"

                clip_enc = nodes.CLIPTextEncode()
                pos_c = clip_enc.encode(clip, compiled_pos)[0]
                neg_c = clip_enc.encode(clip, compiled_neg)[0]

                self._update(jid, progress=15, message=f"Tiled VAE encoding ({up_w}×{up_h})...")
                up_np = np.asarray(upscaled_pil, dtype=np.float32) / 255.0
                up_tensor = torch.from_numpy(up_np).unsqueeze(0)
                lat = nodes.VAEEncodeTiled().encode(vae, up_tensor, 512, 64)[0]
                self._check_cancelled(jid)

                prefix = f"2× Hi-Res Refine ({up_w}×{up_h})"
                with _StepProgressContext(self, jid, 20.0, 88.0, prefix):
                    smp = nodes.KSampler().sample(
                        model=model,
                        seed=seed,
                        steps=steps,
                        cfg=5.5,
                        sampler_name="dpmpp_2m",
                        scheduler="karras",
                        positive=pos_c,
                        negative=neg_c,
                        latent_image=lat,
                        denoise=denoise,
                    )[0]
                self._check_cancelled(jid)
                self._update(jid, progress=92, message=f"Tiled VAE decoding ({up_w}×{up_h})...")
                dec = nodes.VAEDecodeTiled().decode(vae, smp, 512, 64)[0]
                final_arr = (dec[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                final_img = Image.fromarray(final_arr)
            else:
                final_img = upscaled_pil

        out_dir = Path(spec["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        base_stem = Path(src_path).stem if src_path else f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_upscaled"
        clean_stem = base_stem[:48]
        fname = f"{clean_stem}_2x_{up_w}x{up_h}.png"
        fpath = out_dir / fname
        if fpath.exists():
            fname = f"{clean_stem}_2x_{up_w}x{up_h}_{datetime.now().strftime('%H%M%S')}.png"
            fpath = out_dir / fname

        embed_recipe = bool(spec.get("embed_recipe", True))
        png_meta = None
        if embed_recipe:
            up_recipe = dict(recipe) if recipe else {"prompt": "", "checkpoint": active_ckpt}
            up_recipe["upscaled_to"] = f"{up_w}x{up_h}"
            png_meta = PngInfo()
            png_meta.add_text(PNG_RECIPE_KEY, json.dumps(up_recipe))

        tmp_fpath = out_dir / f".tmp_{fname}"
        try:
            if png_meta is not None:
                final_img.save(tmp_fpath, format="PNG", pnginfo=png_meta)
            else:
                final_img.save(tmp_fpath, format="PNG")
            os.replace(str(tmp_fpath), str(fpath))
        finally:
            if tmp_fpath.exists():
                tmp_fpath.unlink()

        elapsed = round(max(0.0, time.time() - t0), 1)
        method_tag = f"{used_esrgan} + Tiled Hi-Res" if used_esrgan else "Tiled Hi-Res Detail Pass"
        out_item = {
            "kind": "image",
            "filename": fname,
            "path": str(fpath),
            "seed": seed,
            "width": up_w,
            "height": up_h,
        }
        self._update(
            jid,
            status="done",
            progress=100,
            elapsed_sec=elapsed,
            remediation="",
            message=f"Upscaled to {up_w}×{up_h} ({method_tag}) in {elapsed:.1f}s -> {fname}",
            outputs=[out_item],
        )

    def _run_video_job(self, jid: str, spec: Dict[str, Any]) -> None:
        import av
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        t0 = time.time()
        self._update(jid, status="running", progress=4, message="Preparing video generation...")
        out_dir = Path(spec["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        frames = snap_wan_frames(spec.get("frames", 81), default=81)
        fps = safe_int(spec.get("fps"), 16, 8, 30)
        segments = safe_int(spec.get("segments"), 1, 1, 12)
        seed = safe_int(spec.get("seed"), 0, 0, 2_000_000_000)
        if seed <= 0:
            seed = int(time.time() * 1000) % 2_000_000_000

        extend_path = str(spec.get("extend_video_path", "") or "").strip()
        all_frames: List[Any] = []
        if extend_path:
            self._update(jid, progress=6, message=f"Extracting last frame from {Path(extend_path).name}...")
            existing_frames, orig_fps = read_video_frames_rgb(extend_path)
            if not spec.get("fps"):
                fps = orig_fps
            src_h, src_w = existing_frames[-1].shape[:2]
            if src_w * src_h > 832 * 480 or (src_w % 16 != 0) or (src_h % 16 != 0):
                w, h = (480, 832) if src_h > src_w else (832, 480)
                existing_frames = [cv2.resize(frm, (w, h), interpolation=cv2.INTER_AREA) for frm in existing_frames]
            else:
                w, h = src_w, src_h
            all_frames.extend(existing_frames)
            pil_fit = Image.fromarray(existing_frames[-1], mode="RGB")
        else:
            pil_in = load_pil_from_inputs(
                str(spec.get("source_image_path", "") or ""),
                str(spec.get("source_image_b64", "") or ""),
            )
            src_w, src_h = pil_in.size
            orientation = str(spec.get("orientation", "auto")).lower()
            if orientation == "portrait" or (orientation == "auto" and src_h > src_w):
                w, h = 480, 832
            else:
                w, h = 832, 480

            target_ar = float(w) / float(h)
            src_ar = float(src_w) / float(max(1, src_h))
            if src_ar > target_ar:
                new_w = int(round(src_h * target_ar))
                left = (src_w - new_w) // 2
                pil_fit = pil_in.crop((left, 0, left + new_w, src_h)).resize((w, h), Image.Resampling.LANCZOS)
            else:
                new_h = int(round(src_w / target_ar))
                top = max(0, int((src_h - new_h) * 0.22))
                pil_fit = pil_in.crop((0, top, src_w, min(src_h, top + new_h))).resize((w, h), Image.Resampling.LANCZOS)

        arr_in = np.asarray(pil_fit, dtype=np.float32) / 255.0
        start_tensor = torch.from_numpy(arr_in).unsqueeze(0)

        raw_motion = spec.get("motion_prompt", "").strip() or (
            "Smooth fluid natural animation, hair and clothing moving smoothly, "
            "subtle breathing and natural lighting shimmer, steady camera."
        )
        beats = [b.strip() for b in raw_motion.split("||") if b.strip()] or [raw_motion]
        default_vid_neg = "blurry, static, frozen frame, text, watermark, distorted face, deformed anatomy, flickering, messy artifacts"
        vid_neg = str(spec.get("negative_prompt", "") or "").strip() or default_vid_neg

        gpu_info = self.get_gpu_info()
        wan14b_ready = gpu_info.get("wan14b_ready", False)
        wan5b_ready = gpu_info.get("wan5b_ready", False)
        req_engine = str(spec.get("video_engine", "auto")).lower()
        if req_engine == "auto":
            req_engine = "wan_14b" if wan14b_ready else "wan_5b"
        elif req_engine == "wan_14b" and not wan14b_ready:
            req_engine = "wan_5b"
        if req_engine == "wan_5b" and not wan5b_ready:
            raise RuntimeError("No Wan 2.2 video models installed. Run `scripts/download_models.py --pack video-14b` (or `--pack video-5b`).")

        engine_tag = "wan14b" if req_engine == "wan_14b" else "wan5b"
        for seg_idx in range(segments):
            self._check_cancelled(jid)
            beat_prompt = beats[min(seg_idx, len(beats) - 1)]
            seg_seed = seed + seg_idx * 7919
            seg_lo = 8.0 + (float(seg_idx) / float(segments)) * 84.0
            seg_hi = 8.0 + (float(seg_idx + 1) / float(segments)) * 84.0
            seg_label = f"Seg {seg_idx + 1}/{segments}" if segments > 1 else "Video"
            if req_engine == "wan_14b":
                seg_np, engine_tag = self._run_wan_14b(
                    jid, start_tensor, beat_prompt, vid_neg, w, h, frames, seg_seed, spec, seg_lo, seg_hi, seg_label
                )
            else:
                seg_np, engine_tag = self._run_wan_5b(
                    jid, start_tensor, beat_prompt, vid_neg, w, h, frames, seg_seed, spec, seg_lo, seg_hi, seg_label
                )

            if seg_np.ndim == 5:
                seg_np = seg_np[0]
            if not all_frames:
                all_frames.extend([seg_np[k] for k in range(seg_np.shape[0])])
            else:
                all_frames.extend([seg_np[k] for k in range(1, seg_np.shape[0])])

            last_arr = seg_np[-1].astype(np.float32) / 255.0
            start_tensor = torch.from_numpy(last_arr).unsqueeze(0)

        self._check_cancelled(jid)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = slugify(beats[0][:28])
        ext_tag = "_ext" if extend_path else (f"_x{segments}" if segments > 1 else "")
        fname = f"{stamp}_{engine_tag}{ext_tag}_{slug}_s{seed}.mp4"
        mp4_path = out_dir / fname
        tmp_mp4_path = out_dir / f".tmp_{fname}"

        self._update(jid, progress=95, message=f"Encoding {len(all_frames)} frames ({len(all_frames)/fps:.1f}s @ {fps}fps) to H.264 MP4...")
        try:
            container = av.open(str(tmp_mp4_path), mode="w")
            try:
                stream = container.add_stream("libx264", rate=fps)
                stream.width = int(all_frames[0].shape[1])
                stream.height = int(all_frames[0].shape[0])
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "20", "preset": "fast"}
                for frm in all_frames:
                    vf = av.VideoFrame.from_ndarray(frm, format="rgb24")
                    for pkt in stream.encode(vf):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)
            finally:
                container.close()
            os.replace(str(tmp_mp4_path), str(mp4_path))
        finally:
            if tmp_mp4_path.exists():
                tmp_mp4_path.unlink()

        elapsed = round(max(0.0, time.time() - t0), 1)
        total_sec = len(all_frames) / float(fps)
        out_item = {
            "kind": "video",
            "filename": fname,
            "path": str(mp4_path),
            "seed": seed,
            "width": w,
            "height": h,
        }
        self._update(
            jid,
            status="done",
            progress=100,
            elapsed_sec=elapsed,
            remediation="",
            message=f"Video ready ({engine_tag}, {len(all_frames)}f / {total_sec:.1f}s @ {fps}fps) in {elapsed:.1f}s -> {mp4_path.name}",
            outputs=[out_item],
        )

    def _run_wan_5b(
        self,
        jid: str,
        start_tensor: Any,
        motion_prompt: str,
        vid_neg: str,
        w: int,
        h: int,
        frames: int,
        seed: int,
        spec: Dict[str, Any],
        pct_lo: float,
        pct_hi: float,
        seg_label: str,
    ) -> Tuple[Any, str]:
        import numpy as np
        import torch
        import nodes
        from comfy_extras import nodes_wan

        span = pct_hi - pct_lo
        self._sync_comfy_extra_paths()
        wan_model, wan_clip, wan_vae = self._ensure_wan_5b(jid)
        avail_loras = list_user_loras()
        lora_only = nodes.LoraLoaderModelOnly()

        lora_name = str(spec.get("lora_name", "") or "").strip()
        if lora_name and lora_name in avail_loras:
            lora_str = safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
            wan_model = lora_only.load_lora_model_only(wan_model, lora_name, lora_str)[0]

        lora2_name = str(spec.get("lora2_name", "") or "").strip()
        if lora2_name and lora2_name != lora_name and lora2_name in avail_loras:
            lora2_str = safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
            wan_model = lora_only.load_lora_model_only(wan_model, lora2_name, lora2_str)[0]

        clip_enc = nodes.CLIPTextEncode()
        sampler = nodes.KSampler()
        vae_dec = nodes.VAEDecode()

        self._update(jid, progress=int(pct_lo + span * 0.10), message=f"{seg_label} • Wan 5B ({frames}f @ {w}×{h}): encoding...")
        with torch.inference_mode():
            v_pos = clip_enc.encode(wan_clip, motion_prompt)[0]
            v_neg = clip_enc.encode(wan_clip, vid_neg)[0]
            lat_out = nodes_wan.Wan22ImageToVideoLatent.execute(
                vae=wan_vae,
                width=w,
                height=h,
                length=frames,
                batch_size=1,
                start_image=start_tensor,
            )
            v_lat = lat_out[0] if isinstance(lat_out, (tuple, list)) else lat_out.result[0]
            self._check_cancelled(jid)
            with _StepProgressContext(
                self, jid, pct_lo + span * 0.14, pct_lo + span * 0.90, f"{seg_label} • Wan 5B ({frames}f)"
            ):
                v_smp = sampler.sample(
                    model=wan_model,
                    seed=seed,
                    steps=20,
                    cfg=5.0,
                    sampler_name="uni_pc",
                    scheduler="simple",
                    positive=v_pos,
                    negative=v_neg,
                    latent_image=v_lat,
                    denoise=1.0,
                )[0]
            self._check_cancelled(jid)
            self._update(jid, progress=int(pct_lo + span * 0.93), message=f"{seg_label} • Decoding Wan 5B frames...")
            v_dec = vae_dec.decode(wan_vae, v_smp)[0]
            frames_np = (v_dec.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return frames_np, "wan5b"

    def _run_wan_14b(
        self,
        jid: str,
        start_tensor: Any,
        motion_prompt: str,
        vid_neg: str,
        w: int,
        h: int,
        frames: int,
        seed: int,
        spec: Dict[str, Any],
        pct_lo: float,
        pct_hi: float,
        seg_label: str,
    ) -> Tuple[Any, str]:
        import numpy as np
        import torch
        import comfy.model_management as mm
        import nodes
        from comfy_extras import nodes_wan

        span = pct_hi - pct_lo
        self._sync_comfy_extra_paths()
        total_steps = 8 if safe_int(spec.get("quality_steps"), 4, 4, 12) >= 8 else 4
        half_steps = total_steps // 2
        avail_loras = list_user_loras()

        user_lora = str(spec.get("lora_name", "") or "").strip()
        user_lora_str = safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
        has_user_lora = bool(user_lora and user_lora in avail_loras)
        high_lora1, low_lora1, paired1 = (
            resolve_wan14b_lora_pair(user_lora, avail_loras) if has_user_lora else ("", "", False)
        )

        user_lora2 = str(spec.get("lora2_name", "") or "").strip()
        user_lora2_str = safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
        has_user_lora2 = bool(
            user_lora2 and user_lora2 in avail_loras and user_lora2 not in {user_lora, high_lora1, low_lora1}
        )
        high_lora2, low_lora2, _paired2 = (
            resolve_wan14b_lora_pair(user_lora2, avail_loras) if has_user_lora2 else ("", "", False)
        )

        self._update(jid, progress=int(pct_lo), message=f"{seg_label} • Wan 14B: Encoding text & first frame...")
        self._unload_all()

        with torch.inference_mode():
            wan_clip = nodes.CLIPLoader().load_clip(WAN_CLIP, "wan", "default")[0]
            wan_vae = nodes.VAELoader().load_vae(WAN_14B_VAE)[0]
            clip_enc = nodes.CLIPTextEncode()
            v_pos = clip_enc.encode(wan_clip, motion_prompt)[0]
            v_neg = clip_enc.encode(wan_clip, vid_neg)[0]
            i2v_out = nodes_wan.WanImageToVideo.execute(
                positive=v_pos,
                negative=v_neg,
                vae=wan_vae,
                width=w,
                height=h,
                length=frames,
                batch_size=1,
                start_image=start_tensor,
            )
            res = i2v_out if isinstance(i2v_out, (tuple, list)) else i2v_out.result
            pos_c, neg_c, latent = res[0], res[1], res[2]

            del wan_clip, wan_vae
            mm.unload_all_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            adv_sampler = nodes.KSamplerAdvanced()
            lora_only = nodes.LoraLoaderModelOnly()
            unet_loader = nodes.UNETLoader()

            self._check_cancelled(jid)
            pair_note = f" + paired {high_lora1}" if paired1 else (f" + {high_lora1}" if has_user_lora else "")
            s1_prefix = f"{seg_label} • Wan 14B Stage 1/2 (High-Noise{pair_note})"
            self._update(jid, progress=int(pct_lo + span * 0.12), message=f"{s1_prefix} • Loading expert...")
            high_m = unet_loader.load_unet(WAN_14B_HIGH, "default")[0]
            high_m = _apply_sd3_shift(high_m, shift=5.0)
            high_m = lora_only.load_lora_model_only(high_m, WAN_14B_LORA_HIGH, 1.0)[0]
            if has_user_lora:
                high_m = lora_only.load_lora_model_only(high_m, high_lora1, user_lora_str)[0]
            if has_user_lora2:
                high_m = lora_only.load_lora_model_only(high_m, high_lora2, user_lora2_str)[0]

            with _StepProgressContext(
                self,
                jid,
                pct_lo + span * 0.18,
                pct_lo + span * 0.48,
                s1_prefix,
                step_offset=0,
                total_override=total_steps,
            ):
                s1_lat = adv_sampler.sample(
                    model=high_m,
                    add_noise="enable",
                    noise_seed=seed,
                    steps=total_steps,
                    cfg=1.0,
                    sampler_name="euler",
                    scheduler="simple",
                    positive=pos_c,
                    negative=neg_c,
                    latent_image=latent,
                    start_at_step=0,
                    end_at_step=half_steps,
                    return_with_leftover_noise="enable",
                )[0]

            del high_m
            mm.unload_all_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._check_cancelled(jid)
            low_note = f" + paired {low_lora1}" if paired1 else (f" + {low_lora1}" if has_user_lora else "")
            s2_prefix = f"{seg_label} • Wan 14B Stage 2/2 (Detail Polish{low_note})"
            self._update(jid, progress=int(pct_lo + span * 0.52), message=f"{s2_prefix} • Loading expert...")
            low_m = unet_loader.load_unet(WAN_14B_LOW, "default")[0]
            low_m = _apply_sd3_shift(low_m, shift=5.0)
            low_m = lora_only.load_lora_model_only(low_m, WAN_14B_LORA_LOW, 1.0)[0]
            if has_user_lora:
                low_m = lora_only.load_lora_model_only(low_m, low_lora1, user_lora_str)[0]
            if has_user_lora2:
                low_m = lora_only.load_lora_model_only(low_m, low_lora2, user_lora2_str)[0]

            with _StepProgressContext(
                self,
                jid,
                pct_lo + span * 0.58,
                pct_lo + span * 0.88,
                s2_prefix,
                step_offset=half_steps,
                total_override=total_steps,
            ):
                s2_lat = adv_sampler.sample(
                    model=low_m,
                    add_noise="disable",
                    noise_seed=seed,
                    steps=total_steps,
                    cfg=1.0,
                    sampler_name="euler",
                    scheduler="simple",
                    positive=pos_c,
                    negative=neg_c,
                    latent_image=s1_lat,
                    start_at_step=half_steps,
                    end_at_step=total_steps,
                    return_with_leftover_noise="disable",
                )[0]

            del low_m
            mm.unload_all_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._check_cancelled(jid)
            self._update(jid, progress=int(pct_lo + span * 0.92), message=f"{seg_label} • Decoding {frames} video frames ({w}×{h})...")
            wan_vae = nodes.VAELoader().load_vae(WAN_14B_VAE)[0]
            v_dec = nodes.VAEDecode().decode(wan_vae, s2_lat)[0]
            frames_np = (v_dec.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            del wan_vae
            mm.unload_all_models()
            mm.soft_empty_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return frames_np, "wan14b"


_WORKER_LOCK = threading.Lock()
_WORKER: Optional[LocalGPUWorker] = None


def get_worker() -> LocalGPUWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = LocalGPUWorker()
        return _WORKER
