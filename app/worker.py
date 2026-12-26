"""
Single-GPU execution coordinator for Graphless:
owns the job queue, terminal history eviction, mid-step cancellation, ComfyUI progress hooks,
and centralized VRAM model lifecycle caching (`sdxl`, `controlnet`, `wan5b`), delegating media I/O
to `media_io.py` and inference execution to `pipelines_image.py` and `pipelines_video.py`.
"""
import gc
import queue
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from config import (
    COMFY_DIR,
    CONTROLNET_NAME,
    DEFAULT_IMAGE_CKPT,
    MAX_JOB_HISTORY,
    MAX_PENDING_JOBS,
    STUDIO_DIR,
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
)
from diagnostics import classify_exception
from media_io import (
    extract_last_frame_pil,
    load_mask_pil_from_b64,
    load_pil_from_inputs,
    read_png_recipe,
    read_video_frames_rgb,
)

__all__ = [
    "JobCancelledError",
    "LocalGPUWorker",
    "QueueFullError",
    "StepProgressContext",
    "extract_last_frame_pil",
    "get_worker",
    "load_mask_pil_from_b64",
    "load_pil_from_inputs",
    "read_png_recipe",
    "read_video_frames_rgb",
]

for _p in (str(COMFY_DIR), str(STUDIO_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


class JobCancelledError(Exception):
    """Raised when the user stops a queued or active GPU job."""


class QueueFullError(Exception):
    """Raised when pending GPU jobs exceed MAX_PENDING_JOBS."""


class StepProgressContext:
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

    def __enter__(self) -> "StepProgressContext":
        import comfy.utils

        self._prev_hook = comfy.utils.PROGRESS_BAR_HOOK

        def _hook(value: int, total: int, preview: Any = None, node_id: Any = None, **kwargs: Any) -> None:
            if total and total > 0:
                frac = max(0.0, min(1.0, float(value) / float(total)))
                pct = int(round(self.start_pct + frac * (self.end_pct - self.start_pct)))
                shown_step = min(self.total_override or total, self.step_offset + int(value))
                shown_total = self.total_override or int(total)
                self.worker.update_job(self.jid, progress=pct, message=f"{self.prefix} • Step {shown_step}/{shown_total}")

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

    def step_progress(
        self,
        jid: str,
        start_pct: float,
        end_pct: float,
        prefix: str,
        step_offset: int = 0,
        total_override: Optional[int] = None,
    ) -> StepProgressContext:
        return StepProgressContext(
            self,
            jid,
            start_pct,
            end_pct,
            prefix,
            step_offset=step_offset,
            total_override=total_override,
        )

    def _prune_terminal_history_locked(self) -> None:
        """Evict only finished jobs (done/error/cancelled) beyond MAX_JOB_HISTORY; never drop queued or running jobs."""
        terminal_ids = [
            jid
            for jid in self.job_order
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

    def sync_comfy_extra_paths(self) -> None:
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

    def is_cancelled(self, jid: str) -> bool:
        with self._lock:
            return jid in self._cancelled_ids

    def check_cancelled(self, jid: str) -> None:
        if self.is_cancelled(jid):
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
            target_ids = (
                [jid]
                if (jid and jid in self.jobs)
                else [
                    j_id
                    for j_id in self.job_order
                    if j_id in self.jobs and self.jobs[j_id].get("status") in ("queued", "running")
                ]
            )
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
            pending_count = sum(1 for j in self.jobs.values() if j.get("status") in ("queued", "running"))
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

    def update_job(self, jid: str, **kwargs: Any) -> None:
        with self._lock:
            if jid in self.jobs:
                self.jobs[jid].update(kwargs)

    _update = update_job
    _is_cancelled = is_cancelled
    _check_cancelled = check_cancelled
    _sync_comfy_extra_paths = sync_comfy_extra_paths

    def unload_all(self) -> None:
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

    _unload_all = unload_all

    def ensure_sdxl(self, jid: str, ckpt_name: str = "") -> Tuple[Any, Any, Any, str, bool]:
        self.sync_comfy_extra_paths()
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
            return m, c, v, target, False
        self.update_job(jid, message=f"Loading {target} into VRAM...", progress=6)
        self.unload_all()
        import nodes

        loader = nodes.CheckpointLoaderSimple()
        self._sdxl = loader.load_checkpoint(target)
        self._loaded_mode = "sdxl"
        self._loaded_ckpt = target
        m, c, v = self._sdxl
        return m, c, v, target, True

    def ensure_controlnet(self, jid: str) -> Any:
        if self._controlnet is not None:
            return self._controlnet
        cn_path = COMFY_DIR / "models" / "controlnet" / CONTROLNET_NAME
        if not cn_path.is_file():
            raise RuntimeError(
                f"ControlNet model ({CONTROLNET_NAME}) is not installed. "
                "Run `scripts/download_models.py --pack controlnet`."
            )
        self.update_job(jid, message=f"Loading ControlNet Union SDXL ({CONTROLNET_NAME})...", progress=10)
        import nodes

        loader = nodes.ControlNetLoader()
        cn_out = loader.load_controlnet(CONTROLNET_NAME)
        self._controlnet = cn_out[0] if isinstance(cn_out, (tuple, list)) else cn_out
        return self._controlnet

    def ensure_wan_5b(self, jid: str) -> Tuple[Any, Any, Any]:
        from pipelines_video import apply_sd3_shift

        if self._loaded_mode == "wan5b" and self._wan5b is not None:
            return self._wan5b
        self.update_job(jid, message="Unloading previous models & loading Wan 2.2 5B video engine...", progress=10)
        self.unload_all()
        import nodes

        wan_model = nodes.UNETLoader().load_unet(WAN_5B_UNET, "default")[0]
        wan_model = apply_sd3_shift(wan_model, shift=5.0)
        wan_clip = nodes.CLIPLoader().load_clip(WAN_CLIP, "wan", "default")[0]
        wan_vae = nodes.VAELoader().load_vae(WAN_5B_VAE)[0]
        self._wan5b = (wan_model, wan_clip, wan_vae)
        self._loaded_mode = "wan5b"
        return self._wan5b

    def _loop(self) -> None:
        from pipelines_image import run_image_pipeline, run_upscale_pipeline
        from pipelines_video import run_video_pipeline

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
            if self.is_cancelled(jid) or job_status == "cancelled":
                self._release_job_blobs(jid)
                self._q.task_done()
                continue
            self._active_job_id = jid
            t_start = time.time()
            self.update_job(jid, started_ts=t_start)
            self._set_comfy_interrupt(False)
            try:
                if spec["kind"] == "image":
                    run_image_pipeline(self, jid, spec)
                elif spec["kind"] == "upscale":
                    run_upscale_pipeline(self, jid, spec)
                elif spec["kind"] == "video":
                    run_video_pipeline(self, jid, spec)
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                elapsed = round(max(0.0, time.time() - t_start), 1)
                if (
                    isinstance(exc, JobCancelledError)
                    or exc.__class__.__name__ == "InterruptProcessingException"
                    or self.is_cancelled(jid)
                ):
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
                    self.update_job(
                        jid,
                        status="cancelled",
                        elapsed_sec=elapsed,
                        error="",
                        remediation="",
                        message=f"Stopped by user ({elapsed:.1f}s).",
                    )
                else:
                    info = classify_exception(exc)
                    self.update_job(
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


_WORKER_LOCK = threading.Lock()
_WORKER: Optional[LocalGPUWorker] = None


def get_worker() -> LocalGPUWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = LocalGPUWorker()
        return _WORKER
