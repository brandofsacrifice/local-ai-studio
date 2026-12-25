"""
Free & Local AI Studio — Natural-Language Image, ControlNet Pose, Img2Img Remix & Wan 2.2 Video Web UI.
- Natural-language prompt parsing (batch count, aspect ratio, style presets, checkpoints & dual stacked LoRAs)
- ControlNet Union SDXL Pose / 3D Depth / Edge referencing with offline-first CPU preprocessors (0 GPU VRAM)
- Optional Img2Img / Remix mode + Pro Sampler/Steps/CFG controls + embedded PNG recipe metadata (1-click Reuse)
- Dual Wan 2.2 Video engine (14B I2V FP8 + LightX2V 4/8-step Experts and 5B TI2V fallback) with per-step progress
- Auto-pairing for split Wan 2.2 14B High-Noise / Low-Noise Motion LoRAs
- Auto-chain multi-segment long video stitching + 1-click Extend Video + custom Output Folder picker
- Localhost security hardening (DNS-rebinding Host guard, CSRF Origin/Sec-Fetch-Site/JSON guard, CSP, output confinement)
"""
import argparse
import base64
import errno
import gc
import io
import json
import mimetypes
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

STUDIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_DIR.parent
COMFY_DIR = REPO_ROOT / "engine" / "ComfyUI"
SCRIPTS_DIR = REPO_ROOT / "scripts"
SETTINGS_PATH = Path(os.environ.get("STUDIO_SETTINGS_PATH", str(STUDIO_DIR / "settings.json")))
DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "LocalAIStudio"
FALLBACK_OUTPUT_DIR = Path.home() / "LocalAIStudio"
LOCAL_FALLBACK_DIR = REPO_ROOT / "outputs"

MAX_JSON_BODY_BYTES = 64 * 1024 * 1024  # 64 MB cap for JSON + base64 image payloads
MAX_DECODED_IMAGE_PIXELS = 64_000_000   # 64 MP decompression-bomb guard
STREAM_CHUNK_BYTES = 64 * 1024          # 64 KB HTTP media streaming chunks
MAX_JOB_HISTORY = 30
PNG_RECIPE_KEY = "local_ai_studio_recipe"

DEFAULT_IMAGE_CKPT = "sd_xl_base_1.0.safetensors"
CONTROLNET_NAME = "controlnet-union-sdxl-promax.safetensors"
UNION_TYPE_MAP: Dict[str, str] = {
    "pose": "openpose",
    "depth": "depth",
    "edges": "canny/lineart/anime_lineart/mlsd",
}
SAMPLER_PRESETS: Dict[str, Tuple[str, str, str]] = {
    "euler_a": ("euler_ancestral", "normal", "Euler Ancestral (Fast & Creative — Default)"),
    "dpmpp_2m_sde_karras": ("dpmpp_2m_sde", "karras", "DPM++ 2M SDE Karras (Rich Detail & Lighting)"),
    "dpmpp_2m_karras": ("dpmpp_2m", "karras", "DPM++ 2M Karras (Crisp & Clean Lines)"),
    "euler_simple": ("euler", "simple", "Euler Simple (Smooth)"),
    "uni_pc": ("uni_pc", "simple", "UniPC (Fast Convergence)"),
}
WAN_5B_UNET = "wan2.2_ti2v_5B_fp16.safetensors"
WAN_5B_VAE = "wan2.2_vae.safetensors"
WAN_14B_HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN_14B_LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
WAN_14B_VAE = "wan_2.1_vae.safetensors"
WAN_14B_LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
WAN_14B_LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
WAN_CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"

HTML_CSP = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

sys.path.insert(0, str(STUDIO_DIR))
sys.path.insert(0, str(COMFY_DIR))

import preprocessors

PRESETS: Dict[str, Dict[str, str]] = {
    "anime_illustration": {
        "label": "Anime Illustration (SDXL / Illustrious)",
        "prefix": "masterpiece, best quality, newest, absurdres, highres, vibrant anime illustration, glossy cel shading, expressive eyes, detailed outfit, ",
        "negative": "lowres, worst quality, bad quality, bad anatomy, bad hands, extra fingers, deformed, blurry, watermark, signature, text, username, ugly, jpeg artifacts, monochrome",
    },
    "hero_portrait": {
        "label": "Fantasy Heroine Portrait (Cinematic)",
        "prefix": "masterpiece, best quality, newest, absurdres, highres, glossy anime cel shading, dramatic rim lighting, dynamic portrait, 1girl, solo, intricate fantasy attire, vibrant atmosphere, ",
        "negative": "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, 3d, realistic, multiple girls, chibi",
    },
    "scenery": {
        "label": "Anime Scenery / Stage",
        "prefix": "masterpiece, best quality, newest, absurdres, no humans, scenery, lush hand-painted anime fantasy background art, vibrant rich lighting, cinematic fantasy world design, ",
        "negative": "1girl, 1boy, human, person, character, text, ui, hud, watermark, signature, blurry, lowres, worst quality, dark, murky, photo, 3d render",
    },
    "sprite": {
        "label": "Game Character Sprite",
        "prefix": "masterpiece, best quality, newest, absurdres, 1girl, solo, full body standing pose, anime RPG game character art, vibrant colors, crisp clean outlines, plain solid dark navy background, ",
        "negative": "multiple girls, cropped, cut off, busy background, scenery, text, watermark, blurry, lowres, worst quality, bad anatomy",
    },
    "photoreal": {
        "label": "Photorealistic / Cinematic",
        "prefix": "photorealistic, ultra detailed photography, natural skin texture, cinematic lighting, shallow depth of field, sharp focus, 8k, ",
        "negative": "anime, cartoon, 3d render, cgi, illustration, lowres, worst quality, bad anatomy, deformed, extra fingers, blurry, watermark, text",
    },
    "raw": {
        "label": "Raw Prompt (No Auto-Tags)",
        "prefix": "",
        "negative": "lowres, worst quality, blurry, watermark, text",
    },
}

ASPECT_MAP: Dict[str, Tuple[int, int]] = {
    "portrait": (864, 1152),
    "landscape": (1216, 832),
    "wide": (1344, 768),
    "square": (1024, 1024),
}

WORD_NUMBERS: Dict[str, int] = {
    "one": 1, "a": 1, "an": 1, "single": 1,
    "two": 2, "pair": 2, "couple": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}

FORBIDDEN_DIR_PARTS = {".git", ".ssh", ".gnupg", ".aws", ".kube"}


def _safe_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        if val is None or val == "" or isinstance(val, bool):
            return default
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        if val is None or val == "" or isinstance(val, bool):
            return default
        x = float(val)
        if x != x:
            return default
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def _snap_wan_frames(raw_frames: Any, default: int = 81) -> int:
    """Wan 3D VAE requires temporal length = 4n + 1 (e.g. 17, 33, 49, 65, 81)."""
    f = _safe_int(raw_frames, default, 17, 121)
    return ((f - 1) // 4) * 4 + 1


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _validate_safe_output_dir(candidate: Path) -> Path:
    """Reject filesystem roots, regular files, engine/.git trees, and sensitive OS/credential directories."""
    p = candidate.expanduser().resolve()
    if p.exists() and not p.is_dir():
        raise ValueError("Target path points to a file, not a directory.")
    if p.parent == p:
        raise ValueError("Cannot use a filesystem root directory as the Output Folder.")

    lower_parts = {part.lower() for part in p.parts}
    if lower_parts & FORBIDDEN_DIR_PARTS:
        raise ValueError("Cannot use a hidden credential or .git directory as the Output Folder.")

    comfy_resolved = COMFY_DIR.resolve()
    git_resolved = (REPO_ROOT / ".git").resolve()
    if _is_within(p, comfy_resolved) or _is_within(p, git_resolved):
        raise ValueError("Output Folder cannot be inside engine/ComfyUI or .git.")

    if os.name == "nt":
        protected_roots = [
            os.environ.get("SystemRoot", r"C:\Windows"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ]
        for root_str in protected_roots:
            if root_str:
                rp = Path(root_str).resolve()
                if p == rp or _is_within(p, rp):
                    raise ValueError(f"Output Folder cannot be inside system directory {rp}.")
    else:
        for sys_prefix in ("/etc", "/bin", "/sbin", "/usr", "/boot", "/proc", "/sys", "/dev"):
            sp = Path(sys_prefix)
            if p == sp or _is_within(p, sp):
                raise ValueError(f"Output Folder cannot be inside system directory {sp}.")

    return p


def _ensure_writable_dir(candidate: Path) -> bool:
    try:
        safe = _validate_safe_output_dir(candidate)
        safe.mkdir(parents=True, exist_ok=True)
        return safe.is_dir()
    except Exception:
        return False


def load_settings() -> Dict[str, Any]:
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and data.get("output_dir"):
                cand = Path(str(data["output_dir"]))
                if _ensure_writable_dir(cand):
                    return {"output_dir": str(cand.expanduser().resolve())}
        except Exception:
            pass
    for candidate in (DEFAULT_OUTPUT_DIR, FALLBACK_OUTPUT_DIR, LOCAL_FALLBACK_DIR):
        if _ensure_writable_dir(candidate):
            return {"output_dir": str(candidate.resolve())}
    fallback = (REPO_ROOT / "outputs").resolve()
    fallback.mkdir(parents=True, exist_ok=True)
    return {"output_dir": str(fallback)}


def save_settings(settings: Dict[str, Any]) -> None:
    tmp_path = SETTINGS_PATH.parent / f".tmp_{SETTINGS_PATH.name}"
    tmp_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(SETTINGS_PATH))


def parse_natural_request(
    raw_text: str,
    preset_id: str = "anime_illustration",
    count_override: Optional[int] = None,
    aspect_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Turn casual English like 'generate me 3 fantasy knights in silver armor' into clean SDXL params."""
    text = (raw_text or "").strip()
    lower = text.lower()

    detected_count = 1
    m_digit = re.search(
        r"\b(?:generate|create|make|render|give\s+me|draw|show\s+me)\s+(?:me\s+)?(\d{1,2})\b",
        lower,
    )
    if not m_digit:
        m_digit = re.search(
            r"\b(\d{1,2})\s+(?:[a-z0-9\-:]+\s+){0,3}(?:pictures?|images?|photos?|pics?|portraits?|wallpapers?|variants?|versions?|anime|waifus?|girls?|knights?|heroes?|heroines?|characters?|scenes?|backgrounds?|sprites?|renders?|shots?)\b",
            lower,
        )
    if m_digit:
        detected_count = int(m_digit.group(1))
    else:
        m_word = re.search(
            r"\b(?:generate|create|make|render|give\s+me|draw|show\s+me)\s+(?:me\s+)?(?:a\s+)?(one|two|three|four|five|six|seven|eight|pair|couple)\b",
            lower,
        )
        if m_word:
            detected_count = WORD_NUMBERS.get(m_word.group(1), 1)

    count = _safe_int(count_override, detected_count, 1, 8) if count_override else max(1, min(8, detected_count))

    detected_aspect = "portrait"
    if any(k in lower for k in ["wallpaper", "widescreen", "16:9", "cinematic", "panoramic", "banner"]):
        detected_aspect = "wide"
    elif any(k in lower for k in ["landscape", "horizontal", "wide shot", "scenery", "background", "stage"]):
        detected_aspect = "landscape"
    elif any(k in lower for k in ["square", "icon", "avatar", "1:1"]):
        detected_aspect = "square"
    elif preset_id == "scenery":
        detected_aspect = "wide"
    elif preset_id == "sprite":
        detected_aspect = "square"

    aspect = aspect_override if (aspect_override in ASPECT_MAP) else detected_aspect
    width, height = ASPECT_MAP[aspect]

    effective_preset = preset_id if preset_id in PRESETS else "anime_illustration"
    if effective_preset == "anime_illustration" and any(
        k in lower for k in ["no humans", "scenery only", "landscape only", "empty background"]
    ):
        effective_preset = "scenery"

    cleaned = re.sub(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:generate|create|make|draw|render|give)\s+(?:me\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"^(?:a\s+pair\s+of|a\s+couple\s+of|\d{1,2}|one|two|three|four|five|six|seven|eight)\s+(?:pictures?\s+of\s+|images?\s+of\s+|pics?\s+of\s+|photos?\s+of\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\b(?:pictures?|images?|pics?|photos?)\s+(?:of\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        cleaned = "anime heroine, smiling, sunlit fantasy balcony"

    cleaned_tags = re.sub(
        r"\banime\s+waifus?\b|\bwaifus?\b",
        "1girl, anime heroine, detailed character art",
        cleaned,
        flags=re.IGNORECASE,
    )

    preset = PRESETS[effective_preset]
    compiled_prompt = f"{preset['prefix']}{cleaned_tags}".strip(", ")
    return {
        "raw_text": raw_text,
        "cleaned_subject": cleaned,
        "compiled_prompt": compiled_prompt,
        "default_negative": preset["negative"],
        "preset": effective_preset,
        "count": count,
        "aspect": aspect,
        "width": width,
        "height": height,
    }


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (s[:max_len].strip("_") or "creation")


def _load_pil_from_inputs(img_path: str, img_b64: str):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    if img_path:
        with Image.open(img_path) as im:
            return im.convert("RGB")
    raw_b64 = img_b64.split(",")[-1]
    with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as im:
        return im.convert("RGB")


def _read_png_recipe(fpath: Path) -> Optional[Dict[str, Any]]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    with Image.open(fpath) as im:
        raw = im.info.get(PNG_RECIPE_KEY)
    if not raw:
        return None
    data = json.loads(raw)
    return data if isinstance(data, dict) else None


def _read_video_frames_rgb(video_path: str) -> Tuple[List[Any], int]:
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


def _extract_last_frame_pil(video_path: str):
    from PIL import Image

    frames, _fps = _read_video_frames_rgb(video_path)
    return Image.fromarray(frames[-1], mode="RGB")


def list_checkpoints() -> List[str]:
    d = COMFY_DIR / "models" / "checkpoints"
    if not d.is_dir():
        return []
    return sorted(
        [p.name for p in d.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".safetensors", ".ckpt"}]
    )


def list_user_loras() -> List[str]:
    d = COMFY_DIR / "models" / "loras"
    if not d.is_dir():
        return []
    builtin = {WAN_14B_LORA_HIGH, WAN_14B_LORA_LOW}
    return sorted(
        [p.name for p in d.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".safetensors" and p.name not in builtin]
    )


def _resolve_wan14b_lora_pair(lora_name: str, avail_loras: List[str]) -> Tuple[str, str, bool]:
    """
    Auto-match split Wan 2.2 14B High-Noise / Low-Noise Motion LoRA pairs when both files exist in models/loras/.
    Returns (high_stage_lora, low_stage_lora, was_paired).
    """
    avail_set = set(avail_loras)
    token_pairs = [
        ("high_noise", "low_noise"),
        ("HIGH_NOISE", "LOW_NOISE"),
        ("HighNoise", "LowNoise"),
        ("highnoise", "lownoise"),
        ("high-noise", "low-noise"),
        ("_high.", "_low."),
        ("-high.", "-low."),
        ("_high_", "_low_"),
        ("-high-", "-low-"),
    ]
    for hi_tok, lo_tok in token_pairs:
        if hi_tok in lora_name:
            cand_low = lora_name.replace(hi_tok, lo_tok, 1)
            if cand_low in avail_set and cand_low != lora_name:
                return lora_name, cand_low, True
        if lo_tok in lora_name:
            cand_high = lora_name.replace(lo_tok, hi_tok, 1)
            if cand_high in avail_set and cand_high != lora_name:
                return cand_high, lora_name, True
    return lora_name, lora_name, False


def _apply_sd3_shift(model: Any, shift: float = 5.0) -> Any:
    from comfy_extras import nodes_model_advanced

    cls = nodes_model_advanced.ModelSamplingSD3
    if hasattr(cls, "execute"):
        out = cls.execute(model=model, shift=shift)
        return out[0] if isinstance(out, (tuple, list)) else out.result[0]
    return cls().patch(model, shift)[0]


class JobCancelledError(Exception):
    """Raised when the user stops a queued or active GPU job."""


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

    def __init__(self) -> None:
        self._q: "queue.Queue[str]" = queue.Queue()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.job_order: List[str] = []
        self._lock = threading.Lock()
        self._cancelled_ids: Set[str] = set()
        self._active_job_id: Optional[str] = None
        self._loaded_mode: Optional[str] = None  # "sdxl" or "wan5b"
        self._loaded_ckpt: Optional[str] = None
        self._sdxl: Optional[Tuple[Any, Any, Any]] = None
        self._controlnet: Any = None
        self._wan5b: Optional[Tuple[Any, Any, Any]] = None
        self._gpu_name: str = "Checking GPU..."
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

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
        """Free multi-MB base64 payloads from job history once execution ends."""
        with self._lock:
            job = self.jobs.get(jid)
            if job and isinstance(job.get("spec"), dict):
                job["spec"].pop("source_image_b64", None)
                job["spec"].pop("control_image_b64", None)
                job["spec"].pop("remix_image_b64", None)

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
                    affected.append(tid)
                elif st == "running":
                    self._cancelled_ids.add(tid)
                    job["message"] = "Stopping current GPU step..."
                    need_interrupt = True
                    affected.append(tid)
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
        }

    def enqueue_job(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        jid = uuid.uuid4().hex[:10]
        job = {
            "id": jid,
            "kind": job_spec["kind"],
            "status": "queued",
            "progress": 0,
            "message": "Queued on local GPU...",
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
            self.jobs[jid] = job
            self.job_order.insert(0, jid)
            while len(self.job_order) > MAX_JOB_HISTORY:
                evicted = self.job_order.pop()
                if evicted != self._active_job_id:
                    self.jobs.pop(evicted, None)
                    self._cancelled_ids.discard(evicted)
        self._q.put(jid)
        return self._public_job(job)

    def list_jobs(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            return [self._public_job(self.jobs[jid], now=now) for jid in self.job_order if jid in self.jobs]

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
                    self._update(jid, status="cancelled", elapsed_sec=elapsed, error="", message=f"Stopped by user ({elapsed:.1f}s).")
                else:
                    self._update(jid, status="error", elapsed_sec=elapsed, error=str(exc), message=f"Failed: {exc}")
            finally:
                self._set_comfy_interrupt(False)
                self._release_job_blobs(jid)
                self._active_job_id = None
                self._q.task_done()

    def _run_image_job(self, jid: str, spec: Dict[str, Any]) -> None:
        import numpy as np
        import torch
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        import nodes

        t0 = time.time()
        self._update(jid, status="running", progress=4, message="Preparing GPU image pipeline...")
        model, clip, vae, active_ckpt = self._ensure_sdxl(jid, str(spec.get("checkpoint", "") or ""))
        avail_loras = list_user_loras()
        lora_loader = nodes.LoraLoader()

        lora_name = str(spec.get("lora_name", "") or "").strip()
        lora_str = _safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
        if lora_name and lora_name in avail_loras:
            self._update(jid, progress=8, message=f"Applying LoRA {lora_name} ({lora_str:.2f})...")
            model, clip = lora_loader.load_lora(model, clip, lora_name, lora_str, lora_str)

        lora2_name = str(spec.get("lora2_name", "") or "").strip()
        lora2_str = _safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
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
        steps = _safe_int(spec.get("steps"), 24, 8, 60)
        cfg = _safe_float(spec.get("cfg"), 6.0, 1.0, 15.0)
        sampler_key = str(spec.get("sampler_preset", "euler_a") or "euler_a")
        if sampler_key not in SAMPLER_PRESETS:
            sampler_key = "euler_a"
        sampler_name, scheduler_name, _sampler_label = SAMPLER_PRESETS[sampler_key]

        base_seed = _safe_int(spec.get("seed"), 0, 0, 2_000_000_000)
        if base_seed <= 0:
            base_seed = int(time.time() * 1000) % 2_000_000_000
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = slugify(spec.get("cleaned_subject", "image"))

        remix_path = str(spec.get("remix_image_path", "") or "").strip()
        remix_b64 = str(spec.get("remix_image_b64", "") or "").strip()
        has_remix = bool(remix_path or remix_b64)
        denoise = _safe_float(spec.get("denoise"), 0.55, 0.15, 1.0) if has_remix else 1.0

        outputs: List[Dict[str, Any]] = []
        with torch.inference_mode():
            pos_c = clip_enc.encode(clip, spec["compiled_prompt"])[0]
            neg_c = clip_enc.encode(clip, spec["negative_prompt"])[0]

            base_remix_latent = None
            remix_label = ""
            if has_remix:
                self._update(jid, progress=10, message=f"Encoding source image for Img2Img Remix (denoise {denoise:.2f})...")
                remix_pil = _load_pil_from_inputs(remix_path, remix_b64)
                remix_fitted = preprocessors._smart_cover_rgb(remix_pil, w, h)
                remix_np = np.asarray(remix_fitted, dtype=np.float32) / 255.0
                remix_tensor = torch.from_numpy(remix_np).unsqueeze(0)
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
                ref_pil = _load_pil_from_inputs(ctrl_path, ctrl_b64)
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
                    img.save(tmp_fpath, format="PNG", pnginfo=png_meta)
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
            message=f"Done! Generated {count} image(s) in {elapsed:.1f}s -> {out_dir}",
            outputs=outputs,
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

        frames = _snap_wan_frames(spec.get("frames", 81), default=81)
        fps = _safe_int(spec.get("fps"), 16, 8, 30)
        segments = _safe_int(spec.get("segments"), 1, 1, 12)
        seed = _safe_int(spec.get("seed"), 0, 0, 2_000_000_000)
        if seed <= 0:
            seed = int(time.time() * 1000) % 2_000_000_000

        extend_path = str(spec.get("extend_video_path", "") or "").strip()
        all_frames: List[Any] = []
        if extend_path:
            self._update(jid, progress=6, message=f"Extracting last frame from {Path(extend_path).name}...")
            existing_frames, orig_fps = _read_video_frames_rgb(extend_path)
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
            pil_in = _load_pil_from_inputs(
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
        wan_model, wan_clip, wan_vae = self._ensure_wan_5b(jid)
        avail_loras = list_user_loras()
        lora_only = nodes.LoraLoaderModelOnly()

        lora_name = str(spec.get("lora_name", "") or "").strip()
        if lora_name and lora_name in avail_loras:
            lora_str = _safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
            wan_model = lora_only.load_lora_model_only(wan_model, lora_name, lora_str)[0]

        lora2_name = str(spec.get("lora2_name", "") or "").strip()
        if lora2_name and lora2_name != lora_name and lora2_name in avail_loras:
            lora2_str = _safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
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
        total_steps = 8 if _safe_int(spec.get("quality_steps"), 4, 4, 12) >= 8 else 4
        half_steps = total_steps // 2
        avail_loras = list_user_loras()

        user_lora = str(spec.get("lora_name", "") or "").strip()
        user_lora_str = _safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
        has_user_lora = bool(user_lora and user_lora in avail_loras)
        high_lora1, low_lora1, paired1 = (
            _resolve_wan14b_lora_pair(user_lora, avail_loras) if has_user_lora else ("", "", False)
        )

        user_lora2 = str(spec.get("lora2_name", "") or "").strip()
        user_lora2_str = _safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
        has_user_lora2 = bool(
            user_lora2 and user_lora2 in avail_loras and user_lora2 not in {user_lora, high_lora1, low_lora1}
        )
        high_lora2, low_lora2, _paired2 = (
            _resolve_wan14b_lora_pair(user_lora2, avail_loras) if has_user_lora2 else ("", "", False)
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

            # Stage 1: High-Noise 14B Expert + LightX2V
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

            # Stage 2: Low-Noise 14B Expert + LightX2V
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

            # Stage 3: Decode latents with Wan 2.1 VAE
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
SETTINGS = load_settings()
SETTINGS_LOCK = threading.Lock()


def get_worker() -> LocalGPUWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = LocalGPUWorker()
        return _WORKER


def get_output_dir() -> Path:
    with SETTINGS_LOCK:
        p = Path(SETTINGS["output_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_output_dir(new_dir: str) -> Path:
    p = _validate_safe_output_dir(Path(new_dir))
    p.mkdir(parents=True, exist_ok=True)
    with SETTINGS_LOCK:
        SETTINGS["output_dir"] = str(p)
        save_settings(SETTINGS)
    return p


def list_gallery_files(folder: Path, limit: int = 36) -> List[Dict[str, Any]]:
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}
    items = [p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts]
    items.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for p in items[:limit]:
        try:
            st = p.stat()
        except OSError:
            continue
        kind = "video" if p.suffix.lower() == ".mp4" else "image"
        out.append({
            "kind": kind,
            "filename": p.name,
            "path": str(p),
            "has_recipe": p.suffix.lower() == ".png",
            "size_kb": round(st.st_size / 1024.0, 1),
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return out


def pick_folder_dialog(initial_dir: str) -> Optional[str]:
    """Open native OS folder picker dialog cleanly via tkinter."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    chosen = filedialog.askdirectory(initialdir=initial_dir, title="Choose Output Folder for Generated Media")
    root.destroy()
    return chosen or None


def _resolve_output_media_path(
    raw_path: str,
    allowed_exts: Set[str],
    extra_allowed_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], int, str]:
    """Ensure media file access is strictly confined to non-hidden media files inside the active Output Folder."""
    if not raw_path:
        return None, 400, "Missing file path."
    try:
        out_dir = get_output_dir().resolve()
        fpath = Path(raw_path).resolve()
    except Exception:
        return None, 400, "Invalid file path."
    allowed_roots = [out_dir]
    if extra_allowed_dir is not None:
        allowed_roots.append(extra_allowed_dir.resolve())
    in_allowed = any(r in fpath.parents for r in allowed_roots)
    if not in_allowed or fpath.name.startswith(".") or fpath.suffix.lower() not in allowed_exts:
        return None, 403, "Access restricted to media files inside the active Output Folder."
    if not fpath.is_file():
        return None, 404, "File not found."
    return fpath, 200, ""


class PayloadError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_security_headers(self, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_html:
            self.send_header("Content-Security-Policy", HTML_CSP)

    def _send_json(self, payload: Any, code: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers(is_html=False)
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _bound_port(self) -> int:
        return int(getattr(self.server, "server_port", int(os.environ.get("STUDIO_PORT", "7865"))))

    def _check_host_header(self) -> bool:
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        port = self._bound_port()
        allowed_hosts = {
            f"127.0.0.1:{port}",
            f"localhost:{port}",
            f"[::1]:{port}",
            "127.0.0.1",
            "localhost",
            "[::1]",
        }
        if not host_hdr or host_hdr not in allowed_hosts:
            self._send_json({"ok": False, "error": "Forbidden Host header."}, 403)
            return False
        return True

    def _check_post_csrf(self) -> bool:
        port = self._bound_port()
        allowed_origins = {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
            f"http://[::1]:{port}",
        }
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in {"same-origin", "none"}:
            self._send_json({"ok": False, "error": "Cross-site POST request blocked."}, 403)
            return False

        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin and origin not in allowed_origins:
            self._send_json({"ok": False, "error": "Forbidden origin."}, 403)
            return False

        referer = (self.headers.get("Referer") or "").strip().lower()
        if not origin and referer:
            if not any(referer == ao or referer.startswith(ao + "/") for ao in allowed_origins):
                self._send_json({"ok": False, "error": "Forbidden referer."}, 403)
                return False

        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json({"ok": False, "error": "Content-Type must be application/json."}, 415)
            return False
        return True

    def _read_json(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            raise PayloadError(400, "Invalid Content-Length.")
        if length < 0:
            raise PayloadError(400, "Negative Content-Length.")
        if length > MAX_JSON_BODY_BYTES:
            raise PayloadError(413, "Request payload exceeds 64 MB limit.")
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise PayloadError(400, f"Invalid JSON: {exc}")
        if not isinstance(parsed, dict):
            raise PayloadError(400, "JSON body must be an object.")
        return parsed

    def _stream_file_slice(self, fpath: Path, start: int, end: int) -> None:
        remaining = end - start + 1
        with fpath.open("rb") as f:
            f.seek(start)
            while remaining > 0:
                chunk = f.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self) -> None:
        if not self._check_host_header():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = (STUDIO_DIR / "index.html").read_bytes()
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self._send_security_headers(is_html=True)
                self.end_headers()
                self.wfile.write(html)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        if path == "/api/status":
            worker = get_worker()
            out_dir = get_output_dir()
            self._send_json({
                "ok": True,
                "output_dir": str(out_dir),
                "gpu": worker.get_gpu_info(),
                "presets": {k: v["label"] for k, v in PRESETS.items()},
                "samplers": {k: v[2] for k, v in SAMPLER_PRESETS.items()},
                "jobs": worker.list_jobs(),
                "gallery": list_gallery_files(out_dir),
            })
            return

        if path == "/api/recipe":
            req_path = qs.get("path", [""])[0]
            fpath, code, err_msg = _resolve_output_media_path(req_path, {".png"})
            if fpath is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            try:
                recipe = _read_png_recipe(fpath)
                if not recipe:
                    self._send_json({"ok": False, "error": "No embedded recipe metadata in this PNG."}, 404)
                    return
                self._send_json({"ok": True, "recipe": recipe})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/file":
            req_path = qs.get("path", [""])[0]
            fpath, code, err_msg = _resolve_output_media_path(req_path, {".png", ".jpg", ".jpeg", ".webp", ".mp4"})
            if fpath is None:
                self._send_json({"error": err_msg}, code)
                return
            ctype, _ = mimetypes.guess_type(str(fpath))
            total_len = fpath.stat().st_size
            range_hdr = self.headers.get("Range")
            try:
                if range_hdr and range_hdr.startswith("bytes=") and total_len > 0:
                    m_rng = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                    if m_rng:
                        start_s, end_s = m_rng.group(1), m_rng.group(2)
                        if start_s == "" and end_s != "":
                            suffix_len = int(end_s)
                            start = max(0, total_len - suffix_len)
                            end = total_len - 1
                        else:
                            start = int(start_s) if start_s else 0
                            end = int(end_s) if end_s else total_len - 1
                        if start >= total_len or end < start:
                            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                            self.send_header("Content-Range", f"bytes */{total_len}")
                            self._send_security_headers(is_html=False)
                            self.end_headers()
                            return
                        end = min(end, total_len - 1)
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", ctype or "application/octet-stream")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
                        self.send_header("Content-Length", str(end - start + 1))
                        self._send_security_headers(is_html=False)
                        self.end_headers()
                        self._stream_file_slice(fpath, start, end)
                        return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total_len))
                self._send_security_headers(is_html=False)
                self.end_headers()
                if total_len > 0:
                    self._stream_file_slice(fpath, 0, total_len - 1)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        if not self._check_host_header() or not self._check_post_csrf():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except PayloadError as exc:
            self._send_json({"ok": False, "error": exc.message}, exc.code)
            return

        if path == "/api/parse":
            res = parse_natural_request(
                str(body.get("prompt", "") or ""),
                str(body.get("preset", "anime_illustration") or "anime_illustration"),
                _safe_int(body.get("count"), 0, 0, 8) or None,
                str(body.get("aspect") or "") or None,
            )
            self._send_json({"ok": True, "parsed": res})
            return

        if path == "/api/set-folder":
            raw_dir = str(body.get("output_dir", "") or "").strip()
            if not raw_dir:
                self._send_json({"ok": False, "error": "Folder path cannot be empty."}, 400)
                return
            try:
                chosen = set_output_dir(raw_dir)
                self._send_json({"ok": True, "output_dir": str(chosen), "gallery": list_gallery_files(chosen)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/pick-folder":
            try:
                chosen = pick_folder_dialog(str(get_output_dir()))
                if chosen:
                    p = set_output_dir(chosen)
                    self._send_json({"ok": True, "output_dir": str(p), "gallery": list_gallery_files(p)})
                else:
                    self._send_json({"ok": True, "cancelled": True, "output_dir": str(get_output_dir())})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/open-folder":
            folder = str(get_output_dir())
            try:
                if os.name == "nt":
                    os.startfile(folder)
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", folder])
                else:
                    subprocess.Popen(["xdg-open", folder])
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/delete-file":
            req_path = str(body.get("path", "") or "").strip()
            fpath, code, err_msg = _resolve_output_media_path(req_path, {".png", ".jpg", ".jpeg", ".webp", ".mp4"})
            if fpath is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            try:
                out_dir = get_output_dir().resolve()
                fpath.unlink()
                self._send_json({"ok": True, "deleted": str(fpath), "gallery": list_gallery_files(out_dir)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/preview-control":
            img_path = str(body.get("image_path", "") or "").strip()
            img_b64 = str(body.get("image_b64", "") or "").strip()
            if not img_path and not img_b64:
                self._send_json({"ok": False, "error": "Provide a reference image first."}, 400)
                return
            if img_path:
                fpath, code, err_msg = _resolve_output_media_path(img_path, {".png", ".jpg", ".jpeg", ".webp"})
                if fpath is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                img_path = str(fpath)
            mode = str(body.get("mode", "pose") or "pose").lower()
            if mode not in UNION_TYPE_MAP:
                mode = "pose"
            try:
                pil_ref = _load_pil_from_inputs(img_path, img_b64)
                detected_aspect = preprocessors.detect_aspect(pil_ref.width, pil_ref.height)
                req_aspect = str(body.get("aspect") or "") or None
                use_aspect = req_aspect if (req_aspect in ASPECT_MAP) else detected_aspect
                w, h = ASPECT_MAP[use_aspect]
                ctrl_pil, meta = preprocessors.extract_control_image(pil_ref, mode, w, h)
                buf = io.BytesIO()
                ctrl_pil.save(buf, format="PNG")
                prev_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json({
                    "ok": True,
                    "preview_b64": prev_b64,
                    "detected_aspect": detected_aspect,
                    "aspect": use_aspect,
                    "width": w,
                    "height": h,
                    "meta": meta,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/generate-image":
            raw_prompt = str(body.get("prompt", "") or "").strip()
            if not raw_prompt:
                self._send_json({"ok": False, "error": "Please enter a prompt first."}, 400)
                return
            prev_out_dir = get_output_dir().resolve()
            req_out_dir = str(body.get("output_dir", "") or "").strip()
            try:
                target_out_dir = set_output_dir(req_out_dir) if req_out_dir else prev_out_dir
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid Output Folder: {exc}"}, 400)
                return

            ctrl_path = str(body.get("control_image_path", "") or "").strip()
            ctrl_b64 = str(body.get("control_image_b64", "") or "").strip()
            if ctrl_path:
                fpath, code, err_msg = _resolve_output_media_path(
                    ctrl_path,
                    {".png", ".jpg", ".jpeg", ".webp"},
                    extra_allowed_dir=prev_out_dir,
                )
                if fpath is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                ctrl_path = str(fpath)

            remix_path = str(body.get("remix_image_path", "") or "").strip()
            remix_b64 = str(body.get("remix_image_b64", "") or "").strip()
            if remix_path:
                rfpath, rcode, rerr = _resolve_output_media_path(
                    remix_path,
                    {".png", ".jpg", ".jpeg", ".webp"},
                    extra_allowed_dir=prev_out_dir,
                )
                if rfpath is None:
                    self._send_json({"ok": False, "error": rerr}, rcode)
                    return
                remix_path = str(rfpath)

            ctrl_mode = str(body.get("control_mode", "pose") or "pose").lower()
            if ctrl_mode not in UNION_TYPE_MAP:
                ctrl_mode = "pose"
            ctrl_strength = _safe_float(body.get("control_strength"), 0.80, 0.15, 1.0)
            ctrl_end_pct = _safe_float(body.get("control_end_percent"), 0.85, 0.40, 1.0)

            aspect_override = str(body.get("aspect") or "") or None
            if not aspect_override and (remix_path or remix_b64 or ctrl_path or ctrl_b64):
                try:
                    src_for_ar = _load_pil_from_inputs(remix_path, remix_b64) if (remix_path or remix_b64) else _load_pil_from_inputs(ctrl_path, ctrl_b64)
                    aspect_override = preprocessors.detect_aspect(src_for_ar.width, src_for_ar.height)
                except Exception:
                    pass

            parsed_req = parse_natural_request(
                raw_prompt,
                str(body.get("preset", "anime_illustration") or "anime_illustration"),
                _safe_int(body.get("count"), 0, 0, 8) or None,
                aspect_override,
            )
            custom_neg = str(body.get("negative_prompt", "") or "").strip()
            neg = custom_neg or parsed_req["default_negative"]
            sampler_preset = str(body.get("sampler_preset", "euler_a") or "euler_a")
            if sampler_preset not in SAMPLER_PRESETS:
                sampler_preset = "euler_a"

            job = get_worker().enqueue_job({
                "kind": "image",
                "output_dir": str(target_out_dir),
                "raw_prompt": raw_prompt,
                "preset": parsed_req["preset"],
                "aspect": parsed_req["aspect"],
                "cleaned_subject": parsed_req["cleaned_subject"],
                "compiled_prompt": parsed_req["compiled_prompt"],
                "custom_negative_prompt": custom_neg,
                "negative_prompt": neg,
                "count": parsed_req["count"],
                "width": parsed_req["width"],
                "height": parsed_req["height"],
                "steps": _safe_int(body.get("steps"), 24, 8, 60),
                "cfg": _safe_float(body.get("cfg"), 6.0, 1.0, 15.0),
                "sampler_preset": sampler_preset,
                "seed": _safe_int(body.get("seed"), 0, 0, 2_000_000_000),
                "checkpoint": str(body.get("checkpoint", "") or "").strip(),
                "lora_name": str(body.get("lora_name", "") or "").strip(),
                "lora_strength": _safe_float(body.get("lora_strength"), 0.80, 0.0, 1.5),
                "lora2_name": str(body.get("lora2_name", "") or "").strip(),
                "lora2_strength": _safe_float(body.get("lora2_strength"), 0.70, 0.0, 1.5),
                "remix_image_path": remix_path,
                "remix_image_b64": remix_b64,
                "denoise": _safe_float(body.get("denoise"), 0.55, 0.15, 1.0),
                "control_image_path": ctrl_path,
                "control_image_b64": ctrl_b64,
                "control_mode": ctrl_mode,
                "control_strength": ctrl_strength,
                "control_end_percent": ctrl_end_pct,
            })
            self._send_json({"ok": True, "job": job, "parsed": parsed_req})
            return

        if path == "/api/extract-last-frame":
            vpath = str(body.get("video_path", "") or "").strip()
            vp, code, err_msg = _resolve_output_media_path(vpath, {".mp4"})
            if vp is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            try:
                pil_last = _extract_last_frame_pil(str(vp))
                buf = io.BytesIO()
                pil_last.save(buf, format="PNG")
                prev_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json({
                    "ok": True,
                    "preview_b64": prev_b64,
                    "width": pil_last.width,
                    "height": pil_last.height,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/generate-video":
            src_path = str(body.get("source_image_path", "") or "").strip()
            src_b64 = str(body.get("source_image_b64", "") or "").strip()
            extend_path = str(body.get("extend_video_path", "") or "").strip()
            if not src_path and not src_b64 and not extend_path:
                self._send_json({"ok": False, "error": "Select or upload a starting image (or click Extend on a video)."}, 400)
                return
            prev_out_dir = get_output_dir().resolve()
            req_out_dir = str(body.get("output_dir", "") or "").strip()
            try:
                target_out_dir = set_output_dir(req_out_dir) if req_out_dir else prev_out_dir
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid Output Folder: {exc}"}, 400)
                return
            if src_path:
                sp, code, err_msg = _resolve_output_media_path(
                    src_path,
                    {".png", ".jpg", ".jpeg", ".webp"},
                    extra_allowed_dir=prev_out_dir,
                )
                if sp is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                src_path = str(sp)
            if extend_path:
                ep, code, err_msg = _resolve_output_media_path(
                    extend_path,
                    {".mp4"},
                    extra_allowed_dir=prev_out_dir,
                )
                if ep is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                extend_path = str(ep)

            motion_prompt = str(body.get("motion_prompt", "") or "").strip()
            job = get_worker().enqueue_job({
                "kind": "video",
                "output_dir": str(target_out_dir),
                "raw_prompt": motion_prompt or ("Extend video smoothly" if extend_path else "Animate image smoothly"),
                "compiled_prompt": motion_prompt,
                "motion_prompt": motion_prompt,
                "negative_prompt": str(body.get("negative_prompt", "") or "").strip(),
                "source_image_path": src_path,
                "source_image_b64": src_b64,
                "extend_video_path": extend_path,
                "frames": _snap_wan_frames(body.get("frames"), default=81),
                "fps": _safe_int(body.get("fps"), 16, 8, 30),
                "segments": _safe_int(body.get("segments"), 1, 1, 12),
                "orientation": str(body.get("orientation", "auto") or "auto"),
                "video_engine": str(body.get("video_engine", "auto") or "auto"),
                "quality_steps": _safe_int(body.get("quality_steps"), 4, 4, 12),
                "lora_name": str(body.get("lora_name", "") or "").strip(),
                "lora_strength": _safe_float(body.get("lora_strength"), 0.80, 0.0, 1.5),
                "lora2_name": str(body.get("lora2_name", "") or "").strip(),
                "lora2_strength": _safe_float(body.get("lora2_strength"), 0.70, 0.0, 1.5),
                "seed": _safe_int(body.get("seed"), 0, 0, 2_000_000_000),
            })
            self._send_json({"ok": True, "job": job})
            return

        if path == "/api/cancel-job":
            job_id = str(body.get("job_id", "") or "").strip() or None
            worker = get_worker()
            cancelled = worker.cancel_job(job_id)
            self._send_json({"ok": True, "cancelled": cancelled, "jobs": worker.list_jobs()})
            return

        self._send_json({"error": "Not found"}, 404)


def run_self_test() -> int:
    """Fast non-destructive health, model-integrity, recipe, and HTTP security verification."""
    print("[SelfTest] Checking core Python & ML dependencies...", flush=True)
    import cv2  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import safetensors  # noqa: F401
    import torch
    import transformers  # noqa: F401
    import av  # noqa: F401
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU / MPS"
    print(f"[SelfTest] PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | Device={gpu_label}", flush=True)

    if not (COMFY_DIR / "nodes.py").is_file():
        print(f"[SelfTest] ERROR: ComfyUI not found at {COMFY_DIR}", flush=True)
        return 1

    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import download_models

        if not download_models.print_status(verify_only=True):
            return 1
    except Exception as exc:
        print(f"[SelfTest] ERROR during model verification: {exc}", flush=True)
        return 1

    # Verify PNG recipe roundtrip in memory/temp inside active output_dir
    out_dir = get_output_dir().resolve()
    probe_png = out_dir / f".selftest_probe_{uuid.uuid4().hex[:8]}.png"
    visible_probe = out_dir / f"selftest_recipe_{uuid.uuid4().hex[:8]}.png"

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        meta = PngInfo()
        meta.add_text(PNG_RECIPE_KEY, json.dumps({"prompt": "silver knight", "seed": 42, "sampler_preset": "dpmpp_2m_sde_karras"}))
        Image.new("RGB", (16, 16), (12, 24, 48)).save(visible_probe, format="PNG", pnginfo=meta)

        r_home = urllib.request.urlopen(f"{base}/")
        assert r_home.status == 200, f"GET / returned {r_home.status}"
        assert "Content-Security-Policy" in r_home.headers, "Missing CSP header"
        html = r_home.read().decode("utf-8")
        assert "replaceChildren" in html and "stopJob" in html, "UI checks missing"

        r_rec = urllib.request.urlopen(f"{base}/api/recipe?path=" + urllib.parse.quote(str(visible_probe)))
        d_rec = json.loads(r_rec.read().decode("utf-8"))
        assert d_rec.get("ok") is True and d_rec["recipe"]["seed"] == 42, f"Recipe check failed: {d_rec}"

        def _expect_http_error(req: urllib.request.Request, expected_code: int, label: str) -> None:
            try:
                urllib.request.urlopen(req)
                raise AssertionError(f"{label}: expected HTTP {expected_code}, got 200")
            except urllib.error.HTTPError as err:
                assert err.code == expected_code, f"{label}: expected HTTP {expected_code}, got {err.code}"

        _expect_http_error(
            urllib.request.Request(f"{base}/api/status", headers={"Host": "evil-rebind.example"}),
            403,
            "Host guard",
        )
        _expect_http_error(
            urllib.request.Request(
                f"{base}/api/cancel-job",
                data=b"{}",
                method="POST",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            ),
            403,
            "Origin guard",
        )
        _expect_http_error(
            urllib.request.Request(
                f"{base}/api/cancel-job",
                data=b"{}",
                method="POST",
                headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
            ),
            403,
            "Sec-Fetch-Site guard",
        )
        _expect_http_error(
            urllib.request.Request(
                f"{base}/api/cancel-job",
                data=b"{}",
                method="POST",
                headers={"Content-Type": "text/plain"},
            ),
            415,
            "Content-Type guard",
        )
        outside_probe = r"C:\Windows\win.ini" if os.name == "nt" else "/etc/passwd"
        _expect_http_error(
            urllib.request.Request(f"{base}/api/file?path=" + urllib.parse.quote(outside_probe)),
            403,
            "/api/file confinement",
        )
        _expect_http_error(
            urllib.request.Request(f"{base}/api/recipe?path=" + urllib.parse.quote(outside_probe)),
            403,
            "/api/recipe confinement",
        )
        root_probe = "C:\\" if os.name == "nt" else "/"
        _expect_http_error(
            urllib.request.Request(
                f"{base}/api/set-folder",
                data=json.dumps({"output_dir": root_probe}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Origin": base},
            ),
            400,
            "Root folder rejection",
        )
        r_parse = urllib.request.urlopen(
            urllib.request.Request(
                f"{base}/api/parse",
                data=json.dumps({"prompt": "generate 2 silver knights", "seed": None}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Origin": base},
            )
        )
        d_parse = json.loads(r_parse.read().decode("utf-8"))
        assert d_parse.get("ok") is True and d_parse["parsed"]["count"] == 2
        assert _snap_wan_frames(50) == 49 and _snap_wan_frames(81) == 81
    finally:
        if probe_png.exists():
            probe_png.unlink()
        if visible_probe.exists():
            visible_probe.unlink()
        srv.shutdown()
        srv.server_close()

    print("[SelfTest] PASSED — security guards, recipe roundtrip, dependencies, and model checks verified.", flush=True)
    return 0


def _is_studio_already_running(host: str, port: int) -> bool:
    try:
        req = urllib.request.Request(f"http://{host}:{port}/api/status", headers={"Host": f"{host}:{port}"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status == 200 and bool(data.get("ok")) and "gpu" in data
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Free & Local AI Studio Web Server.")
    parser.add_argument("--port", type=int, default=int(os.environ.get("STUDIO_PORT", "7865")), help="Local port (default 7865).")
    parser.add_argument("--open-browser", action="store_true", help="Open browser automatically after binding.")
    parser.add_argument("--self-test", action="store_true", help="Run health, model-integrity, and HTTP security self-test and exit.")
    args = parser.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    host = "127.0.0.1"
    port = args.port
    url = f"http://{host}:{port}"
    try:
        server = ThreadingHTTPServer((host, port), StudioHandler)
    except OSError as exc:
        in_use = exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048
        if in_use and _is_studio_already_running(host, port):
            print(f"[LocalAIStudio] Already running at {url}", flush=True)
            if args.open_browser:
                webbrowser.open(url)
            return
        print(f"[LocalAIStudio] ERROR: Could not bind {url} ({exc}). Set STUDIO_PORT or pass --port <port>.", flush=True)
        sys.exit(1)

    get_worker()
    print(f"[LocalAIStudio] Running at {url}  |  Output: {get_output_dir()}", flush=True)
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
