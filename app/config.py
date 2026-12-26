"""
Configuration, manifest loader, presets, runtime license inventory, and filesystem safety guards.
"""
import json
import os
import struct
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

STUDIO_DIR = Path(__file__).resolve().parent
STATIC_DIR = STUDIO_DIR / "static"
REPO_ROOT = STUDIO_DIR.parent
MANIFEST_PATH = REPO_ROOT / "engine-manifest.json"
COMFY_DIR = REPO_ROOT / "engine" / "ComfyUI"
SCRIPTS_DIR = REPO_ROOT / "scripts"
DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "Graphless"
FALLBACK_OUTPUT_DIR = Path.home() / "Graphless"
LOCAL_FALLBACK_DIR = REPO_ROOT / "outputs"

MAX_JSON_BODY_BYTES = 64 * 1024 * 1024
MAX_DECODED_IMAGE_PIXELS = 64_000_000
STREAM_CHUNK_BYTES = 64 * 1024
MAX_JOB_HISTORY = 30
MAX_PENDING_JOBS = 64
PNG_RECIPE_KEY = "graphless_recipe"
LEGACY_PNG_RECIPE_KEY = "local_ai_studio_recipe"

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

# Strict CSP: zero unsafe-inline, zero unsafe-eval
HTML_CSP = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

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
        "label": "Raw Prompt (Literal — Zero Rewriting)",
        "prefix": "",
        "negative": "",
    },
}

ASPECT_MAP: Dict[str, Tuple[int, int]] = {
    "portrait": (864, 1152),
    "landscape": (1216, 832),
    "wide": (1344, 768),
    "square": (1024, 1024),
}

FORBIDDEN_DIR_PARTS = {".git", ".ssh", ".gnupg", ".aws", ".kube"}
ALLOW_EXTERNAL_PICKLE_MODELS = os.environ.get("GRAPHLESS_ALLOW_PICKLE_MODELS", "").strip().lower() in {"1", "true", "yes"}


class DirectoryAuthorizationError(PermissionError):
    """Raised when an unauthenticated HTTP caller attempts to pivot storage or model paths outside authorized roots."""


def set_allow_external_pickle_models(flag: bool) -> None:
    global ALLOW_EXTERNAL_PICKLE_MODELS
    ALLOW_EXTERNAL_PICKLE_MODELS = bool(flag)


def _external_ckpt_exts() -> Set[str]:
    return {".safetensors", ".ckpt"} if ALLOW_EXTERNAL_PICKLE_MODELS else {".safetensors"}


def _external_upscale_exts() -> Set[str]:
    return {".safetensors", ".pth", ".pt"} if ALLOW_EXTERNAL_PICKLE_MODELS else {".safetensors"}


def load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.is_file():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"studio_version": "0.2.0", "comfyui": {}, "packs": {}, "transformers_models": {}}


STUDIO_VERSION = str(load_manifest().get("studio_version", "0.2.0"))


def settings_path() -> Path:
    return Path(os.environ.get("STUDIO_SETTINGS_PATH", str(STUDIO_DIR / "settings.json")))


def safe_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        if val is None or val == "" or isinstance(val, bool):
            return default
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        if val is None or val == "" or isinstance(val, bool):
            return default
        x = float(val)
        if x != x:
            return default
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def snap_wan_frames(raw_frames: Any, default: int = 81) -> int:
    f = safe_int(raw_frames, default, 17, 121)
    return ((f - 1) // 4) * 4 + 1


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_safe_output_dir(candidate: Path) -> Path:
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
        safe = validate_safe_output_dir(candidate)
        safe.mkdir(parents=True, exist_ok=True)
        return safe.is_dir()
    except Exception:
        return False


def validate_safe_external_models_dir(candidate: Path) -> Path:
    p = candidate.expanduser().resolve()
    if not p.exists() or not p.is_dir():
        raise ValueError("External model path must be an existing directory.")
    if p.parent == p:
        raise ValueError("Cannot use a filesystem root directory as an external model library.")
    lower_parts = {part.lower() for part in p.parts}
    if lower_parts & FORBIDDEN_DIR_PARTS:
        raise ValueError("Cannot use a hidden credential or .git directory as an external model library.")
    return p


def resolve_extra_model_subdirs(raw_dir: str) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {"checkpoints": [], "loras": [], "upscale_models": []}
    cleaned = (raw_dir or "").strip()
    if not cleaned:
        return out
    try:
        base = validate_safe_external_models_dir(Path(cleaned))
    except Exception:
        return out

    ckpt_candidates = [
        base / "models" / "checkpoints",
        base / "checkpoints",
        base / "models" / "Stable-diffusion",
        base / "Stable-diffusion",
    ]
    for c in ckpt_candidates:
        if c.is_dir() and c not in out["checkpoints"]:
            out["checkpoints"].append(c)

    lora_candidates = [
        base / "models" / "loras",
        base / "loras",
        base / "models" / "Lora",
        base / "Lora",
    ]
    for lc in lora_candidates:
        if lc.is_dir() and lc not in out["loras"]:
            out["loras"].append(lc)

    upscale_candidates = [
        base / "models" / "upscale_models",
        base / "upscale_models",
        base / "models" / "ESRGAN",
        base / "models" / "RealESRGAN",
    ]
    for uc in upscale_candidates:
        if uc.is_dir() and uc not in out["upscale_models"]:
            out["upscale_models"].append(uc)

    # Fallback: user pointed directly at a flat folder containing .safetensors (or .ckpt when opted in) checkpoints
    if not out["checkpoints"] and not out["loras"] and not out["upscale_models"]:
        allowed_exts = _external_ckpt_exts()
        has_weights = any(
            f.is_file() and not f.name.startswith(".") and f.suffix.lower() in allowed_exts
            for f in base.iterdir()
        )
        if has_weights:
            out["checkpoints"].append(base)
    return out


def _builtin_authorized_output_roots() -> List[Path]:
    roots = [
        DEFAULT_OUTPUT_DIR,
        FALLBACK_OUTPUT_DIR,
        LOCAL_FALLBACK_DIR,
        Path.home() / "Pictures" / "LocalAIStudio",
        Path.home() / "LocalAIStudio",
    ]
    resolved: List[Path] = []
    for r in roots:
        try:
            rp = r.expanduser().resolve()
            if rp not in resolved:
                resolved.append(rp)
        except Exception:
            pass
    return resolved


def load_settings() -> Dict[str, Any]:
    sp = settings_path()
    extra_env = os.environ.get("STUDIO_EXTRA_MODELS_DIR", "").strip()
    extra_dir = ""
    auth_out: List[str] = []
    auth_extra: List[str] = []
    if extra_env:
        try:
            extra_dir = str(validate_safe_external_models_dir(Path(extra_env)))
            auth_extra.append(extra_dir)
        except Exception:
            extra_dir = ""
    if sp.exists():
        try:
            data = json.loads(sp.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                for raw_ao in data.get("authorized_output_dirs", []) if isinstance(data.get("authorized_output_dirs"), list) else []:
                    try:
                        p_ao = str(validate_safe_output_dir(Path(str(raw_ao))))
                        if p_ao not in auth_out:
                            auth_out.append(p_ao)
                    except Exception:
                        pass
                for raw_ae in data.get("authorized_extra_model_dirs", []) if isinstance(data.get("authorized_extra_model_dirs"), list) else []:
                    try:
                        p_ae = str(validate_safe_external_models_dir(Path(str(raw_ae))))
                        if p_ae not in auth_extra:
                            auth_extra.append(p_ae)
                    except Exception:
                        pass
                saved_extra = str(data.get("extra_model_dir", "") or "").strip()
                if saved_extra and not extra_dir:
                    try:
                        extra_dir = str(validate_safe_external_models_dir(Path(saved_extra)))
                    except Exception:
                        extra_dir = ""
                if extra_dir and extra_dir not in auth_extra:
                    auth_extra.append(extra_dir)
                if data.get("output_dir"):
                    cand = Path(str(data["output_dir"]))
                    if _ensure_writable_dir(cand):
                        resolved_out = str(cand.expanduser().resolve())
                        if resolved_out not in auth_out:
                            auth_out.append(resolved_out)
                        return {
                            "output_dir": resolved_out,
                            "extra_model_dir": extra_dir,
                            "authorized_output_dirs": auth_out,
                            "authorized_extra_model_dirs": auth_extra,
                        }
        except Exception:
            pass
    for candidate in (DEFAULT_OUTPUT_DIR, FALLBACK_OUTPUT_DIR, LOCAL_FALLBACK_DIR):
        if _ensure_writable_dir(candidate):
            resolved_out = str(candidate.resolve())
            if resolved_out not in auth_out:
                auth_out.append(resolved_out)
            return {
                "output_dir": resolved_out,
                "extra_model_dir": extra_dir,
                "authorized_output_dirs": auth_out,
                "authorized_extra_model_dirs": auth_extra,
            }
    fallback = (REPO_ROOT / "outputs").resolve()
    fallback.mkdir(parents=True, exist_ok=True)
    resolved_fb = str(fallback)
    if resolved_fb not in auth_out:
        auth_out.append(resolved_fb)
    return {
        "output_dir": resolved_fb,
        "extra_model_dir": extra_dir,
        "authorized_output_dirs": auth_out,
        "authorized_extra_model_dirs": auth_extra,
    }


def save_settings(settings: Dict[str, Any]) -> None:
    sp = settings_path()
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sp.parent / f".tmp_{sp.name}"
    tmp_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(sp))


_SETTINGS_LOCK = threading.Lock()
_SETTINGS_CACHE: Optional[Dict[str, Any]] = None
_SETTINGS_CACHE_PATH: Optional[Path] = None


def _active_settings() -> Dict[str, Any]:
    global _SETTINGS_CACHE, _SETTINGS_CACHE_PATH
    sp = settings_path()
    if _SETTINGS_CACHE is None or _SETTINGS_CACHE_PATH != sp:
        _SETTINGS_CACHE = load_settings()
        _SETTINGS_CACHE_PATH = sp
    return _SETTINGS_CACHE


def get_output_dir() -> Path:
    with _SETTINGS_LOCK:
        p = Path(_active_settings()["output_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_path_within_roots(target: Path, roots: List[Path]) -> bool:
    for r in roots:
        if target == r or _is_within(target, r):
            return True
    return False


def is_authorized_output_dir(candidate: Path) -> bool:
    p = candidate.expanduser().resolve()
    with _SETTINGS_LOCK:
        st = _active_settings()
        saved_roots = [Path(x).resolve() for x in st.get("authorized_output_dirs", []) if x]
        cur = Path(st["output_dir"]).resolve()
        if cur not in saved_roots:
            saved_roots.append(cur)
    all_roots = saved_roots + [r for r in _builtin_authorized_output_roots() if r not in saved_roots]
    return _is_path_within_roots(p, all_roots)


def set_output_dir(new_dir: str, *, grant_authorization: bool = False) -> Path:
    global _SETTINGS_CACHE, _SETTINGS_CACHE_PATH
    p = validate_safe_output_dir(Path(new_dir))
    with _SETTINGS_LOCK:
        st = _active_settings()
        saved_list: List[str] = list(st.get("authorized_output_dirs", []))
        cur_str = str(Path(st["output_dir"]).resolve())
        if cur_str not in saved_list:
            saved_list.append(cur_str)
        allowed_roots = [Path(x).resolve() for x in saved_list if x] + _builtin_authorized_output_roots()
        if not grant_authorization and not _is_path_within_roots(p, allowed_roots):
            raise DirectoryAuthorizationError(
                "Folder is outside authorized Graphless storage locations. "
                "Click 'Browse Folder...' to authorize a new folder via the system dialog, "
                "pass --output-dir at startup, or launch with --require-auth."
            )
        p.mkdir(parents=True, exist_ok=True)
        if str(p) not in saved_list:
            saved_list.append(str(p))
        st["output_dir"] = str(p)
        st["authorized_output_dirs"] = saved_list
        save_settings(st)
        _SETTINGS_CACHE = st
        _SETTINGS_CACHE_PATH = settings_path()
    return p


def resolve_output_media_path(
    raw_path: str,
    allowed_exts: Set[str],
    extra_allowed_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], int, str]:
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


def get_extra_model_dir() -> str:
    with _SETTINGS_LOCK:
        return str(_active_settings().get("extra_model_dir", "") or "")


def set_extra_model_dir(new_dir: str, *, grant_authorization: bool = False) -> str:
    global _SETTINGS_CACHE, _SETTINGS_CACHE_PATH
    cleaned = (new_dir or "").strip()
    resolved_str = ""
    p_resolved: Optional[Path] = None
    if cleaned:
        p_resolved = validate_safe_external_models_dir(Path(cleaned))
        subdirs = resolve_extra_model_subdirs(str(p_resolved))
        if not subdirs["checkpoints"] and not subdirs["loras"] and not subdirs["upscale_models"]:
            raise ValueError(
                "No .safetensors checkpoints, LoRAs, or upscalers found in that folder "
                "(expected a ComfyUI/Forge folder, models/ directory, or folder containing .safetensors)."
            )
        resolved_str = str(p_resolved)
    with _SETTINGS_LOCK:
        st = _active_settings()
        saved_extra_list: List[str] = list(st.get("authorized_extra_model_dirs", []))
        cur_extra = str(st.get("extra_model_dir", "") or "").strip()
        if cur_extra and cur_extra not in saved_extra_list:
            saved_extra_list.append(cur_extra)
        if p_resolved is not None:
            allowed_roots = [Path(x).resolve() for x in saved_extra_list if x]
            if not grant_authorization and not _is_path_within_roots(p_resolved, allowed_roots):
                raise DirectoryAuthorizationError(
                    "External model folder is not yet authorized. "
                    "Click 'Browse...' in Pro Studio Controls to authorize via the system dialog, "
                    "pass --extra-models-dir at startup, or launch with --require-auth."
                )
            if resolved_str not in saved_extra_list:
                saved_extra_list.append(resolved_str)
        st["extra_model_dir"] = resolved_str
        st["authorized_extra_model_dirs"] = saved_extra_list
        save_settings(st)
        _SETTINGS_CACHE = st
        _SETTINGS_CACHE_PATH = settings_path()
    return resolved_str


def list_checkpoints() -> List[str]:
    internal_dir = COMFY_DIR / "models" / "checkpoints"
    extra = resolve_extra_model_subdirs(get_extra_model_dir())
    seen: Set[str] = set()
    if internal_dir.is_dir():
        for p in internal_dir.iterdir():
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".safetensors", ".ckpt"}:
                seen.add(p.name)
    ext_allowed = _external_ckpt_exts()
    for d in extra["checkpoints"]:
        if not d.is_dir() or d == internal_dir:
            continue
        for p in d.iterdir():
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in ext_allowed:
                seen.add(p.name)
    return sorted(seen)


def find_model_file(kind: str, filename: str) -> Optional[Path]:
    clean_name = (filename or "").strip()
    if not clean_name or clean_name.startswith(".") or Path(clean_name).name != clean_name:
        return None
    base_sub = "checkpoints" if kind == "checkpoints" else "loras"
    internal_dir = COMFY_DIR / "models" / base_sub
    dirs = [internal_dir]
    extra = resolve_extra_model_subdirs(get_extra_model_dir())
    for ed in extra.get(base_sub, []):
        if ed not in dirs:
            dirs.append(ed)
    ext_allowed = _external_ckpt_exts() if kind == "checkpoints" else {".safetensors"}
    for d in dirs:
        cand = d / clean_name
        if not cand.is_file():
            continue
        if d != internal_dir and cand.suffix.lower() not in ext_allowed:
            continue
        return cand
    return None


def list_user_loras() -> List[str]:
    dirs = [COMFY_DIR / "models" / "loras"]
    extra = resolve_extra_model_subdirs(get_extra_model_dir())
    for ed in extra["loras"]:
        if ed not in dirs:
            dirs.append(ed)
    builtin = {WAN_14B_LORA_HIGH, WAN_14B_LORA_LOW}
    seen: Set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".safetensors" and p.name not in builtin:
                seen.add(p.name)
    return sorted(seen)


def resolve_wan14b_lora_pair(lora_name: str, avail_loras: List[str]) -> Tuple[str, str, bool]:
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


def list_upscale_models() -> List[str]:
    internal_dir = COMFY_DIR / "models" / "upscale_models"
    dirs = [internal_dir]
    extra = resolve_extra_model_subdirs(get_extra_model_dir())
    for ed in extra["upscale_models"]:
        if ed not in dirs:
            dirs.append(ed)
    ext_allowed = _external_upscale_exts()
    seen: Set[str] = set()
    for d in dirs:
        if not d.is_dir():
            continue
        allowed = {".safetensors", ".pth", ".pt"} if d == internal_dir else ext_allowed
        for p in d.iterdir():
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in allowed:
                seen.add(p.name)
    return sorted(seen)


_FAV_LOCK = threading.Lock()
FAVORITES_FILENAME = ".graphless_favorites.json"
_PROMPT_META_CACHE: Dict[str, Tuple[int, str]] = {}


def _favorites_file(folder: Path) -> Path:
    return folder / FAVORITES_FILENAME


def load_favorites(folder: Path) -> Set[str]:
    fp = _favorites_file(folder)
    if not fp.is_file():
        return set()
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(x) for x in data if isinstance(x, str) and x}
        if isinstance(data, dict) and isinstance(data.get("favorites"), list):
            return {str(x) for x in data["favorites"] if isinstance(x, str) and x}
    except Exception:
        pass
    return set()


def save_favorites(folder: Path, favs: Set[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fp = _favorites_file(folder)
    tmp = folder / f".tmp_{FAVORITES_FILENAME}"
    tmp.write_text(json.dumps({"favorites": sorted(favs)}, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(fp))


def is_favorite_file(fpath: Path) -> bool:
    with _FAV_LOCK:
        return fpath.name in load_favorites(fpath.parent)


def toggle_favorite_file(fpath: Path, explicit: Optional[bool] = None) -> bool:
    with _FAV_LOCK:
        favs = load_favorites(fpath.parent)
        now_fav = (not (fpath.name in favs)) if explicit is None else bool(explicit)
        if now_fav:
            favs.add(fpath.name)
        else:
            favs.discard(fpath.name)
        save_favorites(fpath.parent, favs)
        return now_fav


def _fast_read_png_prompt(path: Path, mtime_ns: int) -> str:
    """Read embedded prompt snippet from PNG tEXt header chunks in <0.1ms without decoding pixels."""
    cache_key = str(path)
    cached = _PROMPT_META_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    prompt_str = ""
    try:
        with path.open("rb") as f:
            sig = f.read(8)
            if sig == b"\x89PNG\r\n\x1a\n":
                for _ in range(16):
                    hdr = f.read(8)
                    if len(hdr) < 8:
                        break
                    length = struct.unpack(">I", hdr[:4])[0]
                    ctype = hdr[4:8]
                    if ctype == b"IDAT" or ctype == b"IEND":
                        break
                    if ctype == b"tEXt" and 0 < length <= 65536:
                        data = f.read(length)
                        f.read(4)  # CRC
                        if b"\x00" in data:
                            k_bytes, v_bytes = data.split(b"\x00", 1)
                            key = k_bytes.decode("latin-1", errors="ignore")
                            if key in (PNG_RECIPE_KEY, LEGACY_PNG_RECIPE_KEY):
                                obj = json.loads(v_bytes.decode("utf-8", errors="ignore"))
                                if isinstance(obj, dict):
                                    prompt_str = str(obj.get("prompt", "") or "")[:240]
                                break
                    else:
                        f.seek(length + 4, os.SEEK_CUR)
    except Exception:
        pass
    if len(_PROMPT_META_CACHE) > 2048:
        _PROMPT_META_CACHE.clear()
    _PROMPT_META_CACHE[cache_key] = (mtime_ns, prompt_str)
    return prompt_str


def list_gallery_files(folder: Path, limit: int = 120) -> List[Dict[str, Any]]:
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}
    favs = load_favorites(folder)
    items = [p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts]
    items.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    # Always keep all favorited files visible even if folder exceeds `limit`
    selected: List[Path] = []
    seen_names: Set[str] = set()
    for p in items[:limit]:
        selected.append(p)
        seen_names.add(p.name)
    for p in items[limit:]:
        if p.name in favs and p.name not in seen_names:
            selected.append(p)
            seen_names.add(p.name)

    out = []
    for p in selected:
        try:
            st = p.stat()
        except OSError:
            continue
        is_png = p.suffix.lower() == ".png"
        kind = "video" if p.suffix.lower() == ".mp4" else "image"
        prompt_snip = _fast_read_png_prompt(p, getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))) if is_png else ""
        out.append({
            "kind": kind,
            "filename": p.name,
            "path": str(p),
            "favorite": p.name in favs,
            "has_recipe": is_png,
            "prompt": prompt_snip,
            "size_kb": round(st.st_size / 1024.0, 1),
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
        })
    return out


def _read_safetensors_embedded_license(path: Path) -> Optional[str]:
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len == 0 or hdr_len > 16 * 1024 * 1024:
                return None
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr.get("__metadata__") if isinstance(hdr, dict) else None
        if isinstance(meta, dict):
            for k in ("modelspec.license", "license", "ss_license"):
                val = str(meta.get(k, "") or "").strip()
                if val:
                    return val[:120]
    except Exception:
        pass
    return None


def collect_runtime_licenses() -> Dict[str, Any]:
    """Return runtime-visible code, engine, pinned model, and custom user model license information."""
    manifest = load_manifest()
    models_dir = COMFY_DIR / "models"
    items: List[Dict[str, Any]] = [
        {
            "component": f"Graphless (v{STUDIO_VERSION})",
            "category": "Application Code",
            "license": "GPL-3.0",
            "url": "https://www.gnu.org/licenses/gpl-3.0.html",
            "installed": True,
        },
        {
            "component": "ComfyUI Execution Backend",
            "category": "Engine Code",
            "license": manifest.get("comfyui", {}).get("license", "GPL-3.0"),
            "url": manifest.get("comfyui", {}).get("license_url", "https://github.com/Comfy-Org/ComfyUI"),
            "installed": (COMFY_DIR / "nodes.py").is_file(),
        },
    ]

    known_locals: Set[str] = set()
    seen_files: Set[str] = set()
    for pack_id, pinfo in manifest.get("packs", {}).items():
        for f in pinfo.get("files", []):
            loc = f["local"]
            known_locals.add(Path(loc).name)
            if loc in seen_files:
                continue
            seen_files.add(loc)
            fp = models_dir / loc
            items.append({
                "component": Path(loc).name,
                "category": f"Model Pack ({pack_id})",
                "license": f.get("license", "Upstream Model License"),
                "url": f.get("license_url", f"https://huggingface.co/{f['repo']}"),
                "installed": fp.is_file(),
            })

    for tf_cfg in manifest.get("transformers_models", {}).values():
        items.append({
            "component": tf_cfg.get("title", tf_cfg.get("repo", "Preprocessor")),
            "category": "Preprocessor Model",
            "license": tf_cfg.get("license", "Apache-2.0"),
            "url": tf_cfg.get("license_url", ""),
            "installed": True,
        })

    for ckpt in list_checkpoints():
        if ckpt not in known_locals:
            cpath = find_model_file("checkpoints", ckpt) or (models_dir / "checkpoints" / ckpt)
            emb = _read_safetensors_embedded_license(cpath)
            fmt_note = " (Warning: .ckpt pickle format — prefer .safetensors)" if ckpt.lower().endswith(".ckpt") else ""
            items.append({
                "component": ckpt,
                "category": "User Checkpoint",
                "license": (emb or "User-supplied checkpoint — verify creator's license") + fmt_note,
                "url": "",
                "installed": True,
            })

    for lora in list_user_loras():
        if lora not in known_locals:
            lpath = find_model_file("loras", lora) or (models_dir / "loras" / lora)
            emb = _read_safetensors_embedded_license(lpath)
            items.append({
                "component": lora,
                "category": "User LoRA",
                "license": emb or "User-supplied LoRA — verify creator's license",
                "url": "",
                "installed": True,
            })

    return {
        "version": STUDIO_VERSION,
        "items": items,
    }
