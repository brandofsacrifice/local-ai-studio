"""
Wan 2.2 local video generation pipelines (Wan 2.2 5B TI2V and two-stage Wan 2.2 14B I2V FP8
with 16 GB VRAM between-stage offloading, split high/low Motion LoRA pairing, multi-beat
segment chaining, video extension, and H.264 MP4 muxing).
"""
import gc
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from config import (
    WAN_14B_HIGH,
    WAN_14B_LORA_HIGH,
    WAN_14B_LORA_LOW,
    WAN_14B_LOW,
    WAN_14B_VAE,
    WAN_CLIP,
    list_user_loras,
    resolve_wan14b_lora_pair,
    safe_float,
    safe_int,
    snap_wan_frames,
)
from media_io import (
    encode_frames_to_mp4_atomic,
    load_pil_from_inputs,
    read_video_frames_rgb,
)
from prompt_parser import slugify


def apply_sd3_shift(model: Any, shift: float = 5.0) -> Any:
    from comfy_extras import nodes_model_advanced

    cls = nodes_model_advanced.ModelSamplingSD3
    if hasattr(cls, "execute"):
        out = cls.execute(model=model, shift=shift)
        return out[0] if isinstance(out, (tuple, list)) else out.result[0]
    return cls().patch(model, shift)[0]


def run_video_pipeline(worker: Any, jid: str, spec: Dict[str, Any]) -> None:
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    t0 = time.time()
    worker.update_job(jid, status="running", progress=4, message="Preparing video generation...")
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
        worker.update_job(jid, progress=6, message=f"Extracting last frame from {Path(extend_path).name}...")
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

    gpu_info = worker.get_gpu_info()
    wan14b_ready = gpu_info.get("wan14b_ready", False)
    wan5b_ready = gpu_info.get("wan5b_ready", False)
    req_engine = str(spec.get("video_engine", "auto")).lower()
    if req_engine == "auto":
        req_engine = "wan_14b" if wan14b_ready else "wan_5b"
    elif req_engine == "wan_14b" and not wan14b_ready:
        req_engine = "wan_5b"
    if req_engine == "wan_5b" and not wan5b_ready:
        raise RuntimeError(
            "No Wan 2.2 video models installed. Run `scripts/download_models.py --pack video-14b` (or `--pack video-5b`)."
        )

    engine_tag = "wan14b" if req_engine == "wan_14b" else "wan5b"
    for seg_idx in range(segments):
        worker.check_cancelled(jid)
        beat_prompt = beats[min(seg_idx, len(beats) - 1)]
        seg_seed = seed + seg_idx * 7919
        seg_lo = 8.0 + (float(seg_idx) / float(segments)) * 84.0
        seg_hi = 8.0 + (float(seg_idx + 1) / float(segments)) * 84.0
        seg_label = f"Seg {seg_idx + 1}/{segments}" if segments > 1 else "Video"
        if req_engine == "wan_14b":
            seg_np, engine_tag = run_wan_14b_segment(
                worker, jid, start_tensor, beat_prompt, vid_neg, w, h, frames, seg_seed, spec, seg_lo, seg_hi, seg_label
            )
        else:
            seg_np, engine_tag = run_wan_5b_segment(
                worker, jid, start_tensor, beat_prompt, vid_neg, w, h, frames, seg_seed, spec, seg_lo, seg_hi, seg_label
            )

        if seg_np.ndim == 5:
            seg_np = seg_np[0]
        if not all_frames:
            all_frames.extend([seg_np[k] for k in range(seg_np.shape[0])])
        else:
            all_frames.extend([seg_np[k] for k in range(1, seg_np.shape[0])])

        last_arr = seg_np[-1].astype(np.float32) / 255.0
        start_tensor = torch.from_numpy(last_arr).unsqueeze(0)

    worker.check_cancelled(jid)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = slugify(beats[0][:28])
    ext_tag = "_ext" if extend_path else (f"_x{segments}" if segments > 1 else "")
    fname = f"{stamp}_{engine_tag}{ext_tag}_{slug}_s{seed}.mp4"
    mp4_path = out_dir / fname

    worker.update_job(
        jid,
        progress=95,
        message=f"Encoding {len(all_frames)} frames ({len(all_frames) / fps:.1f}s @ {fps}fps) to H.264 MP4...",
    )
    encode_frames_to_mp4_atomic(all_frames, fps, mp4_path)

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
    worker.update_job(
        jid,
        status="done",
        progress=100,
        elapsed_sec=elapsed,
        remediation="",
        message=f"Video ready ({engine_tag}, {len(all_frames)}f / {total_sec:.1f}s @ {fps}fps) in {elapsed:.1f}s -> {mp4_path.name}",
        outputs=[out_item],
    )


def run_wan_5b_segment(
    worker: Any,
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
    import nodes
    import numpy as np
    import torch
    from comfy_extras import nodes_wan

    span = pct_hi - pct_lo
    worker.sync_comfy_extra_paths()
    wan_model, wan_clip, wan_vae = worker.ensure_wan_5b(jid)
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

    worker.update_job(
        jid,
        progress=int(pct_lo + span * 0.10),
        message=f"{seg_label} • Wan 5B ({frames}f @ {w}×{h}): encoding...",
    )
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
        worker.check_cancelled(jid)
        with worker.step_progress(
            jid, pct_lo + span * 0.14, pct_lo + span * 0.90, f"{seg_label} • Wan 5B ({frames}f)"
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
        worker.check_cancelled(jid)
        worker.update_job(jid, progress=int(pct_lo + span * 0.93), message=f"{seg_label} • Decoding Wan 5B frames...")
        v_dec = vae_dec.decode(wan_vae, v_smp)[0]
        frames_np = (v_dec.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return frames_np, "wan5b"


def _flush_comfy_vram() -> None:
    import comfy.model_management as mm
    import torch

    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_wan_14b_segment(
    worker: Any,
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
    import nodes
    import numpy as np
    import torch
    from comfy_extras import nodes_wan

    span = pct_hi - pct_lo
    worker.sync_comfy_extra_paths()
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

    worker.update_job(jid, progress=int(pct_lo), message=f"{seg_label} • Wan 14B: Encoding text & first frame...")
    worker.unload_all()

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
        _flush_comfy_vram()

        adv_sampler = nodes.KSamplerAdvanced()
        lora_only = nodes.LoraLoaderModelOnly()
        unet_loader = nodes.UNETLoader()

        worker.check_cancelled(jid)
        pair_note = f" + paired {high_lora1}" if paired1 else (f" + {high_lora1}" if has_user_lora else "")
        s1_prefix = f"{seg_label} • Wan 14B Stage 1/2 (High-Noise{pair_note})"
        worker.update_job(jid, progress=int(pct_lo + span * 0.12), message=f"{s1_prefix} • Loading expert...")
        high_m = unet_loader.load_unet(WAN_14B_HIGH, "default")[0]
        high_m = apply_sd3_shift(high_m, shift=5.0)
        high_m = lora_only.load_lora_model_only(high_m, WAN_14B_LORA_HIGH, 1.0)[0]
        if has_user_lora:
            high_m = lora_only.load_lora_model_only(high_m, high_lora1, user_lora_str)[0]
        if has_user_lora2:
            high_m = lora_only.load_lora_model_only(high_m, high_lora2, user_lora2_str)[0]

        with worker.step_progress(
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
        _flush_comfy_vram()

        worker.check_cancelled(jid)
        low_note = f" + paired {low_lora1}" if paired1 else (f" + {low_lora1}" if has_user_lora else "")
        s2_prefix = f"{seg_label} • Wan 14B Stage 2/2 (Detail Polish{low_note})"
        worker.update_job(jid, progress=int(pct_lo + span * 0.52), message=f"{s2_prefix} • Loading expert...")
        low_m = unet_loader.load_unet(WAN_14B_LOW, "default")[0]
        low_m = apply_sd3_shift(low_m, shift=5.0)
        low_m = lora_only.load_lora_model_only(low_m, WAN_14B_LORA_LOW, 1.0)[0]
        if has_user_lora:
            low_m = lora_only.load_lora_model_only(low_m, low_lora1, user_lora_str)[0]
        if has_user_lora2:
            low_m = lora_only.load_lora_model_only(low_m, low_lora2, user_lora2_str)[0]

        with worker.step_progress(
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
        _flush_comfy_vram()

        worker.check_cancelled(jid)
        worker.update_job(
            jid,
            progress=int(pct_lo + span * 0.92),
            message=f"{seg_label} • Decoding {frames} video frames ({w}×{h})...",
        )
        wan_vae = nodes.VAELoader().load_vae(WAN_14B_VAE)[0]
        v_dec = nodes.VAEDecode().decode(wan_vae, s2_lat)[0]
        frames_np = (v_dec.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        del wan_vae
        _flush_comfy_vram()

    return frames_np, "wan14b"
