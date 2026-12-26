"""
SDXL / Illustrious image generation, ControlNet Union (Pose / Depth / Canny),
Img2Img Remix, feathered Brush Inpainting, and 2x Tiled Hi-Res Upscaling pipelines.
"""
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config import (
    SAMPLER_PRESETS,
    UNION_TYPE_MAP,
    list_upscale_models,
    list_user_loras,
    safe_float,
    safe_int,
)
from media_io import (
    load_mask_pil_from_b64,
    load_pil_from_inputs,
    read_png_recipe,
    save_png_atomic,
)
from prompt_parser import parse_natural_request, slugify


def run_image_pipeline(worker: Any, jid: str, spec: Dict[str, Any]) -> None:
    import nodes
    import numpy as np
    import preprocessors
    import torch
    from PIL import Image, ImageFilter

    t0 = time.time()
    worker.update_job(jid, status="running", progress=4, message="Preparing GPU image pipeline...")
    t_load_start = time.time()
    model, clip, vae, active_ckpt, was_cold_load = worker.ensure_sdxl(jid, str(spec.get("checkpoint", "") or ""))
    load_sec = max(0.0, time.time() - t_load_start)

    avail_loras = list_user_loras()
    lora_loader = nodes.LoraLoader()

    lora_name = str(spec.get("lora_name", "") or "").strip()
    lora_str = safe_float(spec.get("lora_strength"), 0.80, 0.0, 1.5)
    if lora_name and lora_name in avail_loras:
        worker.update_job(jid, progress=8, message=f"Applying LoRA {lora_name} ({lora_str:.2f})...")
        model, clip = lora_loader.load_lora(model, clip, lora_name, lora_str, lora_str)

    lora2_name = str(spec.get("lora2_name", "") or "").strip()
    lora2_str = safe_float(spec.get("lora2_strength"), 0.70, 0.0, 1.5)
    if lora2_name and lora2_name != lora_name and lora2_name in avail_loras:
        worker.update_job(jid, progress=9, message=f"Stacking 2nd LoRA {lora2_name} ({lora2_str:.2f})...")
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

    ctrl_path = str(spec.get("control_image_path", "") or "").strip()
    ctrl_b64 = str(spec.get("control_image_b64", "") or "").strip()
    has_control = bool(ctrl_path or ctrl_b64)
    ctrl_prep_sec = 0.0
    sample_sec = 0.0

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
                remix_fitted = (
                    remix_pil.resize((w, h), Image.Resampling.LANCZOS)
                    if remix_pil.size != (w, h)
                    else remix_pil.copy()
                )
            else:
                remix_fitted = preprocessors._smart_cover_rgb(remix_pil, w, h)

            remix_np = np.asarray(remix_fitted, dtype=np.float32) / 255.0
            remix_tensor = torch.from_numpy(remix_np).unsqueeze(0)

            if has_inpaint:
                worker.update_job(
                    jid,
                    progress=10,
                    message=f"Preparing feathered Inpaint mask ({w}×{h}, denoise {denoise:.2f})...",
                )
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
                worker.update_job(
                    jid,
                    progress=10,
                    message=f"Encoding source image for Img2Img Remix (denoise {denoise:.2f})...",
                )
                base_remix_latent = nodes.VAEEncode().encode(vae, remix_tensor)[0]
                remix_label = f" [remix {denoise:.2f}]"
            worker.check_cancelled(jid)

        ctrl_label = ""
        if has_control:
            from comfy_extras import nodes_controlnet

            t_ctrl0 = time.time()
            ctrl_mode = str(spec.get("control_mode", "pose")).lower()
            if ctrl_mode not in UNION_TYPE_MAP:
                ctrl_mode = "pose"
            ctrl_strength = float(spec.get("control_strength", 0.80))
            ctrl_end_pct = float(spec.get("control_end_percent", 0.85))
            worker.update_job(jid, progress=12, message=f"Extracting {ctrl_mode} map from reference image...")
            ref_pil = load_pil_from_inputs(ctrl_path, ctrl_b64)
            ctrl_pil, _meta = preprocessors.extract_control_image(ref_pil, ctrl_mode, w, h)
            ctrl_np = np.asarray(ctrl_pil, dtype=np.float32) / 255.0
            ctrl_tensor = torch.from_numpy(ctrl_np).unsqueeze(0)

            cn = worker.ensure_controlnet(jid)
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
            ctrl_prep_sec = max(0.0, time.time() - t_ctrl0)
            worker.check_cancelled(jid)

        t_sample_start = time.time()
        for i in range(count):
            worker.check_cancelled(jid)
            seed_i = base_seed + i * 7919
            span_start = 14.0 + (float(i) / float(count)) * 82.0
            span_end = 14.0 + ((float(i) + 0.90) / float(count)) * 82.0
            step_prefix = f"Image {i + 1}/{count} ({w}×{h}){remix_label}{ctrl_label}"
            worker.update_job(jid, progress=int(span_start), message=f"{step_prefix} • Starting...")

            if base_remix_latent is not None:
                lat = {"samples": base_remix_latent["samples"].clone()}
                if "noise_mask" in base_remix_latent:
                    lat["noise_mask"] = base_remix_latent["noise_mask"].clone()
            else:
                lat = latent_gen.generate(w, h, 1)[0]

            with worker.step_progress(jid, span_start, span_end, step_prefix):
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

            worker.update_job(jid, progress=int(span_end) + 1, message=f"{step_prefix} • Decoding PNG...")
            dec = decoder.decode(vae, smp)[0]
            arr = (dec[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            if comp_alpha_pil is not None and remix_fitted is not None:
                img = Image.composite(img, remix_fitted, comp_alpha_pil)

            embed_recipe = bool(spec.get("embed_recipe", True))
            recipe_payload = None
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

            fname = f"{stamp}_{slug}_{i + 1:02d}_s{seed_i}.png"
            fpath = out_dir / fname
            save_png_atomic(img, fpath, recipe_payload=recipe_payload)
            outputs.append({
                "kind": "image",
                "filename": fname,
                "path": str(fpath),
                "seed": seed_i,
                "width": w,
                "height": h,
            })
            worker.update_job(jid, outputs=list(outputs))
        sample_sec = max(0.01, time.time() - t_sample_start)

    elapsed = round(max(0.0, time.time() - t0), 1)
    perf_meta = {
        "sample_sec": round(sample_sec, 2),
        "load_sec": round(load_sec, 2),
        "ctrl_prep_sec": round(ctrl_prep_sec, 2),
        "steps": steps,
        "count": count,
        "pixels": w * h,
        "has_control": has_control,
        "cold_load": bool(was_cold_load),
    }
    worker.update_job(
        jid,
        status="done",
        progress=100,
        elapsed_sec=elapsed,
        remediation="",
        message=f"Done! Generated {count} image(s) in {elapsed:.1f}s -> {out_dir}",
        outputs=outputs,
        perf=perf_meta,
    )


def run_upscale_pipeline(worker: Any, jid: str, spec: Dict[str, Any]) -> None:
    """One-click 2x crisp image upscaler (uses ESRGAN if installed + Tiled VAE SDXL/Illustrious Hi-Res detail pass)."""
    import nodes
    import numpy as np
    import torch
    from PIL import Image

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
    worker.update_job(
        jid,
        status="running",
        progress=5,
        message=f"Preparing 2× Hi-Res Upscale ({src_pil.width}×{src_pil.height} -> {up_w}×{up_h})...",
    )
    worker.sync_comfy_extra_paths()
    model, clip, vae, active_ckpt, _was_cold = worker.ensure_sdxl(jid, ckpt_hint)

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
                worker.update_job(jid, progress=10, message=f"Running neural upscaler ({used_esrgan})...")
                src_np = np.asarray(src_pil, dtype=np.float32) / 255.0
                src_tensor = torch.from_numpy(src_np).unsqueeze(0)
                up_loader_out = nodes_upscale_model.UpscaleModelLoader.execute(used_esrgan)
                up_model = up_loader_out[0] if isinstance(up_loader_out, (tuple, list)) else up_loader_out.result[0]
                up_img_out = nodes_upscale_model.ImageUpscaleWithModel.execute(up_model, src_tensor)
                up_tensor_raw = up_img_out[0] if isinstance(up_img_out, (tuple, list)) else up_img_out.result[0]
                up_arr = (up_tensor_raw[0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                del up_model, up_tensor_raw
                pre_pil = Image.fromarray(up_arr)
                upscaled_pil = (
                    pre_pil.resize((up_w, up_h), Image.Resampling.LANCZOS)
                    if pre_pil.size != (up_w, up_h)
                    else pre_pil
                )
            except Exception:
                used_esrgan = ""
                upscaled_pil = src_pil.resize((up_w, up_h), Image.Resampling.LANCZOS)
        else:
            upscaled_pil = src_pil.resize((up_w, up_h), Image.Resampling.LANCZOS)

        worker.check_cancelled(jid)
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

            worker.update_job(jid, progress=15, message=f"Tiled VAE encoding ({up_w}×{up_h})...")
            up_np = np.asarray(upscaled_pil, dtype=np.float32) / 255.0
            up_tensor = torch.from_numpy(up_np).unsqueeze(0)
            lat = nodes.VAEEncodeTiled().encode(vae, up_tensor, 512, 64)[0]
            worker.check_cancelled(jid)

            prefix = f"2× Hi-Res Refine ({up_w}×{up_h})"
            with worker.step_progress(jid, 20.0, 88.0, prefix):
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
            worker.check_cancelled(jid)
            worker.update_job(jid, progress=92, message=f"Tiled VAE decoding ({up_w}×{up_h})...")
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
    up_recipe = None
    if embed_recipe:
        up_recipe = dict(recipe) if recipe else {"prompt": "", "checkpoint": active_ckpt}
        up_recipe["upscaled_to"] = f"{up_w}x{up_h}"

    save_png_atomic(final_img, fpath, recipe_payload=up_recipe)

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
    worker.update_job(
        jid,
        status="done",
        progress=100,
        elapsed_sec=elapsed,
        remediation="",
        message=f"Upscaled to {up_w}×{up_h} ({method_tag}) in {elapsed:.1f}s -> {fname}",
        outputs=[out_item],
    )
