"""
Media I/O helpers for Graphless: safe Pillow RGB/mask decoding, PNG embedded recipes,
video frame extraction, and atomic PNG / H.264 MP4 file writers.

All heavy libraries (`PIL`, `av`) are imported lazily inside functions so headless
unit tests and CLI tools can import this module without ML/media dependencies.
"""
import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    LEGACY_PNG_RECIPE_KEY,
    MAX_DECODED_IMAGE_PIXELS,
    PNG_RECIPE_KEY,
)


def load_pil_from_inputs(img_path: str, img_b64: str) -> Any:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_DECODED_IMAGE_PIXELS
    if img_path:
        with Image.open(img_path) as im:
            return im.convert("RGB")
    raw_b64 = img_b64.split(",")[-1]
    with Image.open(io.BytesIO(base64.b64decode(raw_b64))) as im:
        return im.convert("RGB")


def load_mask_pil_from_b64(mask_b64: str) -> Any:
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


def extract_last_frame_pil(video_path: str) -> Any:
    from PIL import Image

    frames, _fps = read_video_frames_rgb(video_path)
    return Image.fromarray(frames[-1], mode="RGB")


def save_png_atomic(img: Any, fpath: Path, recipe_payload: Optional[Dict[str, Any]] = None) -> None:
    from PIL.PngImagePlugin import PngInfo

    png_meta = None
    if recipe_payload is not None:
        png_meta = PngInfo()
        png_meta.add_text(PNG_RECIPE_KEY, json.dumps(recipe_payload))

    tmp_fpath = fpath.parent / f".tmp_{fpath.name}"
    try:
        if png_meta is not None:
            img.save(tmp_fpath, format="PNG", pnginfo=png_meta)
        else:
            img.save(tmp_fpath, format="PNG")
        os.replace(str(tmp_fpath), str(fpath))
    finally:
        if tmp_fpath.exists():
            tmp_fpath.unlink()


def encode_frames_to_mp4_atomic(frames: List[Any], fps: int, mp4_path: Path) -> None:
    import av

    tmp_mp4_path = mp4_path.parent / f".tmp_{mp4_path.name}"
    try:
        container = av.open(str(tmp_mp4_path), mode="w")
        try:
            stream = container.add_stream("libx264", rate=fps)
            stream.width = int(frames[0].shape[1])
            stream.height = int(frames[0].shape[0])
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "20", "preset": "fast"}
            for frm in frames:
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
