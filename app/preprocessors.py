"""
CPU-only (0 GPU VRAM) ControlNet preprocessors for Local AI Studio:
- pose  : DWPose ONNX (yolox_l.onnx + dw-ll_ucoco_384.onnx) -> OpenPose-18 + Hands/Face skeleton
- depth : Depth-Anything-V2-Small-hf (HuggingFace transformers) -> 3D depth silhouette
- edges : OpenCV soft Canny edge contours
"""
import json
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "engine-manifest.json"
COMFY_DIR = REPO_ROOT / "engine" / "ComfyUI"
DWPOSE_DIR = COMFY_DIR / "models" / "controlnet" / "preprocessors" / "dwpose"
YOLOX_PATH = DWPOSE_DIR / "yolox_l.onnx"
DWPOSE_PATH = DWPOSE_DIR / "dw-ll_ucoco_384.onnx"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def _pinned_depth_revision() -> str:
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return str(data.get("transformers_models", {}).get("depth", {}).get("revision") or "")
    except Exception:
        return ""

_LOCK = threading.Lock()
_YOLOX_SESS = None
_POSE_SESS = None
_DEPTH_PROC = None
_DEPTH_MODEL = None

# Standard OpenPose-18 limb connectivity (1-indexed pairs converted to 0-indexed)
_LIMB_SEQ: List[Tuple[int, int]] = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]
_COLORS: List[Tuple[int, int, int]] = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
    (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
]
_HAND_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def detect_aspect(width: int, height: int) -> str:
    ar = float(width) / float(max(1, height))
    if ar >= 1.45:
        return "wide"
    if ar >= 1.15:
        return "landscape"
    if ar >= 0.85:
        return "square"
    return "portrait"


def _letterbox_rgb(pil_img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src = pil_img.convert("RGB")
    sw, sh = src.size
    scale = min(float(target_w) / float(max(1, sw)), float(target_h) / float(max(1, sh)))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def _smart_cover_rgb(pil_img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src = pil_img.convert("RGB")
    sw, sh = src.size
    target_ar = float(target_w) / float(max(1, target_h))
    src_ar = float(sw) / float(max(1, sh))
    if src_ar > target_ar:
        new_w = max(1, int(round(sh * target_ar)))
        left = (sw - new_w) // 2
        return src.crop((left, 0, left + new_w, sh)).resize((target_w, target_h), Image.Resampling.LANCZOS)
    new_h = max(1, int(round(sw / target_ar)))
    top = max(0, int((sh - new_h) * 0.25))
    return src.crop((0, top, sw, min(sh, top + new_h))).resize((target_w, target_h), Image.Resampling.LANCZOS)


def _get_dwpose_sessions():
    global _YOLOX_SESS, _POSE_SESS
    with _LOCK:
        if _YOLOX_SESS is None or _POSE_SESS is None:
            import onnxruntime as ort

            if not YOLOX_PATH.is_file() or not DWPOSE_PATH.is_file():
                raise FileNotFoundError(
                    f"DWPose ONNX models missing in {DWPOSE_DIR}. Expected yolox_l.onnx and dw-ll_ucoco_384.onnx."
                )
            providers = ["CPUExecutionProvider"]
            _YOLOX_SESS = ort.InferenceSession(str(YOLOX_PATH), providers=providers)
            _POSE_SESS = ort.InferenceSession(str(DWPOSE_PATH), providers=providers)
    return _YOLOX_SESS, _POSE_SESS


def _get_depth_model():
    global _DEPTH_PROC, _DEPTH_MODEL
    with _LOCK:
        if _DEPTH_PROC is None or _DEPTH_MODEL is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            rev = _pinned_depth_revision() or None
            try:
                _DEPTH_PROC = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID, revision=rev, local_files_only=True)
                _DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, revision=rev, local_files_only=True)
            except Exception:
                _DEPTH_PROC = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID, revision=rev)
                _DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, revision=rev)
            _DEPTH_MODEL.eval()
    return _DEPTH_PROC, _DEPTH_MODEL


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thr)[0]
        order = order[inds + 1]
    return keep


def _detect_people_yolox(sess, bgr: np.ndarray, score_thr: float = 0.30) -> List[Tuple[float, float, float, float]]:
    inp_sz = (640, 640)
    ih, iw = bgr.shape[:2]
    padded = np.full((inp_sz[0], inp_sz[1], 3), 114, dtype=np.uint8)
    ratio = min(float(inp_sz[0]) / float(ih), float(inp_sz[1]) / float(iw))
    rw, rh = int(iw * ratio), int(ih * ratio)
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    padded[:rh, :rw] = resized

    blob = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)
    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: blob})[0][0]  # (8400, 85)

    # Decode YOLOX grids + strides (standard yzd-v/DWPose export)
    grids = []
    expanded_strides = []
    for stride in (8, 16, 32):
        hs = inp_sz[0] // stride
        ws = inp_sz[1] // stride
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
    grids_arr = np.concatenate(grids, axis=0).astype(np.float32)
    strides_arr = np.concatenate(expanded_strides, axis=0).astype(np.float32)

    pred = out.copy()
    if pred.shape[0] == grids_arr.shape[0]:
        pred[:, :2] = (pred[:, :2] + grids_arr) * strides_arr
        pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -10.0, 10.0)) * strides_arr

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:5] * pred[:, 5:]
    cls_idx = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), cls_idx]

    # COCO class 0 = person
    mask = (cls_idx == 0) & (scores >= score_thr)
    if not np.any(mask):
        return []
    b = boxes_xywh[mask]
    s = scores[mask]
    x1 = (b[:, 0] - b[:, 2] * 0.5) / ratio
    y1 = (b[:, 1] - b[:, 3] * 0.5) / ratio
    x2 = (b[:, 0] + b[:, 2] * 0.5) / ratio
    y2 = (b[:, 1] + b[:, 3] * 0.5) / ratio
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
    keep = _nms(boxes_xyxy, s, iou_thr=0.45)

    result: List[Tuple[float, float, float, float]] = []
    for idx in keep[:4]:
        bx1, by1, bx2, by2 = boxes_xyxy[idx]
        result.append((
            float(np.clip(bx1, 0, iw - 1)),
            float(np.clip(by1, 0, ih - 1)),
            float(np.clip(bx2, 1, iw)),
            float(np.clip(by2, 1, ih)),
        ))
    return result


def _estimate_wholebody(pose_sess, rgb: np.ndarray, bbox: Tuple[float, float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Run dw-ll_ucoco_384.onnx on one person bbox; returns (kpts[133, 2], scores[133])."""
    in_w, in_h = 288, 384
    aspect = float(in_w) / float(in_h)
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = max(16.0, x2 - x1)
    bh = max(16.0, y2 - y1)

    if bw > aspect * bh:
        bh = bw / aspect
    elif bw < aspect * bh:
        bw = bh * aspect
    bw *= 1.25
    bh *= 1.25

    src_pts = np.array([
        [cx - bw * 0.5, cy - bh * 0.5],
        [cx + bw * 0.5, cy - bh * 0.5],
        [cx - bw * 0.5, cy + bh * 0.5],
    ], dtype=np.float32)
    dst_pts = np.array([
        [0.0, 0.0],
        [float(in_w), 0.0],
        [0.0, float(in_h)],
    ], dtype=np.float32)
    warp_mat = cv2.getAffineTransform(src_pts, dst_pts)
    inv_mat = cv2.getAffineTransform(dst_pts, src_pts)

    crop = cv2.warpAffine(rgb, warp_mat, (in_w, in_h), flags=cv2.INTER_LINEAR)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    norm = (crop.astype(np.float32) - mean) / std
    inp_tensor = norm.transpose(2, 0, 1)[None, ...].astype(np.float32)

    inp_name = pose_sess.get_inputs()[0].name
    outputs = pose_sess.run(None, {inp_name: inp_tensor})
    simcc_x, simcc_y = outputs[0][0], outputs[1][0]  # (133, 576), (133, 768)

    loc_x = np.argmax(simcc_x, axis=1).astype(np.float32) / 2.0
    loc_y = np.argmax(simcc_y, axis=1).astype(np.float32) / 2.0
    val_x = np.max(simcc_x, axis=1)
    val_y = np.max(simcc_y, axis=1)
    scores = np.minimum(val_x, val_y)

    # Map crop coords back into canvas coords via inverse affine matrix
    pts = np.stack([loc_x, loc_y, np.ones_like(loc_x)], axis=1)  # (133, 3)
    orig_pts = (inv_mat @ pts.T).T  # (133, 2)
    return orig_pts, scores


def _coco17_to_openpose18(kpts: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    op_kpts = np.zeros((18, 2), dtype=np.float32)
    op_scores = np.zeros((18,), dtype=np.float32)
    # Mapping from OpenPose-18 index -> COCO-17 index (-1 = computed neck)
    mapping = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
    for oi, ci in enumerate(mapping):
        if ci == -1:
            op_kpts[oi] = (kpts[5] + kpts[6]) * 0.5
            op_scores[oi] = min(float(scores[5]), float(scores[6]))
        else:
            op_kpts[oi] = kpts[ci]
            op_scores[oi] = float(scores[ci])
    return op_kpts, op_scores


def _draw_openpose_person(canvas: np.ndarray, kpts: np.ndarray, scores: np.ndarray, thr: float = 0.30) -> int:
    h, w = canvas.shape[:2]
    stick_w = max(3, int(round(min(h, w) / 140.0)))
    joint_r = max(3, int(round(min(h, w) / 130.0)))

    op_kpts, op_scores = _coco17_to_openpose18(kpts, scores)
    valid_body = int(np.sum(op_scores >= thr))

    # Colored body limb ellipses
    for idx, (a, b) in enumerate(_LIMB_SEQ):
        if op_scores[a] < thr or op_scores[b] < thr:
            continue
        xa, ya = op_kpts[a]
        xb, yb = op_kpts[b]
        mx = int(round((xa + xb) * 0.5))
        my = int(round((ya + yb) * 0.5))
        length = math.hypot(xb - xa, yb - ya)
        if length < 1.5:
            continue
        angle = math.degrees(math.atan2(yb - ya, xb - xa))
        poly = cv2.ellipse2Poly((mx, my), (int(length * 0.5), stick_w), int(angle), 0, 360, 1)
        col = _COLORS[idx % len(_COLORS)]
        cv2.fillConvexPoly(canvas, poly, col)

    # Colored body joints
    for i in range(18):
        if op_scores[i] < thr:
            continue
        px, py = int(round(op_kpts[i, 0])), int(round(op_kpts[i, 1]))
        cv2.circle(canvas, (px, py), joint_r, _COLORS[i % len(_COLORS)], thickness=-1)

    # Hand skeletons (indices 91..111 and 112..132)
    for start in (91, 112):
        for ei, (ha, hb) in enumerate(_HAND_EDGES):
            ia, ib = start + ha, start + hb
            if scores[ia] < thr or scores[ib] < thr:
                continue
            pa = (int(round(kpts[ia, 0])), int(round(kpts[ia, 1])))
            pb = (int(round(kpts[ib, 0])), int(round(kpts[ib, 1])))
            hue = int((ei / float(len(_HAND_EDGES))) * 179)
            hsv_px = np.uint8([[[hue, 255, 255]]])
            rgb_col = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2RGB)[0, 0]
            cv2.line(canvas, pa, pb, (int(rgb_col[0]), int(rgb_col[1]), int(rgb_col[2])), max(1, stick_w // 2))
        for j in range(21):
            ij = start + j
            if scores[ij] >= thr:
                cv2.circle(canvas, (int(round(kpts[ij, 0])), int(round(kpts[ij, 1]))), max(1, joint_r // 2), (0, 0, 255), -1)

    # Subtle face dots (indices 23..90)
    for fi in range(23, 91):
        if scores[fi] >= thr:
            cv2.circle(canvas, (int(round(kpts[fi, 0])), int(round(kpts[fi, 1]))), max(1, joint_r // 3), (255, 255, 255), -1)

    return valid_body


def _extract_pose(pil_img: Image.Image, target_w: int, target_h: int) -> Tuple[Image.Image, Dict[str, Any]]:
    yolox_sess, pose_sess = _get_dwpose_sessions()
    fitted = _letterbox_rgb(pil_img, target_w, target_h)
    rgb = np.asarray(fitted, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    boxes = _detect_people_yolox(yolox_sess, bgr, score_thr=0.30)
    # Try detected person boxes first; always also compare full-frame fallback for extreme poses
    best_results: List[Tuple[np.ndarray, np.ndarray]] = []
    max_joints = 0
    for box in boxes:
        kpts, scores = _estimate_wholebody(pose_sess, rgb, box)
        valid = int(np.sum(scores[:17] >= 0.30))
        best_results.append((kpts, scores))
        max_joints = max(max_joints, valid)

    if not boxes or max_joints < 7:
        full_box = (0.0, 0.0, float(target_w), float(target_h))
        fkpts, fscores = _estimate_wholebody(pose_sess, rgb, full_box)
        fvalid = int(np.sum(fscores[:17] >= 0.30))
        if fvalid > max_joints:
            best_results = [(fkpts, fscores)]
            max_joints = fvalid

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    total_body_joints = 0
    for kpts, scores in best_results:
        total_body_joints = max(total_body_joints, _draw_openpose_person(canvas, kpts, scores, thr=0.30))

    note = f"DWPose skeleton extracted ({total_body_joints}/18 body joints detected — ignores clothes, hair & UI text)."
    if total_body_joints < 6:
        note = (
            f"Only {total_body_joints}/18 body joints detected on this extreme/occluded pose. "
            "Try switching Mode to '3D Depth Silhouette' for much stronger pose lock!"
        )
    elif total_body_joints < 11:
        note = (
            f"DWPose extracted {total_body_joints}/18 joints. If hands or hips drift, "
            "try '3D Depth Silhouette' mode too."
        )
    return Image.fromarray(canvas, mode="RGB"), {
        "mode": "pose",
        "joints_detected": total_body_joints,
        "people_detected": len(best_results),
        "note": note,
    }


def _extract_depth(pil_img: Image.Image, target_w: int, target_h: int) -> Tuple[Image.Image, Dict[str, Any]]:
    import torch

    proc, model = _get_depth_model()
    fitted = _smart_cover_rgb(pil_img, target_w, target_h)
    inputs = proc(images=fitted, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.predicted_depth
    depth = torch.nn.functional.interpolate(
        pred.unsqueeze(1),
        size=(target_h, target_w),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()
    dmin, dmax = float(depth.min()), float(depth.max())
    norm = (depth - dmin) / max(1e-6, dmax - dmin)
    gray = (norm * 255.0).clip(0, 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    return Image.fromarray(rgb, mode="RGB"), {
        "mode": "depth",
        "note": "3D body depth silhouette extracted (ignores colors & outfits; ideal for extreme horizontal poses!).",
    }


def _extract_edges(pil_img: Image.Image, target_w: int, target_h: int) -> Tuple[Image.Image, Dict[str, Any]]:
    fitted = _letterbox_rgb(pil_img, target_w, target_h)
    rgb = np.asarray(fitted, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 80, 180)
    out = np.stack([edges, edges, edges], axis=-1)
    return Image.fromarray(out, mode="RGB"), {
        "mode": "edges",
        "note": "Clean contour outline extracted (copies exact silhouette & framing).",
    }


def extract_control_image(pil_img: Image.Image, mode: str, target_w: int, target_h: int) -> Tuple[Image.Image, Dict[str, Any]]:
    m = (mode or "pose").strip().lower()
    if m == "depth":
        return _extract_depth(pil_img, target_w, target_h)
    if m in ("edges", "canny"):
        return _extract_edges(pil_img, target_w, target_h)
    return _extract_pose(pil_img, target_w, target_h)
