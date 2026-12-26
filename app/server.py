"""
HTTP Web Server & CLI Entrypoint for Graphless — Free, Local & Uncensored Image + Video Gen.
- Enforces loopback Host (DNS-rebinding defense), strict CSP (zero unsafe-inline), CSRF guards, and output confinement
- Optional cryptographic token/cookie authentication (`STUDIO_API_TOKEN` or `--require-auth`) for multi-user / tunnel setups
- Exposes `/api/diagnostics`, `/api/licenses`, `/api/recipe`, chunked HTTP Range media streaming, and `--doctor` / `--self-test`
"""
import argparse
import base64
import errno
import hmac
import http.cookies
import io
import json
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

STUDIO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDIO_DIR))

from config import (  # noqa: E402
    ASPECT_MAP,
    COMFY_DIR,
    DirectoryAuthorizationError,
    HTML_CSP,
    MAX_JSON_BODY_BYTES,
    PNG_RECIPE_KEY,
    PRESETS,
    SAMPLER_PRESETS,
    SCRIPTS_DIR,
    STATIC_DIR,
    STREAM_CHUNK_BYTES,
    STUDIO_VERSION,
    UNION_TYPE_MAP,
    collect_runtime_licenses,
    get_extra_model_dir,
    get_output_dir,
    is_favorite_file,
    list_checkpoints,
    list_gallery_files,
    list_user_loras,
    resolve_output_media_path,
    safe_float,
    safe_int,
    set_allow_external_pickle_models,
    set_extra_model_dir,
    set_output_dir,
    snap_wan_frames,
    toggle_favorite_file,
)
from diagnostics import classify_exception, collect_diagnostics, format_doctor_report  # noqa: E402
from prompt_parser import parse_natural_request  # noqa: E402


def pick_folder_dialog(initial_dir: str) -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    chosen = filedialog.askdirectory(initialdir=initial_dir, title="Choose Output Folder for Generated Media")
    root.destroy()
    return chosen or None


class PayloadError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StudioHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        api_token: Optional[str] = None,
        allow_arbitrary_dirs: bool = False,
    ):
        super().__init__(server_address, RequestHandlerClass)
        self.api_token: Optional[str] = api_token
        self.allow_arbitrary_dirs: bool = bool(allow_arbitrary_dirs)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _expected_token(self) -> Optional[str]:
        return getattr(self.server, "api_token", None)

    def _can_authorize_dirs(self) -> bool:
        """
        Arbitrary new directory paths submitted over HTTP are only permitted when the caller
        has authenticated via --require-auth / STUDIO_API_TOKEN or the host explicitly opted
        into --allow-arbitrary-dirs. Otherwise new roots must be granted via the native OS folder dialog
        or CLI startup flags.
        """
        return bool(self._expected_token()) or bool(getattr(self.server, "allow_arbitrary_dirs", False))

    def _send_security_headers(self, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_html:
            self.send_header("Content-Security-Policy", HTML_CSP)

    def _drain_small_unread_post_body(self) -> None:
        if getattr(self, "command", "") != "POST" or getattr(self, "_body_consumed", False):
            return
        self._body_consumed = True
        try:
            clen = int(self.headers.get("Content-Length", "0"))
            if 0 < clen <= 65536:
                self.rfile.read(clen)
        except Exception:
            pass

    def _send_json(self, payload: Any, code: int = 200) -> None:
        self._drain_small_unread_post_body()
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

    def _extract_request_token(self) -> str:
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            return auth_hdr[7:].strip()
        x_tok = (self.headers.get("X-Studio-Token") or "").strip()
        if x_tok:
            return x_tok
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            jar = http.cookies.SimpleCookie()
            try:
                jar.load(raw_cookie)
                if "studio_session" in jar:
                    return jar["studio_session"].value
            except Exception:
                pass
        return ""

    def _check_auth(self) -> bool:
        expected = self._expected_token()
        if not expected:
            return True
        provided = self._extract_request_token()
        if provided and hmac.compare_digest(provided, expected):
            return True
        self._send_json(
            {
                "ok": False,
                "error": "Authentication required. Open the tokenized launch URL or pass Authorization: Bearer <STUDIO_API_TOKEN>.",
            },
            401,
        )
        return False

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
        self._body_consumed = True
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
            expected = self._expected_token()
            set_session_cookie = False
            if expected:
                url_tok = qs.get("token", [""])[0]
                if url_tok and hmac.compare_digest(url_tok, expected):
                    set_session_cookie = True
                elif not self._check_auth():
                    return
            html = (STUDIO_DIR / "index.html").read_bytes()
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                if set_session_cookie and expected:
                    self.send_header("Set-Cookie", f"studio_session={expected}; HttpOnly; SameSite=Strict; Path=/")
                self._send_security_headers(is_html=True)
                self.end_headers()
                self.wfile.write(html)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        if path.startswith("/static/"):
            rel_name = path[len("/static/"):]
            if not rel_name or "/" in rel_name or "\\" in rel_name or rel_name.startswith("."):
                self._send_json({"error": "Static asset not found"}, 404)
                return
            asset = (STATIC_DIR / rel_name).resolve()
            if asset.parent != STATIC_DIR.resolve() or asset.suffix.lower() not in {".css", ".js"} or not asset.is_file():
                self._send_json({"error": "Static asset not found"}, 404)
                return
            raw = asset.read_bytes()
            ctype = "text/css; charset=utf-8" if asset.suffix.lower() == ".css" else "application/javascript; charset=utf-8"
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self._send_security_headers(is_html=False)
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return

        if not self._check_auth():
            return

        if path == "/api/status":
            from worker import get_worker

            worker = get_worker()
            out_dir = get_output_dir()
            self._send_json({
                "ok": True,
                "version": STUDIO_VERSION,
                "auth_enabled": bool(self._expected_token()),
                "output_dir": str(out_dir),
                "extra_model_dir": get_extra_model_dir(),
                "gpu": worker.get_gpu_info(),
                "presets": {k: v["label"] for k, v in PRESETS.items()},
                "samplers": {k: v[2] for k, v in SAMPLER_PRESETS.items()},
                "jobs": worker.list_jobs(),
                "gallery": list_gallery_files(out_dir),
            })
            return

        if path == "/api/diagnostics":
            self._send_json({
                "ok": True,
                "diagnostics": collect_diagnostics(port=self._bound_port(), redact_paths=False),
            })
            return

        if path == "/api/licenses":
            self._send_json({
                "ok": True,
                "licenses": collect_runtime_licenses(),
            })
            return

        if path == "/api/job":
            from worker import get_worker

            job_id = (qs.get("id", [""])[0] or "").strip()
            if not job_id:
                self._send_json({"ok": False, "error": "Missing `id` query parameter."}, 400)
                return
            job = get_worker().get_job(job_id)
            if job is None:
                self._send_json({"ok": False, "error": f"Job '{job_id}' not found."}, 404)
                return
            self._send_json({"ok": True, "job": job})
            return

        if path == "/api/recipe":
            from worker import read_png_recipe

            req_path = qs.get("path", [""])[0]
            fpath, code, err_msg = resolve_output_media_path(req_path, {".png"})
            if fpath is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            try:
                recipe = read_png_recipe(fpath)
                if not recipe:
                    self._send_json({"ok": False, "error": "No embedded recipe metadata in this PNG."}, 404)
                    return
                self._send_json({"ok": True, "recipe": recipe})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/file":
            req_path = qs.get("path", [""])[0]
            fpath, code, err_msg = resolve_output_media_path(req_path, {".png", ".jpg", ".jpeg", ".webp", ".mp4"})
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
        if not self._check_host_header() or not self._check_auth() or not self._check_post_csrf():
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
                safe_int(body.get("count"), 0, 0, 8) or None,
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
                chosen = set_output_dir(raw_dir, grant_authorization=self._can_authorize_dirs())
                self._send_json({"ok": True, "output_dir": str(chosen), "gallery": list_gallery_files(chosen)})
            except DirectoryAuthorizationError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 403)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/pick-folder":
            try:
                chosen = pick_folder_dialog(str(get_output_dir()))
                if chosen:
                    p = set_output_dir(chosen, grant_authorization=True)
                    self._send_json({"ok": True, "output_dir": str(p), "gallery": list_gallery_files(p)})
                else:
                    self._send_json({"ok": True, "cancelled": True, "output_dir": str(get_output_dir())})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/set-extra-models":
            raw_extra = str(body.get("extra_model_dir", "") or "").strip()
            try:
                saved = set_extra_model_dir(raw_extra, grant_authorization=self._can_authorize_dirs())
                self._send_json({
                    "ok": True,
                    "extra_model_dir": saved,
                    "checkpoints": list_checkpoints(),
                    "loras": list_user_loras(),
                })
            except DirectoryAuthorizationError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 403)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/pick-extra-models":
            try:
                start_dir = get_extra_model_dir() or str(Path.home())
                chosen = pick_folder_dialog(start_dir)
                if chosen:
                    saved = set_extra_model_dir(chosen, grant_authorization=True)
                    self._send_json({
                        "ok": True,
                        "extra_model_dir": saved,
                        "checkpoints": list_checkpoints(),
                        "loras": list_user_loras(),
                    })
                else:
                    self._send_json({"ok": True, "cancelled": True, "extra_model_dir": get_extra_model_dir()})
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
            fpath, code, err_msg = resolve_output_media_path(req_path, {".png", ".jpg", ".jpeg", ".webp", ".mp4"})
            if fpath is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            if is_favorite_file(fpath):
                self._send_json(
                    {"ok": False, "error": "This file is starred as a ★ Favorite. Unstar it first before deleting."},
                    409,
                )
                return
            try:
                out_dir = get_output_dir().resolve()
                fpath.unlink()
                self._send_json({"ok": True, "deleted": str(fpath), "gallery": list_gallery_files(out_dir)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/toggle-favorite":
            req_path = str(body.get("path", "") or "").strip()
            fpath, code, err_msg = resolve_output_media_path(req_path, {".png", ".jpg", ".jpeg", ".webp", ".mp4"})
            if fpath is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            explicit = body.get("favorite") if "favorite" in body else None
            now_fav = toggle_favorite_file(fpath, explicit=explicit)
            self._send_json({
                "ok": True,
                "path": str(fpath),
                "favorite": now_fav,
                "gallery": list_gallery_files(get_output_dir()),
            })
            return

        if path == "/api/preview-control":
            import preprocessors
            from worker import load_pil_from_inputs

            img_path = str(body.get("image_path", "") or "").strip()
            img_b64 = str(body.get("image_b64", "") or "").strip()
            if not img_path and not img_b64:
                self._send_json({"ok": False, "error": "Provide a reference image first."}, 400)
                return
            if img_path:
                fpath, code, err_msg = resolve_output_media_path(img_path, {".png", ".jpg", ".jpeg", ".webp"})
                if fpath is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                img_path = str(fpath)
            mode = str(body.get("mode", "pose") or "pose").lower()
            if mode not in UNION_TYPE_MAP:
                mode = "pose"
            try:
                pil_ref = load_pil_from_inputs(img_path, img_b64)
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
                info = classify_exception(exc)
                self._send_json({
                    "ok": False,
                    "error": f"{info['title']}: {info['message']}" + (f" ({info['remediation']})" if info["remediation"] else ""),
                }, 500)
            return

        if path == "/api/generate-image":
            from worker import QueueFullError, get_worker, load_pil_from_inputs

            raw_prompt = str(body.get("prompt", "") or "").strip()
            if not raw_prompt:
                self._send_json({"ok": False, "error": "Please enter a prompt first."}, 400)
                return
            prev_out_dir = get_output_dir().resolve()
            req_out_dir = str(body.get("output_dir", "") or "").strip()
            try:
                target_out_dir = (
                    set_output_dir(req_out_dir, grant_authorization=self._can_authorize_dirs())
                    if req_out_dir
                    else prev_out_dir
                )
            except DirectoryAuthorizationError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 403)
                return
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid Output Folder: {exc}"}, 400)
                return

            ctrl_path = str(body.get("control_image_path", "") or "").strip()
            ctrl_b64 = str(body.get("control_image_b64", "") or "").strip()
            if ctrl_path:
                fpath, code, err_msg = resolve_output_media_path(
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
            inpaint_mask_b64 = str(body.get("inpaint_mask_b64", "") or "").strip()
            if inpaint_mask_b64 and not (remix_path or remix_b64):
                self._send_json({"ok": False, "error": "Inpainting requires a source image (remix_image_path or remix_image_b64)."}, 400)
                return
            if remix_path:
                rfpath, rcode, rerr = resolve_output_media_path(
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
            ctrl_strength = safe_float(body.get("control_strength"), 0.80, 0.15, 1.0)
            ctrl_end_pct = safe_float(body.get("control_end_percent"), 0.85, 0.40, 1.0)

            aspect_override = str(body.get("aspect") or "") or None
            if not aspect_override and (remix_path or remix_b64 or ctrl_path or ctrl_b64):
                try:
                    import preprocessors

                    src_for_ar = (
                        load_pil_from_inputs(remix_path, remix_b64)
                        if (remix_path or remix_b64)
                        else load_pil_from_inputs(ctrl_path, ctrl_b64)
                    )
                    aspect_override = preprocessors.detect_aspect(src_for_ar.width, src_for_ar.height)
                except Exception:
                    pass

            parsed_req = parse_natural_request(
                raw_prompt,
                str(body.get("preset", "anime_illustration") or "anime_illustration"),
                safe_int(body.get("count"), 0, 0, 8) or None,
                aspect_override,
            )
            custom_neg = str(body.get("negative_prompt", "") or "").strip()
            neg = custom_neg or parsed_req["default_negative"]
            sampler_preset = str(body.get("sampler_preset", "euler_a") or "euler_a")
            if sampler_preset not in SAMPLER_PRESETS:
                sampler_preset = "euler_a"

            try:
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
                    "steps": safe_int(body.get("steps"), 24, 8, 60),
                    "cfg": safe_float(body.get("cfg"), 6.0, 1.0, 15.0),
                    "sampler_preset": sampler_preset,
                    "seed": safe_int(body.get("seed"), 0, 0, 2_000_000_000),
                    "checkpoint": str(body.get("checkpoint", "") or "").strip(),
                    "lora_name": str(body.get("lora_name", "") or "").strip(),
                    "lora_strength": safe_float(body.get("lora_strength"), 0.80, 0.0, 1.5),
                    "lora2_name": str(body.get("lora2_name", "") or "").strip(),
                    "lora2_strength": safe_float(body.get("lora2_strength"), 0.70, 0.0, 1.5),
                    "embed_recipe": bool(body.get("embed_recipe", True)),
                    "remix_image_path": remix_path,
                    "remix_image_b64": remix_b64,
                    "inpaint_mask_b64": inpaint_mask_b64,
                    "preserve_source_dims": bool(inpaint_mask_b64 or body.get("preserve_source_dims", False)),
                    "denoise": safe_float(body.get("denoise"), 0.85 if inpaint_mask_b64 else 0.55, 0.15, 1.0),
                    "control_image_path": ctrl_path,
                    "control_image_b64": ctrl_b64,
                    "control_mode": ctrl_mode,
                    "control_strength": ctrl_strength,
                    "control_end_percent": ctrl_end_pct,
                })
            except QueueFullError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 429)
                return
            self._send_json({"ok": True, "job": job, "parsed": parsed_req})
            return

        if path == "/api/upscale-image":
            from worker import QueueFullError, get_worker

            src_path = str(body.get("image_path", "") or "").strip()
            src_b64 = str(body.get("image_b64", "") or "").strip()
            if not src_path and not src_b64:
                self._send_json({"ok": False, "error": "Provide an image_path or image_b64 to upscale."}, 400)
                return
            prev_out_dir = get_output_dir().resolve()
            req_out_dir = str(body.get("output_dir", "") or "").strip()
            try:
                target_out_dir = (
                    set_output_dir(req_out_dir, grant_authorization=self._can_authorize_dirs())
                    if req_out_dir
                    else prev_out_dir
                )
            except DirectoryAuthorizationError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 403)
                return
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid Output Folder: {exc}"}, 400)
                return
            if src_path:
                sp, code, err_msg = resolve_output_media_path(
                    src_path,
                    {".png", ".jpg", ".jpeg", ".webp"},
                    extra_allowed_dir=prev_out_dir,
                )
                if sp is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                src_path = str(sp)
            scale = safe_float(body.get("scale"), 2.0, 1.25, 4.0)
            label_name = Path(src_path).name if src_path else "uploaded image"
            try:
                job = get_worker().enqueue_job({
                    "kind": "upscale",
                    "output_dir": str(target_out_dir),
                    "raw_prompt": f"2× Hi-Res Upscale ({label_name})",
                    "compiled_prompt": "",
                    "source_image_path": src_path,
                    "source_image_b64": src_b64,
                    "scale": scale,
                    "denoise": safe_float(body.get("denoise"), 0.28, 0.0, 0.60) if "denoise" in body else None,
                    "steps": safe_int(body.get("steps"), 12, 6, 30),
                    "checkpoint": str(body.get("checkpoint", "") or "").strip(),
                    "embed_recipe": bool(body.get("embed_recipe", True)),
                })
            except QueueFullError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 429)
                return
            self._send_json({"ok": True, "job": job})
            return

        if path == "/api/extract-last-frame":
            from worker import extract_last_frame_pil

            vpath = str(body.get("video_path", "") or "").strip()
            vp, code, err_msg = resolve_output_media_path(vpath, {".mp4"})
            if vp is None:
                self._send_json({"ok": False, "error": err_msg}, code)
                return
            try:
                pil_last = extract_last_frame_pil(str(vp))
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
                info = classify_exception(exc)
                self._send_json({"ok": False, "error": f"{info['title']}: {info['message']}"}, 500)
            return

        if path == "/api/generate-video":
            from worker import QueueFullError, get_worker

            src_path = str(body.get("source_image_path", "") or "").strip()
            src_b64 = str(body.get("source_image_b64", "") or "").strip()
            extend_path = str(body.get("extend_video_path", "") or "").strip()
            if not src_path and not src_b64 and not extend_path:
                self._send_json({"ok": False, "error": "Select or upload a starting image (or click Extend on a video)."}, 400)
                return
            prev_out_dir = get_output_dir().resolve()
            req_out_dir = str(body.get("output_dir", "") or "").strip()
            try:
                target_out_dir = (
                    set_output_dir(req_out_dir, grant_authorization=self._can_authorize_dirs())
                    if req_out_dir
                    else prev_out_dir
                )
            except DirectoryAuthorizationError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 403)
                return
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid Output Folder: {exc}"}, 400)
                return
            if src_path:
                sp, code, err_msg = resolve_output_media_path(
                    src_path,
                    {".png", ".jpg", ".jpeg", ".webp"},
                    extra_allowed_dir=prev_out_dir,
                )
                if sp is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                src_path = str(sp)
            if extend_path:
                ep, code, err_msg = resolve_output_media_path(
                    extend_path,
                    {".mp4"},
                    extra_allowed_dir=prev_out_dir,
                )
                if ep is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                extend_path = str(ep)

            motion_prompt = str(body.get("motion_prompt", "") or "").strip()
            try:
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
                    "frames": snap_wan_frames(body.get("frames"), default=81),
                    "fps": safe_int(body.get("fps"), 16, 8, 30),
                    "segments": safe_int(body.get("segments"), 1, 1, 12),
                    "orientation": str(body.get("orientation", "auto") or "auto"),
                    "video_engine": str(body.get("video_engine", "auto") or "auto"),
                    "quality_steps": safe_int(body.get("quality_steps"), 4, 4, 12),
                    "lora_name": str(body.get("lora_name", "") or "").strip(),
                    "lora_strength": safe_float(body.get("lora_strength"), 0.80, 0.0, 1.5),
                    "lora2_name": str(body.get("lora2_name", "") or "").strip(),
                    "lora2_strength": safe_float(body.get("lora2_strength"), 0.70, 0.0, 1.5),
                    "seed": safe_int(body.get("seed"), 0, 0, 2_000_000_000),
                })
            except QueueFullError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 429)
                return
            self._send_json({"ok": True, "job": job})
            return

        if path == "/api/cancel-job":
            from worker import get_worker

            job_id = str(body.get("job_id", "") or "").strip() or None
            worker = get_worker()
            cancelled = worker.cancel_job(job_id)
            self._send_json({"ok": True, "cancelled": cancelled, "jobs": worker.list_jobs()})
            return

        self._send_json({"error": "Not found"}, 404)


def run_self_test() -> int:
    """Fast non-destructive health, model-integrity, recipe, auth, and strict-CSP security verification."""
    print(f"[SelfTest] Graphless v{STUDIO_VERSION}", flush=True)
    import av  # noqa: F401
    import cv2  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import safetensors  # noqa: F401
    import torch
    import transformers  # noqa: F401
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU / MPS"
    print(f"[SelfTest] PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | Device={gpu_label}", flush=True)

    if not (COMFY_DIR / "nodes.py").is_file():
        print(f"[SelfTest] ERROR: ComfyUI not found at {COMFY_DIR}", flush=True)
        return 1

    sys.path.insert(0, str(SCRIPTS_DIR))
    import download_models

    if not download_models.print_status(verify_only=True):
        return 1

    out_dir = get_output_dir().resolve()
    visible_probe = out_dir / f"selftest_recipe_{uuid.uuid4().hex[:8]}.png"

    srv = StudioHTTPServer(("127.0.0.1", 0), StudioHandler, api_token=None)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        meta = PngInfo()
        meta.add_text(PNG_RECIPE_KEY, json.dumps({"prompt": "silver knight", "seed": 42, "sampler_preset": "dpmpp_2m_sde_karras"}))
        Image.new("RGB", (16, 16), (12, 24, 48)).save(visible_probe, format="PNG", pnginfo=meta)

        r_home = urllib.request.urlopen(f"{base}/")
        csp = r_home.headers.get("Content-Security-Policy", "")
        assert r_home.status == 200 and "unsafe-inline" not in csp, f"Weak CSP: {csp}"
        html = r_home.read().decode("utf-8")
        for asset_url in ("/static/app.css", "/static/state.js", "/static/inpaint.js", "/static/gallery.js", "/static/app.js"):
            assert asset_url in html, f"Missing {asset_url} in index.html"
            r_asset = urllib.request.urlopen(f"{base}{asset_url}")
            assert r_asset.status == 200, f"Static asset {asset_url} returned {r_asset.status}"

        r_rec = urllib.request.urlopen(f"{base}/api/recipe?path=" + urllib.parse.quote(str(visible_probe)))
        d_rec = json.loads(r_rec.read().decode("utf-8"))
        assert d_rec.get("ok") is True and d_rec["recipe"]["seed"] == 42

        r_lic = urllib.request.urlopen(f"{base}/api/licenses")
        d_lic = json.loads(r_lic.read().decode("utf-8"))
        assert d_lic.get("ok") is True and len(d_lic["licenses"]["items"]) >= 3

        def _expect_http_error(req: urllib.request.Request, expected_code: int, label: str) -> None:
            try:
                urllib.request.urlopen(req)
                raise AssertionError(f"{label}: expected HTTP {expected_code}, got 200")
            except urllib.error.HTTPError as err:
                assert err.code == expected_code, f"{label}: expected HTTP {expected_code}, got {err.code}"

        _expect_http_error(urllib.request.Request(f"{base}/api/status", headers={"Host": "evil-rebind.example"}), 403, "Host guard")
        _expect_http_error(
            urllib.request.Request(f"{base}/api/cancel-job", data=b"{}", method="POST", headers={"Content-Type": "application/json", "Origin": "https://evil.example"}),
            403,
            "Origin guard",
        )
        _expect_http_error(
            urllib.request.Request(f"{base}/api/cancel-job", data=b"{}", method="POST", headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}),
            403,
            "Sec-Fetch-Site guard",
        )
        _expect_http_error(
            urllib.request.Request(f"{base}/api/cancel-job", data=b"{}", method="POST", headers={"Content-Type": "text/plain"}),
            415,
            "Content-Type guard",
        )
        outside_probe = r"C:\Windows\win.ini" if os.name == "nt" else "/etc/passwd"
        _expect_http_error(urllib.request.Request(f"{base}/api/file?path=" + urllib.parse.quote(outside_probe)), 403, "/api/file confinement")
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
    finally:
        if visible_probe.exists():
            visible_probe.unlink()
        srv.shutdown()
        srv.server_close()

    print("[SelfTest] PASSED — strict CSP (no unsafe-inline), security guards, licenses, recipes, and models verified.", flush=True)
    return 0


def run_smoke_test() -> int:
    """Run --self-test plus a real minimal 8-step SDXL/Illustrious GPU inference check when a checkpoint is present."""
    rc = run_self_test()
    if rc != 0:
        return rc
    ckpts = list_checkpoints()
    if not ckpts:
        print("[SmokeTest] SKIPPED real inference (no SDXL/Illustrious checkpoint installed) — environment self-test passed.", flush=True)
        return 0

    import tempfile
    import time
    from PIL import Image
    from worker import get_worker

    print(f"[SmokeTest] Running real 8-step 512x512 inference using '{ckpts[0]}'...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        worker = get_worker()
        job = worker.enqueue_job({
            "kind": "image",
            "output_dir": td,
            "raw_prompt": "sunlit crystal archway",
            "preset": "raw",
            "aspect": "square",
            "cleaned_subject": "sunlit crystal archway",
            "compiled_prompt": "masterpiece, sunlit crystal archway",
            "custom_negative_prompt": "blurry",
            "negative_prompt": "blurry",
            "count": 1,
            "width": 512,
            "height": 512,
            "steps": 8,
            "cfg": 5.0,
            "sampler_preset": "euler_a",
            "seed": 12345,
            "checkpoint": ckpts[0],
            "embed_recipe": True,
        })
        jid = job["id"]
        deadline = time.time() + 180.0
        final_job = None
        while time.time() < deadline:
            cur = worker.get_job(jid)
            if cur and cur["status"] in ("done", "error", "cancelled"):
                final_job = cur
                break
            time.sleep(0.25)
        if not final_job or final_job["status"] != "done":
            print(f"[SmokeTest] FAILED: job status={final_job['status'] if final_job else 'timeout'} msg={final_job.get('message') if final_job else ''}", flush=True)
            return 1
        out_path = Path(final_job["outputs"][0]["path"])
        with Image.open(out_path) as im:
            assert im.size == (512, 512), f"Unexpected smoke output size: {im.size}"
            extrema = im.convert("L").getextrema()
            assert extrema[1] > extrema[0], "Smoke output image was solid flat color"
        print(f"[SmokeTest] PASSED — generated real 512x512 PNG in {final_job['elapsed_sec']}s ({ckpts[0]}).", flush=True)
    return 0


def _is_studio_already_running(host: str, port: int) -> bool:
    try:
        req = urllib.request.Request(f"http://{host}:{port}/api/status", headers={"Host": f"{host}:{port}"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status == 200 and bool(data.get("ok")) and "gpu" in data
    except urllib.error.HTTPError as err:
        return err.code == 401
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Graphless Web Server — Free, Local & Uncensored Image + Video Gen (v{STUDIO_VERSION}).")
    parser.add_argument("--port", type=int, default=int(os.environ.get("STUDIO_PORT", "7865")), help="Local port (default 7865).")
    parser.add_argument("--open-browser", action="store_true", help="Open browser automatically after binding.")
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help="Require token authentication on all /api/* routes (uses STUDIO_API_TOKEN or generates a random session token).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Authorize and set the active Output Folder on startup.",
    )
    parser.add_argument(
        "--extra-models-dir",
        type=str,
        default="",
        help="Optional path to an existing ComfyUI/Forge installation or external checkpoints/LoRAs folder.",
    )
    parser.add_argument(
        "--allow-arbitrary-dirs",
        action="store_true",
        help="Allow unauthenticated localhost HTTP calls to authorize new Output/Model directories without the OS dialog.",
    )
    parser.add_argument(
        "--allow-pickle-models",
        action="store_true",
        help="Allow legacy .ckpt pickle checkpoints from external model folders (.safetensors-only by default).",
    )
    parser.add_argument("--doctor", action="store_true", help="Run environment & model diagnostics report and exit.")
    parser.add_argument("--self-test", action="store_true", help="Run health, model-integrity, and HTTP security self-test and exit.")
    parser.add_argument("--smoke-test", action="store_true", help="Run --self-test plus a real 8-step 512x512 GPU image generation check.")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run reproducible GPU & VRAM/RAM benchmark across installed packs (SDXL, ControlNet, Wan 5B, Wan 14B) and exit.",
    )
    parser.add_argument(
        "--benchmark-stages",
        type=str,
        default="all",
        help="Comma-separated benchmark stages to run: all (default), image, controlnet, wan5b, wan14b.",
    )
    parser.add_argument(
        "--benchmark-out",
        type=str,
        default="",
        help="Write sanitized Markdown (or .json) benchmark report to this file path for sharing/contributing.",
    )
    parser.add_argument(
        "--benchmark-json",
        action="store_true",
        help="Print sanitized JSON benchmark output to stdout in addition to the summary table.",
    )
    parser.add_argument(
        "--include-model-names",
        action="store_true",
        help="Include exact custom user checkpoint filenames in benchmark output (redacted to generic label by default).",
    )
    args = parser.parse_args()

    if args.allow_pickle_models:
        set_allow_external_pickle_models(True)

    if args.output_dir:
        try:
            out_linked = set_output_dir(args.output_dir, grant_authorization=True)
            print(f"[Graphless] Authorized Output Folder: {out_linked}", flush=True)
        except Exception as exc:
            print(f"[Graphless] WARN: Could not set --output-dir ({exc})", flush=True)

    if args.extra_models_dir:
        try:
            linked = set_extra_model_dir(args.extra_models_dir, grant_authorization=True)
            print(f"[Graphless] Linked external model library: {linked}", flush=True)
        except Exception as exc:
            print(f"[Graphless] WARN: Could not link --extra-models-dir ({exc})", flush=True)

    if args.doctor:
        diag = collect_diagnostics(port=args.port)
        print(format_doctor_report(diag), flush=True)
        sys.exit(1 if diag["overall"] == "error" else 0)

    if args.benchmark:
        from benchmark import (
            format_benchmark_console,
            format_benchmark_json,
            format_benchmark_markdown,
            run_benchmark,
        )

        try:
            rep = run_benchmark(stages_csv=args.benchmark_stages, include_model_names=args.include_model_names)
        except ValueError as exc:
            print(f"[Benchmark] ERROR: {exc}", flush=True)
            sys.exit(2)
        print("\n" + format_benchmark_console(rep) + "\n", flush=True)
        if args.benchmark_json:
            print(format_benchmark_json(rep), flush=True)
        if args.benchmark_out:
            out_p = Path(args.benchmark_out).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            content = format_benchmark_json(rep) if out_p.suffix.lower() == ".json" else format_benchmark_markdown(rep)
            out_p.write_text(content, encoding="utf-8")
            print(f"[Benchmark] Saved sanitized report -> {out_p}", flush=True)
        any_err = any(st.get("status") == "error" for st in rep["stages"].values())
        sys.exit(1 if any_err else 0)

    if args.smoke_test:
        sys.exit(run_smoke_test())

    if args.self_test:
        sys.exit(run_self_test())

    env_token = os.environ.get("STUDIO_API_TOKEN", "").strip()
    api_token: Optional[str] = env_token or (secrets.token_urlsafe(32) if args.require_auth else None)

    host = "127.0.0.1"
    port = args.port
    base_url = f"http://{host}:{port}"
    launch_url = f"{base_url}/?token={urllib.parse.quote(api_token)}" if api_token else base_url

    try:
        server = StudioHTTPServer(
            (host, port),
            StudioHandler,
            api_token=api_token,
            allow_arbitrary_dirs=args.allow_arbitrary_dirs,
        )
    except OSError as exc:
        in_use = exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048
        if in_use and _is_studio_already_running(host, port):
            print(f"[Graphless] Already running at {base_url}", flush=True)
            if args.open_browser:
                webbrowser.open(base_url)
            return
        print(
            f"[Graphless] ERROR: Port {port} is unavailable ({exc}).\n"
            f"  Fix -> Pass `--port 7866` or set `STUDIO_PORT=7866`.",
            flush=True,
        )
        sys.exit(1)

    from worker import get_worker

    get_worker()
    auth_label = "ENABLED (Bearer / HttpOnly session cookie)" if api_token else "off (single-user localhost; pass --require-auth to lock)"
    print(f"[Graphless v{STUDIO_VERSION}] Running at {launch_url}  |  Auth: {auth_label}  |  Output: {get_output_dir()}", flush=True)
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(launch_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
