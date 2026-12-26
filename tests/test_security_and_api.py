import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app"))

import config  # noqa: E402
from server import StudioHandler, StudioHTTPServer  # noqa: E402


class SecurityAndAPITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.out_dir = self.tmp_path / "outputs"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.settings_file = self.tmp_path / "settings.json"
        self.settings_file.write_text(json.dumps({"output_dir": str(self.out_dir)}), encoding="utf-8")
        self._prev_settings_env = os.environ.get("STUDIO_SETTINGS_PATH")
        os.environ["STUDIO_SETTINGS_PATH"] = str(self.settings_file)
        config._SETTINGS_CACHE = None

    def tearDown(self):
        if self._prev_settings_env is None:
            os.environ.pop("STUDIO_SETTINGS_PATH", None)
        else:
            os.environ["STUDIO_SETTINGS_PATH"] = self._prev_settings_env
        config._SETTINGS_CACHE = None
        self._tmp.cleanup()

    def _start_server(self, api_token=None):
        srv = StudioHTTPServer(("127.0.0.1", 0), StudioHandler, api_token=api_token)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, f"http://127.0.0.1:{srv.server_port}"

    def test_no_inline_handlers_or_styles_for_strict_csp(self):
        html = (REPO_ROOT / "app" / "index.html").read_text(encoding="utf-8")
        static_dir = REPO_ROOT / "app" / "static"
        js_files = sorted(static_dir.glob("*.js"))
        self.assertGreaterEqual(len(js_files), 4, "Expected modular static JS files (state, inpaint, gallery, app)")

        self.assertNotIn("<style", html.lower())
        self.assertNotIn("~4s/img", html)
        self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", html, re.IGNORECASE))
        self.assertIsNone(re.search(r"""\bon[a-z]+\s*=\s*["']""", html, re.IGNORECASE), "Inline event attribute in index.html")
        self.assertIsNone(re.search(r"""\bstyle\s*=\s*["']""", html, re.IGNORECASE), "Inline style attribute in index.html")
        for js_path in js_files:
            js = js_path.read_text(encoding="utf-8")
            self.assertNotIn("p.count * 4", js, f"Hardcoded 4s speed estimate remained in {js_path.name}")
            self.assertIsNone(
                re.search(r"""\bon[a-z]+\s*=\s*["']""", js, re.IGNORECASE),
                f"Inline event attribute in {js_path.name} template",
            )
            self.assertIsNone(
                re.search(r"""\bstyle\s*=\s*["']""", js, re.IGNORECASE),
                f"Inline style attribute in {js_path.name} template",
            )

    def test_csp_host_csrf_and_confinement_guards(self):
        srv, base = self._start_server(api_token=None)
        try:
            r_home = urllib.request.urlopen(f"{base}/")
            csp = r_home.headers.get("Content-Security-Policy", "")
            self.assertEqual(r_home.status, 200)
            self.assertIn("default-src 'none'", csp)
            self.assertIn("script-src 'self'", csp)
            self.assertIn("style-src 'self'", csp)
            self.assertNotIn("unsafe-inline", csp)
            self.assertNotIn("unsafe-eval", csp)

            # Static assets + path traversal rejection
            for asset_name in ("app.css", "state.js", "inpaint.js", "gallery.js", "app.js"):
                self.assertEqual(urllib.request.urlopen(f"{base}/static/{asset_name}").status, 200)

            def expect_err(req, code):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, code)

            expect_err(urllib.request.Request(f"{base}/static/.hidden.js"), 404)
            expect_err(urllib.request.Request(f"{base}/static/sub/evil.js"), 404)

            # DNS rebinding Host rejection
            expect_err(urllib.request.Request(f"{base}/api/licenses", headers={"Host": "attacker.example"}), 403)

            # Programmatic job status endpoint validation (/api/job)
            expect_err(urllib.request.Request(f"{base}/api/job"), 400)
            expect_err(urllib.request.Request(f"{base}/api/job?id=nonexistent_job_999"), 404)

            # Cross-site CSRF rejections
            expect_err(
                urllib.request.Request(
                    f"{base}/api/parse",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "application/json", "Origin": "https://attacker.example"},
                ),
                403,
            )
            expect_err(
                urllib.request.Request(
                    f"{base}/api/parse",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
                ),
                403,
            )
            expect_err(
                urllib.request.Request(
                    f"{base}/api/parse",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "application/json", "Referer": "https://attacker.example/page"},
                ),
                403,
            )
            expect_err(
                urllib.request.Request(
                    f"{base}/api/parse",
                    data=b"{}",
                    method="POST",
                    headers={"Content-Type": "text/plain"},
                ),
                415,
            )

            # Path confinement & HTTP Range streaming
            outside = self.tmp_path / "outside_secret.png"
            outside.write_bytes(b"secret")
            expect_err(urllib.request.Request(f"{base}/api/file?path=" + urllib.parse.quote(str(outside))), 403)

            inside = self.out_dir / "sample.mp4"
            inside.write_bytes(b"0123456789ABCDEF")
            r_range = urllib.request.urlopen(
                urllib.request.Request(
                    f"{base}/api/file?path=" + urllib.parse.quote(str(inside)),
                    headers={"Range": "bytes=4-9"},
                )
            )
            self.assertEqual(r_range.status, 206)
            self.assertEqual(r_range.read(), b"456789")

            # Optional PNG recipe test if Pillow is installed
            try:
                from PIL import Image
                from PIL.PngImagePlugin import PngInfo

                rec_png = self.out_dir / "recipe_test.png"
                meta = PngInfo()
                meta.add_text(config.PNG_RECIPE_KEY, json.dumps({"prompt": "castle", "seed": 777}))
                Image.new("RGB", (8, 8), (0, 0, 0)).save(rec_png, format="PNG", pnginfo=meta)
                r_rec = urllib.request.urlopen(f"{base}/api/recipe?path=" + urllib.parse.quote(str(rec_png)))
                d_rec = json.loads(r_rec.read().decode("utf-8"))
                self.assertTrue(d_rec["ok"])
                self.assertEqual(d_rec["recipe"]["seed"], 777)
            except ImportError:
                pass
        finally:
            srv.shutdown()
            srv.server_close()

    def test_token_and_cookie_authentication_mode(self):
        token = "unit-test-secret-token-998877"
        srv, base = self._start_server(api_token=token)
        try:
            # Unauthenticated API call -> 401
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/api/licenses")
            self.assertEqual(ctx.exception.code, 401)

            with self.assertRaises(urllib.error.HTTPError) as ctx_job:
                urllib.request.urlopen(f"{base}/api/job?id=test123")
            self.assertEqual(ctx_job.exception.code, 401)

            # Bearer token -> 200
            r_bearer = urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/licenses", headers={"Authorization": f"Bearer {token}"})
            )
            self.assertEqual(r_bearer.status, 200)

            # Tokenized launch URL exchanges into HttpOnly SameSite=Strict cookie
            r_launch = urllib.request.urlopen(f"{base}/?token={token}")
            self.assertEqual(r_launch.status, 200)
            set_cookie = r_launch.headers.get("Set-Cookie", "")
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("SameSite=Strict", set_cookie)

            cookie_pair = set_cookie.split(";", 1)[0]
            r_cookie = urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/licenses", headers={"Cookie": cookie_pair})
            )
            self.assertEqual(r_cookie.status, 200)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_queue_never_evicts_pending_jobs_and_enforces_capacity(self):
        from worker import LocalGPUWorker, QueueFullError

        worker = LocalGPUWorker(start_worker_thread=False)
        spec_base = {"kind": "image", "output_dir": str(self.out_dir), "raw_prompt": "knight", "compiled_prompt": "knight"}

        # Queue 35 jobs (> MAX_JOB_HISTORY=30): zero pending jobs may be evicted
        queued_ids = [worker.enqueue_job(dict(spec_base))["id"] for _ in range(35)]
        self.assertEqual(len(worker.list_jobs()), 35)
        for jid in queued_ids:
            j = worker.get_job(jid)
            self.assertIsNotNone(j)
            self.assertEqual(j["status"], "queued")

        # Fill remaining pending capacity up to MAX_PENDING_JOBS (64), then verify 65th raises QueueFullError
        for _ in range(config.MAX_PENDING_JOBS - 35):
            worker.enqueue_job(dict(spec_base))
        with self.assertRaises(QueueFullError):
            worker.enqueue_job(dict(spec_base))

        # Mark 35 jobs done -> next enqueue trims terminal history to 30 while preserving every remaining queued job
        for jid in queued_ids:
            worker._update(jid, status="done")
        extra = worker.enqueue_job(dict(spec_base))["id"]
        remaining_queued = [j for j in worker.list_jobs() if j["status"] == "queued"]
        remaining_done = [j for j in worker.list_jobs() if j["status"] == "done"]
        self.assertEqual(len(remaining_queued), (config.MAX_PENDING_JOBS - 35) + 1)
        self.assertEqual(len(remaining_done), config.MAX_JOB_HISTORY)
        self.assertIsNotNone(worker.get_job(extra))

    def test_worker_survives_comfyui_base_exception_interrupt_and_recovers(self):
        import time
        import unittest.mock
        import pipelines_image
        from worker import LocalGPUWorker

        class InterruptProcessingException(BaseException):
            """Matches ComfyUI comfy.model_management.InterruptProcessingException inheriting BaseException."""

        calls = []

        def fake_pipeline(w, jid, spec):
            calls.append(jid)
            if len(calls) == 1:
                raise InterruptProcessingException()
            w.update_job(jid, status="done", progress=100, message="Recovered cleanly")

        with unittest.mock.patch.object(pipelines_image, "run_image_pipeline", side_effect=fake_pipeline):
            w = LocalGPUWorker(start_worker_thread=True)
            j1 = w.enqueue_job({"kind": "image", "output_dir": str(self.out_dir), "raw_prompt": "cancel me", "compiled_prompt": "x"})
            j2 = w.enqueue_job({"kind": "image", "output_dir": str(self.out_dir), "raw_prompt": "recover me", "compiled_prompt": "y"})
            deadline = time.time() + 5.0
            while time.time() < deadline:
                s1 = (w.get_job(j1["id"]) or {}).get("status")
                s2 = (w.get_job(j2["id"]) or {}).get("status")
                if s1 == "cancelled" and s2 == "done":
                    break
                time.sleep(0.05)
            self.assertEqual((w.get_job(j1["id"]) or {}).get("status"), "cancelled")
            self.assertEqual((w.get_job(j2["id"]) or {}).get("status"), "done")

    def test_external_model_library_linking_and_directory_authorization_policy(self):
        ext_root = self.tmp_path / "ExternalComfyUI"
        (ext_root / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
        (ext_root / "models" / "loras").mkdir(parents=True, exist_ok=True)
        (ext_root / "models" / "checkpoints" / "external_anime_xl.safetensors").write_bytes(b"fake")
        (ext_root / "models" / "checkpoints" / "untrusted_legacy.ckpt").write_bytes(b"pickle")
        (ext_root / "models" / "loras" / "external_style_lora.safetensors").write_bytes(b"fake")

        unauth_other_dir = self.tmp_path / "UnauthoredDesktopFolder"
        unauth_other_dir.mkdir(parents=True, exist_ok=True)
        auth_child_dir = self.out_dir / "CampaignPortraits"

        # 1. Default no-auth mode: unauthenticated HTTP cannot pivot output_dir or extra_model_dir to arbitrary folders
        srv, base = self._start_server(api_token=None)
        try:
            for route, payload in (
                ("/api/set-folder", {"output_dir": str(unauth_other_dir)}),
                ("/api/generate-image", {"prompt": "knight", "output_dir": str(unauth_other_dir)}),
                ("/api/set-extra-models", {"extra_model_dir": str(ext_root)}),
            ):
                req_deny = urllib.request.Request(
                    f"{base}{route}",
                    data=json.dumps(payload).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json", "Origin": base},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_deny:
                    urllib.request.urlopen(req_deny)
                self.assertEqual(ctx_deny.exception.code, 403, f"Expected 403 on unauthorized {route}")

            # Subfolders inside an already-authorized Output Folder remain seamlessly usable
            req_sub = urllib.request.Request(
                f"{base}/api/set-folder",
                data=json.dumps({"output_dir": str(auth_child_dir)}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Origin": base},
            )
            resp_sub = json.loads(urllib.request.urlopen(req_sub).read().decode("utf-8"))
            self.assertTrue(resp_sub["ok"])
            self.assertEqual(Path(resp_sub["output_dir"]).resolve(), auth_child_dir.resolve())
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. Authenticated (--require-auth / token) mode CAN authorize new valid folders, while still blocking external .ckpt pickles
        token = "dir-auth-secret-token-12345"
        srv_auth, base_auth = self._start_server(api_token=token)
        try:
            auth_hdrs = {
                "Content-Type": "application/json",
                "Origin": base_auth,
                "Authorization": f"Bearer {token}",
            }
            req_ext = urllib.request.Request(
                f"{base_auth}/api/set-extra-models",
                data=json.dumps({"extra_model_dir": str(ext_root)}).encode("utf-8"),
                method="POST",
                headers=auth_hdrs,
            )
            resp = json.loads(urllib.request.urlopen(req_ext).read().decode("utf-8"))
            self.assertTrue(resp["ok"])
            self.assertIn("external_anime_xl.safetensors", resp["checkpoints"])
            self.assertNotIn("untrusted_legacy.ckpt", resp["checkpoints"], "External .ckpt pickles must be blocked by default")
            self.assertIn("external_style_lora.safetensors", resp["loras"])

            req_out = urllib.request.Request(
                f"{base_auth}/api/set-folder",
                data=json.dumps({"output_dir": str(unauth_other_dir)}).encode("utf-8"),
                method="POST",
                headers=auth_hdrs,
            )
            resp_out = json.loads(urllib.request.urlopen(req_out).read().decode("utf-8"))
            self.assertTrue(resp_out["ok"])

            # Clear external link
            req_clr = urllib.request.Request(
                f"{base_auth}/api/set-extra-models",
                data=json.dumps({"extra_model_dir": ""}).encode("utf-8"),
                method="POST",
                headers=auth_hdrs,
            )
            resp_clr = json.loads(urllib.request.urlopen(req_clr).read().decode("utf-8"))
            self.assertTrue(resp_clr["ok"])
            self.assertEqual(resp_clr["extra_model_dir"], "")
        finally:
            srv_auth.shutdown()
            srv_auth.server_close()

    def test_favorites_delete_protection_inpaint_and_upscale_guards(self):
        import base64
        import io
        import struct
        import zlib

        def _make_png_with_text(key: str, text_val: str) -> bytes:
            def _chunk(ctype: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

            ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
            text_data = key.encode("latin-1") + b"\x00" + text_val.encode("utf-8")
            raw_scan = b"\x00\x28\x3c\x5a\x28\x3c\x5a\x00\x28\x3c\x5a\x28\x3c\x5a"
            return (
                b"\x89PNG\r\n\x1a\n"
                + _chunk(b"IHDR", ihdr)
                + _chunk(b"tEXt", text_data)
                + _chunk(b"IDAT", zlib.compress(raw_scan))
                + _chunk(b"IEND", b"")
            )

        keeper_bytes = _make_png_with_text(
            config.PNG_RECIPE_KEY,
            json.dumps({"prompt": "crimson valkyrie on sunlit balcony", "seed": 101}),
        )
        dummy_mask_b64 = "data:image/png;base64," + base64.b64encode(keeper_bytes).decode("ascii")

        # Verify mask loader handles both black/white and RGBA alpha masks when Pillow is present
        try:
            from PIL import Image
            from worker import load_mask_pil_from_b64

            bw_buf = io.BytesIO()
            bw_im = Image.new("L", (32, 32), 0)
            bw_im.putpixel((16, 16), 255)
            bw_im.save(bw_buf, format="PNG")
            m1 = load_mask_pil_from_b64("data:image/png;base64," + base64.b64encode(bw_buf.getvalue()).decode("ascii"))
            self.assertEqual(m1.getextrema(), (0, 255))

            rgba_buf = io.BytesIO()
            rgba_im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            rgba_im.putpixel((10, 10), (244, 114, 182, 255))
            rgba_im.save(rgba_buf, format="PNG")
            m2 = load_mask_pil_from_b64("data:image/png;base64," + base64.b64encode(rgba_buf.getvalue()).decode("ascii"))
            self.assertEqual(m2.getextrema(), (0, 255))
        except ImportError:
            pass

        keeper = self.out_dir / "keeper_heroine.png"
        keeper.write_bytes(keeper_bytes)

        outside = self.tmp_path / "outside_target.png"
        outside.write_bytes(keeper_bytes)

        srv, base = self._start_server(api_token=None)
        try:
            def post_json(route, payload):
                req = urllib.request.Request(
                    f"{base}{route}",
                    data=json.dumps(payload).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json", "Origin": base},
                )
                return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

            def expect_post_err(route, payload, expected_code):
                req = urllib.request.Request(
                    f"{base}{route}",
                    data=json.dumps(payload).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json", "Origin": base},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, expected_code)

            # 1. Fast PNG tEXt prompt indexing appears in gallery items
            gal = config.list_gallery_files(self.out_dir)
            self.assertEqual(len(gal), 1)
            self.assertIn("crimson valkyrie", gal[0]["prompt"])
            self.assertFalse(gal[0]["favorite"])

            # 2. Star as favorite -> blocks /api/delete-file with 409 -> unstar -> delete succeeds
            fav_on = post_json("/api/toggle-favorite", {"path": str(keeper)})
            self.assertTrue(fav_on["ok"])
            self.assertTrue(fav_on["favorite"])
            expect_post_err("/api/delete-file", {"path": str(keeper)}, 409)
            self.assertTrue(keeper.is_file())

            fav_off = post_json("/api/toggle-favorite", {"path": str(keeper)})
            self.assertFalse(fav_off["favorite"])

            # 3. Inpaint without source image -> 400
            expect_post_err("/api/generate-image", {"prompt": "fix hand", "inpaint_mask_b64": dummy_mask_b64}, 400)

            # 4. Upscale missing path -> 400; outside output_dir -> 403
            expect_post_err("/api/upscale-image", {}, 400)
            expect_post_err("/api/upscale-image", {"image_path": str(outside)}, 403)

            # 5. Delete now succeeds after unstarring
            del_res = post_json("/api/delete-file", {"path": str(keeper)})
            self.assertTrue(del_res["ok"])
            self.assertFalse(keeper.exists())
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
