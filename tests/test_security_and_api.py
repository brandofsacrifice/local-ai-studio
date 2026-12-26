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
        js = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")

        self.assertNotIn("<style", html.lower())
        self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", html, re.IGNORECASE))
        self.assertIsNone(re.search(r"""\bon[a-z]+\s*=\s*["']""", html, re.IGNORECASE), "Inline event attribute in index.html")
        self.assertIsNone(re.search(r"""\bstyle\s*=\s*["']""", html, re.IGNORECASE), "Inline style attribute in index.html")
        self.assertIsNone(re.search(r"""\bon[a-z]+\s*=\s*["']""", js, re.IGNORECASE), "Inline event attribute in app.js template")
        self.assertIsNone(re.search(r"""\bstyle\s*=\s*["']""", js, re.IGNORECASE), "Inline style attribute in app.js template")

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

            # Static assets
            self.assertEqual(urllib.request.urlopen(f"{base}/static/app.css").status, 200)
            self.assertEqual(urllib.request.urlopen(f"{base}/static/app.js").status, 200)

            def expect_err(req, code):
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                self.assertEqual(ctx.exception.code, code)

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

    def test_external_model_library_linking_api(self):
        ext_root = self.tmp_path / "ExternalComfyUI"
        (ext_root / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
        (ext_root / "models" / "loras").mkdir(parents=True, exist_ok=True)
        (ext_root / "models" / "checkpoints" / "external_anime_xl.safetensors").write_bytes(b"fake")
        (ext_root / "models" / "loras" / "external_style_lora.safetensors").write_bytes(b"fake")

        srv, base = self._start_server(api_token=None)
        try:
            req = urllib.request.Request(
                f"{base}/api/set-extra-models",
                data=json.dumps({"extra_model_dir": str(ext_root)}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Origin": base},
            )
            resp = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
            self.assertTrue(resp["ok"])
            self.assertIn("external_anime_xl.safetensors", resp["checkpoints"])
            self.assertIn("external_style_lora.safetensors", resp["loras"])

            # Clear external link
            req_clr = urllib.request.Request(
                f"{base}/api/set-extra-models",
                data=json.dumps({"extra_model_dir": ""}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json", "Origin": base},
            )
            resp_clr = json.loads(urllib.request.urlopen(req_clr).read().decode("utf-8"))
            self.assertTrue(resp_clr["ok"])
            self.assertEqual(resp_clr["extra_model_dir"], "")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
