# Security Policy & Threat Model

**Graphless** is a local-first web application that runs an HTTP server bound to `127.0.0.1` (loopback) and drives a local ComfyUI/PyTorch inference worker on your GPU. Because "runs on localhost" does **not** automatically mean "unreachable by untrusted code," this document explicitly states what the application defends against, what is opt-in, and what is out of scope.

---

## 1. Threat Model

### A. In-Scope Threats (Defended by Default)

1. **Browser-Based DNS Rebinding Against Localhost (`127.0.0.1:7865`):**
   - *Threat:* A malicious website visited in the user's browser rebinds its DNS `A` record to `127.0.0.1` and attempts to read `/api/status`, `/api/file`, or enqueue/delete files.
   - *Defense:* Every `GET` and `POST` request validates the HTTP `Host` header against a strict loopback allowlist (`127.0.0.1`, `localhost`, `[::1]` on the bound port) and rejects anything else with `403`.

2. **Cross-Site Request Forgery (CSRF) From Malicious Web Pages:**
   - *Threat:* An external web page submits a cross-site `fetch()` or HTML `<form method="POST">` to `http://127.0.0.1:7865/api/...`.
   - *Defense:* All `POST` endpoints enforce:
     - `Sec-Fetch-Site` in `{"same-origin", "none"}` when present (`403` otherwise),
     - `Origin` matching `http://127.0.0.1:<port>` / `http://localhost:<port>` / `http://[::1]:<port>` (`403` otherwise),
     - `Referer` prefix check when `Origin` is absent (`403` otherwise),
     - Strict `Content-Type: application/json` (`415` otherwise, forcing a CORS preflight in all browsers).

3. **DOM / Stored Cross-Site Scripting (XSS) via Filenames, Prompts, or Metadata:**
   - *Threat:* Crafted filenames or PNG recipe fields inject script/HTML when rendered in the Web UI.
   - *Defense:*
     - Strict `Content-Security-Policy` with **zero `'unsafe-inline'`** and **zero `'unsafe-eval'`** (`default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'`).
     - Dynamic text is escaped (`escapeHtml` / `textContent`) and media modals use `document.createElement` + `replaceChildren`.

4. **Arbitrary Host File Read / Write / Delete Traversal & Privileged Storage Authorization:**
   - *Threat:* Requests to `/api/file`, `/api/recipe`, `/api/delete-file`, `/api/extract-last-frame`, or local reference paths attempt to read or delete files outside the user's active Output Folder — **or** an unauthenticated local HTTP caller attempts to pivot `output_dir` (`/api/set-folder`, `/api/generate-*`) or `extra_model_dir` (`/api/set-extra-models`) to sensitive user directories (`~/Desktop`, `~/Documents`, `~/Downloads`) in order to enumerate/delete personal media or load untrusted `.ckpt` pickle weights.
   - *Defense:*
     - **Centralized Storage & Model Directory Authorization (`DirectoryAuthorizationError`):** Unauthenticated HTTP requests cannot designate new arbitrary roots on disk (`HTTP 403`). A storage or external model root is only authorized when explicitly granted by the physical desktop user via the native OS folder dialog (`Browse Folder...`), passed at startup via `--output-dir` / `--extra-models-dir` / `settings.json`, or submitted by a cryptographically authenticated `--require-auth` / `STUDIO_API_TOKEN` session (subfolders inside an already-authorized root remain usable seamlessly).
     - **Confinement & System Root Blocking:** `resolve_output_media_path()` resolves canonical paths and confines access strictly to non-hidden media extensions (`.png`, `.jpg`, `.jpeg`, `.webp`, `.mp4`) inside the active authorized Output Folder. `validate_safe_output_dir()` blocks filesystem roots, regular files, `engine/ComfyUI`, `.git`, hidden credential directories (`.ssh`, `.gnupg`, `.aws`, `.kube`), and OS system directories even for privileged callers.
     - **`.safetensors`-Only External Model Policy:** External model libraries (`extra_model_dir`) expose only safe `.safetensors` checkpoints and LoRAs by default; legacy `.ckpt` pickle archives in external directories are ignored unless `--allow-pickle-models` is explicitly passed on the CLI.

5. **Memory / Payload Denial of Service:**
   - *Defense:* JSON request bodies are capped at `64 MB` (`413`), Pillow `MAX_IMAGE_PIXELS` is capped at `64 MP`, completed job history evicts base64 image payloads immediately, and `/api/file` streams `64 KB` slices instead of loading full MP4s into memory.

6. **Supply-Chain, Model Ledger & Wheel Artifact Integrity:**
   - *Model Integrity States:* `engine-manifest.json` pins the tested ComfyUI git commit SHA plus immutable 40-char Hugging Face commit `revision` SHAs, exact `size_bytes`, and cryptographic **SHA-256** digests for all managed model packs. `scripts/download_models.py` computes full SHA-256 on download (and during `--verify --checksum`) and persists size+mtime-bound receipts in `engine/ComfyUI/models/.verified_sha256.json`. Both `download_models.py` and `Doctor` explicitly distinguish **`SHA-256 verified`** files from **`Header-valid (SHA-256 unverified)`** files and **`User-supplied (unpinned)`** checkpoints so fast `<1ms` startup checks never overclaim cryptographic verification.
   - *Dependency Pinning vs. Wheel Artifact Integrity vs. Provenance:*
     - **Version Pinning (`requirements.in` / `requirements-lock.txt`):** Locks exact `package==version` across Windows, Linux, and macOS so upstream releases do not silently alter runtime behavior.
     - **PyPI Artifact Integrity (`--require-hashes`):** `requirements-lock.txt` embeds universal wheel and sdist `sha256` digests compiled via `uv pip compile`, and `scripts/install_engine.py` installs with `uv pip install --require-hashes --no-deps` followed by `uv pip check`, aborting if any PyPI artifact byte differs from the locked digest.
     - **PyTorch Hardware Index Boundary & Provenance Note:** Because `torch`, `torchvision`, and `torchaudio` must match the user's detected CUDA driver (`cu130` / `cu128` / `cu126` / `cu124` / `cpu` / macOS `pypi`), they are installed first over HTTPS from `https://download.pytorch.org/whl/<tag>` within the manifest's `version_spec` (`>=2.7,<2.13`). Note that SHA-256 lockfile hashes guarantee byte-for-byte artifact reproducibility, not independent upstream source-code audits of third-party PyPI publishers.

---

### B. Opt-In Defense: Multi-User / Shared-Machine Local Process Isolation

- *Threat:* On a shared multi-user Linux workstation, university/cloud server, or SSH port-forwarded setup, another local OS user or untrusted background process on the same machine can connect to `127.0.0.1:7865` without browser CORS restrictions.
- *How to Lock Down:* Launch with **`--require-auth`** (or set **`STUDIO_API_TOKEN=<secret>`**):
  ```bash
  ./launch.sh --require-auth
  # or on Windows:
  LAUNCH_STUDIO.bat --require-auth
  ```
  When enabled, all `/api/*` endpoints require constant-time (`hmac.compare_digest`) authentication via `Authorization: Bearer <token>`, `X-Studio-Token: <token>`, or the `HttpOnly; SameSite=Strict` session cookie issued when opening the printed `http://127.0.0.1:7865/?token=...` launch URL.

---

### C. Out of Scope (What This Does NOT Protect Against)

1. **Untrusted `.ckpt` Pickle Checkpoints:** Legacy PyTorch `.ckpt` files use Python `pickle`, which can execute arbitrary code when loaded. **Always prefer `.safetensors` checkpoints and LoRAs** (`scripts/doctor.py` and the runtime Licenses panel flag `.ckpt` files with a warning).
2. **Same-User Malware / Compromised Local Dependencies:** Code already running under your OS user account has direct filesystem access without going through the HTTP server.
3. **Direct Public Internet Exposure:** `app/server.py` binds strictly to `127.0.0.1` and is not hardened as a public internet multi-tenant service. If accessing remotely, use Tailscale/WireGuard or an authenticated TLS reverse proxy **plus** `--require-auth`.

---

## 2. Reporting a Vulnerability

Please report security issues privately via [GitHub Security Advisories](https://github.com/brandofsacrifice/graphless/security/advisories/new) rather than opening a public issue, including reproduction steps and affected versions.
