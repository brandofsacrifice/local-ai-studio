"""
Self-diagnosis CLI for Free, Local & Uncensored AI Studio.
Checks Python venv, GPU/CUDA/driver match, pinned ComfyUI commit, model pack integrity, disk space, and port status.
Usage:
  python scripts/doctor.py             # Human-readable diagnostic report
  python scripts/doctor.py --redact    # Redact user home path as ~ (ideal for GitHub bug reports)
  python scripts/doctor.py --json      # Machine-readable JSON output
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "app"))

from diagnostics import collect_diagnostics, format_doctor_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Local AI Studio environment & model diagnostics.")
    parser.add_argument("--port", type=int, default=7865, help="Port to probe (default 7865).")
    parser.add_argument("--redact", action="store_true", help="Redact home directory paths for safe sharing in bug reports.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    parser.add_argument("--exit-zero", action="store_true", help="Always exit 0 after printing diagnostics (for CI smoke checks).")
    args = parser.parse_args()

    diag = collect_diagnostics(port=args.port, redact_paths=args.redact)
    if args.json:
        print(json.dumps(diag, indent=2), flush=True)
    else:
        print(format_doctor_report(diag), flush=True)
    sys.exit(0 if args.exit_zero else (1 if diag["overall"] == "error" else 0))


if __name__ == "__main__":
    main()
