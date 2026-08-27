from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

# Running a script from tools/ normally puts only tools/ on sys.path.
# Add the project root so the package can always be imported during setup.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Core modules must work for the application to launch.
CORE_MODULES = [
    "numpy",
    "cv2",
    "yaml",
    "mss",
    "pynput",
    "PySide6",
    "pytesseract",
]
if platform.system() == "Windows":
    CORE_MODULES.append("win32gui")

# These modules are deliberately checked in isolated Python processes.
# On Windows, dxcam and soundcard initialize COM with different apartment
# models. Importing both in the same validation thread can raise
# RPC_E_CHANGED_MODE even though each package works correctly in its own
# runtime thread. They are optional because CaptureManager falls back to MSS
# and AudioListener disables itself gracefully when loopback audio is absent.
OPTIONAL_ISOLATED = ["dxcam", "soundcard"] if platform.system() == "Windows" else ["soundcard"]


def isolated_import(name: str) -> tuple[bool, str]:
    code = (
        "import importlib, json; "
        f"m=importlib.import_module({name!r}); "
        "print(json.dumps({'version': getattr(m, '__version__', 'ok')}))"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or f"exit code {completed.returncode}").strip()
        return False, detail.splitlines()[-1] if detail else f"exit code {completed.returncode}"
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        return True, str(payload.get("version", "ok"))
    except Exception:
        return True, "ok"


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"OS: {platform.platform()}")

    failed = False
    for name in CORE_MODULES:
        ok, detail = isolated_import(name)
        print(f"{'OK' if ok else 'FAIL':4} {name:12} {detail}")
        failed |= not ok

    for name in OPTIONAL_ISOLATED:
        ok, detail = isolated_import(name)
        print(f"{'OK' if ok else 'WARN':4} {name:12} {detail}")

    if platform.system() == "Windows":
        try:
            from superhot_sentry.windowing import GameWindow

            info = GameWindow("SUPERHOT").find()
            print(
                "SUPERHOT window:",
                f"{info.title} | {info.process_name} | {info.class_name}" if info else "not running",
            )
        except Exception as exc:
            # The game is allowed to be closed during installation.
            print("Window check warning:", exc)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
