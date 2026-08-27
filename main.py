from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    try:
        from superhot_sentry.ui import run_app
    except ImportError as exc:
        print("GUI dependencies are missing. Run START_BOT.bat first.")
        print(exc)
        return 2
    return run_app("configs/default.yaml")


if __name__ == "__main__":
    raise SystemExit(main())
