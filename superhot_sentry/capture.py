from __future__ import annotations

import platform
from typing import Protocol

import cv2
import numpy as np


class CaptureBackend(Protocol):
    name: str

    def grab(self, region: tuple[int, int, int, int]) -> np.ndarray | None: ...

    def close(self) -> None: ...


class DXCamBackend:
    name = "DXCam"

    def __init__(self) -> None:
        import dxcam

        self._camera = dxcam.create(output_color="BGR")

    def grab(self, region: tuple[int, int, int, int]) -> np.ndarray | None:
        frame = self._camera.grab(region=region)
        if frame is None:
            return None
        return np.ascontiguousarray(frame)

    def close(self) -> None:
        try:
            self._camera.stop()
        except Exception:
            pass


class MSSBackend:
    name = "MSS"

    def __init__(self) -> None:
        from mss import mss

        self._sct = mss()

    def grab(self, region: tuple[int, int, int, int]) -> np.ndarray | None:
        left, top, right, bottom = region
        if right <= left or bottom <= top:
            return None
        shot = self._sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
        bgra = np.asarray(shot)
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


class CaptureManager:
    def __init__(self, preferred: str = "auto") -> None:
        self.preferred = preferred.lower()
        self.backend: CaptureBackend | None = None
        self.last_error: str = ""

    @property
    def backend_name(self) -> str:
        return self.backend.name if self.backend else "—"

    def open(self) -> None:
        self.close()
        choices = [self.preferred] if self.preferred != "auto" else ["dxcam", "mss"]
        errors: list[str] = []
        for choice in choices:
            try:
                if choice == "dxcam":
                    if platform.system() != "Windows":
                        raise RuntimeError("DXCam works on Windows only")
                    self.backend = DXCamBackend()
                elif choice == "mss":
                    self.backend = MSSBackend()
                else:
                    raise ValueError(f"Unknown capture backend: {choice}")
                self.last_error = ""
                return
            except Exception as exc:
                errors.append(f"{choice}: {exc}")
        self.backend = None
        self.last_error = "; ".join(errors)
        raise RuntimeError(f"Could not initialize screen capture: {self.last_error}")

    def grab(self, region: tuple[int, int, int, int]) -> np.ndarray | None:
        if self.backend is None:
            self.open()
        assert self.backend is not None
        return self.backend.grab(region)

    def close(self) -> None:
        if self.backend:
            self.backend.close()
        self.backend = None
