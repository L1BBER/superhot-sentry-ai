from __future__ import annotations

import os
import re
import shutil
import time
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig


class KillCounterOCR:
    """Read the brief in-game Endless kill number with temporal consensus.

    A number is exposed to the bot only after it has been read consistently on multiple OCR passes.
    Red-target disappearance, attack count, and any heuristic prediction never change this value.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.last_run = -1e9
        self.last_value: int | None = None  # accepted stable game value
        self.last_confidence = 0.0
        self.last_raw_value: int | None = None
        self.last_raw_confidence = 0.0
        self._candidate_value: int | None = None
        self._candidate_hits = 0
        self._candidate_since = -1e9
        self._last_candidate_seen = -1e9
        self.available = False
        self.status = "OCR вимкнено"
        self._pytesseract = None
        self._output = None
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._initialize()

    def _initialize(self) -> None:
        if not self.config.vision.enable_kill_counter_ocr:
            self.status = "OCR вимкнено в налаштуваннях"
            return
        try:
            import pytesseract
            from pytesseract import Output
        except Exception:
            self.status = "pytesseract не встановлено — кіли не рахуються"
            return

        candidates = [
            self.config.vision.tesseract_path.strip(),
            shutil.which("tesseract") or "",
            os.path.expandvars(r"%ProgramFiles%\Tesseract-OCR\tesseract.exe"),
            os.path.expandvars(r"%LocalAppData%\Programs\Tesseract-OCR\tesseract.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Tesseract-OCR\tesseract.exe"),
        ]
        executable = next((p for p in candidates if p and Path(p).exists()), "")
        if not executable:
            self.status = "Tesseract не знайдено — кіли не рахуються"
            return
        pytesseract.pytesseract.tesseract_cmd = executable
        self._pytesseract = pytesseract
        self._output = Output
        self.available = True
        self.status = f"OCR готовий: {Path(executable).name}"

    @staticmethod
    def _preprocess_variants(crop: np.ndarray) -> list[np.ndarray]:
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        scale = max(1.8, 1100.0 / max(1, gray.shape[1]))
        scale = min(scale, 3.5)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # SUPERHOT text is white but the environment is also bright. Top-hat removes broad walls
        # and keeps the thin pixel-font strokes. A second adaptive variant catches anti-aliased text.
        top_hat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (21, 9)),
        )
        _, local = cv2.threshold(top_hat, 16, 255, cv2.THRESH_BINARY)
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            -7,
        )
        adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return [local, adaptive]

    def _ocr_candidates(self, prepared: np.ndarray) -> list[tuple[int, float, int]]:
        data = self._pytesseract.image_to_data(
            prepared,
            output_type=self._output.DICT,
            config="--psm 11 -c tessedit_char_whitelist=0123456789",
            timeout=1.4,
        )
        out: list[tuple[int, float, int]] = []
        for text, conf, width, height in zip(
            data.get("text", []), data.get("conf", []), data.get("width", []), data.get("height", [])
        ):
            digits = re.sub(r"\D", "", str(text))
            if not digits or len(digits) > 4:
                continue
            try:
                value = int(digits)
                score = float(conf)
                area = int(width) * int(height)
            except (TypeError, ValueError):
                continue
            if not 0 <= value <= self.config.vision.kill_counter_max_value:
                continue
            if score < 22 or area < 20:
                continue
            out.append((value, score, area))
        return out

    def _rank(self, item: tuple[int, float, int]) -> float:
        value, score, area = item
        continuity = 0.0
        reference = self.last_value if self.last_value is not None else self._candidate_value
        if reference is not None:
            delta = value - reference
            if delta == 0:
                continuity = 38.0
            elif 0 < delta <= self.config.vision.kill_counter_max_step:
                continuity = 24.0 - delta * 2.0
            elif value <= 2 and reference >= 3:
                continuity = 6.0  # possible new run, still needs consensus
            else:
                continuity = -60.0
        return score + min(28.0, area / 700.0) + continuity

    def _accept_candidate(self, value: int, confidence: float, timestamp: float) -> None:
        if self._candidate_value == value and timestamp - self._last_candidate_seen <= 0.9:
            self._candidate_hits += 1
        else:
            self._candidate_value = value
            self._candidate_hits = 1
            self._candidate_since = timestamp
        self._last_candidate_seen = timestamp
        needed = max(2, int(self.config.vision.kill_counter_consensus_reads))
        if self._candidate_hits < needed:
            self.status = f"OCR перевіряє число {value} ({self._candidate_hits}/{needed})"
            return

        current = self.last_value
        allowed = current is None or value == current
        if current is not None and value > current:
            allowed = value - current <= max(1, int(self.config.vision.kill_counter_max_step))
        if current is not None and value < current:
            # Reset is accepted only after one extra confirming read.
            allowed = value <= 2 and current >= 3 and self._candidate_hits >= needed + 1
        if not allowed:
            self.status = f"OCR відхилив стрибок {current}→{value}"
            return

        self.last_value = value
        self.last_confidence = confidence
        self.status = f"OCR підтверджено: {value}"

    def _process_crop(self, crop: np.ndarray, timestamp: float) -> None:
        candidates: list[tuple[int, float, int]] = []
        try:
            for prepared in self._preprocess_variants(crop):
                candidates.extend(self._ocr_candidates(prepared))
        except Exception as exc:
            with self._lock:
                self.status = f"OCR помилка: {exc}"
            return

        with self._lock:
            if not candidates:
                self.last_raw_value = None
                self.last_raw_confidence = 0.0
                return
            value, score, area = max(candidates, key=self._rank)
            confidence = min(1.0, max(0.0, score / 100.0) + min(0.20, area / 50000.0))
            self.last_raw_value = value
            self.last_raw_confidence = confidence
            if confidence < float(self.config.vision.kill_counter_min_confidence):
                self.status = f"OCR слабке читання: {value} ({confidence:.2f})"
                return
            self._accept_candidate(value, confidence, timestamp)

    def read(self, frame: np.ndarray, timestamp: float) -> tuple[int | None, float]:
        """Return the latest stable value and schedule OCR without blocking the vision loop."""
        with self._lock:
            current = (self.last_value, self.last_confidence)
            if not self.available:
                return current
            interval = max(60, self.config.vision.kill_counter_ocr_interval_ms) / 1000.0
            if timestamp - self.last_run < interval:
                return current
            if self._worker is not None and self._worker.is_alive():
                return current
            self.last_run = timestamp

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.config.rois.kill_counter.to_pixels(w, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            with self._lock:
                self.status = "OCR: зона лічильника порожня"
                return self.last_value, self.last_confidence
        # Tesseract is comparatively slow. A copied ROI is processed on a daemon thread while the
        # main loop continues scanning enemies/bullets at its normal rate.
        worker = threading.Thread(
            target=self._process_crop, args=(crop.copy(), float(timestamp)),
            name="SHSentryKillOCR", daemon=True,
        )
        with self._lock:
            self._worker = worker
            current = (self.last_value, self.last_confidence)
        worker.start()
        return current

