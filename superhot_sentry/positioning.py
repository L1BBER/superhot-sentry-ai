from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np

from .config import AppConfig


@dataclass(slots=True)
class PositionReading:
    ready: bool = False
    edge_x: float | None = None
    seam_y: float | None = None
    edge_confidence: float = 0.0
    similarity: float = 0.0


class CornerPositionAnchor:
    """Visual anchor for the larger corner sweet spot.

    The game does not expose player coordinates. This class instead memorizes the static white
    wall/corner geometry at the desired position. At runtime it detects the long vertical corner
    edge, aligns the scene around that edge, and compares the remaining wall/floor geometry with
    the reference. The score is intentionally used as a feedback signal, not as a claim of exact
    metric distance.
    """

    _SIZE = (420, 300)

    def __init__(self, config: AppConfig, path: str | Path | None = None) -> None:
        self.config = config
        self._path_override = None if path is None else Path(path)
        self.path = Path(path or config.vision.position_reference_path)
        self.reference_frame: np.ndarray | None = None
        self.reference_prepared: np.ndarray | None = None
        self.reference_edge_x_norm: float | None = None
        self.reference_seam_y_norm: float | None = None
        self.reload()

    @property
    def ready(self) -> bool:
        return self.reference_prepared is not None and self.reference_edge_x_norm is not None

    def reload(self) -> None:
        self.path = Path(self._path_override or self.config.vision.position_reference_path)
        frame = cv2.imread(str(self.path), cv2.IMREAD_COLOR) if self.path.exists() else None
        self.reference_frame = frame
        self.reference_prepared = None
        self.reference_edge_x_norm = None
        self.reference_seam_y_norm = None
        if frame is None or frame.size == 0:
            return
        prepared, geometry = self._prepare(frame)
        if geometry[0] is None:
            return
        self.reference_prepared = prepared
        self.reference_edge_x_norm = geometry[0] / max(1.0, frame.shape[1])
        self.reference_seam_y_norm = None if geometry[1] is None else geometry[1] / max(1.0, frame.shape[0])

    def save_reference(self, frame: np.ndarray, path: str | Path | None = None) -> Path:
        if frame is None or frame.size == 0:
            raise ValueError("Порожній кадр — еталон позиції не збережено")
        target = Path(path or self.config.vision.position_reference_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        prepared, geometry = self._prepare(frame)
        edge_x, _seam_y, confidence = geometry
        if edge_x is None or confidence < self.config.vision.position_edge_min_confidence:
            raise RuntimeError(
                "Не вдалося знайти довгий вертикальний край кута. Наведи камеру як на прикладі: "
                "кут стіни лівіше центра, підлога й горизонтальний шов видимі."
            )
        if not cv2.imwrite(str(target), frame):
            raise RuntimeError(f"Не вдалося записати еталон: {target}")
        self.path = target
        self._path_override = target
        self.reference_frame = frame.copy()
        self.reference_prepared = prepared
        self.reference_edge_x_norm = edge_x / max(1.0, frame.shape[1])
        self.reference_seam_y_norm = None if geometry[1] is None else geometry[1] / max(1.0, frame.shape[0])
        return target

    def set_path(self, path: str | Path) -> None:
        self._path_override = Path(path)
        self.reload()

    def clear_reference(self) -> None:
        try:
            # Keep the bundled example intact. User-captured references live in runtime/.
            if not self.path.name.lower().endswith("_default.png"):
                self.path.unlink(missing_ok=True)
        finally:
            self.reference_frame = None
            self.reference_prepared = None
            self.reference_edge_x_norm = None
            self.reference_seam_y_norm = None

    def home_edge_x(self, width: int) -> float | None:
        if self.reference_edge_x_norm is None:
            return None
        return self.reference_edge_x_norm * width

    def home_seam_y(self, height: int) -> float | None:
        if self.reference_seam_y_norm is None:
            return None
        return self.reference_seam_y_norm * height

    def analyze(self, frame: np.ndarray) -> PositionReading:
        if frame is None or frame.size == 0:
            return PositionReading(ready=self.ready)
        prepared, geometry = self._prepare(frame)
        edge_x, seam_y, confidence = geometry
        if not self.ready or edge_x is None:
            return PositionReading(self.ready, edge_x, seam_y, confidence, 0.0)

        # Normalize yaw first: the static corner edge must sit at the same horizontal location as
        # in the reference. This makes the score respond primarily to player drift and camera pitch.
        current_edge_norm = edge_x / max(1.0, frame.shape[1])
        reference_edge_norm = float(self.reference_edge_x_norm)
        dx = int(round((reference_edge_norm - current_edge_norm) * self._SIZE[0] / max(1e-6, self._anchor_width_norm())))
        aligned = cv2.warpAffine(
            prepared,
            np.float32([[1, 0, dx], [0, 1, 0]]),
            self._SIZE,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        similarity = self._similarity(self.reference_prepared, aligned)
        # Edge confidence gates the score. If a weapon/enemy hides the corner, do not pretend the
        # player is accurately localized.
        similarity *= min(1.0, max(0.0, confidence / max(0.01, self.config.vision.position_edge_min_confidence)))
        return PositionReading(True, edge_x, seam_y, confidence, float(max(0.0, min(1.0, similarity))))

    def _anchor_width_norm(self) -> float:
        r = self.config.rois.position_anchor.normalized()
        return max(0.05, r.x2 - r.x1)

    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[float | None, float | None, float]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.config.rois.position_anchor.to_pixels(w, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((self._SIZE[1], self._SIZE[0]), np.float32), (None, None, 0.0)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # Remove Red Dudes, black weapons, and the central crosshair from the structural image.
        hch = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        red = (((hch <= 15) | (hch >= 164)) & (sat >= 60) & (val >= 45))
        dark = val <= max(42, min(100, int(self.config.vision.dark_value_max)))
        valid = ~(red | dark)
        masked = gray.copy()
        fill = int(np.median(gray[valid])) if np.any(valid) else 180
        masked[~valid] = fill

        # Mask the crosshair area in anchor-crop coordinates.
        cx, cy = w // 2 - x1, h // 2 - y1
        if 0 <= cx < crop.shape[1] and 0 <= cy < crop.shape[0]:
            cv2.rectangle(masked, (max(0, cx - 25), max(0, cy - 25)),
                          (min(crop.shape[1] - 1, cx + 25), min(crop.shape[0] - 1, cy + 25)), fill, -1)

        edge_x_local, seam_y_local, confidence = self._detect_geometry(masked)
        edge_x = None if edge_x_local is None else float(x1 + edge_x_local)
        seam_y = None if seam_y_local is None else float(y1 + seam_y_local)

        normalized = cv2.resize(masked, self._SIZE, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        normalized = clahe.apply(normalized)
        gx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        magnitude = cv2.GaussianBlur(magnitude, (3, 3), 0)
        magnitude /= max(1.0, float(np.percentile(magnitude, 96)))
        magnitude = np.clip(magnitude, 0.0, 1.0).astype(np.float32)
        return magnitude, (edge_x, seam_y, confidence)

    @staticmethod
    def _detect_geometry(gray: np.ndarray) -> tuple[float | None, float | None, float]:
        hh, ww = gray.shape
        edges = cv2.Canny(gray, 28, 88)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180.0, threshold=max(35, int(hh * 0.075)),
            minLineLength=max(70, int(hh * 0.24)), maxLineGap=max(18, int(hh * 0.035)),
        )
        vertical: list[tuple[float, float]] = []
        horizontal: list[tuple[float, float]] = []
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                dx, dy = float(x2 - x1), float(y2 - y1)
                length = math.hypot(dx, dy)
                if length <= 0:
                    continue
                angle = abs(math.degrees(math.atan2(dy, dx)))
                if 77.0 <= angle <= 103.0:
                    xmid = (x1 + x2) / 2.0
                    # Prefer the central-left wall edge and reject extreme crop borders.
                    if ww * 0.18 <= xmid <= ww * 0.84:
                        vertical.append((length, xmid))
                elif angle <= 10.0 or angle >= 170.0:
                    ymid = (y1 + y2) / 2.0
                    if hh * 0.20 <= ymid <= hh * 0.88:
                        horizontal.append((length, ymid))
        # Perspective often turns floor/wall seams into slightly diagonal lines that Hough does
        # not classify as horizontal. Use horizontal-gradient energy as a robust pitch marker.
        if not horizontal:
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            row_energy = np.mean(np.abs(gy), axis=1)
            lo, hi = int(hh * 0.16), max(int(hh * 0.88), int(hh * 0.16) + 1)
            if hi > lo:
                segment = row_energy[lo:hi]
                if segment.size:
                    smooth = cv2.GaussianBlur(segment.reshape(-1, 1), (1, 17), 0).reshape(-1)
                    idx = int(np.argmax(smooth))
                    strength = float(smooth[idx])
                    baseline = float(np.median(smooth)) + 1e-6
                    if strength >= baseline * 1.45:
                        horizontal.append((strength * max(1.0, ww / 20.0), float(lo + idx)))

        if not vertical:
            return None, None, 0.0
        vertical.sort(reverse=True)
        best_length, best_x = vertical[0]
        # Average compatible lines so both sides of a thick edge do not make the read jitter.
        compatible = [(length, x) for length, x in vertical[:8] if abs(x - best_x) <= max(12.0, ww * 0.035)]
        total = sum(length for length, _ in compatible)
        edge_x = sum(length * x for length, x in compatible) / max(1.0, total)
        seam_y = max(horizontal, default=(0.0, float('nan')))[1]
        seam_value = None if math.isnan(seam_y) else float(seam_y)
        confidence = min(1.0, best_length / max(1.0, hh * 0.72))
        return float(edge_x), seam_value, float(confidence)

    @staticmethod
    def _similarity(reference: np.ndarray | None, current: np.ndarray) -> float:
        if reference is None or reference.shape != current.shape:
            return 0.0
        # Weighted cosine similarity is stable in this mostly-white scene. The low-gradient empty
        # wall contributes little; cracks, tile seams and the corner edge dominate.
        ref = reference.astype(np.float32, copy=False).ravel()
        cur = current.astype(np.float32, copy=False).ravel()
        denom = float(np.linalg.norm(ref) * np.linalg.norm(cur))
        if denom <= 1e-8:
            return 0.0
        cosine = float(np.dot(ref, cur) / denom)
        # Also compare coarse edge density so a translated but unrelated wall is not over-scored.
        density_delta = abs(float(reference.mean()) - float(current.mean()))
        return max(0.0, min(1.0, cosine - min(0.22, density_delta * 0.45)))
