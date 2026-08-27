from __future__ import annotations

import math
import time
from collections import deque

import cv2
import numpy as np

from .config import AppConfig
from .models import ActionPlan, WorldState


class SceneUnderstanding:
    """Low-cost visual odometry, horizon anchor and local free-space estimates.

    This is deliberately not full metric SLAM. SUPERHOT's white geometry and absent depth sensor
    make a precise map unreliable from RGB alone. Instead it supplies the controller with the
    information it was missing: whether a movement changed the view, whether the camera pitch
    drifted from the F7 pose, which horizontal sector looks least blocked, and whether a scene is
    novel or a repeated dead end.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._home_profile: np.ndarray | None = None
        self._previous_gray: np.ndarray | None = None
        self._previous_timestamp = 0.0
        self._last_plan: ActionPlan | None = None
        self._last_plan_timestamp = -1e9
        self._scene_memory: deque[np.ndarray] = deque(maxlen=max(8, int(config.strategy.full_scene_memory_size)))
        self._last_memory_add = -1e9

    @staticmethod
    def _small_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _edge_profile(gray: np.ndarray) -> np.ndarray:
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        profile = np.mean(np.abs(gy), axis=1)
        profile = cv2.GaussianBlur(profile.reshape(-1, 1), (1, 7), 0).reshape(-1)
        norm = float(np.linalg.norm(profile))
        return profile / norm if norm > 1e-6 else profile

    @staticmethod
    def _descriptor(gray: np.ndarray) -> np.ndarray:
        tiny = cv2.resize(gray, (24, 14), interpolation=cv2.INTER_AREA).astype(np.float32)
        tiny -= float(tiny.mean())
        scale = float(tiny.std())
        if scale > 1e-5:
            tiny /= scale
        return tiny.reshape(-1)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    @staticmethod
    def _translational_progress(previous: np.ndarray, current: np.ndarray) -> float:
        """Estimate player translation while rejecting a camera-only pan/turn.

        Normal textured scenes use sparse optical flow and remove one global similarity transform.
        SUPERHOT also contains nearly blank white corridors where there are too few corners.  For
        those frames we first remove the phase-correlation shift, then use a constrained affine ECC
        fit.  Scale/perspective remaining after the pure screen translation is evidence of moving
        through the 3-D scene; the removed horizontal/vertical shift is *not* counted as progress.
        """
        score = 0.0
        try:
            points = cv2.goodFeaturesToTrack(
                previous, maxCorners=160, qualityLevel=0.015, minDistance=6, blockSize=5
            )
            if points is not None and len(points) >= 16:
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(
                    previous, current, points, None, winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                )
                ok = status.reshape(-1) > 0
                src = points.reshape(-1, 2)[ok]
                dst = nxt.reshape(-1, 2)[ok]
                if len(src) >= 16:
                    matrix, _ = cv2.estimateAffinePartial2D(
                        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                        maxIters=600, confidence=0.98, refineIters=5,
                    )
                    if matrix is not None:
                        predicted = cv2.transform(src.reshape(1, -1, 2), matrix).reshape(-1, 2)
                        residual = float(np.median(np.linalg.norm(dst - predicted, axis=1)))
                        a, b = float(matrix[0, 0]), float(matrix[0, 1])
                        scale = (a * a + b * b) ** 0.5
                        parallax = max(0.0, residual - 0.8) / 4.5
                        zoom = abs(scale - 1.0) * 18.0
                        score = float(np.clip(max(parallax, zoom), 0.0, 1.0))
        except Exception:
            score = 0.0

        # Low-texture fallback.  Align away a pure pan first; otherwise affine ECC can explain a
        # repeated horizontal line with a wildly incorrect scale and create a false movement event.
        if score < 0.01:
            try:
                prev32 = previous.astype(np.float32) / 255.0
                curr32 = current.astype(np.float32) / 255.0
                shift, response = cv2.phaseCorrelate(prev32, curr32)
                align = np.float32([[1.0, 0.0, -float(shift[0])], [0.0, 1.0, -float(shift[1])]])
                aligned = cv2.warpAffine(
                    current, align, (previous.shape[1], previous.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
                )
                warp = np.eye(2, 3, dtype=np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
                correlation, warp = cv2.findTransformECC(
                    prev32, aligned.astype(np.float32) / 255.0, warp,
                    cv2.MOTION_AFFINE, criteria, None, 5,
                )
                singular = np.linalg.svd(warp[:, :2], compute_uv=False)
                if (
                    float(correlation) >= 0.55
                    and float(response) >= 0.02
                    and np.all(np.isfinite(singular))
                    and float(singular.min()) >= 0.75
                    and float(singular.max()) <= 1.25
                ):
                    scale_change = float(np.max(np.abs(singular - 1.0)))
                    ecc_score = float(np.clip(max(0.0, scale_change - 0.003) * 18.0, 0.0, 1.0))
                    score = max(score, ecc_score)
            except Exception:
                pass

        if float(np.mean(cv2.absdiff(previous, current))) / 255.0 < 0.002:
            return 0.0
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def _sector_open_score(gray: np.ndarray, x1: int, x2: int) -> float:
        h, _w = gray.shape
        roi = gray[int(h * 0.24):int(h * 0.88), x1:x2]
        if roi.size == 0:
            return 0.0
        edges = cv2.Canny(roi, 45, 115)
        edge_fraction = float(np.count_nonzero(edges)) / max(1, edges.size)
        variance = min(1.0, float(roi.std()) / 42.0)
        # Very dark regions are generally weapon/transition/occlusion rather than navigable space.
        bright_fraction = float(np.count_nonzero(roi > 95)) / max(1, roi.size)
        horizontal = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
        perspective_lines = min(1.0, float(np.mean(np.abs(horizontal))) / 32.0)
        return max(0.0, min(1.0, 0.34 * variance + 0.30 * edge_fraction * 5.0 + 0.21 * perspective_lines + 0.15 * bright_fraction))

    @staticmethod
    def _sector_cover_score(gray: np.ndarray, x1: int, x2: int, open_score: float) -> float:
        """Estimate whether a nearby vertical barrier can break a projectile ray.

        The score is intentionally different from navigable-space openness. Cover tends to have a
        strong vertical boundary, a coherent near-field mass and comparatively little free-space
        texture. Both white walls and black props are supported, while flat blank sky/ceiling is
        rejected because it lacks the lower-frame vertical structure needed to hide the player.
        """
        h, _w = gray.shape
        roi = gray[int(h * 0.30):int(h * 0.96), x1:x2]
        if roi.size == 0 or roi.shape[1] < 4:
            return 0.0
        vertical = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        vertical_strength = min(1.0, float(np.mean(np.abs(vertical))) / 38.0)
        edges = cv2.Canny(roi, 42, 110)
        # A cover boundary should persist across many rows rather than be a tiny weapon silhouette.
        row_coverage = float(np.count_nonzero(np.any(edges > 0, axis=1))) / max(1, roi.shape[0])
        col_energy = np.mean(np.abs(vertical), axis=0)
        coherent_boundary = min(1.0, float(np.percentile(col_energy, 90)) / 72.0)
        lower = roi[int(roi.shape[0] * 0.45):]
        tonal_mass = max(
            float(np.count_nonzero(lower < 72)) / max(1, lower.size),
            float(np.count_nonzero(lower > 188)) / max(1, lower.size),
        )
        blockedness = max(0.0, min(1.0, 1.0 - float(open_score)))
        score = (
            0.31 * vertical_strength
            + 0.23 * row_coverage
            + 0.21 * coherent_boundary
            + 0.13 * tonal_mass
            + 0.12 * blockedness
        )
        # Reject almost featureless regions even if their open score is low.
        if vertical_strength < 0.08 and coherent_boundary < 0.10:
            score *= 0.25
        return max(0.0, min(1.0, score))

    def reset(self, home_frame: np.ndarray | None = None) -> None:
        self._previous_gray = None
        self._previous_timestamp = 0.0
        self._last_plan = None
        self._last_plan_timestamp = -1e9
        self._scene_memory.clear()
        self._last_memory_add = -1e9
        self._home_profile = None
        if home_frame is not None and home_frame.size:
            gray = self._small_gray(home_frame)
            self._home_profile = self._edge_profile(gray)
            self._scene_memory.append(self._descriptor(gray))

    def reset_level(self) -> None:
        """Clear odometry/visited-scene memory while preserving the F7 horizon profile."""
        home = None if self._home_profile is None else self._home_profile.copy()
        self.reset(None)
        self._home_profile = home

    def register_executed_plan(self, plan: ActionPlan, timestamp: float | None = None) -> None:
        self._last_plan = plan
        self._last_plan_timestamp = time.perf_counter() if timestamp is None else float(timestamp)

    def _pitch_error(self, profile: np.ndarray) -> tuple[float, float]:
        home = self._home_profile
        if home is None or home.size != profile.size:
            return 0.0, 0.0
        max_shift = max(3, int(round(profile.size * 0.22)))
        best_shift = 0
        best_score = -1.0
        scored: list[tuple[float, int]] = []
        for shift in range(-max_shift, max_shift + 1):
            if shift < 0:
                a, b = home[-shift:], profile[:shift]
            elif shift > 0:
                a, b = home[:-shift], profile[shift:]
            else:
                a, b = home, profile
            if a.size < profile.size * 0.55:
                continue
            score = self._cosine(a, b)
            scored.append((score, shift))
            if score > best_score:
                best_score = score
                best_shift = shift
        # A blank wall/ceiling often produces a broad, ambiguous correlation plateau whose maximum
        # lands exactly at ±max_shift. v3.3.6 trusted that ~0.65 score and issued the same pitch
        # command hundreds of times. Require a distinct peak, and heavily discount boundary hits.
        separated = [score for score, shift in scored if abs(shift - best_shift) >= 3]
        runner_up = max(separated) if separated else -1.0
        peak_margin = max(0.0, best_score - runner_up)
        confidence = max(0.0, min(1.0, best_score))
        profile_energy = float(np.std(profile))
        home_energy = float(np.std(home))
        # Blank walls and repeated radiator/window bands can correlate well while carrying almost
        # no unique vertical structure. Refuse to call them a horizon anchor.
        if min(profile_energy, home_energy) < 0.018:
            confidence *= max(0.0, min(1.0, min(profile_energy, home_energy) / 0.018))
        if peak_margin < 0.018:
            confidence *= max(0.20, peak_margin / 0.018)
        if abs(best_shift) >= max_shift - 1 and best_score < 0.93:
            confidence *= 0.25
        # Current horizontal structures shifted down => camera looked up; mouse correction must look down.
        full_scale = 1080.0 / max(1.0, float(profile.size))
        return float(best_shift * full_scale), max(0.0, min(1.0, confidence))

    def update(self, frame: np.ndarray, world: WorldState) -> WorldState:
        gray = self._small_gray(frame)
        h, w = gray.shape
        profile = self._edge_profile(gray)
        pitch_error, pitch_confidence = self._pitch_error(profile)
        world.visual_pitch_error_px = pitch_error
        world.visual_horizon_confidence = pitch_confidence

        descriptor = self._descriptor(gray)
        if self._scene_memory:
            best_similarity = max(self._cosine(descriptor, old) for old in self._scene_memory)
            novelty = max(0.0, min(1.0, 1.0 - (best_similarity + 1.0) * 0.5))
        else:
            novelty = 1.0
        world.scene_novelty_score = novelty
        if world.timestamp - self._last_memory_add >= max(0.15, self.config.strategy.full_scene_memory_interval_ms / 1000.0):
            if novelty >= float(self.config.strategy.full_scene_memory_novelty_threshold) or not self._scene_memory:
                self._scene_memory.append(descriptor)
                self._last_memory_add = world.timestamp

        left = self._sector_open_score(gray, 0, w // 3)
        center = self._sector_open_score(gray, w // 3, 2 * w // 3)
        right = self._sector_open_score(gray, 2 * w // 3, w)
        world.open_left_score = left
        world.open_center_score = center
        world.open_right_score = right
        world.cover_left_score = self._sector_cover_score(gray, 0, w // 3, left)
        world.cover_center_score = self._sector_cover_score(gray, w // 3, 2 * w // 3, center)
        world.cover_right_score = self._sector_cover_score(gray, 2 * w // 3, w, right)

        progress = 0.0
        if self._previous_gray is not None:
            progress = self._translational_progress(self._previous_gray, gray)
        world.forward_progress_score = max(0.0, min(1.0, progress))

        movement_recent = self._last_plan is not None and world.timestamp - self._last_plan_timestamp <= 1.2
        moving_forward = movement_recent and self._last_plan is not None and (
            self.config.controls.forward in self._last_plan.hold_keys
            or any(p.key == self.config.controls.forward for p in self._last_plan.key_pulses)
        )
        no_progress = 1.0 - min(1.0, progress / max(1e-4, float(self.config.strategy.full_progress_good_threshold)))
        visual_wall = 1.0 - center
        world.wall_ahead_score = max(0.0, min(1.0, 0.58 * visual_wall + (0.42 * no_progress if moving_forward else 0.0)))
        world.navigation_confidence = max(0.0, min(1.0, 0.42 * pitch_confidence + 0.34 * max(left, center, right) + 0.24 * min(1.0, progress * 8.0 + 0.25)))

        self._previous_gray = gray
        self._previous_timestamp = world.timestamp
        return world
