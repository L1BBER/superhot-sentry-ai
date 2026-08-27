from __future__ import annotations

import math
import time
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig
from .models import Blob, BulletTrack, RectN, WorldState, BotMode
from .ocr import KillCounterOCR
from .positioning import CornerPositionAnchor
from .perception_ml import RedLiveClassifier
from .reference_pack import VisualReferencePack


@dataclass(slots=True)
class _TrackState:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    age: int = 1
    missed: int = 0


class VisionEngine:
    _reference_pack_cache: dict[str, VisualReferencePack] = {}

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._prev_gray: np.ndarray | None = None
        self._tracks: dict[int, _TrackState] = {}
        self._next_track_id = 1
        self._fps_ema = 0.0
        self._last_ts: float | None = None
        self._death_template: np.ndarray | None = None
        self._death_restart_template_mask: np.ndarray | None = None
        self._death_restart_hits = 0
        self._death_restart_last_seen = -1e9
        self._death_restart_cached = 0.0
        self._death_restart_last_scan_frame = -10_000
        self._crosshair_ready_hits = 0
        self._crosshair_reload_until = -1e9
        self._crosshair_last_state = "unknown"
        self._crosshair_last_angle = 0.0
        self._crosshair_last_confidence = 0.0
        self._movement_hint_hits = 0
        self._movement_hint_last_seen = -1e9
        self._movement_hint_cached = 0.0
        self._movement_hint_last_scan_frame = -10_000
        # Crosshair-cycle temporal state. Reload is immediate; READY requires repeated axis-aligned
        # observations so the bot cannot shoot early during the last part of the rotation.
        self._crosshair_ready_hits = 0
        self._crosshair_reload_until = -1e9
        self._crosshair_last_state = "unknown"
        self._crosshair_last_angle = 0.0
        self._crosshair_last_confidence = 0.0
        self._motion_suppression_frames = 0
        self._frame_index = 0
        self.kill_ocr = KillCounterOCR(config)
        self.live_classifier = RedLiveClassifier(config.vision.visual_model_path)
        project_root = Path(__file__).resolve().parent.parent
        reference_manifest = VisualReferencePack.resolve_path(
            config.vision.reference_pack_path, project_root
        )
        reference_key = str(reference_manifest.resolve())
        cached_pack = self._reference_pack_cache.get(reference_key)
        if cached_pack is None:
            cached_pack = VisualReferencePack(reference_manifest)
            self._reference_pack_cache[reference_key] = cached_pack
        self.reference_pack = cached_pack
        self._prev_red_candidates: list[tuple[float, float, int, int, int, int, int]] = []
        # Separate temporal bank for ultra-distant Red Dudes. At process_scale=0.55 they can be
        # only 4-10 pixels tall and are intentionally excluded by the normal body classifier.
        self._prev_micro_red_candidates: list[tuple[float, float, int, int, int, int, int]] = []
        self._completion_template: np.ndarray | None = None
        self._outcome_last_run = -1e9
        self._outcome_ocr = None
        self._outcome_lock = threading.RLock()
        self._outcome_worker: threading.Thread | None = None
        self._outcome_cached = (0.0, 0.0, 0.0, 0.0, -1e9)
        self._outcome_generation = 0
        self._training_mode = False
        # Shared CRT/glitch transition state (death and successful level changes use the same effect).
        self._transition_glitch_hits = 0
        self._transition_glitch_last_seen = -1e9
        self._transition_active = False
        self._transition_started_at = -1e9
        self._transition_last_glitch_at = -1e9
        self._transition_clear_frames = 0
        self._transition_post_frames = 0
        self._transition_post_similarities: list[float] = []
        self._transition_pre_memory: list[np.ndarray] = []
        self._transition_result = "none"
        self._transition_result_confidence = 0.0
        self._transition_result_until = -1e9
        self._transition_last_similarity = 0.0
        self._transition_explicit_completion = False
        self._last_explicit_completion_at = -1e9
        self._transition_peak_glitch = 0.0
        self._level_scene_memory: deque[np.ndarray] = deque(
            maxlen=max(4, int(config.vision.transition_scene_memory_size))
        )
        self._level_scene_last_sample = -1e9
        try:
            import pytesseract
            self._outcome_ocr = pytesseract if self.kill_ocr.available else None
        except Exception:
            self._outcome_ocr = None
        self.position_anchor = CornerPositionAnchor(config, config.vision.position_reference_path)
        self.combat_anchor = CornerPositionAnchor(config, config.vision.combat_reference_path)
        self.reload_death_template()
        self.reload_death_restart_banner()
        self.reload_completion_template()

    def reload_visual_model(self) -> bool:
        self.live_classifier = RedLiveClassifier(self.config.vision.visual_model_path)
        return self.live_classifier.ready

    def reload_completion_template(self) -> None:
        path = Path(self.config.vision.level_complete_template_path)
        self._completion_template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None

    def reload_death_template(self) -> None:
        path = Path(self.config.vision.death_template_path)
        self._death_template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None

    @staticmethod
    def _prepare_death_restart_mask(gray: np.ndarray) -> np.ndarray:
        """Extract SUPERHOT's bright pixel-font while suppressing the pale 3D background."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
        # Local high-pass keeps the thin white glyph strokes even on a bright wall/sky.
        background = cv2.GaussianBlur(gray, (0, 0), sigmaX=4.0, sigmaY=2.0)
        high = cv2.subtract(gray, background)
        mask = (((gray >= 225) & (high >= 12)) | ((gray >= 248) & (high >= 5))).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)
        # Remove isolated sparkles/highlights but preserve the blocky font components.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        cleaned = np.zeros_like(mask)
        for idx in range(1, count):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            width = int(stats[idx, cv2.CC_STAT_WIDTH])
            height = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area >= 5 and height >= 3 and width >= 1:
                cleaned[labels == idx] = 255
        return cleaned

    def reload_death_restart_banner(self) -> None:
        path = Path(self.config.vision.death_restart_banner_path)
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
        self._death_restart_template_mask = None
        if raw is None or raw.size == 0:
            return
        mask = self._prepare_death_restart_mask(raw)
        ys, xs = np.nonzero(mask)
        if len(xs) < 80 or len(ys) < 20:
            return
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        cropped = mask[y1:y2, x1:x2]
        if cropped.shape[0] >= 8 and cropped.shape[1] >= 120:
            self._death_restart_template_mask = cropped

    def reset(self) -> None:
        """Clear per-attempt visual state without touching trained classifiers/templates.

        OCR runs on a background thread. Incrementing the generation prevents a late result from
        the previous attempt from declaring the freshly restarted level dead or complete.
        """
        self._prev_gray = None
        self._tracks.clear()
        self._next_track_id = 1
        self._last_ts = None
        self._fps_ema = 0.0
        self._motion_suppression_frames = 0
        self._frame_index = 0
        self._prev_red_candidates.clear()
        self._prev_micro_red_candidates.clear()
        self._death_restart_hits = 0
        self._death_restart_last_seen = -1e9
        self._death_restart_cached = 0.0
        self._death_restart_last_scan_frame = -10_000
        self._movement_hint_hits = 0
        self._movement_hint_last_seen = -1e9
        self._movement_hint_cached = 0.0
        self._movement_hint_last_scan_frame = -10_000
        self._crosshair_ready_hits = 0
        self._crosshair_reload_until = -1e9
        self._crosshair_last_state = "unknown"
        self._crosshair_last_angle = 0.0
        self._crosshair_last_confidence = 0.0
        self._transition_glitch_hits = 0
        self._transition_glitch_last_seen = -1e9
        self._transition_active = False
        self._transition_started_at = -1e9
        self._transition_last_glitch_at = -1e9
        self._transition_clear_frames = 0
        self._transition_post_frames = 0
        self._transition_post_similarities.clear()
        self._transition_pre_memory.clear()
        self._transition_result = "none"
        self._transition_result_confidence = 0.0
        self._transition_result_until = -1e9
        self._transition_last_similarity = 0.0
        self._transition_explicit_completion = False
        self._last_explicit_completion_at = -1e9
        self._transition_peak_glitch = 0.0
        self._level_scene_memory.clear()
        self._level_scene_last_sample = -1e9
        with self._outcome_lock:
            self._outcome_generation += 1
            self._outcome_cached = (0.0, 0.0, 0.0, 0.0, -1e9)
            self._outcome_last_run = -1e9

    def notify_camera_motion(self, frames: int = 2) -> None:
        self._motion_suppression_frames = max(self._motion_suppression_frames, int(frames))

    @staticmethod
    def _crop(mask_or_frame: np.ndarray, rect: RectN) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = mask_or_frame.shape[:2]
        x1, y1, x2, y2 = rect.to_pixels(w, h)
        x2 = max(x1 + 1, x2)
        y2 = max(y1 + 1, y2)
        return mask_or_frame[y1:y2, x1:x2], (x1, y1)

    def _red_mask(self, frame: np.ndarray, *, spawn: bool = False) -> np.ndarray:
        cfg = self.config.vision
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = cfg.spawn_s_min if spawn else cfg.red_s_min
        value = cfg.spawn_v_min if spawn else cfg.red_v_min
        low1 = np.array([cfg.red_h1_low, saturation, value], dtype=np.uint8)
        high1 = np.array([cfg.red_h1_high, 255, 255], dtype=np.uint8)
        low2 = np.array([cfg.red_h2_low, saturation, value], dtype=np.uint8)
        high2 = np.array([cfg.red_h2_high, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, low1, high1) | cv2.inRange(hsv, low2, high2)

        if spawn:
            # Spawn glow is broad and pale; remove isolated noise without aggressively joining it.
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        else:
            # Red Dudes use a dark diagonal hatch. A 2x2 opening preserves the anti-aliased
            # bridge pixels, then closing reconstructs one usable standing silhouette.
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        return mask

    def _micro_red_mask(self, frame: np.ndarray) -> np.ndarray:
        """Preserve tiny saturated-red targets that the normal 2x2 opening would erase.

        This is deliberately a second pass rather than weakening the main mask. The ordinary
        detector needs morphological opening to keep corpse fragments and red hatch noise under
        control; the micro pass instead relies on compact geometry and temporal confirmation.
        """
        cfg = self.config.vision
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = max(105, int(cfg.red_s_min) - 8)
        value = max(45, int(cfg.red_v_min) - 12)
        low1 = np.array([cfg.red_h1_low, saturation, value], dtype=np.uint8)
        high1 = np.array([cfg.red_h1_high, 255, 255], dtype=np.uint8)
        low2 = np.array([cfg.red_h2_low, saturation, value], dtype=np.uint8)
        high2 = np.array([cfg.red_h2_high, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, low1, high1) | cv2.inRange(hsv, low2, high2)
        # One close joins anti-aliased body pixels without deleting a 1-2 px limb.
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)

    def _micro_enemy_blobs(self, red_mask: np.ndarray, existing: list[Blob]) -> list[Blob]:
        """Detect temporally stable, ultra-distant Red Dudes in full autonomous mode.

        A far opponent can occupy less than 0.02 of the frame height and less than 20 processed
        pixels. Anatomical PCA/head ratios are meaningless at that scale, so this pass uses strict
        red saturation, compact/upright component geometry and a multi-frame lock. It never runs in
        fixed-corner modes and it does not accept a one-frame red sparkle or projectile trail.
        """
        cfg = self.config.vision
        if self.config.strategy.mode != BotMode.FULL_AUTONOMOUS or not cfg.full_micro_enemy_enabled:
            self._prev_micro_red_candidates = []
            return []

        # A micro pass is for a lone far silhouette in an otherwise clean view. When the screen is
        # full of red shards/corpses, tiny persistent fragments are not safe attack candidates.
        total_red_fraction = float(cv2.countNonZero(red_mask)) / max(1, red_mask.size)
        if existing or total_red_fraction > float(cfg.full_micro_enemy_max_total_red_fraction):
            self._prev_micro_red_candidates = []
            return []

        h, w = red_mask.shape[:2]
        arena, (ox, oy) = self._crop(red_mask, self.config.rois.arena)
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            (arena > 0).astype(np.uint8), 8
        )
        frame_area = float(max(1, w * h))
        diagonal = max(1.0, math.hypot(w, h))
        match_radius = diagonal * max(0.008, float(cfg.full_micro_enemy_match_distance_fraction))
        min_area = max(2, int(cfg.full_micro_enemy_min_area_px))
        max_area = frame_area * max(0.0001, float(cfg.full_micro_enemy_max_area_fraction))
        confirm = max(2, int(cfg.full_micro_enemy_confirm_frames))
        candidates: list[tuple[float, float, int, int, int, int, int]] = []
        accepted: list[Blob] = []

        for idx in range(1, count):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area or bw <= 0 or bh <= 0:
                continue
            height_fraction = bh / max(1.0, float(h))
            if not (
                float(cfg.full_micro_enemy_min_height_fraction)
                <= height_fraction
                <= float(cfg.full_micro_enemy_max_height_fraction)
            ):
                continue
            aspect = bh / max(1.0, float(bw))
            if not (
                float(cfg.full_micro_enemy_min_aspect_ratio)
                <= aspect
                <= float(cfg.full_micro_enemy_max_aspect_ratio)
            ):
                continue
            fill = area / max(1.0, float(bw * bh))
            if fill < float(cfg.full_micro_enemy_min_fill_ratio):
                continue
            # Reject extremely line-like red trails and isolated single-row highlights.
            shape = arena[y:y + bh, x:x + bw]
            active_rows = int(np.count_nonzero(np.count_nonzero(shape, axis=1) > 0))
            active_cols = int(np.count_nonzero(np.count_nonzero(shape, axis=0) > 0))
            if active_rows < min(3, bh) or active_cols < min(2, bw):
                continue

            cx = ox + float(centroids[idx][0])
            cy = oy + float(centroids[idx][1])
            gx, gy = ox + x, oy + y
            # Do not duplicate a normal body detection.
            duplicate_radius = max(12.0, 0.75 * max(bw, bh))
            if any(math.dist((cx, cy), enemy.center) <= duplicate_radius for enemy in existing):
                continue

            track_age = 1
            best_dist = match_radius
            best_age = 0
            for pcx, pcy, _px, _py, _pw, _ph, page in self._prev_micro_red_candidates:
                dist = math.hypot(cx - pcx, cy - pcy)
                if dist < best_dist:
                    best_dist = dist
                    best_age = page
            if best_age:
                track_age = min(120, best_age + 1)
            candidates.append((cx, cy, gx, gy, bw, bh, track_age))
            # Sub-one-percent silhouettes are only a handful of processed pixels. Keep them, but
            # demand one extra consistent observation so a tiny stationary shard is less likely
            # to become an attack target.
            required_confirm = confirm + (1 if height_fraction < 0.010 else 0)
            if track_age < required_confirm:
                continue

            # Very small targets need a confidence that grows with persistence, not size.
            age_score = min(1.0, track_age / max(1.0, float(required_confirm + 2)))
            vertical_score = min(1.0, aspect / 1.5)
            compact_score = min(1.0, fill / 0.42)
            confidence = float(min(0.92, 0.36 + 0.30 * age_score + 0.16 * vertical_score + 0.10 * compact_score))
            if confidence < float(cfg.full_micro_enemy_min_confidence):
                continue
            aim_x = cx
            aim_y = gy + bh * 0.42
            zone = "arena"
            if self.config.rois.corner_lane.contains((aim_x, aim_y), w, h):
                zone = "corner"
            elif self.config.rois.front_spawn.contains((aim_x, aim_y), w, h):
                zone = "front"
            elif self.config.rois.left_lane.contains((aim_x, aim_y), w, h):
                zone = "left"
            # Keep the feature-vector contract intact. The explicit confidence/age values are what
            # the full-map policy consumes; the close-body classifier is intentionally bypassed.
            features = (
                height_fraction, area / frame_area, aspect, fill,
                active_rows / max(1.0, float(bh)), fill,
                min(1.0, vertical_score), min(1.0, fill), min(1.0, vertical_score), 0.0,
                min(1.0, track_age / 8.0), min(1.0, best_dist / max(1.0, match_radius)),
                0.0, math.dist((aim_x, aim_y), (w / 2.0, h / 2.0)) / diagonal,
                min(1.0, fill),
            )
            accepted.append(Blob(
                gx, gy, bw, bh, float(area), confidence, zone,
                aim_x, aim_y, tuple(float(v) for v in features),
                max(0.58, confidence), track_age, 0.0, 0.0,
            ))

        self._prev_micro_red_candidates = candidates[:48]
        accepted.sort(key=lambda blob: (blob.track_age, blob.confidence, blob.area), reverse=True)
        return accepted

    def _enemy_blobs(
        self, red_mask: np.ndarray, prompt_score: float, frame: np.ndarray | None = None
    ) -> tuple[list[Blob], list[Blob]]:
        """Detect coherent living silhouettes and reject shattered red fragments.

        The detector combines geometry, temporal coherence and a trainable logistic classifier.
        Video-folder training changes only the classifier; hard corpse guards remain in place.
        """
        cfg = self.config.vision
        h, w = red_mask.shape
        arena, (ox, oy) = self._crop(red_mask, self.config.rois.arena)
        contours, _ = cv2.findContours(arena, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        accepted: list[Blob] = []
        ignored: list[Blob] = []
        current_tracks: list[tuple[float, float, int, int, int, int, int]] = []
        frame_area = float(w * h)
        max_area = frame_area * cfg.max_enemy_area_fraction
        diagonal = math.hypot(w, h)
        max_match = diagonal * max(0.02, float(cfg.temporal_match_distance_fraction))

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < cfg.min_enemy_area_px or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            fill = area / max(1.0, bw * bh)
            if fill < cfg.min_enemy_fill_ratio:
                continue
            global_x, global_y = ox + x, oy + y
            cx, cy = global_x + bw / 2.0, global_y + bh / 2.0
            height_fraction = bh / max(1.0, h)
            area_fraction = area / max(1.0, frame_area)
            aspect_ratio = bh / max(1.0, bw)
            shape_crop = arena[y:y + bh, x:x + bw]
            active_rows = float(np.count_nonzero(np.count_nonzero(shape_crop, axis=1) > 0)) / max(1.0, bh)
            upper_band_h = max(1, int(round(bh * 0.24)))
            upper_density = float(np.count_nonzero(shape_crop[:upper_band_h])) / max(1.0, shape_crop[:upper_band_h].size)
            row_widths = np.count_nonzero(shape_crop, axis=1).astype(np.float32) / max(1.0, float(bw))
            upper_end = max(1, int(round(bh * 0.20)))
            torso_start = min(bh - 1, max(0, int(round(bh * 0.25))))
            torso_end = max(torso_start + 1, min(bh, int(round(bh * 0.55))))
            upper_support = float(np.mean(row_widths[:upper_end]))
            torso_support = float(np.mean(row_widths[torso_start:torso_end]))
            head_torso_ratio = upper_support / max(0.05, torso_support)
            lower_start = min(bh - 1, max(0, int(round(bh * 0.65))))
            lower_mass_ratio = float(np.mean(row_widths[lower_start:])) / max(0.05, torso_support)

            pca_vertical_ratio = 0.0
            py, px = np.nonzero(shape_crop)
            if len(px) >= 24:
                points = np.column_stack((px, py)).astype(np.float32)
                centered = points - points.mean(axis=0, keepdims=True)
                covariance = centered.T @ centered / max(1.0, float(len(points) - 1))
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                major = eigenvectors[:, int(np.argmax(eigenvalues))]
                pca_vertical_ratio = float(abs(major[1]) / max(1e-6, np.linalg.norm(major)))

            # Fragmentation after a light erosion exposes touching limbs/shards that closing joined.
            eroded = cv2.erode(shape_crop, np.ones((3, 3), np.uint8), iterations=1)
            components, _labels, stats, _cent = cv2.connectedComponentsWithStats((eroded > 0).astype(np.uint8), 8)
            meaningful = sum(1 for i in range(1, components) if stats[i, cv2.CC_STAT_AREA] >= max(5, area * 0.012))
            fragmentation = min(1.0, max(0, meaningful - 1) / 5.0)

            track_age = 1
            motion_score = 0.0
            best = None
            best_dist = max_match
            for pcx, pcy, px0, py0, pbw, pbh, page in self._prev_red_candidates:
                dist = math.hypot(cx - pcx, cy - pcy)
                if dist < best_dist:
                    best_dist = dist
                    best = (pcx, pcy, page)
            if best is not None:
                track_age = min(120, best[2] + 1)
                motion_score = min(1.0, best_dist / max(1.0, diagonal * 0.08))
            current_tracks.append((cx, cy, global_x, global_y, bw, bh, track_age))

            upper_h = max(1, min(bh, int(round(bh * cfg.enemy_aim_upper_fraction))))
            ys, xs = np.nonzero(shape_crop[:upper_h])
            if len(xs):
                aim_x = global_x + float(xs.mean())
                aim_y = global_y + float(ys.mean())
            else:
                aim_x, aim_y = cx, global_y + bh * 0.36
            zone = "arena"
            if self.config.rois.corner_lane.contains((aim_x, aim_y), w, h): zone = "corner"
            elif self.config.rois.front_spawn.contains((aim_x, aim_y), w, h): zone = "front"
            elif self.config.rois.left_lane.contains((aim_x, aim_y), w, h): zone = "left"

            center_distance = math.dist((aim_x, aim_y), (w / 2.0, h / 2.0)) / max(1.0, diagonal)
            features = (
                height_fraction, area_fraction, aspect_ratio, fill, active_rows, upper_density,
                pca_vertical_ratio, upper_support, head_torso_ratio, fragmentation,
                min(1.0, track_age / 8.0), motion_score, float(prompt_score), center_distance,
                lower_mass_ratio,
            )
            ml_probability = self.live_classifier.predict_proba(features)
            reference_label, reference_confidence, reference_margin = "unknown", 0.0, 0.0
            if bool(cfg.reference_scene_enabled) and frame is not None and self.reference_pack.ready:
                pad = max(5, int(round(max(bw, bh) * 0.10)))
                candidate_crop = self._padded_crop(frame, global_x, global_y, bw, bh, pad=pad)
                reference_label, reference_confidence, reference_margin = (
                    self.reference_pack.classify_scene_entity(candidate_crop)
                )
                if (
                    reference_confidence < float(cfg.reference_scene_min_confidence)
                    or reference_margin < float(cfg.reference_scene_min_margin)
                ):
                    reference_label = "unknown"
            coherent_body_profile = upper_support >= cfg.enemy_min_upper_support and head_torso_ratio >= cfg.enemy_min_head_torso_ratio
            full_map = self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
            min_height = float(cfg.full_min_enemy_height_fraction if full_map else cfg.min_enemy_height_fraction)
            min_area = float(cfg.full_min_enemy_area_fraction if full_map else cfg.min_enemy_area_fraction)
            # Distant full-map targets are smaller and noisier, so geometry thresholds relax only
            # after the hard body-profile/fragmentation guards. Corner modes keep their old strict
            # close-range limits to preserve the corpse regressions.
            min_aspect = float(cfg.enemy_min_aspect_ratio) if not full_map else min(float(cfg.enemy_min_aspect_ratio), 0.72)
            min_rows = float(cfg.enemy_min_active_row_fraction) if not full_map else min(float(cfg.enemy_min_active_row_fraction), 0.50)
            min_axis = float(cfg.enemy_min_vertical_axis_ratio) if not full_map else min(float(cfg.enemy_min_vertical_axis_ratio), 0.78)
            hard_upright = (
                height_fraction >= min_height
                and area_fraction >= min_area
                and aspect_ratio >= min_aspect
                and active_rows >= min_rows
                and upper_density >= cfg.enemy_min_upper_density
                and pca_vertical_ratio >= min_axis
                and coherent_body_profile
                and fragmentation <= 0.62
            )
            temporal_ok = track_age >= max(1, int(cfg.temporal_live_min_age)) or prompt_score >= 0.62
            if self._training_mode or not self.live_classifier.ready:
                upright = hard_upright
            else:
                ml_floor = 0.22 if full_map and track_age >= max(2, int(cfg.temporal_live_min_age)) else 0.30
                upright = hard_upright and temporal_ok and ml_probability >= ml_floor
                # A model trained mostly on close combat can assign a low probability to a small
                # but anatomically coherent distant person. In full-map mode, two stable frames of
                # strong upright geometry may override that distribution shift. Corpse hard-gates
                # (head/torso profile, PCA axis and fragmentation) still have to pass first.
                distant_geometry_lock = (
                    full_map and hard_upright and track_age >= max(2, int(cfg.temporal_live_min_age))
                    and fragmentation <= 0.30 and pca_vertical_ratio >= 0.88
                    and head_torso_ratio >= max(0.32, float(cfg.enemy_min_head_torso_ratio))
                )
                if distant_geometry_lock:
                    upright = True
                if ml_probability >= 0.82 and prompt_score >= 0.55 and fragmentation <= 0.42 and height_fraction >= 0.24:
                    upright = True
                if (ml_probability <= 0.16 and not distant_geometry_lock) or fragmentation >= 0.82:
                    upright = False

            # The user's labelled corpse/glow frames are a veto, never a sole LIVE detector. This
            # specifically prevents intact horizontal bodies from passing a close-range shape model.
            exceptionally_coherent_upright = (
                pca_vertical_ratio >= 0.93 and active_rows >= 0.86
                and head_torso_ratio >= 0.38 and fragmentation <= 0.10
            )
            if (
                reference_label == "debris"
                and reference_confidence >= float(cfg.reference_debris_override_confidence)
                and not exceptionally_coherent_upright
            ):
                upright = False
                ml_probability = min(ml_probability, max(0.02, 1.0 - reference_confidence))
            elif (
                reference_label == "spawn_glow"
                and reference_confidence >= float(cfg.reference_spawn_override_confidence)
            ):
                upright = False
                ml_probability = min(ml_probability, 0.20)
            elif (
                reference_label == "live"
                and reference_confidence >= float(cfg.reference_live_boost_confidence)
                and hard_upright and fragmentation <= 0.55
            ):
                upright = True
                ml_probability = max(ml_probability, 0.60 + reference_confidence * 0.35)

            confidence = float(min(1.0, max(0.0,
                0.30 * ml_probability + 0.18 * min(1.0, height_fraction / 0.55)
                + 0.15 * pca_vertical_ratio + 0.12 * min(1.0, upper_support / 0.35)
                + 0.12 * min(1.0, track_age / 4.0) + 0.13 * min(1.0, prompt_score / 0.7)
                - 0.22 * fragmentation)))
            blob = Blob(global_x, global_y, bw, bh, area, confidence, zone if upright else "ignored",
                        aim_x, aim_y, tuple(float(v) for v in features), ml_probability,
                        track_age, motion_score, fragmentation)
            if upright:
                accepted.append(blob)
            elif height_fraction >= 0.045 or area_fraction >= 0.0012:
                ignored.append(blob)

        self._prev_red_candidates = current_tracks[:32]
        accepted.sort(key=lambda b: (b.live_probability, b.area), reverse=True)
        ignored.sort(key=lambda b: b.area, reverse=True)
        return accepted, ignored[:20]

    def _annotate_enemy_threat(
        self, gray: np.ndarray, enemies: list[Blob], frame: np.ndarray | None = None
    ) -> None:
        """Estimate enemy weapon identity, aiming pose and immediate threat.

        Black-pixel geometry is retained as a fallback. The user's labelled enemy crops provide a
        conservative weapon/state prior; temporal confirmation happens later in
        EnemyWeaponStateTracker and therefore one uncertain frame cannot re-arm a disarmed enemy.
        """
        h, w = gray.shape
        cx, cy = w / 2.0, h / 2.0
        diag = max(1.0, math.hypot(w, h))
        cfg = self.config.vision
        for enemy in enemies:
            pad_fraction = max(0.12, min(0.60, float(cfg.enemy_weapon_roi_pad_fraction)))
            pad_x = max(8, int(enemy.w * pad_fraction * 1.45))
            pad_y = max(6, int(enemy.h * pad_fraction * 0.55))
            x1 = max(0, enemy.x - pad_x)
            x2 = min(w, enemy.x + enemy.w + pad_x)
            y1 = max(0, enemy.y - pad_y)
            y2 = min(h, enemy.y + enemy.h + pad_y)
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                enemy.threat_score = 0.0
                continue
            dark = cv2.inRange(roi, 0, int(cfg.dark_value_max))
            dark_fraction = float(cv2.countNonZero(dark)) / max(1, dark.size)
            enemy.enemy_weapon_dark_fraction = dark_fraction

            # Keep only dark components touching a dilated red silhouette. This rejects most
            # windows/walls while retaining a pistol, long gun or bat protruding from the body.
            near_dark = dark
            if frame is not None:
                color_roi = frame[y1:y2, x1:x2]
                if color_roi.size:
                    hsv = cv2.cvtColor(color_roi, cv2.COLOR_BGR2HSV)
                    hue, sat, val = cv2.split(hsv)
                    red = ((((hue <= 18) | (hue >= 160)) & (sat >= 55) & (val >= 35)).astype(np.uint8) * 255)
                    kernel_size = max(5, int(round(max(enemy.w, enemy.h) * 0.10)))
                    if kernel_size % 2 == 0:
                        kernel_size += 1
                    red_near = cv2.dilate(red, np.ones((kernel_size, kernel_size), np.uint8), iterations=1)
                    near_dark = cv2.bitwise_and(dark, red_near)

            ys, xs = np.nonzero(near_dark)
            aiming_score = 0.0
            if len(xs) >= 6:
                weapon_x = x1 + float(np.mean(xs))
                weapon_y = y1 + float(np.mean(ys))
                ex, ey = enemy.aim_point
                wx, wy = weapon_x - ex, weapon_y - ey
                tx, ty = cx - ex, cy - ey
                wn, tn = math.hypot(wx, wy), math.hypot(tx, ty)
                if wn > 2.0 and tn > 2.0:
                    alignment = max(0.0, min(1.0, (wx * tx + wy * ty) / (wn * tn) * 0.5 + 0.5))
                    extension = min(1.0, wn / max(8.0, enemy.w * 0.55))
                    aiming_score = alignment * extension * min(1.0, len(xs) / max(10.0, enemy.area * 0.018))

            reference_variant = "unknown"
            reference_state = "unknown"
            reference_conf = 0.0
            if (
                frame is not None and bool(cfg.enemy_weapon_reference_enabled)
                and self.reference_pack.ready
            ):
                color_crop = frame[y1:y2, x1:x2]
                variant, state_hint, confidence, margin = self.reference_pack.classify_enemy_weapon(color_crop)
                if (
                    confidence >= float(cfg.enemy_weapon_reference_min_confidence)
                    and margin >= float(cfg.enemy_weapon_reference_min_margin)
                ):
                    reference_variant = variant
                    reference_state = state_hint
                    reference_conf = confidence

            armed_geometry = min(1.0, dark_fraction / 0.035)
            if reference_variant != "unknown":
                enemy.enemy_weapon_variant = reference_variant
                enemy.enemy_weapon_confidence = reference_conf
            elif armed_geometry >= 0.72 and aiming_score >= 0.48:
                enemy.enemy_weapon_variant = "unknown_firearm"
                enemy.enemy_weapon_confidence = min(0.47, 0.28 + aiming_score * 0.22)

            enemy.enemy_aiming_score = max(aiming_score, 0.82 * reference_conf if reference_state == "aiming" else 0.0)
            enemy.enemy_firing_score = 0.94 * reference_conf if reference_state == "firing" else 0.0
            if reference_state == "running_to_weapon":
                enemy.enemy_weapon_visual_state = "running_to_weapon"
                enemy.enemy_weapon_state_confidence = reference_conf
            elif reference_state == "firing":
                enemy.enemy_weapon_visual_state = "firing"
                enemy.enemy_weapon_state_confidence = reference_conf
            elif enemy.enemy_aiming_score >= 0.58 and enemy.enemy_weapon_variant not in {"unknown", "unarmed"}:
                enemy.enemy_weapon_visual_state = "aiming"
                enemy.enemy_weapon_state_confidence = max(reference_conf * 0.75, enemy.enemy_aiming_score * 0.72)
            elif reference_variant == "unarmed":
                enemy.enemy_weapon_visual_state = "unarmed"
                enemy.enemy_weapon_state_confidence = reference_conf
            elif reference_variant != "unknown":
                enemy.enemy_weapon_visual_state = "armed"
                enemy.enemy_weapon_state_confidence = reference_conf

            proximity = 1.0 - min(1.0, math.dist(enemy.aim_point, (cx, cy)) / (diag * 0.62))
            size = min(1.0, enemy.h / max(1.0, h * 0.55))
            armed = max(armed_geometry, reference_conf if reference_variant not in {"unknown", "unarmed"} else 0.0)
            unarmed_discount = 0.30 if reference_variant == "unarmed" and reference_conf >= 0.55 else 1.0
            firing = enemy.enemy_firing_score
            aiming = enemy.enemy_aiming_score
            enemy.threat_score = max(0.0, min(1.0, unarmed_discount * (
                0.30 * armed + 0.24 * proximity + 0.14 * size + 0.18 * aiming + 0.14 * firing
            )))

    def _prompt_band_score(self, gray: np.ndarray, rect: RectN) -> tuple[float, int]:
        """Detect the duplicated white Hotswitch prompt without OCR.

        The prompt contains dozens of small, high-frequency white glyph components. Broad white
        doors/walls disappear under a local top-hat operation, so this remains stable across the
        bright SUPERHOT scene and across Russian/English language settings.
        """
        crop, _ = self._crop(gray, rect)
        if crop.size == 0:
            return 0.0, 0
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        top_hat = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, kernel)
        _, binary = cv2.threshold(top_hat, 25, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        components = 0
        component_area = 0
        for i in range(1, count):
            _x, _y, w, h, area = stats[i]
            if 3 <= w <= 90 and 4 <= h <= 44 and area >= 8:
                components += 1
                component_area += int(area)
        density = component_area / max(1, crop.size)
        score = min(1.0, components / 48.0) * 0.72 + min(1.0, density / 0.035) * 0.28
        return float(score), components

    def _hotswitch_prompt_score(self, gray: np.ndarray) -> float:
        if not self.config.vision.enable_hotswitch_prompt:
            return 0.0
        top_score, top_count = self._prompt_band_score(gray, self.config.rois.hotswitch_top)
        bottom_score, bottom_count = self._prompt_band_score(gray, self.config.rois.hotswitch_bottom)
        # The game duplicates the instruction at top and bottom. Requiring both suppresses wall noise.
        if top_count < 20 or bottom_count < 20:
            return min(top_score, bottom_score) * 0.55
        return min(top_score, bottom_score)

    def _roi_fraction(self, mask: np.ndarray, rect: RectN) -> float:
        crop, _ = self._crop(mask, rect)
        return float(cv2.countNonZero(crop)) / max(1, crop.size)

    def _visual_trail_bullets(self, frame: np.ndarray, gray: np.ndarray) -> list[BulletTrack]:
        """Detect SUPERHOT bullets from one frozen frame.

        A projectile is a compact black head attached to an elongated saturated-red trail. Unlike
        frame differencing, this detector still works when the player stops moving and game time is
        almost frozen. The trail direction also reveals where the projectile is travelling: from
        the far red tail endpoint toward the black head.
        """
        cfg = self.config.vision
        if not cfg.bullet_trail_enabled:
            return []

        px_scale = min(1.0, max(0.25, float(self.config.capture.process_scale)))
        h, w = gray.shape
        min_dim = max(1, min(h, w))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        low1 = np.array([cfg.red_h1_low, cfg.bullet_trail_red_s_min, cfg.bullet_trail_red_v_min], dtype=np.uint8)
        high1 = np.array([cfg.red_h1_high, 255, 255], dtype=np.uint8)
        low2 = np.array([cfg.red_h2_low, cfg.bullet_trail_red_s_min, cfg.bullet_trail_red_v_min], dtype=np.uint8)
        high2 = np.array([cfg.red_h2_high, 255, 255], dtype=np.uint8)
        red = cv2.inRange(hsv, low1, high1) | cv2.inRange(hsv, low2, high2)
        # At low processing scale a real trail may be only one pixel thick, so avoid erosion.
        if px_scale >= 0.75:
            red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
        _label_count, red_labels, red_stats, _red_centroids = cv2.connectedComponentsWithStats(
            (red > 0).astype(np.uint8), connectivity=8
        )
        max_component_area = max(
            40.0, float(cfg.bullet_trail_max_component_area_px) * px_scale * px_scale
        )

        # Use low-value, low-saturation pixels for the bullet head. A pure red trail can have a
        # dark grayscale value (~76) and must not merge into the black dot.
        head_value_max = min(105, max(72, int(cfg.dark_value_max) + 20))
        dark = cv2.inRange(
            hsv,
            np.array([0, 0, 0], dtype=np.uint8),
            np.array([179, 115, head_value_max], dtype=np.uint8),
        )
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        heads: list[tuple[float, float, float, float]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            min_head_area = max(1.0, float(cfg.bullet_head_min_area_px) * px_scale * px_scale)
            max_head_area = max(min_head_area + 1.0, float(cfg.bullet_head_max_area_px) * px_scale * px_scale)
            if not min_head_area <= area <= max_head_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if max(bw, bh) > max(4, int(round(cfg.bullet_head_max_size_px * px_scale))) or min(bw, bh) < 1:
                continue
            fill = area / max(1.0, float(bw * bh))
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            perimeter = max(1e-6, cv2.arcLength(contour, True))
            circularity = 4.0 * math.pi * area / (perimeter * perimeter)
            # The bullet head is a small compact dot. This rejects weapon barrels, seams and text.
            if fill < 0.32 or aspect > 2.4 or circularity < 0.18:
                continue
            heads.append((x + bw / 2.0, y + bh / 2.0, area, min(1.0, 0.45 + fill * 0.35 + circularity * 0.25)))

        min_length = max(8, int(round(min_dim * cfg.bullet_trail_min_length_fraction)))
        lines = cv2.HoughLinesP(
            red, 1, np.pi / 180.0,
            threshold=max(10, min_length // 2),
            minLineLength=min_length,
            maxLineGap=max(2, int(round(cfg.bullet_trail_max_gap_px * px_scale))),
        )
        if lines is None or not heads:
            return []

        cx, cy = w / 2.0, h / 2.0
        threat_radius = min_dim * max(
            float(cfg.bullet_threat_radius_fraction),
            float(cfg.bullet_visual_ray_threat_fraction),
        )
        endpoint_radius = max(6.0, float(cfg.bullet_head_endpoint_radius_px) * px_scale)
        speed = max(3.0, float(cfg.bullet_visual_speed_px) * px_scale)
        candidates: list[BulletTrack] = []

        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(float, line)
            line_length = math.dist((x1, y1), (x2, y2))
            if line_length < min_length:
                continue
            # Red human bodies can produce thick Hough segments. Sample perpendicular occupancy and
            # reject broad bands; a bullet trail is only a few pixels wide.
            dx, dy = x2 - x1, y2 - y1
            norm = max(1e-6, math.hypot(dx, dy))
            nx, ny = -dy / norm, dx / norm
            midx, midy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            max_trail_width = max(3, int(round(cfg.bullet_trail_max_width_px * px_scale)))
            half_width = max(2, min(max_trail_width, 12))
            samples = []
            for offset in range(-half_width, half_width + 1):
                sx = int(round(midx + nx * offset))
                sy = int(round(midy + ny * offset))
                if 0 <= sx < w and 0 <= sy < h:
                    samples.append(1 if red[sy, sx] else 0)
            apparent_width = sum(samples)
            if apparent_width > max_trail_width:
                continue

            # A real trail is a mostly continuous thin component. Red arms/torsos can also produce
            # Hough lines, but they belong to a much larger connected red body. Reject those before
            # a nearby black gun is mistaken for the projectile head.
            line_labels: list[int] = []
            occupied = 0
            sample_count = 18
            for index in range(sample_count):
                alpha = index / max(1, sample_count - 1)
                sx = int(round(x1 + (x2 - x1) * alpha))
                sy = int(round(y1 + (y2 - y1) * alpha))
                if 0 <= sx < w and 0 <= sy < h and red[sy, sx] > 0:
                    occupied += 1
                    label = int(red_labels[sy, sx])
                    if label > 0:
                        line_labels.append(label)
            if occupied / sample_count < 0.62:
                continue
            if line_labels:
                dominant = max(set(line_labels), key=line_labels.count)
                if float(red_stats[dominant, cv2.CC_STAT_AREA]) > max_component_area:
                    continue

            best = None
            for hx, hy, head_area, head_conf in heads:
                d1 = math.dist((hx, hy), (x1, y1))
                d2 = math.dist((hx, hy), (x2, y2))
                near = min(d1, d2)
                if near > endpoint_radius:
                    continue
                if best is None or near < best[0]:
                    # The opposite line endpoint is the tail; velocity points from tail to head.
                    tail = (x2, y2) if d1 <= d2 else (x1, y1)
                    best = (near, hx, hy, head_area, head_conf, tail)
            if best is None:
                continue

            near, hx, hy, _head_area, head_conf, tail = best
            vx0, vy0 = hx - tail[0], hy - tail[1]
            vnorm = max(1e-6, math.hypot(vx0, vy0))
            ux, uy = vx0 / vnorm, vy0 / vnorm
            vx, vy = ux * speed, uy * speed

            # Distance from the forward projectile ray to the screen centre.
            rx, ry = cx - hx, cy - hy
            forward = rx * ux + ry * uy
            perp = abs(rx * uy - ry * ux)
            threat = 0.0
            if forward >= -4.0 and perp < threat_radius:
                approach = 1.0 - min(1.0, perp / max(1.0, threat_radius))
                proximity = 1.0 - min(1.0, math.dist((hx, hy), (cx, cy)) / max(1.0, min_dim * 1.2))
                threat = min(1.0, 0.70 * approach + 0.30 * proximity)

            line_conf = min(1.0, line_length / max(1.0, min_dim * 0.30))
            endpoint_conf = 1.0 - min(1.0, near / endpoint_radius)
            confidence = min(1.0, 0.45 * head_conf + 0.35 * line_conf + 0.20 * endpoint_conf)
            if confidence < float(cfg.bullet_visual_min_threat_confidence):
                threat = 0.0
            candidates.append(BulletTrack(
                -1000 - len(candidates), hx, hy, vx, vy, 2, threat,
                source="red_trail", visual_confidence=confidence, trail_length=line_length,
            ))

        # Hough may return several overlapping segments for the same red trail.
        merged: list[BulletTrack] = []
        for candidate in sorted(candidates, key=lambda b: (b.visual_confidence, b.trail_length), reverse=True):
            if any(math.dist(candidate.point, kept.point) < endpoint_radius * 0.75 for kept in merged):
                continue
            merged.append(candidate)
        return merged[:12]

    def _update_bullet_tracks(self, frame: np.ndarray, gray: np.ndarray) -> tuple[list[BulletTrack], float]:
        cfg = self.config.vision
        if self._motion_suppression_frames > 0:
            self._motion_suppression_frames -= 1
            self._prev_gray = gray.copy()
            self._tracks.clear()
            return self._visual_trail_bullets(frame, gray), 0.0
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return self._visual_trail_bullets(frame, gray), 0.0

        diff = cv2.absdiff(gray, self._prev_gray)
        _, moving = cv2.threshold(diff, cfg.bullet_diff_threshold, 255, cv2.THRESH_BINARY)
        dark = cv2.inRange(gray, 0, cfg.dark_value_max)
        motion_dark = cv2.bitwise_and(moving, dark)
        motion_dark = cv2.morphologyEx(motion_dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # Moving enemy weapons/hands and corpse debris are the main source of false projectile
        # tracks. Exclude dark motion touching a dilated red body; true bullets are handled by the
        # black-head/red-trail detector and can still fuse into temporal tracks below.
        red_exclusion = self._red_mask(frame, spawn=False)
        exclusion_radius = max(3, int(round(cfg.bullet_motion_red_exclusion_px * min(1.0, self.config.capture.process_scale))))
        kernel_size = exclusion_radius * 2 + 1
        red_exclusion = cv2.dilate(
            red_exclusion, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)), iterations=1
        )
        contours, _ = cv2.findContours(motion_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points: list[tuple[float, float]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not cfg.bullet_min_area_px <= area <= cfg.bullet_max_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw > 65 or bh > 65:
                continue
            px = x + bw / 2.0
            py = y + bh / 2.0
            ix = min(gray.shape[1] - 1, max(0, int(round(px))))
            iy = min(gray.shape[0] - 1, max(0, int(round(py))))
            if red_exclusion[iy, ix] > 0:
                continue
            # The player's own held weapon dominates the lower-right during camera movement.
            if px > gray.shape[1] * 0.48 and py > gray.shape[0] * 0.78:
                continue
            points.append((px, py))

        unmatched_tracks = set(self._tracks)
        matched: dict[int, tuple[float, float]] = {}
        for point in points:
            best_id = None
            best_dist = float(cfg.bullet_track_distance_px)
            for tid in list(unmatched_tracks):
                t = self._tracks[tid]
                predicted = (t.x + t.vx, t.y + t.vy)
                dist = math.dist(point, predicted)
                if dist < best_dist:
                    best_dist = dist
                    best_id = tid
            if best_id is not None:
                matched[best_id] = point
                unmatched_tracks.remove(best_id)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = _TrackState(*point)
                matched[tid] = point

        for tid, point in matched.items():
            track = self._tracks[tid]
            nx, ny = point
            measured_vx, measured_vy = nx - track.x, ny - track.y
            track.vx = 0.58 * track.vx + 0.42 * measured_vx
            track.vy = 0.58 * track.vy + 0.42 * measured_vy
            track.x, track.y = nx, ny
            track.age += 1
            track.missed = 0

        for tid in unmatched_tracks:
            track = self._tracks[tid]
            track.missed += 1

        for tid in [tid for tid, t in self._tracks.items() if t.missed > 3]:
            del self._tracks[tid]

        h, w = gray.shape
        cx, cy = w / 2.0, h / 2.0
        threat_radius = min(w, h) * cfg.bullet_threat_radius_fraction
        tracks_out: list[BulletTrack] = []
        for tid, t in self._tracks.items():
            speed2 = t.vx * t.vx + t.vy * t.vy
            threat = 0.0
            temporal_speed = math.sqrt(speed2)
            if (
                cfg.bullet_motion_only_threat_enabled
                and t.age >= max(2, int(cfg.bullet_motion_min_age))
                and temporal_speed >= float(cfg.bullet_motion_min_speed_px)
            ):
                rx, ry = cx - t.x, cy - t.y
                future = (rx * t.vx + ry * t.vy) / speed2
                if 0.0 <= future <= cfg.bullet_prediction_frames:
                    closest_x = t.x + t.vx * future
                    closest_y = t.y + t.vy * future
                    closest = math.dist((closest_x, closest_y), (cx, cy))
                    approach = temporal_speed / max(1.0, math.dist((t.x, t.y), (cx, cy)))
                    if closest < threat_radius:
                        threat = min(1.0, (1.0 - closest / threat_radius) * 0.78 + min(0.22, approach * 22.0))
            tracks_out.append(BulletTrack(
                tid, t.x, t.y, t.vx, t.vy, t.age, threat,
                source="motion", visual_confidence=0.0, trail_length=0.0,
            ))

        # Fuse static black-head/red-trail detections with temporal dark-point tracks. A visual
        # trail supplies a reliable direction even when the game is frozen.
        visual_tracks = self._visual_trail_bullets(frame, gray)
        for visual in visual_tracks:
            nearest = None
            nearest_dist = max(12.0, float(cfg.bullet_track_distance_px) * 0.55)
            for idx, temporal in enumerate(tracks_out):
                dist = math.dist(visual.point, temporal.point)
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest = idx
            if nearest is None:
                tracks_out.append(visual)
            else:
                temporal = tracks_out[nearest]
                tracks_out[nearest] = BulletTrack(
                    temporal.track_id,
                    visual.x, visual.y,
                    visual.vx, visual.vy,
                    max(temporal.age, visual.age),
                    max(temporal.threat, visual.threat),
                    source="motion+red_trail",
                    visual_confidence=visual.visual_confidence,
                    trail_length=visual.trail_length,
                )

        if not cfg.bullet_motion_only_threat_enabled:
            tracks_out = [track for track in tracks_out if "red_trail" in track.source]

        self._prev_gray = gray.copy()
        motion_fraction = float(cv2.countNonZero(motion_dark)) / max(1, motion_dark.size)
        return tracks_out, motion_fraction

    @staticmethod
    def _padded_crop(image: np.ndarray, x: int, y: int, w: int, h: int, pad: int = 8) -> np.ndarray:
        ih, iw = image.shape[:2]
        x1 = max(0, int(x) - pad)
        y1 = max(0, int(y) - pad)
        x2 = min(iw, int(x + w) + pad)
        y2 = min(ih, int(y + h) + pad)
        return image[y1:y2, x1:x2]

    def _reference_object_prediction(self, crop: np.ndarray, context: str):
        cfg = self.config.vision
        if not bool(cfg.reference_pack_enabled) or not self.reference_pack.ready:
            return None
        prediction = self.reference_pack.classify_object(crop, context)
        if (
            prediction.confidence < float(cfg.reference_object_min_confidence)
            or prediction.margin < float(cfg.reference_object_min_margin)
        ):
            return None
        return prediction

    def _item_blobs(self, frame: np.ndarray, gray: np.ndarray, motion_fraction: float, movement_hint_confidence: float = 0.0) -> list[Blob]:
        cfg = self.config.vision
        if movement_hint_confidence >= float(cfg.movement_hint_threshold) * float(cfg.item_movement_hint_suppression_fraction):
            return []
        floor, (ox, oy) = self._crop(gray, self.config.rois.floor_items)
        floor_bgr, _ = self._crop(frame, self.config.rois.floor_items)
        dark = cv2.inRange(floor, 0, cfg.dark_value_max)
        # Red enemies/corpses are dark in grayscale and used to be offered as black floor weapons.
        # Remove saturated red before contour extraction while retaining genuinely black/blue guns.
        hsv = cv2.cvtColor(floor_bgr, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red_like = (((hue <= 12) | (hue >= 168)) & (saturation >= 95) & (value >= 35)).astype(np.uint8) * 255
        red_like = cv2.dilate(red_like, np.ones((5, 5), np.uint8), iterations=1)
        dark = cv2.bitwise_and(dark, cv2.bitwise_not(red_like))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        items: list[Blob] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not cfg.item_min_area_px <= area <= cfg.item_max_area_px:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            global_x, global_y = ox + x, oy + y
            # The first-person weapon also overlaps the broad floor ROI. Never offer a large black
            # component attached to the lower-right screen edge as loot.
            held_like = (
                (
                    global_y + h >= gray.shape[0] * 0.90
                    and global_x + w >= gray.shape[1] * 0.36
                    and (global_y >= gray.shape[0] * 0.60 or h >= gray.shape[0] * 0.08)
                )
                or (
                    global_x >= gray.shape[1] * 0.56
                    and global_y + h >= gray.shape[0] * 0.68
                )
            )
            if held_like:
                continue
            if max(w, h) > 280 or min(w, h) < 2:
                continue

            confidence = 0.45 if motion_fraction > 0.01 else 0.68
            long_axis = float(max(w, h))
            short_axis = float(max(1, min(w, h)))
            elongation = long_axis / short_axis
            mean_thickness = area / max(1.0, long_axis)
            fill = area / max(1.0, float(w * h))
            margin = max(2, int(cfg.floor_item_border_margin_px))
            touches_roi_boundary = (
                x <= margin
                or x + w >= floor.shape[1] - margin
                or y + h >= floor.shape[0] - margin
            )
            cable_like = elongation >= 6.2 and fill <= 0.30 and mean_thickness <= 13.0
            text_bar_like = w >= floor.shape[1] * 0.34 and h <= floor.shape[0] * 0.18

            geometry_kind = "unknown"
            geometry_confidence = 0.0
            if elongation >= 5.2 and mean_thickness <= 12.0 and fill <= 0.48:
                geometry_kind = "melee"
                geometry_confidence = min(0.92, 0.55 + (elongation - 5.2) * 0.055)
            elif mean_thickness >= 9.0 and elongation <= 4.8 and area >= max(220.0, cfg.item_min_area_px * 1.3):
                geometry_kind = "firearm"
                geometry_confidence = min(0.90, 0.52 + min(0.30, mean_thickness / 55.0))

            candidate_crop = self._padded_crop(floor_bgr, x, y, w, h, pad=max(5, int(min(w, h) * 0.18)))
            reference = self._reference_object_prediction(candidate_crop, "floor")
            item_kind = geometry_kind
            item_kind_confidence = geometry_confidence
            item_variant = "unknown"
            item_variant_confidence = 0.0

            if reference is not None:
                ref_kind = "melee" if reference.tactical_kind == "throwable" else reference.tactical_kind
                # A high-confidence throwable is the most valuable correction: bottles, cups,
                # keyboards and computers used to be mistaken for firearms.
                throwable_override = (
                    reference.tactical_kind == "throwable"
                    and reference.confidence >= float(cfg.reference_throwable_override_confidence)
                )
                compatible = geometry_kind == "unknown" or geometry_kind == ref_kind
                if throwable_override or compatible or reference.confidence >= 0.78:
                    item_kind = ref_kind
                    item_kind_confidence = max(geometry_confidence * 0.88, reference.confidence)
                    item_variant = reference.variant
                    item_variant_confidence = reference.confidence
                elif reference.variant != "unknown" and reference.tactical_kind == geometry_kind:
                    item_variant = reference.variant
                    item_variant_confidence = reference.confidence

            reference_confidence = float(reference.confidence) if reference is not None else 0.0
            boundary_rescued = reference is not None and reference_confidence >= float(cfg.floor_item_boundary_reference_confidence)
            # Runtime regressions showed radiator edges, cables, text outlines and ROI-cut wall seams
            # dominating pickup intent for minutes. Boundary/line candidates now require a strong
            # labelled visual match; real weapons can still recover after several stable frames.
            if touches_roi_boundary and not boundary_rescued:
                continue
            if text_bar_like and not boundary_rescued:
                continue
            if cable_like and not (reference is not None and reference_confidence >= 0.78
                                   and reference.tactical_kind in {"melee", "firearm"}):
                continue
            if area < max(180.0, cfg.item_min_area_px * 1.15) and reference_confidence < 0.78:
                continue

            # Keep the old conservative rejection only when neither geometry nor the labelled pack
            # recognizes the candidate. False targets are still more harmful than waiting a frame.
            if item_kind == "unknown":
                continue
            items.append(Blob(
                global_x, global_y, w, h, area, confidence, "floor",
                item_kind=item_kind, item_kind_confidence=float(item_kind_confidence),
                item_variant=item_variant, item_variant_confidence=float(item_variant_confidence),
            ))
        items.sort(key=lambda b: math.dist(b.center, (gray.shape[1] / 2, gray.shape[0] / 2)))
        return items[:10]

    def _crosshair_reload_state(self, frame: np.ndarray, timestamp: float) -> tuple[str, float, float]:
        """Classify SUPERHOT's rotating crosshair as READY or RELOADING.

        The four bright reticle bars create a four-fold orientation pattern. Axis-aligned bars have
        an angle near 0 degrees; the reload animation rotates them toward 45 degrees. The method
        uses gradient orientation rather than raw white pixels, so it still works on pale walls.
        """
        cfg = self.config.vision
        if not bool(cfg.crosshair_reload_enabled) or frame is None or frame.size == 0:
            return "unknown", 0.0, 0.0
        h, w = frame.shape[:2]
        crop_size = int(round(min(h, w) * float(cfg.crosshair_crop_fraction)))
        crop_size = max(58, min(150, crop_size))
        cx, cy = w // 2, h // 2
        half = crop_size // 2
        x1, x2 = max(0, cx - half), min(w, cx + half + 1)
        y1, y2 = max(0, cy - half), min(h, cy + half + 1)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            return "unknown", 0.0, 0.0
        canonical = max(64, int(cfg.crosshair_canonical_size_px))
        crop = cv2.resize(crop, (canonical, canonical), interpolation=cv2.INTER_AREA)
        reference_state, reference_confidence = "unknown", 0.0
        if bool(cfg.reference_crosshair_enabled) and self.reference_pack.ready:
            reference_state, reference_confidence = self.reference_pack.classify_crosshair(crop)

        def reference_fallback(angle: float, native_confidence: float) -> tuple[str, float, float]:
            if reference_confidence < float(cfg.reference_crosshair_min_confidence):
                return "unknown", angle, native_confidence
            if reference_state == "reloading":
                self._crosshair_ready_hits = 0
                self._crosshair_reload_until = timestamp + max(0.10, int(cfg.crosshair_reload_hold_ms) / 1000.0)
                self._crosshair_last_state = "reloading"
                self._crosshair_last_confidence = reference_confidence
                return "reloading", angle, reference_confidence
            if reference_state == "ready":
                self._crosshair_ready_hits += 1
                state = "ready" if self._crosshair_ready_hits >= max(1, int(cfg.crosshair_ready_confirm_frames)) else "unknown"
                self._crosshair_last_state = state
                self._crosshair_last_confidence = reference_confidence
                return state, angle, reference_confidence
            return "unknown", angle, native_confidence

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.GaussianBlur(gray, (3, 3), 0.55)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        theta = cv2.phase(gx, gy, angleInDegrees=False)
        yy, xx = np.mgrid[0:canonical, 0:canonical]
        center = (canonical - 1) / 2.0
        radius = np.hypot(xx - center, yy - center)
        ring = (radius >= float(cfg.crosshair_ring_inner_px)) & (radius <= float(cfg.crosshair_ring_outer_px))
        values = magnitude[ring]
        if values.size < 80:
            return reference_fallback(0.0, 0.0)
        threshold = max(float(cfg.crosshair_min_gradient), float(np.percentile(values, float(cfg.crosshair_gradient_percentile))))
        selected = ring & (magnitude >= threshold)
        count = int(np.count_nonzero(selected))
        if count < 36:
            self._crosshair_ready_hits = 0
            return reference_fallback(0.0, 0.0)
        weights = magnitude[selected].astype(np.float64)
        # Clamp dominant scenery edges so a single wall seam cannot overpower all four reticle arms.
        cap = float(np.percentile(weights, 92.0)) if weights.size else 0.0
        if cap > 0.0:
            weights = np.minimum(weights, cap)
        angles = theta[selected].astype(np.float64)
        z = np.sum(weights * np.exp(1j * 4.0 * angles)) / max(1e-9, float(np.sum(weights)))
        concentration = float(abs(z))
        orientation = float(abs(math.degrees(math.atan2(z.imag, z.real) / 4.0)))
        orientation = min(45.0, orientation)

        # Reticle edges appear in all four quadrants; reward that symmetry and reject one-line noise.
        qweights = []
        for qx, qy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            qmask = selected & (((xx - center) * qx) >= 0) & (((yy - center) * qy) >= 0)
            qweights.append(float(np.sum(magnitude[qmask])))
        positive = [value for value in qweights if value > 1e-6]
        balance = (min(positive) / max(1e-6, sum(positive) / len(positive))) if len(positive) == 4 else 0.0
        support = min(1.0, count / 150.0)
        confidence = max(0.0, min(1.0, concentration * (0.58 + 0.42 * min(1.0, balance)) * support))
        min_conf = float(cfg.crosshair_min_concentration)
        if concentration < min_conf or confidence < min_conf * 0.70:
            self._crosshair_ready_hits = 0
            if timestamp < self._crosshair_reload_until:
                return "reloading", orientation, max(confidence, self._crosshair_last_confidence * 0.72)
            return reference_fallback(orientation, confidence)

        if orientation <= float(cfg.crosshair_ready_angle_degrees):
            self._crosshair_ready_hits += 1
            if self._crosshair_ready_hits >= max(1, int(cfg.crosshair_ready_confirm_frames)):
                state = "ready"
            elif timestamp < self._crosshair_reload_until or self._crosshair_last_state == "reloading":
                state = "reloading"
            else:
                state = "unknown"
        else:
            self._crosshair_ready_hits = 0
            # Any clearly non-axis orientation is reload/cycle. The explicit reload threshold is
            # used for high confidence, while the small hysteresis band is still never READY.
            state = "reloading"
            self._crosshair_reload_until = timestamp + max(0.10, int(cfg.crosshair_reload_hold_ms) / 1000.0)

        self._crosshair_last_state = state
        self._crosshair_last_angle = orientation
        self._crosshair_last_confidence = confidence
        return state, orientation, confidence

    def _held_weapon_state(self, frame: np.ndarray, gray: np.ndarray) -> tuple[str, float, str, float]:
        """Infer broad weapon kind and subtype using geometry plus the labelled reference pack."""
        cfg = self.config.vision
        h, w = gray.shape
        # Wider than the legacy lower-right crop so vertical katana/pipe and centred throwables are
        # not lost. Red hands/enemies are removed before black-object contour extraction.
        y0 = int(round(h * 0.25))
        x0 = int(round(w * 0.20))
        roi = gray[y0:h, x0:w]
        roi_bgr = frame[y0:h, x0:w]
        if roi.size == 0:
            return "unknown", 0.0, "unknown", 0.0
        dark = cv2.inRange(roi, 0, int(cfg.held_weapon_dark_value_max))
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red_like = (((hue <= 14) | (hue >= 166)) & (saturation >= 82) & (value >= 30)).astype(np.uint8) * 255
        red_like = cv2.dilate(red_like, np.ones((3, 3), np.uint8), iterations=1)
        dark = cv2.bitwise_and(dark, cv2.bitwise_not(red_like))
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(max(1, roi.shape[0] * roi.shape[1]))
        components: list[tuple[float, int, int, int, int, float, float, float, float]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area / roi_area < float(cfg.held_weapon_min_area_fraction) * 0.45:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            bottom_ratio = (y + bh) / max(1.0, float(roi.shape[0]))
            height_fraction = bh / max(1.0, float(h))
            right_ratio = (x + bw) / max(1.0, float(roi.shape[1]))
            # Held objects normally touch the lower hand band, but a vertical katana/pipe can stop
            # slightly above it while still occupying a large portion of screen height.
            attached = bottom_ratio >= 0.78 or (height_fraction >= 0.34 and right_ratio >= 0.42)
            if not attached or height_fraction < float(cfg.held_weapon_min_height_fraction) * 0.55:
                continue
            fill = area / max(1.0, float(bw * bh))
            aspect = max(bh / max(1.0, bw), bw / max(1.0, bh))
            components.append((area, x, y, bw, bh, fill, aspect, height_fraction, bottom_ratio))

        geometry_kind, geometry_conf = "unknown", 0.0
        geometry_variant, geometry_variant_conf = "unknown", 0.0
        if components:
            melee_candidates = [c for c in components if c[6] >= float(cfg.held_weapon_melee_aspect_ratio) and c[5] <= 0.56]
            if melee_candidates:
                area, _x, _y, bw, bh, fill, aspect, height_fraction, _bottom = max(
                    melee_candidates, key=lambda c: c[6] * c[0]
                )
                geometry_kind = "melee"
                geometry_conf = min(0.96, 0.58 + min(0.28, (aspect - float(cfg.held_weapon_melee_aspect_ratio)) * 0.08) + min(0.08, height_fraction * 0.12))
                if aspect >= float(cfg.held_weapon_katana_aspect_ratio) and fill <= float(cfg.held_weapon_katana_fill_max):
                    geometry_variant = "katana"
                    geometry_variant_conf = min(0.90, 0.55 + (aspect - float(cfg.held_weapon_katana_aspect_ratio)) * 0.06)
                else:
                    geometry_variant = "baseball_bat"
                    geometry_variant_conf = min(0.82, 0.50 + max(0.0, fill - 0.20) * 0.65)
            else:
                area, _x, _y, bw, bh, fill, aspect, height_fraction, _bottom = max(components, key=lambda c: c[0])
                width_fraction = bw / max(1.0, float(w))
                top_global = (y0 + _y) / max(1.0, float(h))
                firearm_like = (
                    fill >= float(cfg.held_weapon_firearm_min_fill)
                    and width_fraction >= 0.070
                    and top_global <= 0.84
                    and aspect <= 3.50
                )
                if firearm_like:
                    geometry_kind = "firearm"
                    geometry_conf = min(0.94, 0.54 + min(0.22, fill * 0.30) + min(0.16, width_fraction * 0.75))
                    long_gun = (
                        width_fraction >= float(cfg.held_weapon_long_gun_width_fraction)
                        or aspect >= float(cfg.held_weapon_long_gun_aspect_ratio)
                    )
                    if not long_gun:
                        geometry_variant = "pistol"
                        geometry_variant_conf = min(0.92, 0.62 + max(0.0, 0.18 - width_fraction) * 1.4)
                    elif fill <= float(cfg.held_weapon_shotgun_fill_max):
                        geometry_variant = "shotgun"
                        geometry_variant_conf = min(0.82, 0.52 + max(0.0, aspect - 1.5) * 0.12)
                    else:
                        geometry_variant = "rifle"
                        geometry_variant_conf = min(0.84, 0.53 + max(0.0, fill - float(cfg.held_weapon_shotgun_fill_max)) * 0.9)

        # First classify the complete lower-hand pose. Two empty polygonal forearms were often
        # split into separate compact contours and mistaken for a rifle/shotgun. A dedicated fist
        # pose may veto those component-level guesses.
        fist_y0 = int(round(h * 0.52))
        fist_x0 = int(round(w * 0.05))
        fist_x1 = int(round(w * 0.95))
        fist_crop = frame[fist_y0:h, fist_x0:fist_x1]
        fist_confidence, fist_similarity, fist_weapon_similarity = (0.0, 0.0, 0.0)
        if bool(cfg.reference_pack_enabled) and self.reference_pack.ready and fist_crop.size:
            fist_confidence, fist_similarity, fist_weapon_similarity = self.reference_pack.classify_fist_pose(fist_crop)

        # Classify several plausible held-object components and keep the strongest labelled prior.
        reference = None
        for component in sorted(components, key=lambda c: c[0], reverse=True)[:6]:
            _area, x, y, bw, bh, _fill, _aspect, _height, _bottom = component
            crop = self._padded_crop(roi_bgr, x, y, bw, bh, pad=max(8, int(min(bw, bh) * 0.22)))
            candidate = self._reference_object_prediction(crop, "held")
            if candidate is not None and (reference is None or candidate.confidence > reference.confidence):
                reference = candidate
        if reference is None and not components:
            # Some thin/fragmented objects are split below the contour threshold; the full lower
            # hand region remains a low-authority fallback only.
            reference = self._reference_object_prediction(roi_bgr, "held")

        # Require a clear advantage before calling fists. A strong fist pose is authoritative over
        # a weak component firearm guess; a real labelled held weapon can still win.
        reference_strength = float(reference.confidence) if reference is not None else 0.0
        fist_authoritative = (
            fist_confidence >= 0.56
            and fist_similarity >= 0.60
            and (geometry_kind == "unknown" or fist_confidence >= geometry_conf - 0.03)
            and (reference is None or fist_confidence >= reference_strength + 0.08)
        )
        if fist_authoritative:
            return "fist", float(max(0.68, fist_confidence)), "fist", float(max(0.68, fist_confidence))

        if reference is not None:
            ref_kind = "melee" if reference.tactical_kind == "throwable" else reference.tactical_kind
            throwable_override = (
                reference.tactical_kind == "throwable"
                and reference.confidence >= float(cfg.reference_throwable_override_confidence)
            )
            if throwable_override:
                return (
                    "melee",
                    float(max(reference.confidence, geometry_conf * 0.90)),
                    "throwable",
                    float(reference.confidence),
                )
            if geometry_kind == "unknown" and reference.confidence >= float(cfg.reference_object_min_confidence):
                return ref_kind, float(reference.confidence), reference.variant, float(reference.confidence)
            if geometry_kind == ref_kind and reference.variant != "unknown":
                # Broad reference agreement can refine geometry, but a weaker labelled neighbour
                # must not turn a compact pistol into a rifle merely because both are firearms.
                may_replace_variant = (
                    geometry_variant == "unknown"
                    or (reference.tactical_kind == "melee" and reference.variant == "pipe")
                    or reference.confidence >= max(0.76, geometry_variant_conf + 0.08)
                )
                if may_replace_variant:
                    geometry_variant = reference.variant
                    geometry_variant_conf = max(geometry_variant_conf, reference.confidence)
                geometry_conf = max(geometry_conf, reference.confidence * 0.92)
            elif reference.confidence >= 0.84:
                return ref_kind, float(reference.confidence), reference.variant, float(reference.confidence)

        return geometry_kind, float(geometry_conf), geometry_variant, float(geometry_variant_conf)

    def _death_confidence(self, gray: np.ndarray) -> float:
        if self._death_template is None:
            return 0.0
        crop, _ = self._crop(gray, self.config.rois.death)
        template = self._death_template
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            return 0.0
        resized = cv2.resize(crop, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
        score = cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)
        return float(score[0, 0])

    def _death_restart_banner_confidence(self, frame_or_gray: np.ndarray, timestamp: float) -> float:
        """Fast language-independent match for the exact Russian PRESS-R death message.

        The bundled reference is reduced to the white pixel-font mask. Runtime glyph components are
        grouped into horizontal text lines and compared at the candidate line's exact size. This is
        both faster and more scale-tolerant than running OCR or sweeping dozens of template scales.
        A strong match is immediate; a weaker valid match must repeat on consecutive scans.
        """
        template = self._death_restart_template_mask
        if template is None:
            return 0.0
        every = max(1, int(self.config.vision.death_restart_banner_scan_every_frames))
        if self._frame_index - self._death_restart_last_scan_frame < every:
            return float(self._death_restart_cached)
        self._death_restart_last_scan_frame = self._frame_index

        mask = self._prepare_death_restart_mask(frame_or_gray)
        h, w = mask.shape
        search = mask[:max(1, int(round(h * 0.82))), :]
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats((search > 0).astype(np.uint8), 8)
        components: list[tuple[int, int, int, int, int, int]] = []
        max_component_h = max(40, int(round(h * 0.12)))
        max_component_w = max(20, int(round(w * 0.16)))
        for idx in range(1, component_count):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= 5 and 3 <= bh <= max_component_h and 1 <= bw <= max_component_w:
                components.append((x, y, bw, bh, area, idx))

        groups: list[dict[str, object]] = []
        for component in sorted(components, key=lambda item: item[1] + item[3] / 2.0):
            x, y, bw, bh, _area, _idx = component
            cy = y + bh / 2.0
            selected = None
            selected_distance = 1e9
            for group in groups:
                gy = (float(group["y1"]) + float(group["y2"])) / 2.0
                median_h = float(group["hmed"])
                tolerance = max(4.0, max(float(bh), median_h) * 0.65)
                overlap = max(0.0, min(y + bh, int(group["y2"])) - max(y, int(group["y1"])))
                overlap /= max(1.0, min(float(bh), float(group["y2"]) - float(group["y1"])))
                distance = abs(cy - gy)
                if (distance <= tolerance or overlap >= 0.45) and distance < selected_distance:
                    selected = group
                    selected_distance = distance
            if selected is None:
                groups.append({
                    "components": [component], "x1": x, "y1": y,
                    "x2": x + bw, "y2": y + bh, "hmed": float(bh),
                })
            else:
                group_components = selected["components"]
                assert isinstance(group_components, list)
                group_components.append(component)
                selected["x1"] = min(int(selected["x1"]), x)
                selected["y1"] = min(int(selected["y1"]), y)
                selected["x2"] = max(int(selected["x2"]), x + bw)
                selected["y2"] = max(int(selected["y2"]), y + bh)
                selected["hmed"] = float(np.median([item[3] for item in group_components]))

        best = 0.0
        max_line_h = max(45, int(round(h * 0.14)))
        for group in groups:
            group_components = group["components"]
            assert isinstance(group_components, list)
            if len(group_components) < 8:
                continue
            x1, y1 = int(group["x1"]), int(group["y1"])
            x2, y2 = int(group["x2"]), int(group["y2"])
            bw, bh = x2 - x1, y2 - y1
            if not (w * 0.22 <= bw <= w * 0.92) or not (5 <= bh <= max_line_h):
                continue

            candidate = np.zeros((bh, bw), dtype=np.uint8)
            for x, y, cw, ch, _area, idx in group_components:
                component_mask = (labels[y:y + ch, x:x + cw] == idx).astype(np.uint8) * 255
                yy, xx = y - y1, x - x1
                candidate[yy:yy + ch, xx:xx + cw] = np.maximum(
                    candidate[yy:yy + ch, xx:xx + cw], component_mask
                )
            resized_template = cv2.resize(template, (bw, bh), interpolation=cv2.INTER_NEAREST)
            correlation = float(cv2.matchTemplate(candidate, resized_template, cv2.TM_CCOEFF_NORMED)[0, 0])
            candidate_on = candidate > 0
            template_on = resized_template > 0
            dice = 2.0 * float(np.count_nonzero(candidate_on & template_on))
            dice /= max(1.0, float(np.count_nonzero(candidate_on) + np.count_nonzero(template_on)))
            score = 0.65 * correlation + 0.35 * dice
            best = max(best, score)

        threshold = float(self.config.vision.death_restart_banner_threshold)
        strong = float(self.config.vision.death_restart_banner_strong_threshold)
        max_gap = max(100, int(self.config.vision.death_restart_banner_max_gap_ms)) / 1000.0
        required = max(1, int(self.config.vision.death_restart_banner_confirm_frames))
        if best >= threshold:
            if timestamp - self._death_restart_last_seen <= max_gap:
                self._death_restart_hits += 1
            else:
                self._death_restart_hits = 1
            self._death_restart_last_seen = timestamp
        elif best < threshold * 0.65:
            self._death_restart_hits = 0

        confirmed = best >= strong or self._death_restart_hits >= required
        confidence = max(best, 0.96 if confirmed else best * 0.80)
        self._death_restart_cached = float(min(1.0, max(0.0, confidence)))
        return self._death_restart_cached

    def _movement_hint_confidence(self, frame_or_gray: np.ndarray, timestamp: float) -> float:
        """Detect SUPERHOT's large three-line Russian inactivity tutorial without OCR.

        The supplied video shows three very wide rows of pure-white glyphs. The middle word is
        exceptionally tall, while the first and third rows contain many medium-height letters.
        Component geometry is stable across scene backgrounds and avoids confusing the horizontal
        CRT death glitch, whose bright components are screen-wide bands rather than letters.
        """
        cfg = self.config.vision
        if not bool(cfg.movement_hint_enabled):
            return 0.0
        every = max(1, int(cfg.movement_hint_scan_every_frames))
        if self._frame_index - self._movement_hint_last_scan_frame < every:
            return float(self._movement_hint_cached)
        self._movement_hint_last_scan_frame = self._frame_index
        mask = self._prepare_death_restart_mask(frame_or_gray)
        h, w = mask.shape[:2]
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), 8
        )
        components: list[tuple[int, int, int, int, int, float, float]] = []
        min_area = max(250, int(round(h * w * 0.00070)))
        for idx in range(1, count):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if y < h * 0.07 or y + bh > h * 0.91 or area < min_area:
                continue
            if not (h * 0.055 <= bh <= h * 0.34):
                continue
            if not (w * 0.018 <= bw <= w * 0.20):
                continue
            fill = area / max(1.0, float(bw * bh))
            if not (0.035 <= fill <= 0.75):
                continue
            components.append((x, y, bw, bh, area, x + bw / 2.0, y + bh / 2.0))

        def band(lo: float, hi: float) -> tuple[int, float, float]:
            items = [item for item in components if lo * h <= item[6] <= hi * h]
            if not items:
                return 0, 0.0, 0.0
            span = (max(item[0] + item[2] for item in items) - min(item[0] for item in items)) / max(1.0, w)
            median_height = float(np.median([item[3] / max(1.0, h) for item in items]))
            return len(items), float(span), median_height

        top = band(0.12, 0.37)
        middle = band(0.34, 0.72)
        bottom = band(0.65, 0.90)
        clip = lambda value: float(max(0.0, min(1.0, value)))
        top_score = 0.5 * clip(top[0] / 8.0) + 0.5 * clip((top[1] - 0.35) / 0.40)
        middle_score = (
            0.35 * clip(middle[0] / 5.0)
            + 0.35 * clip((middle[1] - 0.35) / 0.40)
            + 0.30 * clip((middle[2] - 0.12) / 0.12)
        )
        bottom_score = 0.5 * clip(bottom[0] / 8.0) + 0.5 * clip((bottom[1] - 0.35) / 0.40)
        raw = float((top_score + middle_score + bottom_score) / 3.0)

        threshold = float(cfg.movement_hint_threshold)
        max_gap = max(100, int(cfg.movement_hint_max_gap_ms)) / 1000.0
        required = max(1, int(cfg.movement_hint_confirm_frames))
        if raw >= threshold:
            if timestamp - self._movement_hint_last_seen <= max_gap:
                self._movement_hint_hits += 1
            else:
                self._movement_hint_hits = 1
            self._movement_hint_last_seen = timestamp
        elif raw < threshold * 0.58:
            self._movement_hint_hits = 0
        confirmed = self._movement_hint_hits >= required
        confidence = max(raw, 0.96 if confirmed else raw * 0.82)
        self._movement_hint_cached = float(max(0.0, min(1.0, confidence)))
        return self._movement_hint_cached

    @staticmethod
    def _count_true_runs(values: np.ndarray, minimum_length: int = 3) -> int:
        values = np.asarray(values, dtype=bool).ravel()
        runs = 0
        index = 0
        while index < values.size:
            if not values[index]:
                index += 1
                continue
            end = index + 1
            while end < values.size and values[end]:
                end += 1
            if end - index >= minimum_length:
                runs += 1
            index = end
        return runs

    def _transition_glitch_score(self, frame: np.ndarray) -> float:
        """Detect SUPERHOT's horizontal CRT/glitch transition without OCR.

        The effect has a distinctive combination that normal white levels do not: many broad
        horizontal white bands, a dark surround, strong row-to-row brightness variance and
        predominantly horizontal edges. The metric intentionally does not rely on one resolution.
        """
        if not self.config.vision.transition_glitch_enabled or frame is None or frame.size == 0:
            return 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        crop = gray[int(h * 0.05):int(h * 0.95), int(w * 0.08):int(w * 0.92)]
        if crop.size == 0:
            return 0.0
        # Downscale only for speed; all measurements remain normalized.
        if crop.shape[1] > 960:
            ratio = 960.0 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        white = crop >= 220
        dark = crop <= 40
        row_white = white.mean(axis=1)
        strong_rows = row_white >= 0.45
        runs = self._count_true_runs(strong_rows, minimum_length=max(2, crop.shape[0] // 360))
        gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
        horizontal_edge_ratio = float(np.mean(np.abs(gy))) / max(1e-6, float(np.mean(np.abs(gx))))

        clip = lambda value: float(max(0.0, min(1.0, value)))
        features = (
            clip((float(white.mean()) - 0.28) / 0.25),
            clip((float(dark.mean()) - 0.10) / 0.25),
            clip((float(np.mean(strong_rows)) - 0.12) / 0.45),
            clip((float(runs) - 3.0) / 7.0),
            clip((float(row_white.std()) - 0.15) / 0.16),
            clip((horizontal_edge_ratio - 1.0) / 0.70),
        )
        weights = (0.18, 0.20, 0.22, 0.18, 0.14, 0.08)
        return float(sum(weight * value for weight, value in zip(weights, features)))

    @staticmethod
    def _scene_thumbnail(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        crop = gray[int(h * 0.055):int(h * 0.945), int(w * 0.035):int(w * 0.965)]
        thumb = cv2.resize(crop, (96, 54), interpolation=cv2.INTER_AREA)
        thumb = cv2.GaussianBlur(thumb, (3, 3), 0)
        return np.ascontiguousarray(thumb, dtype=np.uint8)

    @staticmethod
    def _scene_similarity(first: np.ndarray, second: np.ndarray) -> float:
        """Small-shift tolerant scene similarity used only around a transition."""
        if first is None or second is None or first.size == 0 or second.size == 0:
            return 0.0
        a = cv2.resize(first, (96, 54), interpolation=cv2.INTER_AREA)
        b = cv2.resize(second, (96, 54), interpolation=cv2.INTER_AREA)
        # Search a few pixels of camera jitter. Correlation handles global brightness changes.
        pad = 5
        padded = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        intensity = float(cv2.matchTemplate(padded, b, cv2.TM_CCOEFF_NORMED).max())
        edge_a = cv2.Canny(a, 45, 125)
        edge_b = cv2.Canny(b, 45, 125)
        padded_edge = cv2.copyMakeBorder(edge_a, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        edge = float(cv2.matchTemplate(padded_edge, edge_b, cv2.TM_CCOEFF_NORMED).max())
        if not np.isfinite(intensity):
            intensity = 0.0
        if not np.isfinite(edge):
            edge = 0.0
        return float(max(0.0, min(1.0, 0.72 * max(0.0, intensity) + 0.28 * max(0.0, edge))))

    def _remember_level_scene(self, frame: np.ndarray, timestamp: float) -> None:
        interval = max(120, int(self.config.vision.transition_scene_memory_interval_ms)) / 1000.0
        if timestamp - self._level_scene_last_sample < interval:
            return
        thumb = self._scene_thumbnail(frame)
        # Keep diverse views rather than filling the bank with identical adjacent frames.
        if self._level_scene_memory:
            best = max(self._scene_similarity(thumb, known) for known in self._level_scene_memory)
            if best >= 0.94:
                self._level_scene_last_sample = timestamp
                return
        self._level_scene_memory.append(thumb)
        self._level_scene_last_sample = timestamp

    def _resolve_transition(self, result: str, confidence: float, timestamp: float) -> None:
        self._transition_active = False
        self._transition_result = result
        self._transition_result_confidence = float(max(0.0, min(1.0, confidence)))
        self._transition_result_until = timestamp + max(
            500, int(self.config.vision.transition_result_hold_ms)
        ) / 1000.0
        self._transition_post_frames = 0
        self._transition_post_similarities.clear()
        self._transition_clear_frames = 0
        if result == "complete":
            # The next stable frames belong to a new level and must form a fresh memory bank.
            self._level_scene_memory.clear()
            self._level_scene_last_sample = -1e9

    def _update_transition_state(
        self,
        frame: np.ndarray,
        timestamp: float,
        glitch_score: float,
        death_hint: float,
        completion_hint: float,
        live_gameplay_hint: float = 0.0,
    ) -> tuple[str, float, float, float]:
        """Classify SUPERHOT's CRT transition with an explicit completion veto.

        Runtime(3) contains twelve deaths. All twelve share the same invariant: a multi-frame
        horizontal CRT/scanline transition. The previous scene-similarity heuristic called those
        transitions new levels because the camera restarted at a different angle. v3.8 instead
        uses the only safe distinction available from the game UI:

        * explicit LEVEL COMPLETE / repeated SUPER HOT before or during CRT => completion;
        * confirmed CRT without that explicit success evidence => death/autorestart.

        This deliberately never creates completion from scene change alone.
        """
        cfg = self.config.vision
        if not cfg.transition_glitch_enabled:
            self._remember_level_scene(frame, timestamp)
            return "none", 0.0, 0.0, 0.0

        completion_gate = 0.75
        if completion_hint >= completion_gate:
            self._last_explicit_completion_at = timestamp
        completion_veto_window = max(500, int(cfg.transition_completion_veto_ms)) / 1000.0

        if self._transition_result != "none":
            if timestamp <= self._transition_result_until:
                death = self._transition_result_confidence if self._transition_result == "death" else 0.0
                complete = self._transition_result_confidence if self._transition_result == "complete" else 0.0
                return self._transition_result, self._transition_last_similarity, death, complete
            self._transition_result = "none"
            self._transition_result_confidence = 0.0

        threshold = float(cfg.transition_glitch_threshold)
        strong = float(cfg.transition_glitch_strong_threshold)
        continue_threshold = float(cfg.transition_glitch_continue_threshold)
        memory_max_glitch = float(cfg.transition_scene_memory_max_glitch)
        max_gap = max(100, int(cfg.transition_glitch_max_gap_ms)) / 1000.0
        required_hits = max(1, int(cfg.transition_glitch_confirm_frames))

        if not self._transition_active:
            if glitch_score >= threshold:
                if timestamp - self._transition_glitch_last_seen <= max_gap:
                    self._transition_glitch_hits += 1
                else:
                    self._transition_glitch_hits = 1
                self._transition_glitch_last_seen = timestamp
            elif glitch_score < min(threshold * 0.82, continue_threshold):
                self._transition_glitch_hits = 0

            if glitch_score >= strong or self._transition_glitch_hits >= required_hits:
                self._transition_active = True
                self._transition_started_at = timestamp
                self._transition_last_glitch_at = timestamp
                self._transition_clear_frames = 0
                self._transition_post_frames = 0
                self._transition_post_similarities.clear()
                self._transition_pre_memory = [item.copy() for item in self._level_scene_memory]
                self._transition_last_similarity = 0.0
                self._transition_peak_glitch = float(glitch_score)
                self._transition_explicit_completion = bool(
                    completion_hint >= completion_gate
                    or timestamp - self._last_explicit_completion_at <= completion_veto_window
                )
                return "glitch", 0.0, 0.0, 0.0

            if glitch_score < memory_max_glitch and death_hint < 0.45 and completion_hint < 0.45:
                self._remember_level_scene(frame, timestamp)
            return "none", 0.0, 0.0, 0.0

        self._transition_peak_glitch = max(self._transition_peak_glitch, float(glitch_score))
        if completion_hint >= completion_gate:
            self._transition_explicit_completion = True
            self._last_explicit_completion_at = timestamp

        if glitch_score >= continue_threshold:
            self._transition_last_glitch_at = timestamp
            self._transition_clear_frames = 0
            return "glitch", self._transition_last_similarity, 0.0, 0.0

        self._transition_clear_frames += 1
        if self._transition_clear_frames < max(1, int(cfg.transition_clear_frames)):
            return "glitch", self._transition_last_similarity, 0.0, 0.0

        glitch_duration = max(0.0, self._transition_last_glitch_at - self._transition_started_at)
        minimum_duration = max(60, int(cfg.transition_death_min_glitch_ms)) / 1000.0
        if (
            glitch_duration < minimum_duration
            and self._transition_peak_glitch < strong
            and self._transition_glitch_hits < required_hits
        ):
            # Short one-frame flashes are not terminal. Resume ordinary gameplay.
            self._transition_active = False
            self._transition_glitch_hits = 0
            self._transition_clear_frames = 0
            self._transition_peak_glitch = 0.0
            self._transition_explicit_completion = False
            self._remember_level_scene(frame, timestamp)
            return "none", 0.0, 0.0, 0.0

        # The CRT has cleared. At this point SUPERHOT has already restarted the same level after
        # death, so no extra R press is necessary. Explicit success is the sole completion path.
        if self._transition_explicit_completion:
            confidence = max(0.99, float(completion_hint))
            self._resolve_transition("complete", confidence, timestamp)
            return "complete", 0.0, 0.0, confidence

        confidence = max(0.95, min(1.0, float(cfg.transition_death_confidence)))
        self._resolve_transition("death", confidence, timestamp)
        return "death", 0.0, confidence, 0.0

    def _template_score(self, gray: np.ndarray, template: np.ndarray | None, rect: RectN) -> float:
        if template is None:
            return 0.0
        crop, _ = self._crop(gray, rect)
        if crop.size == 0:
            return 0.0
        resized = cv2.resize(crop, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
        return float(cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)[0, 0])

    def _process_outcome_ocr(self, crop: np.ndarray, timestamp: float, generation: int) -> None:
        death = complete = tutorial_throw = tutorial_missed = 0.0
        try:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] > 720:
                ratio = 720.0 / gray.shape[1]
                gray = cv2.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            # The large tutorial words are thin white outlines on an almost-white room. OCR on
            # ordinary grayscale frequently reads nothing; the same high-pass mask used by the
            # death-banner detector makes THROW / YOUR / GUN and YOU / MISSED unambiguous.
            text_mask = self._prepare_death_restart_mask(gray)
            text_gray = self._outcome_ocr.image_to_string(
                gray, config="--psm 11", timeout=1.4
            ).upper().replace("\n", " ")
            text_masked = self._outcome_ocr.image_to_string(
                text_mask, config="--psm 11", timeout=1.4
            ).upper().replace("\n", " ")
            text = f"{text_gray} {text_masked}"
            death_words = (
                "YOU DIED", "YOU ARE DEAD", "УМЕР", "СМЕРТ",
                "НАЖМИТЕ R", "НАЧАТЬ ЗАНОВО", "СРАЗУ НАЧАТЬ ЗАНОВО",
            )
            complete_words = ("LEVEL COMPLETE", "COMPLETED", "LEVEL CLEARED", "ПРОЙДЕН")
            tutorial_missed = 1.0 if "MISSED" in text and ("YOU" in text or "MISS" in text) else 0.0
            # Tesseract sometimes reads the outlined T/H pair as TAROW. YOUR+GUN is therefore
            # sufficient inside the central outcome ROI; the small bottom help line is excluded.
            throw_word = "THROW" in text or "TAROW" in text or "TAIROW" in text
            tutorial_throw = 1.0 if ("YOUR" in text and "GUN" in text) or (throw_word and "GUN" in text) else 0.0
            press_restart = (("PRESS" in text or "HOLD" in text) and "RESTART" in text and "R" in text)
            death = 1.0 if any(word in text for word in death_words) or press_restart else 0.0
            repeated_superhot = text.count("SUPER") >= 2 and text.count("HOT") >= 2
            complete = 1.0 if any(word in text for word in complete_words) or repeated_superhot else 0.0
        except Exception:
            pass
        with self._outcome_lock:
            if generation == self._outcome_generation:
                self._outcome_cached = (death, complete, tutorial_throw, tutorial_missed, float(timestamp))

    def _outcome_text_scores(self, frame: np.ndarray, timestamp: float) -> tuple[float, float, float, float]:
        """Schedule slow Tesseract work and return death, complete, THROW and MISSED scores."""
        if self._outcome_ocr is None:
            return 0.0, 0.0, 0.0, 0.0
        with self._outcome_lock:
            death, complete, tutorial_throw, tutorial_missed, result_ts = self._outcome_cached
            interval = max(250, int(self.config.vision.outcome_ocr_interval_ms)) / 1000.0
            worker_busy = self._outcome_worker is not None and self._outcome_worker.is_alive()
            should_start = timestamp - self._outcome_last_run >= interval and not worker_busy
            if should_start:
                self._outcome_last_run = timestamp
        if should_start:
            h, w = frame.shape[:2]
            crop = frame[int(h * 0.18):int(h * 0.82), int(w * 0.08):int(w * 0.92)].copy()
            with self._outcome_lock:
                generation = int(self._outcome_generation)
            worker = threading.Thread(
                target=self._process_outcome_ocr, args=(crop, float(timestamp), generation),
                name="SHSentryOutcomeOCR", daemon=True,
            )
            with self._outcome_lock:
                self._outcome_worker = worker
            worker.start()
        # A positive result is kept briefly so the brain cannot miss the one asynchronous read.
        age = max(0.0, timestamp - result_ts)
        if age > 1.40:
            return 0.0, 0.0, 0.0, 0.0
        # Tutorial overlays are brief. Do not let a stale MISSED/THROW result leak into the next
        # attempt while terminal text remains available slightly longer for reliable latching.
        if age > 0.90:
            tutorial_throw = 0.0
            tutorial_missed = 0.0
        return float(death), float(complete), float(tutorial_throw), float(tutorial_missed)

    def analyze(self, frame: np.ndarray, timestamp: float | None = None, training_mode: bool = False) -> WorldState:
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame")
        timestamp = time.perf_counter() if timestamp is None else float(timestamp)
        self._frame_index += 1
        self._training_mode = bool(training_mode)
        scale = float(self.config.capture.process_scale)
        scale = min(1.0, max(0.25, scale))
        if scale != 1.0:
            processed = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            processed = frame

        red = self._red_mask(processed, spawn=False)
        micro_red = self._micro_red_mask(processed)
        spawn_red = self._red_mask(processed, spawn=True)
        # A real pre-spawn glow is pale red around an empty opening. Only highly saturated
        # red is removed here; using the broader enemy mask would erase the glow itself.
        hsv_for_guard = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
        guard_s = max(120, self.config.vision.red_s_min + 30)
        guard_low1 = np.array([self.config.vision.red_h1_low, guard_s, self.config.vision.red_v_min], dtype=np.uint8)
        guard_high1 = np.array([self.config.vision.red_h1_high, 255, 255], dtype=np.uint8)
        guard_low2 = np.array([self.config.vision.red_h2_low, guard_s, self.config.vision.red_v_min], dtype=np.uint8)
        guard_high2 = np.array([self.config.vision.red_h2_high, 255, 255], dtype=np.uint8)
        solid_red_guard = cv2.inRange(hsv_for_guard, guard_low1, guard_high1) | cv2.inRange(hsv_for_guard, guard_low2, guard_high2)
        solid_red_guard = cv2.dilate(solid_red_guard, np.ones((5, 5), np.uint8), iterations=1)
        spawn_glow = cv2.bitwise_and(spawn_red, cv2.bitwise_not(solid_red_guard))
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        hotswitch_prompt_score = self._hotswitch_prompt_score(gray)
        enemies, ignored_red = self._enemy_blobs(red, hotswitch_prompt_score, processed)
        micro_enemies = self._micro_enemy_blobs(micro_red, enemies)
        if micro_enemies:
            enemies.extend(micro_enemies)
            enemies.sort(key=lambda b: (b.live_probability, b.track_age, b.area), reverse=True)
        self._annotate_enemy_threat(gray, enemies, processed)
        bullets, motion_fraction = self._update_bullet_tracks(processed, gray)
        movement_hint_confidence = 0.0 if training_mode else self._movement_hint_confidence(frame, timestamp)
        items = self._item_blobs(processed, gray, motion_fraction, movement_hint_confidence)
        held_weapon_kind, held_weapon_confidence, held_weapon_variant, held_weapon_variant_confidence = self._held_weapon_state(processed, gray)
        crosshair_state, crosshair_orientation_degrees, crosshair_confidence = self._crosshair_reload_state(frame, timestamp)
        if training_mode:
            # Offline video training needs only visual body features. Avoid spawning Tesseract
            # processes or evaluating level templates for every sampled frame.
            death_confidence = 0.0
            death_restart_banner_confidence = 0.0
            death_text_confidence = 0.0
            level_complete_confidence = 0.0
            transition_glitch_confidence = 0.0
            transition_state = "none"
            transition_scene_similarity = 0.0
            movement_hint_confidence = 0.0
            tutorial_throw_confidence = 0.0
            tutorial_missed_confidence = 0.0
            observed_kills, kill_counter_confidence = None, 0.0
        else:
            death_restart_banner_confidence = self._death_restart_banner_confidence(frame, timestamp)
            raw_death_confidence = max(self._death_confidence(gray), death_restart_banner_confidence)
            (
                death_text_confidence, complete_text_confidence,
                tutorial_throw_confidence, tutorial_missed_confidence,
            ) = self._outcome_text_scores(frame, timestamp)
            death_text_confidence = max(
                death_text_confidence, death_restart_banner_confidence
            )
            completion_template = self._template_score(gray, self._completion_template, self.config.rois.death)
            # v3.7: the generic completion template matched an ordinary empty arena. Keep it only
            # as diagnostics; an episode may terminate successfully only from explicit OCR text.
            raw_complete_confidence = float(complete_text_confidence)
            transition_glitch_confidence = self._transition_glitch_score(frame)
            transition_state, transition_scene_similarity, transition_death, transition_complete = (
                self._update_transition_state(
                    frame, timestamp, transition_glitch_confidence,
                    max(raw_death_confidence, death_text_confidence), raw_complete_confidence,
                    max(
                        max((float(enemy.live_probability) for enemy in enemies), default=0.0),
                        float(movement_hint_confidence), float(hotswitch_prompt_score),
                        float(held_weapon_confidence) * 0.72,
                    ),
                )
            )
            # OCR remains authoritative when available, but the deterministic CRT state machine
            # now supplies death after an automatic same-level restart. Completion still requires
            # explicit success text; scene change can never award a win.
            authoritative_death = max(float(death_text_confidence), float(death_restart_banner_confidence))
            death_confidence = max(authoritative_death, float(transition_death))
            level_complete_confidence = max(float(raw_complete_confidence), float(transition_complete))
            # While the common glitch is still unresolved, neither reward nor restart is allowed.
            if transition_state in {"glitch", "classifying"}:
                death_confidence = 0.0
                level_complete_confidence = 0.0
            observed_kills, kill_counter_confidence = self.kill_ocr.read(frame, timestamp)
        need_pose_anchors = (
            not training_mode
            and self.config.strategy.mode != BotMode.FULL_AUTONOMOUS
        )
        empty_anchor = type("A", (), {"ready":False,"edge_x":None,"seam_y":None,"edge_confidence":0.0,"similarity":0.0})
        if need_pose_anchors and self._frame_index % 3 == 0:
            position = self.position_anchor.analyze(frame)
            combat = self.combat_anchor.analyze(frame)
            self._last_position = position
            self._last_combat = combat
        elif need_pose_anchors:
            position = getattr(self, "_last_position", empty_anchor())
            combat = getattr(self, "_last_combat", empty_anchor())
        else:
            # Full autonomous play does not use the old fixed-corner templates. Skipping two Hough
            # passes saves a substantial part of every vision frame.
            position = empty_anchor()
            combat = empty_anchor()

        if self._last_ts is not None:
            dt = max(1e-6, timestamp - self._last_ts)
            instant = 1.0 / dt
            self._fps_ema = instant if self._fps_ema == 0 else self._fps_ema * 0.90 + instant * 0.10
        self._last_ts = timestamp

        # Convert detections back to source-frame coordinates.
        inv = 1.0 / scale
        def unscale_blob(blob: Blob) -> Blob:
            out = Blob(
                int(blob.x * inv), int(blob.y * inv), int(blob.w * inv), int(blob.h * inv),
                blob.area * inv * inv, blob.confidence, blob.zone,
                None if blob.aim_x is None else blob.aim_x * inv,
                None if blob.aim_y is None else blob.aim_y * inv,
                blob.feature_vector, blob.live_probability, blob.track_age,
                blob.motion_score, blob.fragmentation,
                blob.item_kind, blob.item_kind_confidence, blob.track_id,
                blob.missed_frames, blob.stable_score, blob.threat_score,
                blob.item_variant, blob.item_variant_confidence,
                blob.enemy_weapon_variant, blob.enemy_weapon_confidence,
            )
            for name in (
                "enemy_weapon_visual_state", "enemy_weapon_state_confidence",
                "enemy_aiming_score", "enemy_firing_score", "enemy_weapon_dark_fraction",
            ):
                setattr(out, name, getattr(blob, name))
            return out


        source_h, source_w = frame.shape[:2]
        bullets_unscaled = [
            BulletTrack(
                b.track_id, b.x * inv, b.y * inv, b.vx * inv, b.vy * inv,
                b.age, b.threat, b.source, b.visual_confidence, b.trail_length * inv,
            )
            for b in bullets
        ]
        return WorldState(
            timestamp=timestamp,
            frame_width=source_w,
            frame_height=source_h,
            enemies=[unscale_blob(b) for b in enemies],
            ignored_red=[unscale_blob(b) for b in ignored_red],
            bullets=bullets_unscaled,
            items=[unscale_blob(b) for b in items],
            front_spawn_score=self._roi_fraction(spawn_glow, self.config.rois.front_spawn),
            left_spawn_score=self._roi_fraction(spawn_glow, self.config.rois.left_lane),
            death_confidence=death_confidence,
            red_fraction=float(cv2.countNonZero(red)) / max(1, red.size),
            motion_fraction=motion_fraction,
            fps=self._fps_ema,
            hotswitch_prompt_score=hotswitch_prompt_score,
            observed_kills=observed_kills,
            kill_counter_confidence=kill_counter_confidence,
            position_reference_ready=position.ready,
            position_edge_x=position.edge_x,
            position_home_edge_x=self.position_anchor.home_edge_x(source_w),
            position_seam_y=position.seam_y,
            position_home_seam_y=self.position_anchor.home_seam_y(source_h),
            position_edge_confidence=position.edge_confidence,
            position_similarity=position.similarity,
            combat_reference_ready=combat.ready,
            combat_edge_x=combat.edge_x,
            combat_home_edge_x=self.combat_anchor.home_edge_x(source_w),
            combat_seam_y=combat.seam_y,
            combat_home_seam_y=self.combat_anchor.home_seam_y(source_h),
            combat_edge_confidence=combat.edge_confidence,
            combat_similarity=combat.similarity,
            death_text_confidence=death_text_confidence,
            death_restart_banner_confidence=death_restart_banner_confidence,
            level_complete_confidence=level_complete_confidence,
            scene_change_score=motion_fraction,
            transition_state=transition_state,
            transition_glitch_confidence=transition_glitch_confidence,
            transition_scene_similarity=transition_scene_similarity,
            movement_hint_confidence=movement_hint_confidence,
            tutorial_throw_confidence=tutorial_throw_confidence,
            tutorial_missed_confidence=tutorial_missed_confidence,
            held_weapon_kind=held_weapon_kind,
            held_weapon_confidence=held_weapon_confidence,
            held_weapon_variant=held_weapon_variant,
            held_weapon_variant_confidence=held_weapon_variant_confidence,
            crosshair_state=crosshair_state,
            crosshair_orientation_degrees=crosshair_orientation_degrees,
            crosshair_confidence=crosshair_confidence,
        )

    def draw_debug(self, frame: np.ndarray, world: WorldState, brain_state: str = "") -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        colors = {
            "arena": (160, 160, 160),
            "front_spawn": (0, 130, 255),
            "left_lane": (255, 180, 0),
            "corner_lane": (50, 220, 110),
            "position_anchor": (220, 155, 55),
            "floor_items": (180, 80, 210),
            "danger_center": (0, 210, 210),
        }
        for name in ("arena", "front_spawn", "left_lane", "corner_lane", "position_anchor", "floor_items", "danger_center"):
            rect = getattr(self.config.rois, name)
            x1, y1, x2, y2 = rect.to_pixels(w, h)
            cv2.rectangle(out, (x1, y1), (x2, y2), colors[name], 2)
            cv2.putText(out, name, (x1 + 4, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colors[name], 1, cv2.LINE_AA)

        prompt_confirmed = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold
        center = world.center
        confirmed_target = None
        if prompt_confirmed and world.enemies:
            confirmed_target = min(world.enemies, key=lambda e: math.dist(e.aim_point, center))
        for enemy in world.enemies:
            x, y, bw, bh = enemy.bbox
            confirmed = enemy is confirmed_target
            color = (40, 210, 80) if confirmed else (0, 165, 255)
            thickness = 3 if confirmed else 2
            cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness)
            cv2.circle(out, (int(enemy.aim_point[0]), int(enemy.aim_point[1])), 7, color, -1)
            tag = "CONFIRMED LIVE" if confirmed else "candidate / no prompt"
            cv2.putText(out, f"{tag} #{enemy.track_id or '?'} {enemy.zone} conf {enemy.confidence:.2f} "
                        f"ML {enemy.live_probability:.2f} threat {enemy.threat_score:.2f} age {enemy.track_age} "
                        f"wpn {enemy.enemy_weapon_variant}/{enemy.enemy_weapon_state} "
                        f"aim {enemy.enemy_aiming_score:.2f}",
                        (x, max(16, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

        for ignored in world.ignored_red:
            x, y, bw, bh = ignored.bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (105, 105, 105), 1)
            cv2.putText(out, f"debris ML {ignored.live_probability:.2f} frag {ignored.fragmentation:.2f}", (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)

        for bullet in world.bullets:
            p = (int(bullet.x), int(bullet.y))
            q = (int(bullet.x + bullet.vx * 5), int(bullet.y + bullet.vy * 5))
            color = (0, 0, 255) if bullet.threat > 0.35 else (70, 70, 70)
            cv2.circle(out, p, 5, color, 2)
            cv2.arrowedLine(out, p, q, color, 2, tipLength=0.35)
            cv2.putText(
                out, f"{bullet.source} {bullet.visual_confidence:.2f}",
                (p[0] + 7, max(14, p[1] - 7)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
            )

        for item in world.items[:5]:
            x, y, bw, bh = item.bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (180, 80, 210), 1)
            cv2.putText(out, f"#{item.track_id or '?'} {item.item_kind}", (x, max(14, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 80, 210), 1, cv2.LINE_AA)

        cx, cy = int(w / 2), int(h / 2)
        cv2.drawMarker(out, (cx, cy), (20, 20, 20), cv2.MARKER_CROSS, 26, 2)
        if world.position_edge_x is not None:
            ex = int(round(world.position_edge_x))
            cv2.line(out, (ex, int(h * 0.10)), (ex, int(h * 0.92)), (40, 220, 120), 2)
            cv2.putText(out, f"align {world.position_similarity:.2f}", (max(8, ex + 6), int(h * 0.14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 190, 100), 2, cv2.LINE_AA)
        if world.combat_edge_x is not None:
            ex2 = int(round(world.combat_edge_x))
            cv2.line(out, (ex2, int(h * 0.12)), (ex2, int(h * 0.90)), (230, 165, 40), 1)
            cv2.putText(out, f"combat {world.combat_similarity:.2f}", (max(8, ex2 + 6), int(h * 0.18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 145, 30), 1, cv2.LINE_AA)
        label = (
            f"{brain_state} | FPS {world.fps:.1f} | live {len(world.enemies)} | "
            f"debris {len(world.ignored_red)} | prompt {world.hotswitch_prompt_score:.2f} | "
            f"OCR {world.observed_kills if world.observed_kills is not None else '—'} | "
            f"death-R {world.death_restart_banner_confidence:.2f} | "
            f"transition {world.transition_state}:{world.transition_glitch_confidence:.2f}/{world.transition_scene_similarity:.2f} | "
            f"death-watch {world.death_watchdog_state}:{world.death_watchdog_confidence:.2f}@{world.death_watchdog_fps:.1f} | "
            f"move-hint {world.movement_hint_confidence:.2f} | "
            f"held {world.held_weapon_variant}/{world.held_weapon_kind} {world.held_weapon_confidence:.2f} | "
            f"reticle {world.crosshair_state} {world.crosshair_orientation_degrees:.1f}° {world.crosshair_confidence:.2f} | "
            f"mem E{len(world.remembered_enemies)}/I{len(world.remembered_items)} | "
            f"nav p{world.forward_progress_score:.3f} wall{world.wall_ahead_score:.2f} "
            f"open {world.open_left_score:.2f}/{world.open_center_score:.2f}/{world.open_right_score:.2f} "
            f"pitch {world.visual_pitch_error_px:+.0f}@{world.visual_horizon_confidence:.2f} | "
            f"bullets {len(world.bullets)} / threats {len(world.threats)}"
        )
        cv2.rectangle(out, (10, 10), (min(w - 10, 1080), 44), (245, 245, 245), -1)
        cv2.putText(out, label, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
        campaign_label = (
            f"CAMPAIGN {world.campaign_phase}/{world.campaign_level_id} "
            f"conf {world.campaign_confidence:.2f} core {world.campaign_core_score:.2f} "
            f"upload {world.campaign_upload_progress}% | HOTSWITCH {world.hotswitch_state} "
            f"target {world.hotswitch_target_kind}:{world.hotswitch_target_track_id or '—'} "
            f"cooldown {world.hotswitch_cooldown_remaining_seconds:.1f}s "
            f"success {world.hotswitch_successes}/{world.hotswitch_activations}"
        )
        cv2.rectangle(out, (10, 48), (min(w - 10, 1080), 78), (245, 245, 245), -1)
        cv2.putText(out, campaign_label, (18, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        return out
