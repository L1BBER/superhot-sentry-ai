from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .capture import CaptureManager
from .config import AppConfig
from .models import ActionPlan, Blob, BrainState, BulletTrack, WeaponKind, WorldState
from .held_weapon_watchdog import HeldWeaponWatchdog
from .vision import VisionEngine
from .windowing import GameWindow


@dataclass(slots=True)
class CombatPerceptionSnapshot:
    timestamp: float = 0.0
    capture_fps: float = 0.0
    weapon_fps: float = 0.0
    projectile_fps: float = 0.0
    enemy_fps: float = 0.0
    enemies: list[Blob] = field(default_factory=list)
    ignored_red: list[Blob] = field(default_factory=list)
    held_weapon_kind: str = "unknown"
    held_weapon_confidence: float = 0.0
    held_weapon_variant: str = "unknown"
    held_weapon_variant_confidence: float = 0.0
    held_watchdog_state: str = "initializing"
    held_watchdog_presence: str = "unknown"
    held_watchdog_stable_for_seconds: float = 0.0
    held_watchdog_raw_kind: str = "unknown"
    held_watchdog_raw_variant: str = "unknown"
    held_watchdog_raw_confidence: float = 0.0
    held_watchdog_last_action: str = "none"
    crosshair_state: str = "unknown"
    crosshair_angle: float = 0.0
    crosshair_confidence: float = 0.0
    bullets: list[BulletTrack] = field(default_factory=list)
    imminent: bool = False
    min_tti: float = 99.0
    dodge_direction: str = "unknown"
    prediction_confidence: float = 0.0


class ProjectileTrajectoryPredictor:
    """Adds closest-approach, time-to-impact and a recommended evasion direction."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._next_id = 1
        self._previous: list[BulletTrack] = []

    def reset(self) -> None:
        self._previous.clear()
        self._next_id = 1

    def enrich(self, bullets: list[BulletTrack], width: int, height: int) -> list[BulletTrack]:
        cx, cy = width / 2.0, height / 2.0
        radius = min(width, height) * float(self.config.strategy.combat_projectile_player_radius_fraction)
        speed_px_s = max(100.0, float(self.config.strategy.combat_projectile_speed_px_s))
        match_radius = min(width, height) * 0.075
        output: list[BulletTrack] = []
        unused = list(self._previous)
        for bullet in bullets:
            # Match by position to stabilize identity and direction between high-frequency frames.
            match = min(unused, key=lambda p: math.dist(p.point, bullet.point), default=None)
            if match is not None and math.dist(match.point, bullet.point) <= match_radius:
                unused.remove(match)
                track_id = match.track_id
                raw_dx = bullet.x - match.x
                raw_dy = bullet.y - match.y
                if math.hypot(raw_dx, raw_dy) >= 1.0:
                    direction_x, direction_y = raw_dx, raw_dy
                else:
                    direction_x, direction_y = bullet.vx, bullet.vy
            else:
                track_id = self._next_id
                self._next_id += 1
                direction_x, direction_y = bullet.vx, bullet.vy
            norm = math.hypot(direction_x, direction_y)
            if norm <= 1e-6:
                direction_x, direction_y, norm = cx - bullet.x, cy - bullet.y, math.hypot(cx - bullet.x, cy - bullet.y)
            ux, uy = direction_x / max(1e-6, norm), direction_y / max(1e-6, norm)
            to_center_x, to_center_y = cx - bullet.x, cy - bullet.y
            along = to_center_x * ux + to_center_y * uy
            tti = along / speed_px_s if along > 0.0 else 99.0
            closest_x = bullet.x + ux * max(0.0, along)
            closest_y = bullet.y + uy * max(0.0, along)
            closest = math.dist((closest_x, closest_y), (cx, cy))
            trajectory_conf = max(0.0, min(1.0, 0.45 * bullet.visual_confidence + 0.25 * min(1.0, bullet.trail_length / 90.0) + 0.30 * (1.0 if along > 0 else 0.0)))
            time_score = max(0.0, 1.0 - tti / max(0.1, float(self.config.strategy.combat_dodge_override_tti_seconds))) if tti < 90 else 0.0
            proximity_score = max(0.0, 1.0 - closest / max(1.0, radius))
            threat = max(float(bullet.threat), min(1.0, 0.62 * proximity_score + 0.38 * time_score) * trajectory_conf)

            # Pick a perpendicular direction that increases distance from the predicted ray. The
            # sign is based on which side of the ray contains screen center.
            cross = ux * to_center_y - uy * to_center_x
            if abs(cross) < 0.05:
                dodge = "left" if bullet.x >= cx else "right"
            else:
                dodge = "right" if cross > 0 else "left"
            output.append(BulletTrack(
                track_id=track_id, x=float(bullet.x), y=float(bullet.y),
                vx=float(ux * speed_px_s), vy=float(uy * speed_px_s), age=max(1, int(bullet.age)),
                threat=float(threat), source=f"{bullet.source}+async_prediction",
                visual_confidence=float(bullet.visual_confidence), trail_length=float(bullet.trail_length),
                time_to_impact=float(tti), closest_approach_px=float(closest),
                recommended_dodge=dodge, trajectory_confidence=float(trajectory_conf),
                intercept_x=float(closest_x), intercept_y=float(closest_y),
            ))
        self._previous = output
        return output


class AsyncCombatPipeline:
    """Independent capture/perception pipeline for latency-critical combat signals.

    The main vision loop still handles enemies, OCR and floor items. This pipeline owns a separate
    capture backend and dedicated workers for the crosshair/held weapon and red-trail projectiles,
    so input sleeps, OCR and online training cannot make reload or dodge decisions stale.
    """

    def __init__(self, config: AppConfig, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.log = logger or logging.getLogger("superhot_sentry.combat_pipeline")
        self.window = GameWindow(config.window.title_contains)
        self.capture = CaptureManager(config.strategy.combat_pipeline_capture_backend)
        self.weapon_vision = VisionEngine(config)
        self.enemy_vision = VisionEngine(config)
        self.projectile_vision = VisionEngine(config)
        self.predictor = ProjectileTrajectoryPredictor(config)
        self.held_watchdog = HeldWeaponWatchdog(config)
        self._armed = False
        self._running = False
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_seq = 0
        self._latest_frame_ts = 0.0
        self._snapshot = CombatPerceptionSnapshot()
        self._snapshot_lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        self._capture_counter = 0
        self._capture_window_start = time.perf_counter()

    def start(self) -> None:
        if self._running or not bool(self.config.strategy.combat_pipeline_enabled):
            return
        self._running = True
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._capture_loop, name="CombatCapture", daemon=True),
            threading.Thread(target=self._weapon_loop, name="CombatWeapon", daemon=True),
            threading.Thread(target=self._enemy_loop, name="CombatEnemy", daemon=True),
            threading.Thread(target=self._projectile_loop, name="CombatProjectile", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads.clear()
        self.capture.close()
        self._running = False

    def set_armed(self, armed: bool) -> None:
        self._armed = bool(armed)
        if not armed:
            self.predictor.reset()

    def report_plan(self, plan: ActionPlan, world: WorldState, executed: bool) -> None:
        """Feed action causality to the temporal held-item watchdog."""
        if not executed or not bool(self.config.vision.held_watchdog_enabled):
            return
        action = "none"
        if plan.state == BrainState.RESTARTING:
            action = "restart"
        elif plan.right_click:
            action = "throw"
        elif plan.left_click and plan.state == BrainState.PICKING_UP:
            action = "pickup"
        elif plan.left_click:
            kind = str(world.held_weapon_kind)
            if kind in {WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value}:
                action = "shoot"
            elif kind == WeaponKind.MELEE.value:
                action = "melee"
            else:
                action = "punch"
        if action != "none":
            self.held_watchdog.report_action(action, world.timestamp)

    def acknowledge_terminal(self, outcome: str) -> None:
        if bool(self.config.vision.held_watchdog_enabled):
            self.held_watchdog.report_action(str(outcome), time.perf_counter())

    def _capture_loop(self) -> None:
        target = max(10.0, float(self.config.strategy.combat_pipeline_capture_fps))
        interval = 1.0 / target
        while not self._stop.is_set():
            started = time.perf_counter()
            if not self._armed:
                time.sleep(0.05)
                continue
            try:
                info = self.window.info(client_area=self.config.window.capture_client_area) or self.window.find()
                if info is None:
                    time.sleep(0.15)
                    continue
                frame = self.capture.grab(info.rect)
                if frame is None or frame.size == 0:
                    time.sleep(0.03)
                    continue
                now = time.perf_counter()
                self._capture_counter += 1
                elapsed = now - self._capture_window_start
                if elapsed >= 1.0:
                    fps = self._capture_counter / elapsed
                    self._capture_counter = 0
                    self._capture_window_start = now
                    with self._snapshot_lock:
                        self._snapshot.capture_fps = float(fps)
                with self._condition:
                    self._latest_frame = frame
                    self._latest_frame_seq += 1
                    self._latest_frame_ts = now
                    self._condition.notify_all()
            except Exception as exc:
                self.log.debug("combat capture: %s", exc)
                time.sleep(0.08)
            delay = interval - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)

    def _wait_frame(self, previous_seq: int, timeout: float = 0.25) -> tuple[int, float, np.ndarray | None]:
        with self._condition:
            if self._latest_frame_seq <= previous_seq:
                self._condition.wait(timeout=timeout)
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return self._latest_frame_seq, self._latest_frame_ts, frame

    def _weapon_loop(self) -> None:
        seq = 0
        last_run = 0.0
        target_interval = 1.0 / max(5.0, float(self.config.strategy.combat_pipeline_weapon_fps))
        count, window_start = 0, time.perf_counter()
        while not self._stop.is_set():
            seq, ts, frame = self._wait_frame(seq)
            if frame is None or not self._armed or ts - last_run < target_interval:
                continue
            last_run = ts
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                kind, kind_conf, variant, variant_conf = self.weapon_vision._held_weapon_state(frame, gray)
                crosshair, angle, crosshair_conf = self.weapon_vision._crosshair_reload_state(frame, ts)
                if bool(self.config.vision.held_watchdog_enabled):
                    held = self.held_watchdog.observe(
                        ts, kind, kind_conf, variant, variant_conf, crosshair, crosshair_conf
                    )
                else:
                    held = None
                count += 1
                now = time.perf_counter()
                fps = count / max(1e-6, now - window_start)
                if now - window_start >= 1.0:
                    count, window_start = 0, now
                with self._snapshot_lock:
                    self._snapshot.timestamp = max(self._snapshot.timestamp, ts)
                    self._snapshot.weapon_fps = float(fps)
                    self._snapshot.held_weapon_kind = held.kind if held is not None else kind
                    self._snapshot.held_weapon_confidence = float(held.confidence if held is not None else kind_conf)
                    self._snapshot.held_weapon_variant = held.variant if held is not None else variant
                    self._snapshot.held_weapon_variant_confidence = float(held.variant_confidence if held is not None else variant_conf)
                    if held is not None:
                        self._snapshot.held_watchdog_state = held.state
                        self._snapshot.held_watchdog_presence = held.presence
                        self._snapshot.held_watchdog_stable_for_seconds = float(held.stable_for_seconds)
                        self._snapshot.held_watchdog_raw_kind = held.raw_kind
                        self._snapshot.held_watchdog_raw_variant = held.raw_variant
                        self._snapshot.held_watchdog_raw_confidence = float(held.raw_confidence)
                        self._snapshot.held_watchdog_last_action = held.last_action
                    self._snapshot.crosshair_state = crosshair
                    self._snapshot.crosshair_angle = float(angle)
                    self._snapshot.crosshair_confidence = float(crosshair_conf)
            except Exception as exc:
                self.log.debug("combat weapon worker: %s", exc)

    @staticmethod
    def _scale_blob(blob: Blob, inv: float) -> Blob:
        out = Blob(
            int(round(blob.x * inv)), int(round(blob.y * inv)),
            int(round(blob.w * inv)), int(round(blob.h * inv)),
            float(blob.area * inv * inv), float(blob.confidence), blob.zone,
            None if blob.aim_x is None else float(blob.aim_x * inv),
            None if blob.aim_y is None else float(blob.aim_y * inv),
            blob.feature_vector, float(blob.live_probability), int(blob.track_age),
            float(blob.motion_score), float(blob.fragmentation), blob.item_kind,
            float(blob.item_kind_confidence), int(blob.track_id), int(blob.missed_frames),
            float(blob.stable_score), float(blob.threat_score), blob.item_variant,
            float(blob.item_variant_confidence), blob.enemy_weapon_variant,
            float(blob.enemy_weapon_confidence),
        )
        for name in (
            "enemy_weapon_visual_state", "enemy_weapon_state_confidence",
            "enemy_aiming_score", "enemy_firing_score", "enemy_weapon_dark_fraction",
        ):
            setattr(out, name, getattr(blob, name))
        return out

    def _enemy_loop(self) -> None:
        seq = 0
        last_run = 0.0
        target_interval = 1.0 / max(6.0, float(self.config.strategy.combat_pipeline_enemy_fps))
        count, window_start = 0, time.perf_counter()
        while not self._stop.is_set():
            seq, ts, frame = self._wait_frame(seq)
            if frame is None or not self._armed or ts - last_run < target_interval:
                continue
            last_run = ts
            try:
                scale = min(1.0, max(0.45, float(self.config.capture.process_scale)))
                processed = frame if scale >= 0.999 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                red = self.enemy_vision._red_mask(processed, spawn=False)
                gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                prompt = self.enemy_vision._hotswitch_prompt_score(gray)
                enemies, ignored = self.enemy_vision._enemy_blobs(red, prompt, processed)
                self.enemy_vision._annotate_enemy_threat(gray, enemies, processed)
                if scale < 0.999:
                    inv = 1.0 / scale
                    enemies = [self._scale_blob(blob, inv) for blob in enemies]
                    ignored = [self._scale_blob(blob, inv) for blob in ignored]
                count += 1
                now = time.perf_counter()
                fps = count / max(1e-6, now - window_start)
                if now - window_start >= 1.0:
                    count, window_start = 0, now
                with self._snapshot_lock:
                    self._snapshot.timestamp = max(self._snapshot.timestamp, ts)
                    self._snapshot.enemy_fps = float(fps)
                    self._snapshot.enemies = list(enemies)
                    self._snapshot.ignored_red = list(ignored)
            except Exception as exc:
                self.log.debug("combat enemy worker: %s", exc)

    def _projectile_loop(self) -> None:
        seq = 0
        last_run = 0.0
        target_interval = 1.0 / max(8.0, float(self.config.strategy.combat_pipeline_projectile_fps))
        count, window_start = 0, time.perf_counter()
        while not self._stop.is_set():
            seq, ts, frame = self._wait_frame(seq)
            if frame is None or not self._armed or ts - last_run < target_interval:
                continue
            last_run = ts
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bullets = self.projectile_vision._visual_trail_bullets(frame, gray)
                bullets = self.predictor.enrich(bullets, frame.shape[1], frame.shape[0])
                count += 1
                now = time.perf_counter()
                fps = count / max(1e-6, now - window_start)
                if now - window_start >= 1.0:
                    count, window_start = 0, now
                top = max(bullets, key=lambda b: (b.threat, -b.time_to_impact), default=None)
                imminent = bool(top and top.time_to_impact <= float(self.config.strategy.combat_dodge_override_tti_seconds) and top.closest_approach_px <= min(frame.shape[:2]) * float(self.config.strategy.combat_projectile_player_radius_fraction))
                with self._snapshot_lock:
                    self._snapshot.timestamp = max(self._snapshot.timestamp, ts)
                    self._snapshot.projectile_fps = float(fps)
                    self._snapshot.bullets = list(bullets)
                    self._snapshot.imminent = imminent
                    self._snapshot.min_tti = float(top.time_to_impact if top else 99.0)
                    self._snapshot.dodge_direction = str(top.recommended_dodge if top else "unknown")
                    self._snapshot.prediction_confidence = float(top.trajectory_confidence if top else 0.0)
            except Exception as exc:
                self.log.debug("combat projectile worker: %s", exc)

    def snapshot(self) -> CombatPerceptionSnapshot:
        with self._snapshot_lock:
            raw = self._snapshot
            return CombatPerceptionSnapshot(
                timestamp=raw.timestamp, capture_fps=raw.capture_fps,
                weapon_fps=raw.weapon_fps, enemy_fps=raw.enemy_fps, projectile_fps=raw.projectile_fps,
                enemies=list(raw.enemies), ignored_red=list(raw.ignored_red),
                held_weapon_kind=raw.held_weapon_kind,
                held_weapon_confidence=raw.held_weapon_confidence,
                held_weapon_variant=raw.held_weapon_variant,
                held_weapon_variant_confidence=raw.held_weapon_variant_confidence,
                held_watchdog_state=raw.held_watchdog_state,
                held_watchdog_presence=raw.held_watchdog_presence,
                held_watchdog_stable_for_seconds=raw.held_watchdog_stable_for_seconds,
                held_watchdog_raw_kind=raw.held_watchdog_raw_kind,
                held_watchdog_raw_variant=raw.held_watchdog_raw_variant,
                held_watchdog_raw_confidence=raw.held_watchdog_raw_confidence,
                held_watchdog_last_action=raw.held_watchdog_last_action,
                crosshair_state=raw.crosshair_state, crosshair_angle=raw.crosshair_angle,
                crosshair_confidence=raw.crosshair_confidence, bullets=list(raw.bullets),
                imminent=raw.imminent, min_tti=raw.min_tti,
                dodge_direction=raw.dodge_direction,
                prediction_confidence=raw.prediction_confidence,
            )

    def inject(self, world: WorldState) -> None:
        snapshot = self.snapshot()
        max_age = max(0.08, float(self.config.strategy.combat_pipeline_max_age_ms) / 1000.0)
        age = time.perf_counter() - snapshot.timestamp if snapshot.timestamp > 0 else 999.0
        world.combat_pipeline_capture_fps = snapshot.capture_fps
        world.combat_pipeline_weapon_fps = snapshot.weapon_fps
        world.combat_pipeline_enemy_fps = snapshot.enemy_fps
        world.combat_pipeline_projectile_fps = snapshot.projectile_fps
        world.combat_pipeline_age_ms = max(0.0, age * 1000.0)
        if age > max_age:
            return
        if snapshot.enemies:
            # Prefer high-frequency coherent LIVE tracks; merge by position so main-loop track IDs
            # and world memory remain available when they are stronger.
            merged = list(world.enemies)
            diagonal = math.hypot(world.frame_width, world.frame_height)
            for enemy in snapshot.enemies:
                near = min(merged, key=lambda e: math.dist(e.aim_point, enemy.aim_point), default=None)
                if near is None or math.dist(near.aim_point, enemy.aim_point) > diagonal * 0.06:
                    merged.append(enemy)
                elif enemy.live_probability > near.live_probability + 0.08:
                    # Preserve the stable main-loop identity while accepting fresher async vision.
                    enemy.track_id = near.track_id
                    enemy.track_age = max(enemy.track_age, near.track_age)
                    enemy.stable_score = max(enemy.stable_score, near.stable_score)
                    merged[merged.index(near)] = enemy
                else:
                    # Even when the main detection wins, import stronger weapon-state evidence.
                    if enemy.enemy_weapon_confidence > near.enemy_weapon_confidence:
                        near.enemy_weapon_variant = enemy.enemy_weapon_variant
                        near.enemy_weapon_confidence = enemy.enemy_weapon_confidence
                    if enemy.enemy_weapon_state_confidence > near.enemy_weapon_state_confidence:
                        near.enemy_weapon_visual_state = enemy.enemy_weapon_visual_state
                        near.enemy_weapon_state_confidence = enemy.enemy_weapon_state_confidence
                    near.enemy_aiming_score = max(near.enemy_aiming_score, enemy.enemy_aiming_score)
                    near.enemy_firing_score = max(near.enemy_firing_score, enemy.enemy_firing_score)
            world.enemies = sorted(merged, key=lambda e: (e.threat_score, e.live_probability, e.h), reverse=True)[:12]
            if snapshot.ignored_red:
                world.ignored_red = snapshot.ignored_red
        world.held_watchdog_state = snapshot.held_watchdog_state
        world.held_watchdog_presence = snapshot.held_watchdog_presence
        world.held_watchdog_confidence = float(snapshot.held_weapon_confidence)
        world.held_watchdog_stable_for_seconds = float(snapshot.held_watchdog_stable_for_seconds)
        world.held_watchdog_raw_kind = snapshot.held_watchdog_raw_kind
        world.held_watchdog_raw_variant = snapshot.held_watchdog_raw_variant
        world.held_watchdog_raw_confidence = float(snapshot.held_watchdog_raw_confidence)
        world.held_watchdog_last_action = snapshot.held_watchdog_last_action
        if snapshot.held_weapon_confidence >= max(0.35, float(world.held_weapon_confidence)):
            world.held_weapon_kind = snapshot.held_weapon_kind
            world.held_weapon_confidence = snapshot.held_weapon_confidence
            world.held_weapon_variant = snapshot.held_weapon_variant
            world.held_weapon_variant_confidence = snapshot.held_weapon_variant_confidence
        elif snapshot.held_weapon_kind == WeaponKind.UNKNOWN.value and snapshot.held_watchdog_state == "uncertain":
            # UNKNOWN is explicit. Do not silently turn failed recognition into fists.
            world.held_weapon_kind = WeaponKind.UNKNOWN.value
            world.held_weapon_variant = "unknown"
            world.held_weapon_confidence = max(world.held_weapon_confidence, snapshot.held_weapon_confidence)
            world.held_weapon_variant_confidence = 0.0
        if snapshot.crosshair_confidence >= max(0.20, float(world.crosshair_confidence)):
            world.crosshair_state = snapshot.crosshair_state
            world.crosshair_orientation_degrees = snapshot.crosshair_angle
            world.crosshair_confidence = snapshot.crosshair_confidence
        if snapshot.bullets:
            existing = {(round(b.x / 20), round(b.y / 20)): b for b in world.bullets}
            for bullet in snapshot.bullets:
                key = (round(bullet.x / 20), round(bullet.y / 20))
                old = existing.get(key)
                if old is None or bullet.trajectory_confidence >= old.trajectory_confidence:
                    existing[key] = bullet
            world.bullets = list(existing.values())
        world.projectile_imminent = bool(snapshot.imminent)
        world.projectile_time_to_impact = float(snapshot.min_tti)
        world.projectile_dodge_direction = snapshot.dodge_direction
        world.projectile_prediction_confidence = float(snapshot.prediction_confidence)
