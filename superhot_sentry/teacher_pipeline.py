from __future__ import annotations

import json
import math
import platform
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .human_input import HumanInputEvent, NativeHumanInputMonitor
from .learning_core import StructuredStateEncoder
from .models import ActionPlan, WorldState


@dataclass(slots=True)
class TeacherSessionStats:
    samples: int = 0
    events: int = 0
    kills: int = 0
    deaths: int = 0
    completions: int = 0
    attempts: int = 1
    dropped_stale_world: int = 0


class HighFrequencyTeacherRecorder:
    """Independent teacher-input timeline sampled at a stable high frequency.

    Vision may run much slower than input capture. Every sample therefore stores both an exact
    input timestamp and the age of the latest structured world snapshot. Raw key/mouse events are
    also persisted, so key hold durations and short clicks survive even when the main AI loop runs
    at only a few frames per second.
    """

    def __init__(
        self,
        data_path: str | Path,
        event_path: str | Path,
        outcome_path: str | Path,
        session_path: str | Path,
        feature_encoder: Callable[[WorldState], np.ndarray],
        sample_hz: float = 60.0,
        max_world_age_ms: int = 600,
        foreground_guard: Callable[[], bool] | None = None,
    ) -> None:
        self.data_path = Path(data_path)
        self.event_path = Path(event_path)
        self.outcome_path = Path(outcome_path)
        self.session_path = Path(session_path)
        self.feature_encoder = feature_encoder
        self.sample_hz = max(20.0, min(120.0, float(sample_hz)))
        self.sample_interval = 1.0 / self.sample_hz
        self.max_world_age_ms = max(100, int(max_world_age_ms))
        self.foreground_guard = foreground_guard

        self._lock = threading.RLock()
        self._active = False
        self._stop_event = threading.Event()
        self._sample_thread: threading.Thread | None = None
        self._native_monitor: NativeHumanInputMonitor | None = None
        self._mouse_listener = None
        self._keyboard_listener = None
        self._last_mouse: tuple[int, int] | None = None

        self._held_keys: set[str] = set()
        self._key_down_at: dict[str, float] = {}
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._attack_pulse = 0.0
        self._throw_pulse = 0.0
        self._jump_pulse = 0.0
        self._latest_world: dict | None = None
        self._last_world_update_seq = 0
        self._last_reported_update_seq = 0
        self._event_buffer: list[str] = []
        self._sample_buffer: list[str] = []
        self._outcome_buffer: list[str] = []

        self.session_id = ""
        self.session_started_wall = 0.0
        self.session_started_mono = 0.0
        self.attempt_id = 1
        self.session_samples = 0
        self.sample_seq = 0
        self._segment_id = 0
        self._segment_started_at = 0.0
        self._last_macro = "wait_observe"
        self._last_sample_at = 0.0
        self._last_attack: dict | None = None
        self._last_kill_at = -1e9
        self._last_outcome_at: dict[str, float] = {}
        self.stats = TeacherSessionStats()

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def using_native_monitor(self) -> bool:
        with self._lock:
            return bool(self._native_monitor and self._native_monitor.running)

    def _foreground_ok(self) -> bool:
        if self.foreground_guard is None:
            return True
        try:
            return bool(self.foreground_guard())
        except Exception:
            return False

    @staticmethod
    def _weapon_mode(world: WorldState) -> str:
        held = str(world.held_weapon_kind or "unknown")
        variant = str(world.held_weapon_variant or "unknown")
        if held in {"fist", "unknown"}:
            return "fist"
        if held == "empty_firearm":
            return "empty_firearm"
        if held == "firearm":
            return variant if variant in {"pistol", "shotgun", "rifle"} else "firearm"
        if held == "melee":
            return variant if variant in {"baseball_bat", "katana", "pipe", "throwable"} else "melee"
        return held

    @staticmethod
    def _primary_target(world: WorldState) -> tuple[float, float] | None:
        if not world.enemies:
            return None
        return max(
            world.enemies,
            key=lambda e: (float(e.threat_score), float(e.live_probability), -math.dist(e.aim_point, world.center)),
        ).aim_point

    @staticmethod
    def _enemy_points(world: WorldState) -> list[tuple[float, float]]:
        return [(float(e.aim_point[0]), float(e.aim_point[1])) for e in world.enemies]

    @staticmethod
    def _debris_points(world: WorldState) -> list[tuple[float, float, float]]:
        rows: list[tuple[float, float, float]] = []
        for blob in world.ignored_red:
            corpse_like = float(blob.fragmentation) >= 0.28 or float(blob.live_probability) <= 0.25
            if corpse_like:
                rows.append((float(blob.center[0]), float(blob.center[1]), float(blob.area)))
        return rows

    def _append_json(self, buffer: list[str], payload: dict) -> None:
        buffer.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    def _flush_locked(self) -> None:
        for path, buffer in (
            (self.data_path, self._sample_buffer),
            (self.event_path, self._event_buffer),
            (self.outcome_path, self._outcome_buffer),
        ):
            if not buffer:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write("\n".join(buffer) + "\n")
            buffer.clear()

    def _log_raw_event_locked(self, event: HumanInputEvent) -> None:
        self.stats.events += 1
        payload = {
            "v": 1,
            "session_id": self.session_id,
            "attempt_id": self.attempt_id,
            "t": time.time(),
            "mono": float(event.timestamp),
            "kind": event.kind,
            "key": event.key,
            "button": event.button,
            "dx": int(event.dx),
            "dy": int(event.dy),
        }
        self._append_json(self._event_buffer, payload)
        if len(self._event_buffer) >= 128:
            self._flush_locked()

    def _on_event(self, event: HumanInputEvent) -> None:
        with self._lock:
            if not self._active or not self._foreground_ok():
                return
            self._log_raw_event_locked(event)
            now = float(event.timestamp or time.perf_counter())
            if event.kind == "mouse_move":
                self._mouse_dx += float(event.dx)
                self._mouse_dy += float(event.dy)
            elif event.kind == "mouse_down":
                if event.button == "left":
                    self._attack_pulse = 1.0
                    snapshot = self._latest_world or {}
                    target = snapshot.get("primary_target")
                    if target is not None:
                        self._last_attack = {
                            "at": now,
                            "target": tuple(target),
                            "enemy_points": list(snapshot.get("enemy_points") or []),
                            "sample_seq": self.sample_seq,
                        }
                elif event.button == "right":
                    self._throw_pulse = 1.0
            elif event.kind == "key_down" and event.key in {"w", "a", "s", "d", "space"}:
                key = str(event.key)
                if key not in self._held_keys:
                    self._key_down_at[key] = now
                self._held_keys.add(key)
                if key == "space":
                    self._jump_pulse = 1.0
            elif event.kind == "key_up" and event.key is not None:
                key = str(event.key)
                self._held_keys.discard(key)
                self._key_down_at.pop(key, None)

    def _start_fallback_listeners(self) -> None:
        from pynput import keyboard, mouse

        def on_move(x: int, y: int) -> None:
            with self._lock:
                previous = self._last_mouse
                self._last_mouse = (int(x), int(y))
            if previous is None:
                return
            dx, dy = int(x) - previous[0], int(y) - previous[1]
            if (dx or dy) and abs(dx) <= 420 and abs(dy) <= 420:
                self._on_event(HumanInputEvent("mouse_move", time.perf_counter(), dx=dx, dy=dy))

        def on_click(_x, _y, button, pressed: bool) -> None:
            if not pressed:
                return
            name = "left" if str(button).lower().endswith("left") else "right" if str(button).lower().endswith("right") else None
            if name:
                self._on_event(HumanInputEvent("mouse_down", time.perf_counter(), button=name))

        def key_name(key) -> str | None:
            if key == keyboard.Key.space:
                return "space"
            char = getattr(key, "char", None)
            if char and str(char).lower() in {"w", "a", "s", "d"}:
                return str(char).lower()
            return None

        def on_press(key) -> None:
            name = key_name(key)
            if name:
                self._on_event(HumanInputEvent("key_down", time.perf_counter(), key=name))

        def on_release(key) -> None:
            name = key_name(key)
            if name:
                self._on_event(HumanInputEvent("key_up", time.perf_counter(), key=name))

        self._mouse_listener = mouse.Listener(on_move=on_move, on_click=on_click)
        self._keyboard_listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._mouse_listener.start()
        self._keyboard_listener.start()

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._stop_event.clear()
            self.session_id = f"teacher-{int(time.time())}-{uuid.uuid4().hex[:10]}"
            self.session_started_wall = time.time()
            self.session_started_mono = time.perf_counter()
            self.attempt_id = 1
            self.session_samples = 0
            self.sample_seq = 0
            self._segment_id = 0
            self._segment_started_at = self.session_started_mono
            self._last_macro = "wait_observe"
            self._last_sample_at = self.session_started_mono
            self._held_keys.clear()
            self._key_down_at.clear()
            self._mouse_dx = self._mouse_dy = 0.0
            self._attack_pulse = self._throw_pulse = self._jump_pulse = 0.0
            self._latest_world = None
            self._last_attack = None
            self._last_kill_at = -1e9
            self._last_outcome_at = {}
            self.stats = TeacherSessionStats()

        if NativeHumanInputMonitor.supported():
            monitor = NativeHumanInputMonitor(self._on_event)
            if not monitor.start():
                with self._lock:
                    self._active = False
                raise RuntimeError("high-frequency teacher input hook did not start")
            self._native_monitor = monitor
        else:
            self._start_fallback_listeners()

        self._sample_thread = threading.Thread(target=self._sample_loop, name="F6TeacherSampler60Hz", daemon=True)
        self._sample_thread.start()

    def _macro_action_locked(self) -> str:
        keys = set(self._held_keys)
        if self._throw_pulse > 0:
            return "throw"
        if self._attack_pulse > 0:
            return "attack"
        if "space" in keys or self._jump_pulse > 0:
            return "jump"
        # Preserve both keys in the sample; macro policy uses the dominant forward/back component.
        if "w" in keys:
            return "move_forward"
        if "s" in keys:
            return "move_backward"
        if "a" in keys:
            return "move_left"
        if "d" in keys:
            return "move_right"
        if self._mouse_dx < -1.0:
            return "scan_left"
        if self._mouse_dx > 1.0:
            return "scan_right"
        return "wait_observe"

    def _sample_once(self, now: float | None = None) -> bool:
        now = time.perf_counter() if now is None else float(now)
        with self._lock:
            if not self._active or not self._foreground_ok():
                return False
            snapshot = self._latest_world
            if snapshot is None:
                return False
            world_age_ms = max(0.0, (now - float(snapshot["mono"])) * 1000.0)
            if world_age_ms > self.max_world_age_ms:
                self.stats.dropped_stale_world += 1
                return False
            macro = self._macro_action_locked()
            if macro != self._last_macro:
                self._segment_id += 1
                self._segment_started_at = now
                self._last_macro = macro
            dt_ms = max(0.0, (now - self._last_sample_at) * 1000.0)
            self._last_sample_at = now
            held_ms = {
                key: max(0.0, (now - float(self._key_down_at.get(key, now))) * 1000.0)
                for key in sorted(self._held_keys)
            }
            action = {
                "mouse_dx": float(np.clip(self._mouse_dx, -500.0, 500.0)),
                "mouse_dy": float(np.clip(self._mouse_dy, -500.0, 500.0)),
                "attack": float(self._attack_pulse > 0),
                "throw": float(self._throw_pulse > 0),
                "jump": float(self._jump_pulse > 0),
                "held_keys": sorted(self._held_keys),
                "held_ms": {key: round(value, 3) for key, value in held_ms.items()},
            }
            self._mouse_dx = self._mouse_dy = 0.0
            self._attack_pulse = self._throw_pulse = self._jump_pulse = 0.0
            self.sample_seq += 1
            payload = {
                "v": 4,
                "source": "teacher_f6",
                "priority": 1.0,
                "session_id": self.session_id,
                "attempt_id": self.attempt_id,
                "sample_seq": self.sample_seq,
                "t": time.time(),
                "mono": now,
                "dt_ms": round(dt_ms, 3),
                "world_age_ms": round(world_age_ms, 3),
                "segment_id": self._segment_id,
                "segment_elapsed_ms": round(max(0.0, (now - self._segment_started_at) * 1000.0), 3),
                "features": list(snapshot["features"]),
                "state": list(snapshot["state"]),
                "weapon_mode": snapshot["weapon_mode"],
                "crosshair_state": snapshot["crosshair_state"],
                "macro_action": macro,
                "control_state": "teacher",
                "intervention": False,
                "action": action,
            }
            self._append_json(self._sample_buffer, payload)
            self.session_samples += 1
            self.stats.samples += 1
            if len(self._sample_buffer) >= 128:
                self._flush_locked()
            return True

    def _sample_loop(self) -> None:
        next_at = time.perf_counter()
        while not self._stop_event.is_set():
            now = time.perf_counter()
            if now >= next_at:
                self._sample_once(now)
                next_at += self.sample_interval
                if next_at < now - self.sample_interval * 3:
                    next_at = now + self.sample_interval
            self._stop_event.wait(max(0.001, min(0.010, next_at - time.perf_counter())))

    def _detect_kill_locked(self, world: WorldState, now: float) -> None:
        pending = self._last_attack
        if pending is None or now - float(pending["at"]) > 2.2 or now - self._last_kill_at < 0.65:
            if pending is not None and now - float(pending["at"]) > 2.2:
                self._last_attack = None
            return
        target = tuple(pending["target"])
        radius = min(float(world.frame_width), float(world.frame_height)) * 0.18
        still_live = any(math.dist(tuple(point), target) <= radius for point in self._enemy_points(world))
        debris = self._debris_points(world)
        debris_score = 0.0
        for x, y, area in debris:
            distance = math.dist((x, y), target)
            if distance <= radius:
                proximity = max(0.0, 1.0 - distance / max(1.0, radius))
                area_term = min(1.0, area / max(1.0, world.frame_width * world.frame_height * 0.010))
                debris_score = max(debris_score, 0.65 * proximity + 0.35 * area_term)
        if not still_live and debris_score >= 0.56:
            self._last_kill_at = now
            self._last_attack = None
            self.annotate_outcome("kill", confidence=min(0.99, debris_score), metadata={"target": target})

    def record_world(
        self,
        world: WorldState,
        proposed_plan: ActionPlan | None = None,
        control_state: str | None = None,
    ) -> bool:
        del proposed_plan, control_state
        now = float(world.timestamp or time.perf_counter())
        with self._lock:
            if not self._active:
                return False
            self._latest_world = {
                "mono": now,
                "features": [round(float(v), 7) for v in self.feature_encoder(world)],
                "state": [round(float(v), 7) for v in StructuredStateEncoder.encode(world)],
                "weapon_mode": self._weapon_mode(world),
                "crosshair_state": str(world.crosshair_state or "unknown"),
                "primary_target": self._primary_target(world),
                "enemy_points": self._enemy_points(world),
            }
            self._last_world_update_seq += 1
            self._detect_kill_locked(world, now)
            changed = self._last_world_update_seq != self._last_reported_update_seq
            self._last_reported_update_seq = self._last_world_update_seq
            return changed

    def annotate_outcome(
        self,
        kind: str,
        confidence: float = 1.0,
        metadata: dict | None = None,
        timestamp: float | None = None,
    ) -> None:
        kind = str(kind)
        if kind not in {"kill", "death", "level_complete", "timeout", "session_stop"}:
            return
        now = time.perf_counter() if timestamp is None else float(timestamp)
        with self._lock:
            if not self._active and kind != "session_stop":
                return
            duplicate_window = 0.65 if kind == "kill" else 1.25 if kind in {"death", "level_complete"} else 0.0
            if duplicate_window > 0 and now - float(self._last_outcome_at.get(kind, -1e9)) < duplicate_window:
                return
            self._last_outcome_at[kind] = now
            payload = {
                "v": 1,
                "session_id": self.session_id,
                "attempt_id": self.attempt_id,
                "sample_seq": self.sample_seq,
                "t": time.time(),
                "mono": now,
                "kind": kind,
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
                "metadata": metadata or {},
            }
            self._append_json(self._outcome_buffer, payload)
            if kind == "kill":
                self.stats.kills += 1
            elif kind == "death":
                self.stats.deaths += 1
                self.attempt_id += 1
                self.stats.attempts = max(self.stats.attempts, self.attempt_id)
                self._last_attack = None
            elif kind == "level_complete":
                self.stats.completions += 1
                self.attempt_id += 1
                self.stats.attempts = max(self.stats.attempts, self.attempt_id)
                self._last_attack = None
            if len(self._outcome_buffer) >= 32:
                self._flush_locked()

    def stop(self) -> int:
        with self._lock:
            if not self._active:
                return self.session_samples
            self.annotate_outcome("session_stop", confidence=1.0)
            self._active = False
            self._stop_event.set()
        current = threading.current_thread()
        if self._sample_thread is not None and self._sample_thread is not current:
            self._sample_thread.join(timeout=1.2)
        self._sample_thread = None
        monitor = self._native_monitor
        self._native_monitor = None
        if monitor is not None:
            monitor.stop()
        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._mouse_listener = self._keyboard_listener = None
        with self._lock:
            self._flush_locked()
            summary = {
                "v": 1,
                "session_id": self.session_id,
                "started_at": self.session_started_wall,
                "stopped_at": time.time(),
                "sample_hz": self.sample_hz,
                "native_hook": platform.system() == "Windows",
                "stats": {
                    "samples": self.stats.samples,
                    "events": self.stats.events,
                    "kills": self.stats.kills,
                    "deaths": self.stats.deaths,
                    "completions": self.stats.completions,
                    "attempts": self.stats.attempts,
                    "dropped_stale_world": self.stats.dropped_stale_world,
                },
            }
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            with self.session_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
        return self.session_samples
