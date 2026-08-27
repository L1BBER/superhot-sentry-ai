from __future__ import annotations

import json
import math
import threading
import time
from enum import Enum
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .models import ActionPlan, BrainState, KeyPulse, WorldState
from .learning_core import StructuredStateEncoder, macro_from_plan
from .human_input import HumanInputEvent, NativeHumanInputMonitor
from .teacher_pipeline import HighFrequencyTeacherRecorder


FEATURE_NAMES = [
    "enemy_count", "ignored_red_count", "prompt", "red_fraction", "motion_fraction",
    "combat_similarity", "front_spawn", "left_spawn", "threat_count", "max_threat",
    "primary_exists", "primary_x", "primary_y", "primary_w", "primary_h", "primary_area",
    "primary_confidence", "primary_corner", "second_exists", "second_x", "second_y",
    "second_h", "second_confidence", "fps",
]


@dataclass(slots=True)
class TeacherAction:
    mouse_dx: float = 0.0
    mouse_dy: float = 0.0
    attack: float = 0.0
    throw: float = 0.0
    jump: float = 0.0
    held_keys: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return (
            abs(self.mouse_dx) >= 1.0 or abs(self.mouse_dy) >= 1.0
            or self.attack > 0.0 or self.throw > 0.0 or self.jump > 0.0
            or bool(self.held_keys)
        )


@dataclass(slots=True)
class ImitationPrediction:
    mouse_dx: int = 0
    mouse_dy: int = 0
    attack_probability: float = 0.0
    throw_probability: float = 0.0
    jump_probability: float = 0.0
    forward_probability: float = 0.0
    backward_probability: float = 0.0
    left_probability: float = 0.0
    right_probability: float = 0.0
    confidence: float = 0.0
    neighbours: int = 0
    weapon_mode: str = "unknown"


@dataclass(slots=True)
class DemonstrationStats:
    samples: int = 0
    active_samples: int = 0
    attacks: int = 0
    throws: int = 0
    jumps: int = 0
    movement_samples: int = 0
    mouse_samples: int = 0
    correction_samples: int = 0
    successful_samples: int = 0
    rejected_death_window_samples: int = 0
    model_samples: int = 0
    sessions: int = 0




class CorrectionControlState(str, Enum):
    OFF = "off"
    BOT_CONTROL = "bot_control"
    HUMAN_TAKEOVER = "human_takeover"
    RETURNING_TO_BOT = "returning_to_bot"

    @property
    def display(self) -> str:
        return {
            self.OFF: "CORRECTION: OFF",
            self.BOT_CONTROL: "CORRECTION: BOT CONTROL",
            self.HUMAN_TAKEOVER: "CORRECTION: HUMAN TAKEOVER",
            self.RETURNING_TO_BOT: "CORRECTION: RETURNING TO BOT",
        }[self]


class FeatureEncoder:
    @staticmethod
    def encode(world: WorldState) -> np.ndarray:
        width = max(1.0, float(world.frame_width))
        height = max(1.0, float(world.frame_height))
        cx, cy = world.center
        enemies = sorted(world.enemies, key=lambda e: math.dist(e.aim_point, (cx, cy)))
        primary = enemies[0] if enemies else None
        second = enemies[1] if len(enemies) > 1 else None
        max_threat = max((float(t.threat) for t in world.threats), default=0.0)

        def enemy_values(enemy):
            if enemy is None:
                return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            ax, ay = enemy.aim_point
            return (
                1.0,
                float((ax - cx) / width),
                float((ay - cy) / height),
                float(enemy.w / width),
                float(enemy.h / height),
                float(enemy.area / (width * height)),
                float(enemy.confidence),
                1.0 if enemy.zone == "corner" else 0.0,
            )

        p = enemy_values(primary)
        s = enemy_values(second)
        values = [
            min(1.0, len(enemies) / 3.0),
            min(1.0, len(world.ignored_red) / 8.0),
            float(np.clip(world.hotswitch_prompt_score, 0.0, 1.0)),
            float(np.clip(world.red_fraction * 8.0, 0.0, 1.0)),
            float(np.clip(world.motion_fraction * 10.0, 0.0, 1.0)),
            float(np.clip(world.combat_similarity, 0.0, 1.0)),
            float(np.clip(world.front_spawn_score * 60.0, 0.0, 1.0)),
            float(np.clip(world.left_spawn_score * 60.0, 0.0, 1.0)),
            min(1.0, len(world.threats) / 4.0),
            float(np.clip(max_threat, 0.0, 1.0)),
            *p,
            s[0], s[1], s[2], s[4], s[6],
            float(np.clip(world.fps / 60.0, 0.0, 1.5)),
        ]
        return np.asarray(values, dtype=np.float32)


class DemonstrationRecorder:
    """Capture full human control while vision keeps running.

    Teacher mode uses the regular pynput listeners because bot input is disabled. Correction mode
    prefers a Windows low-level hook that rejects injected SendInput events, allowing physical
    W/A/S/D, mouse movement and clicks to trigger an exclusive takeover without treating the
    bot's own commands as demonstrations.
    """

    def __init__(
        self,
        data_path: str | Path,
        idle_hz: float = 3.0,
        foreground_guard: Callable[[], bool] | None = None,
        activity_callback: Callable[[HumanInputEvent], None] | None = None,
        native_human_only: bool = False,
        mouse_activity_threshold_px: float = 2.0,
        infer_visual_mouse: bool = True,
    ) -> None:
        self.data_path = Path(data_path)
        self.idle_interval = 1.0 / max(0.25, float(idle_hz))
        self.foreground_guard = foreground_guard
        self.activity_callback = activity_callback
        self.native_human_only = bool(native_human_only)
        self.mouse_activity_threshold_px = max(1.0, float(mouse_activity_threshold_px))
        self.infer_visual_mouse = bool(infer_visual_mouse)
        self._lock = threading.RLock()
        self._active = False
        self._mouse_listener = None
        self._keyboard_listener = None
        self._native_monitor: NativeHumanInputMonitor | None = None
        self._using_native_monitor = False
        self._last_mouse: tuple[int, int] | None = None
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._mouse_activity_accum = 0.0
        self._attack = 0.0
        self._throw = 0.0
        self._jump = 0.0
        self._held_keys: set[str] = set()
        self._last_saved_at = -1e9
        self._last_combat_edge: float | None = None
        self._last_combat_seam: float | None = None
        self._fallback_ignore_until = -1e9
        self._buffer: list[str] = []
        self.session_samples = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def using_native_monitor(self) -> bool:
        with self._lock:
            return self._using_native_monitor

    @property
    def held_human_keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._held_keys))

    def _accept_event(self) -> bool:
        if not self._active:
            return False
        if self.foreground_guard is None:
            return True
        try:
            return bool(self.foreground_guard())
        except Exception:
            return False

    def suppress_fallback_events(self, seconds: float = 0.075) -> None:
        """Ignore pynput events briefly around bot SendInput.

        The native Windows hook filters injected events exactly. This small fallback window exists
        only for platforms/configurations where native hooks are unavailable.
        """
        with self._lock:
            if not self._using_native_monitor:
                self._fallback_ignore_until = max(
                    self._fallback_ignore_until, time.perf_counter() + max(0.0, float(seconds))
                )

    def _fallback_suppressed(self) -> bool:
        return not self._using_native_monitor and time.perf_counter() < self._fallback_ignore_until

    def _notify_activity(self, event: HumanInputEvent) -> None:
        callback = self.activity_callback
        if callback is None:
            return
        try:
            callback(event)
        except Exception:
            pass

    def _on_native_event(self, event: HumanInputEvent) -> None:
        notify = False
        with self._lock:
            if not self._accept_event():
                return
            if event.kind == "mouse_move":
                self._mouse_dx += float(event.dx)
                self._mouse_dy += float(event.dy)
                self._mouse_activity_accum += abs(float(event.dx)) + abs(float(event.dy))
                if self._mouse_activity_accum >= self.mouse_activity_threshold_px:
                    self._mouse_activity_accum = 0.0
                    notify = True
            elif event.kind == "mouse_down":
                if event.button == "left":
                    self._attack = 1.0
                elif event.button == "right":
                    self._throw = 1.0
                notify = True
            elif event.kind == "key_down" and event.key in {"w", "a", "s", "d", "space"}:
                self._held_keys.add(str(event.key))
                if event.key == "space":
                    self._jump = 1.0
                notify = True
            elif event.kind == "key_up" and event.key is not None:
                self._held_keys.discard(str(event.key))
        if notify:
            self._notify_activity(event)

    def _on_move(self, x: int, y: int) -> None:
        event: HumanInputEvent | None = None
        with self._lock:
            if not self._accept_event() or self._fallback_suppressed():
                self._last_mouse = (x, y)
                return
            if self._last_mouse is not None:
                dx = x - self._last_mouse[0]
                dy = y - self._last_mouse[1]
                if abs(dx) <= 420 and abs(dy) <= 420:
                    self._mouse_dx += float(dx)
                    self._mouse_dy += float(dy)
                    self._mouse_activity_accum += abs(float(dx)) + abs(float(dy))
                    if self._mouse_activity_accum >= self.mouse_activity_threshold_px:
                        self._mouse_activity_accum = 0.0
                        event = HumanInputEvent("mouse_move", time.perf_counter(), dx=int(dx), dy=int(dy))
            self._last_mouse = (x, y)
        if event is not None:
            self._notify_activity(event)

    def _on_click(self, _x: int, _y: int, button, pressed: bool) -> None:
        if not pressed:
            return
        try:
            from pynput import mouse
            is_left = button == mouse.Button.left
            is_right = button == mouse.Button.right
        except Exception:
            text = str(button).lower()
            is_left = text.endswith("left")
            is_right = text.endswith("right")
        event: HumanInputEvent | None = None
        with self._lock:
            if self._accept_event() and not self._fallback_suppressed():
                if is_left:
                    self._attack = 1.0
                    event = HumanInputEvent("mouse_down", time.perf_counter(), button="left")
                elif is_right:
                    self._throw = 1.0
                    event = HumanInputEvent("mouse_down", time.perf_counter(), button="right")
        if event is not None:
            self._notify_activity(event)

    @staticmethod
    def _key_name(key) -> str | None:
        try:
            from pynput import keyboard
            if key == keyboard.Key.space:
                return "space"
            char = getattr(key, "char", None)
            if char:
                return str(char).lower()
        except Exception:
            pass
        text = str(key).lower().replace("'", "")
        if text.endswith("space"):
            return "space"
        for name in ("w", "a", "s", "d"):
            if text.endswith(name):
                return name
        return None

    def _on_press(self, key) -> None:
        name = self._key_name(key)
        if name not in {"w", "a", "s", "d", "space"}:
            return
        event: HumanInputEvent | None = None
        with self._lock:
            if self._accept_event() and not self._fallback_suppressed():
                self._held_keys.add(name)
                if name == "space":
                    self._jump = 1.0
                event = HumanInputEvent("key_down", time.perf_counter(), key=name)
        if event is not None:
            self._notify_activity(event)

    def _on_release(self, key) -> None:
        name = self._key_name(key)
        if name is None:
            return
        event: HumanInputEvent | None = None
        with self._lock:
            if self._accept_event() and not self._fallback_suppressed():
                self._held_keys.discard(name)
                event = HumanInputEvent("key_up", time.perf_counter(), key=name)
        if event is not None:
            # A release extends the takeover timer so control is not returned between a short press
            # and the next intended action.
            self._notify_activity(event)

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._last_mouse = None
            self._mouse_dx = self._mouse_dy = self._attack = self._throw = self._jump = 0.0
            self._mouse_activity_accum = 0.0
            self._held_keys.clear()
            self._last_saved_at = -1e9
            self._last_combat_edge = None
            self._last_combat_seam = None
            self._fallback_ignore_until = -1e9
            self.session_samples = 0

        if self.native_human_only:
            try:
                monitor = NativeHumanInputMonitor(self._on_native_event)
                if monitor.start():
                    with self._lock:
                        self._native_monitor = monitor
                        self._using_native_monitor = True
                    return
                if NativeHumanInputMonitor.supported():
                    raise RuntimeError("exclusive F5 physical-input hook did not start")
            except Exception:
                if NativeHumanInputMonitor.supported():
                    with self._lock:
                        self._active = False
                    raise
                # Non-Windows development environments may use the regular listener fallback.

        try:
            from pynput import keyboard, mouse
            self._mouse_listener = mouse.Listener(on_move=self._on_move, on_click=self._on_click)
            self._keyboard_listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            self._mouse_listener.start()
            self._keyboard_listener.start()
        except Exception:
            with self._lock:
                self._active = False
            raise

    def _consume_action(self) -> TeacherAction:
        action = TeacherAction(
            self._mouse_dx, self._mouse_dy, self._attack, self._throw, self._jump,
            tuple(sorted(self._held_keys)),
        )
        self._mouse_dx = self._mouse_dy = self._attack = self._throw = self._jump = 0.0
        return action

    @staticmethod
    def _macro_action(action: TeacherAction) -> str:
        keys = set(action.held_keys)
        if action.throw > 0.0:
            return "throw"
        if action.attack > 0.0:
            return "attack"
        if "space" in keys or action.jump > 0.0:
            return "jump"
        if "w" in keys:
            return "move_forward"
        if "s" in keys:
            return "move_backward"
        if "a" in keys:
            return "move_left"
        if "d" in keys:
            return "move_right"
        if action.mouse_dx < -1.0:
            return "scan_left"
        if action.mouse_dx > 1.0:
            return "scan_right"
        return "wait_observe"

    def record_world(
        self,
        world: WorldState,
        proposed_plan: ActionPlan | None = None,
        control_state: str | None = None,
    ) -> bool:
        now = float(world.timestamp)
        with self._lock:
            if not self._active:
                return False
            if self.foreground_guard is not None and not self._accept_event():
                self._consume_action()
                return False
            action = self._consume_action()
            # Visual fallback is useful in F6 and during an exclusive HUMAN TAKEOVER, when all
            # SendInput has already stopped. It stays disabled during BOT CONTROL so scene motion
            # produced by the bot can never become a false human correction.
            allow_visual_inference = (
                self.infer_visual_mouse
                or control_state == CorrectionControlState.HUMAN_TAKEOVER.value
            )
            if allow_visual_inference:
                if abs(action.mouse_dx) < 1.0 and world.combat_edge_x is not None and self._last_combat_edge is not None:
                    edge_delta = float(world.combat_edge_x - self._last_combat_edge)
                    if 2.0 <= abs(edge_delta) <= 260.0:
                        action.mouse_dx = float(np.clip(-edge_delta * 0.72, -240.0, 240.0))
                if abs(action.mouse_dy) < 1.0 and world.combat_seam_y is not None and self._last_combat_seam is not None:
                    seam_delta = float(world.combat_seam_y - self._last_combat_seam)
                    if 2.0 <= abs(seam_delta) <= 220.0:
                        action.mouse_dy = float(np.clip(seam_delta * 0.58, -180.0, 180.0))
            if world.combat_edge_x is not None:
                self._last_combat_edge = float(world.combat_edge_x)
            if world.combat_seam_y is not None:
                self._last_combat_seam = float(world.combat_seam_y)
            if not action.active and now - self._last_saved_at < self.idle_interval:
                return False
            features = FeatureEncoder.encode(world)
            macro_action = self._macro_action(action)
            proposed_macro = macro_from_plan(proposed_plan) if proposed_plan is not None else "none"
            payload = {
                "v": 3,
                "t": time.time(),
                "features": [round(float(v), 7) for v in features],
                "state": [round(float(v), 7) for v in StructuredStateEncoder.encode(world)],
                "macro_action": macro_action,
                "proposed_macro": proposed_macro,
                "control_state": control_state or "teacher",
                "intervention": bool(proposed_plan is not None and action.active and macro_action != proposed_macro),
                "action": {
                    "mouse_dx": float(np.clip(action.mouse_dx, -500.0, 500.0)),
                    "mouse_dy": float(np.clip(action.mouse_dy, -500.0, 500.0)),
                    "attack": float(action.attack > 0.0),
                    "throw": float(action.throw > 0.0),
                    "jump": float(action.jump > 0.0),
                    "held_keys": list(action.held_keys),
                },
            }
            self._buffer.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            self._last_saved_at = now
            self.session_samples += 1
            if len(self._buffer) >= 24:
                self._flush_locked()
            return True

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        with self.data_path.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(self._buffer) + "\n")
        self._buffer.clear()

    def stop(self) -> int:
        with self._lock:
            if not self._active:
                return self.session_samples
            self._active = False
            self._flush_locked()
            monitor = self._native_monitor
            self._native_monitor = None
            self._using_native_monitor = False
        if monitor is not None:
            try:
                monitor.stop()
            except Exception:
                pass
        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._mouse_listener = None
        self._keyboard_listener = None
        return self.session_samples


class ImitationModel:
    OUTPUT_SIZE = 9  # mouse x/y, attack, throw, jump, W, S, A, D

    def __init__(self, model_path: str | Path, meta_path: str | Path, max_mouse_step: int = 240) -> None:
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.max_mouse_step = max(20, int(max_mouse_step))
        self.x: np.ndarray | None = None
        self.y: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.modes: np.ndarray | None = None
        self.stats = DemonstrationStats()
        self.load()

    @property
    def ready(self) -> bool:
        return self.x is not None and self.y is not None and len(self.x) >= 20

    @staticmethod
    def _mode_from_state(state: list[float] | np.ndarray) -> str:
        names = StructuredStateEncoder.FEATURE_NAMES
        try:
            values = np.asarray(state, dtype=np.float32)
            if values[names.index("held_empty")] > 0.5:
                return "empty_firearm"
            if values[names.index("variant_pistol")] > 0.5:
                return "pistol"
            if values[names.index("variant_shotgun")] > 0.5:
                return "shotgun"
            if values[names.index("variant_rifle")] > 0.5:
                return "rifle"
            if values[names.index("variant_katana")] > 0.5:
                return "katana"
            if values[names.index("variant_bat")] > 0.5:
                return "baseball_bat"
            if values[names.index("held_melee")] > 0.5:
                return "melee"
            if values[names.index("held_firearm")] > 0.5:
                return "firearm"
            return "fist"
        except Exception:
            return "unknown"

    def load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            data = np.load(self.model_path, allow_pickle=False)
            x = np.asarray(data["x"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.float32)
            mean = np.asarray(data["mean"], dtype=np.float32)
            scale = np.asarray(data["scale"], dtype=np.float32)
            modes = np.asarray(data["modes"], dtype="<U24") if "modes" in data.files else np.full(len(x), "unknown", dtype="<U24")
            if x.ndim != 2 or x.shape[1] != len(StructuredStateEncoder.FEATURE_NAMES) or y.shape != (x.shape[0], self.OUTPUT_SIZE):
                # v4.2 stored a four-output, vision-only k-NN model. Preserve it for diagnostics;
                # the v4.3 model is rebuilt automatically from persistent demonstrations/corrections.
                backup = self.model_path.with_name(self.model_path.stem + ".pre_v430" + self.model_path.suffix)
                if not backup.exists():
                    self.model_path.replace(backup)
                if self.meta_path.exists():
                    meta_backup = self.meta_path.with_name(self.meta_path.stem + ".pre_v430" + self.meta_path.suffix)
                    if not meta_backup.exists():
                        self.meta_path.replace(meta_backup)
                return
            self.x, self.y, self.mean, self.scale, self.modes = x, y, mean, scale, modes
            self.stats.model_samples = int(len(x))
            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                for key in asdict(self.stats):
                    if key in meta:
                        setattr(self.stats, key, int(meta[key]))
                self.stats.model_samples = int(len(x))
        except Exception:
            self.x = self.y = self.mean = self.scale = self.modes = None

    @staticmethod
    def _load_outcomes(path: Path) -> dict[str, list[dict]]:
        result: dict[str, list[dict]] = {}
        if not path.exists():
            return result
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[-100000:]:
            try:
                row = json.loads(line)
                sid = str(row.get("session_id") or "")
                if sid:
                    result.setdefault(sid, []).append(row)
            except Exception:
                continue
        return result

    @staticmethod
    def _outcome_weight(row: dict, outcomes: dict[str, list[dict]], correction: bool) -> tuple[float, bool, bool]:
        if correction:
            return 6.0, True, False
        sid = str(row.get("session_id") or "")
        attempt = int(row.get("attempt_id", 1) or 1)
        mono = float(row.get("mono", 0.0) or 0.0)
        events = [e for e in outcomes.get(sid, []) if int(e.get("attempt_id", 1) or 1) == attempt]
        weight = float(row.get("priority", 1.0) or 1.0)
        successful = False
        death_window = False
        for event in events:
            dt = float(event.get("mono", mono)) - mono
            kind = str(event.get("kind", ""))
            if kind == "level_complete":
                successful = True
                weight = max(weight, 2.5 if dt > 8.0 else 5.0)
            elif kind == "kill" and 0.0 <= dt <= 2.5:
                successful = True
                weight = max(weight, 3.5)
            elif kind == "death" and 0.0 <= dt <= 3.0:
                death_window = True
                weight = min(weight, 0.08)
            elif kind == "death" and 3.0 < dt <= 6.0:
                weight = min(weight, 0.45)
        return weight, successful, death_window

    def _read_demonstrations(
        self,
        paths: list[tuple[Path, bool]],
        outcome_path: Path,
        max_samples: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, DemonstrationStats]:
        outcomes = self._load_outcomes(outcome_path)
        rows: list[tuple[list[float], list[float], str, float, int]] = []
        stats = DemonstrationStats()
        for path, correction in paths:
            if not path.exists():
                continue
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if max_samples > 0:
                lines = lines[-max_samples * 3:]
            last_segment: tuple[str, int, int] | None = None
            segment_stride = 0
            for line in lines:
                try:
                    payload = json.loads(line)
                    state = payload.get("state")
                    if not isinstance(state, list) or len(state) != len(StructuredStateEncoder.FEATURE_NAMES):
                        continue
                    action = payload.get("action") or {}
                    held = {str(k).lower() for k in action.get("held_keys", [])}
                    dx = float(np.clip(float(action.get("mouse_dx", 0.0)) / self.max_mouse_step, -1.0, 1.0))
                    dy = float(np.clip(float(action.get("mouse_dy", 0.0)) / self.max_mouse_step, -1.0, 1.0))
                    target = [
                        dx, dy,
                        float(float(action.get("attack", 0.0)) > 0),
                        float(float(action.get("throw", 0.0)) > 0),
                        float(float(action.get("jump", 0.0)) > 0 or "space" in held),
                        float("w" in held), float("s" in held), float("a" in held), float("d" in held),
                    ]
                    stats.samples += 1
                    stats.correction_samples += int(correction)
                    stats.attacks += int(target[2] > 0)
                    stats.throws += int(target[3] > 0)
                    stats.jumps += int(target[4] > 0)
                    stats.movement_samples += int(any(v > 0 for v in target[5:]))
                    stats.mouse_samples += int(abs(dx) + abs(dy) > 0.004)
                    active = abs(dx) + abs(dy) > 0.004 or any(v > 0 for v in target[2:])
                    stats.active_samples += int(active)
                    weight, successful, death_window = self._outcome_weight(payload, outcomes, correction)
                    stats.successful_samples += int(successful)
                    stats.rejected_death_window_samples += int(death_window)
                    if weight < 0.10 and not correction:
                        continue
                    # At 60 Hz, long holds create many identical rows. Keep every third interior
                    # row but preserve action edges, clicks, throws, jumps and all F5 corrections.
                    segment_key = (str(payload.get("session_id", "")), int(payload.get("attempt_id", 1)), int(payload.get("segment_id", -1)))
                    if segment_key == last_segment:
                        segment_stride += 1
                    else:
                        last_segment = segment_key
                        segment_stride = 0
                    pulse = any(v > 0 for v in target[2:5])
                    if not correction and not pulse and segment_stride % 3 != 0:
                        continue
                    mode = str(payload.get("weapon_mode") or self._mode_from_state(state))
                    repeat = max(1, min(8, int(round(weight))))
                    rows.append((state, target, mode, weight, repeat))
                except Exception:
                    continue
        if not rows:
            return (
                np.empty((0, len(StructuredStateEncoder.FEATURE_NAMES)), np.float32),
                np.empty((0, self.OUTPUT_SIZE), np.float32),
                np.empty((0,), dtype="<U24"), stats,
            )
        expanded: list[tuple[list[float], list[float], str]] = []
        for state, target, mode, _weight, repeat in rows:
            expanded.extend((state, target, mode) for _ in range(repeat))
        if max_samples > 0 and len(expanded) > max_samples:
            expanded = expanded[-max_samples:]
        x = np.asarray([r[0] for r in expanded], dtype=np.float32)
        y = np.asarray([r[1] for r in expanded], dtype=np.float32)
        modes = np.asarray([r[2] for r in expanded], dtype="<U24")
        return x, y, modes, stats

    def train(
        self,
        data_path: str | Path,
        max_samples: int = 60000,
        correction_path: str | Path | None = None,
        outcome_path: str | Path | None = None,
    ) -> DemonstrationStats:
        paths = [(Path(data_path), False)]
        if correction_path is not None:
            paths.append((Path(correction_path), True))
        x_raw, y, modes, stats = self._read_demonstrations(
            paths, Path(outcome_path or "runtime/teacher_outcomes.jsonl"), int(max_samples)
        )
        if len(x_raw) < 20 or stats.active_samples < 5:
            self.stats = stats
            return stats
        mean = x_raw.mean(axis=0).astype(np.float32)
        scale = x_raw.std(axis=0).astype(np.float32)
        scale = np.where(scale < 0.035, 0.035, scale).astype(np.float32)
        x = ((x_raw - mean) / scale).astype(np.float32)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.model_path, x=x, y=y, mean=mean, scale=scale, modes=modes)
        stats.model_samples = int(len(x))
        stats.sessions = max(1, self.stats.sessions + 1)
        meta = {
            **asdict(stats), "schema": 2,
            "feature_names": list(StructuredStateEncoder.FEATURE_NAMES),
            "output_names": ["mouse_dx", "mouse_dy", "attack", "throw", "jump", "w", "s", "a", "d"],
            "weapon_modes": sorted(set(str(m) for m in modes)),
            "trained_at": time.time(),
        }
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.x, self.y, self.mean, self.scale, self.modes = x, y, mean, scale, modes
        self.stats = stats
        return stats

    def predict(self, world: WorldState, k: int = 15) -> ImitationPrediction:
        if not self.ready or self.x is None or self.y is None or self.mean is None or self.scale is None:
            return ImitationPrediction()
        raw = StructuredStateEncoder.encode(world)
        query = (raw - self.mean) / self.scale
        mode = self._mode_from_state(raw)
        candidate_idx = np.arange(len(self.x))
        if self.modes is not None:
            same = np.flatnonzero(self.modes == mode)
            if len(same) >= max(12, int(k)):
                candidate_idx = same
        distances = np.mean((self.x[candidate_idx] - query) ** 2, axis=1)
        requested = min(max(5, int(k)), len(distances))
        local = np.argpartition(distances, requested - 1)[:requested]
        cutoff = float(np.max(distances[local]))
        local = np.flatnonzero(distances <= cutoff + 1e-7)
        if len(local) > 256:
            local = local[np.argsort(distances[local])[:256]]
        idx = candidate_idx[local]
        d = distances[local]
        weights = 1.0 / (0.035 + d)
        weights /= max(1e-9, float(weights.sum()))
        output = (self.y[idx] * weights[:, None]).sum(axis=0)
        proximity = math.exp(-1.10 * float(np.mean(d)))
        agreement = 1.0 - min(1.0, float(np.mean(np.std(self.y[idx], axis=0))))
        confidence = float(np.clip(proximity * (0.45 + 0.55 * agreement), 0.0, 1.0))
        return ImitationPrediction(
            mouse_dx=int(np.clip(output[0] * self.max_mouse_step, -self.max_mouse_step, self.max_mouse_step)),
            mouse_dy=int(np.clip(output[1] * self.max_mouse_step, -self.max_mouse_step, self.max_mouse_step)),
            attack_probability=float(np.clip(output[2], 0.0, 1.0)),
            throw_probability=float(np.clip(output[3], 0.0, 1.0)),
            jump_probability=float(np.clip(output[4], 0.0, 1.0)),
            forward_probability=float(np.clip(output[5], 0.0, 1.0)),
            backward_probability=float(np.clip(output[6], 0.0, 1.0)),
            left_probability=float(np.clip(output[7], 0.0, 1.0)),
            right_probability=float(np.clip(output[8], 0.0, 1.0)),
            confidence=confidence,
            neighbours=int(len(idx)),
            weapon_mode=mode,
        )

    def clear(self) -> None:
        for path in (self.model_path, self.meta_path):
            path.unlink(missing_ok=True)
        self.x = self.y = self.mean = self.scale = self.modes = None
        self.stats = DemonstrationStats()


class ImitationLearningSystem:
    def __init__(self, config, foreground_guard: Callable[[], bool] | None = None) -> None:
        self.config = config
        lc = config.learning
        self.model = ImitationModel(lc.imitation_model_path, lc.imitation_meta_path, config.strategy.max_mouse_step_px)
        self.recorder = HighFrequencyTeacherRecorder(
            lc.demonstration_path,
            lc.teacher_input_event_path,
            lc.teacher_outcome_path,
            lc.teacher_session_path,
            FeatureEncoder.encode,
            sample_hz=lc.teacher_record_hz,
            max_world_age_ms=lc.teacher_max_world_age_ms,
            foreground_guard=foreground_guard,
        )
        self._correction_lock = threading.RLock()
        self._correction_state = CorrectionControlState.OFF
        self._last_human_activity_at = -1e9
        self._returning_since = -1e9
        self._takeover_callback: Callable[[HumanInputEvent], None] | None = None
        self.correction_recorder = DemonstrationRecorder(
            lc.correction_demonstration_path,
            max(8.0, lc.record_idle_hz),
            foreground_guard,
            activity_callback=self._on_correction_human_activity,
            native_human_only=bool(lc.correction_native_hook_enabled),
            mouse_activity_threshold_px=float(lc.correction_mouse_takeover_threshold_px),
            infer_visual_mouse=False,
        )
        self.last_prediction = ImitationPrediction()
        self.last_recorded = False
        self.last_ai_attack_at = -1e9
        self.last_ai_jump_at = -1e9
        self.last_generated_jump = False

    @property
    def recording(self) -> bool:
        return self.recorder.active

    @property
    def correction_recording(self) -> bool:
        return self.correction_recorder.active

    def set_takeover_callback(self, callback: Callable[[HumanInputEvent], None] | None) -> None:
        self._takeover_callback = callback

    def _on_correction_human_activity(self, event: HumanInputEvent) -> None:
        now = float(event.timestamp or time.perf_counter())
        with self._correction_lock:
            if not self.correction_recorder.active:
                return
            self._correction_state = CorrectionControlState.HUMAN_TAKEOVER
            self._last_human_activity_at = now
            self._returning_since = -1e9
        callback = self._takeover_callback
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass

    def correction_control_state(self, now: float | None = None) -> CorrectionControlState:
        if not self.correction_recorder.active:
            return CorrectionControlState.OFF
        now = time.perf_counter() if now is None else float(now)
        idle_seconds = max(0.20, float(self.config.learning.correction_takeover_idle_seconds))
        return_delay = max(0.0, float(self.config.learning.correction_return_delay_seconds))
        with self._correction_lock:
            state = self._correction_state
            if state == CorrectionControlState.HUMAN_TAKEOVER:
                if self.correction_recorder.held_human_keys:
                    self._last_human_activity_at = now
                elif now - self._last_human_activity_at >= idle_seconds:
                    self._correction_state = CorrectionControlState.RETURNING_TO_BOT
                    self._returning_since = now
            elif state == CorrectionControlState.RETURNING_TO_BOT:
                if now - self._returning_since >= return_delay:
                    self._correction_state = CorrectionControlState.BOT_CONTROL
                    self._returning_since = -1e9
            return self._correction_state

    def correction_status(self, now: float | None = None) -> tuple[CorrectionControlState, float]:
        now = time.perf_counter() if now is None else float(now)
        state = self.correction_control_state(now)
        remaining = 0.0
        with self._correction_lock:
            if state == CorrectionControlState.HUMAN_TAKEOVER:
                remaining = max(
                    0.0,
                    float(self.config.learning.correction_takeover_idle_seconds)
                    - (now - self._last_human_activity_at),
                )
            elif state == CorrectionControlState.RETURNING_TO_BOT:
                remaining = max(
                    0.0,
                    float(self.config.learning.correction_return_delay_seconds)
                    - (now - self._returning_since),
                )
        return state, remaining

    def bot_control_allowed(self, now: float | None = None) -> bool:
        return self.correction_control_state(now) in {
            CorrectionControlState.OFF,
            CorrectionControlState.BOT_CONTROL,
        }

    def mark_bot_input_window(self, seconds: float | None = None) -> None:
        # Exact injected-event filtering is used on Windows. This grace window protects the pynput
        # fallback without suppressing native physical input.
        if seconds is None:
            seconds = max(0.02, float(self.config.learning.correction_fallback_injected_grace_ms) / 1000.0)
        self.correction_recorder.suppress_fallback_events(float(seconds))

    def start_recording(self) -> None:
        self.recorder.start()

    def record(self, world: WorldState) -> bool:
        self.last_recorded = self.recorder.record_world(world)
        return self.last_recorded

    def start_correction(self) -> None:
        with self._correction_lock:
            self._correction_state = CorrectionControlState.BOT_CONTROL
            self._last_human_activity_at = -1e9
            self._returning_since = -1e9
        try:
            self.correction_recorder.start()
        except Exception:
            with self._correction_lock:
                self._correction_state = CorrectionControlState.OFF
            raise

    def record_correction(self, world: WorldState, proposed_plan: ActionPlan) -> bool:
        state = self.correction_control_state()
        return self.correction_recorder.record_world(
            world,
            proposed_plan=proposed_plan,
            control_state=state.value,
        )

    def stop_correction(self) -> int:
        samples = self.correction_recorder.stop()
        with self._correction_lock:
            self._correction_state = CorrectionControlState.OFF
            self._last_human_activity_at = -1e9
            self._returning_since = -1e9
        return samples

    def stop_recording(self, train: bool = True) -> DemonstrationStats:
        self.recorder.stop()
        if train and self.config.learning.auto_train_on_teacher_stop:
            return self.train()
        return self.model.stats

    def train(self) -> DemonstrationStats:
        self.model.max_mouse_step = max(20, int(self.config.strategy.max_mouse_step_px))
        return self.model.train(
            self.config.learning.demonstration_path,
            self.config.learning.max_demonstration_samples,
            correction_path=self.config.learning.correction_demonstration_path,
            outcome_path=self.config.learning.teacher_outcome_path,
        )

    def clear(self, include_demonstrations: bool = True) -> None:
        self.recorder.stop()
        self.stop_correction()
        self.model.clear()
        if include_demonstrations:
            for path in (
                self.config.learning.demonstration_path,
                self.config.learning.teacher_input_event_path,
                self.config.learning.teacher_outcome_path,
                self.config.learning.teacher_session_path,
            ):
                Path(path).unlink(missing_ok=True)

    def annotate_teacher_outcome(self, kind: str, confidence: float = 1.0, metadata: dict | None = None) -> None:
        if self.recorder.active:
            self.recorder.annotate_outcome(kind, confidence=confidence, metadata=metadata)

    def assist(self, world: WorldState, plan: ActionPlan) -> ActionPlan:
        lc = self.config.learning
        self.last_generated_jump = False
        if not lc.imitation_enabled or not self.model.ready:
            self.last_prediction = ImitationPrediction()
            return plan
        pred = self.model.predict(world, lc.imitation_k)
        self.last_prediction = pred
        if pred.confidence < lc.imitation_min_confidence:
            return plan

        has_live = bool(world.enemies)
        prompt_live = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold
        terminal = (
            world.death_confidence >= float(self.config.vision.death_template_threshold)
            or world.level_complete_confidence >= float(self.config.vision.level_complete_template_threshold)
            or world.transition_state != "none"
        )
        if terminal:
            return plan

        blend = float(np.clip(lc.imitation_blend, 0.0, 1.0))
        if has_live and prompt_live and abs(pred.mouse_dx) + abs(pred.mouse_dy) >= 2:
            plan.mouse_dx = int(round(plan.mouse_dx * (1.0 - blend) + pred.mouse_dx * blend))
            plan.mouse_dy = int(round(plan.mouse_dy * (1.0 - blend) + pred.mouse_dy * blend))

        attack_ready = (
            has_live and prompt_live
            and pred.attack_probability >= lc.imitation_attack_threshold
            and world.timestamp - self.last_ai_attack_at >= max(0.12, self.config.strategy.attack_cooldown_ms / 1000.0)
        )
        if attack_ready and plan.state in (BrainState.WAITING, BrainState.AIMING, BrainState.ATTACKING):
            plan.left_click = True
            plan.state = BrainState.ATTACKING
            plan.target = min(world.enemies, key=lambda e: math.dist(e.aim_point, world.center)).aim_point
            self.last_ai_attack_at = world.timestamp
            plan.reason = f"{plan.reason} | imitation attack {pred.attack_probability:.2f}/{pred.weapon_mode}"

        throw_ready = (
            has_live and prompt_live
            and pred.throw_probability >= float(lc.imitation_throw_threshold)
            and world.held_weapon_kind in {"melee", "firearm"}
            and world.held_weapon_kind != "empty_firearm"
            and not plan.left_click
        )
        if throw_ready and plan.state not in {BrainState.RESTARTING, BrainState.LEVEL_COMPLETE}:
            plan.right_click = True
            plan.state = BrainState.ATTACKING
            plan.target = min(world.enemies, key=lambda e: math.dist(e.aim_point, world.center)).aim_point
            plan.reason = f"{plan.reason} | imitation throw {pred.throw_probability:.2f}/{pred.weapon_mode}"

        # Movement is learned from exact 60 Hz key holds. It may augment only a passive/navigation
        # plan; it never overrides a rule-based dodge, pickup, active attack or recovery maneuver.
        movement_allowed = (
            pred.confidence >= float(lc.imitation_movement_min_confidence)
            and plan.state in {BrainState.WAITING, BrainState.EXPLORING, BrainState.LISTENING, BrainState.AIMING}
            and not plan.left_click and not plan.right_click
            and not plan.combo_pulse_keys
            and not any(float(t.threat) >= 0.72 for t in world.threats)
        )
        if movement_allowed:
            movement = [
                (pred.forward_probability, self.config.controls.forward, "forward"),
                (pred.backward_probability, self.config.controls.backward, "backward"),
                (pred.left_probability, self.config.controls.left, "left"),
                (pred.right_probability, self.config.controls.right, "right"),
            ]
            movement.sort(reverse=True, key=lambda row: row[0])
            threshold = float(lc.imitation_movement_threshold)
            chosen = [row for row in movement[:2] if row[0] >= threshold]
            # Opposite directions cancel; a diagonal (W+A etc.) is preserved.
            keys = [row[1] for row in chosen]
            if self.config.controls.forward in keys and self.config.controls.backward in keys:
                keys = keys[:1]
            if self.config.controls.left in keys and self.config.controls.right in keys:
                keys = keys[:1]
            if keys:
                pulse_ms = max(35, min(220, int(lc.imitation_key_pulse_ms)))
                existing = {str(p.key).lower() for p in plan.key_pulses}
                for key in keys:
                    if str(key).lower() not in existing:
                        plan.key_pulses.append(KeyPulse(key, pulse_ms))
                plan.reason = (
                    f"{plan.reason} | imitation move "
                    + "+".join(row[2] for row in chosen if row[1] in keys)
                    + f" conf {pred.confidence:.2f}"
                )

        if pred.jump_probability >= lc.imitation_jump_threshold:
            no_immediate_threat = not any(float(t.threat) >= 0.78 for t in world.threats)
            jump_cooldown = max(0.22, self.config.strategy.corner_jump_interval_ms / 1000.0)
            can_jump = (
                no_immediate_threat
                and plan.state not in {BrainState.RESTARTING, BrainState.LEVEL_COMPLETE, BrainState.PICKING_UP}
                and world.timestamp - self.last_ai_jump_at >= jump_cooldown
            )
            if can_jump:
                pulse_ms = max(25, min(180, int(lc.imitation_key_pulse_ms)))
                if not any(str(p.key).lower() == str(self.config.controls.jump).lower() for p in plan.key_pulses):
                    plan.key_pulses.append(KeyPulse(self.config.controls.jump, pulse_ms))
                self.last_ai_jump_at = world.timestamp
                self.last_generated_jump = True
                plan.reason = f"{plan.reason} | imitation jump {pred.jump_probability:.2f}"
        return plan

