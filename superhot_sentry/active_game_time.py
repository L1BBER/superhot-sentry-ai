from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import ActionPlan, BrainState, WorldState


@dataclass(slots=True)
class ActiveGameTimeSnapshot:
    active_seconds: float = 0.0
    delta_seconds: float = 0.0
    activity_rate: float = 0.0
    command_rate: float = 0.0
    visual_rate: float = 0.0
    idle_rate: float = 0.0
    source: str = "idle"
    level_id: str = "unknown"
    episode_index: int = 0
    updated_at: float = 0.0


class ActiveGameTimeTracker:
    """Estimate SUPERHOT's action-driven in-game time independently from wall-clock time.

    The game does not expose its internal time scale to a screen-only agent. This tracker therefore
    fuses two observable signals:

    * commanded player activity (translation, jump, mouse motion, attacks and Hotswitch), and
    * visible world progression (scene motion, projectile/enemy motion and translational parallax).

    It deliberately keeps a small idle baseline because the original game is extremely slow rather
    than mathematically frozen while the player is still. Duplicate annotations of the same frame are
    idempotent, which is important because the engine annotates WorldState both before and after
    campaign/level processing.
    """

    TERMINAL_STATES = {"death", "level_complete", "restarting"}
    PAUSED_PHASES = {
        "chat", "password_input", "system_menu", "forced_quit", "relaunch_required",
        "level_transition", "level_intro",
    }

    def __init__(self, config) -> None:
        lc = config.learning
        self.enabled = bool(lc.active_game_time_enabled)
        self.path = Path(lc.active_game_time_state_path)
        self.log_path = Path(lc.active_game_time_log_path)
        self.target_seconds = max(5.0, float(lc.active_game_time_target_seconds))
        self.idle_rate = max(0.0, min(0.25, float(lc.active_game_time_idle_rate)))
        self.translation_rate = max(0.0, min(1.0, float(lc.active_game_time_translation_rate)))
        self.mouse_full_speed_px_s = max(50.0, float(lc.active_game_time_mouse_full_speed_px_s))
        self.attack_rate = max(0.0, min(1.0, float(lc.active_game_time_attack_rate)))
        self.attack_pulse_seconds = max(0.02, float(lc.active_game_time_attack_pulse_seconds))
        self.visual_motion_gain = max(0.0, float(lc.active_game_time_visual_motion_gain))
        self.visual_progress_gain = max(0.0, float(lc.active_game_time_visual_progress_gain))
        self.max_sample_seconds = max(0.02, float(lc.active_game_time_max_sample_seconds))
        self.save_interval_seconds = max(0.25, float(lc.active_game_time_save_interval_seconds))
        self.snapshot = ActiveGameTimeSnapshot(updated_at=time.perf_counter())
        self._last_timestamp = 0.0
        self._last_saved_at = 0.0
        self._command_rate = 0.0
        self._command_until = -1e9
        self._command_source = "idle"
        self._load()

    @staticmethod
    def _level_id(world: WorldState | None) -> str:
        if world is None:
            return "unknown"
        level_id = str(getattr(world, "level_identity_id", "unknown") or "unknown")
        if level_id.lower() == "unknown":
            level_id = str(getattr(world, "campaign_level_id", "unknown") or "unknown")
        return level_id

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            current = raw.get("current_episode") or {}
            self.snapshot.active_seconds = max(0.0, float(current.get("active_seconds", 0.0)))
            self.snapshot.activity_rate = max(0.0, min(1.0, float(current.get("activity_rate", 0.0))))
            self.snapshot.level_id = str(current.get("level_id", "unknown"))
            self.snapshot.episode_index = max(0, int(raw.get("episode_index", 0)))
        except Exception:
            pass

    def _append_log(self, event: str, **extra) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "event": str(event),
                "timestamp": time.time(),
                **asdict(self.snapshot),
                **extra,
            }
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def save(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "objective": "estimate_action_driven_superhot_time",
            "target_seconds": self.target_seconds,
            "episode_index": self.snapshot.episode_index,
            "current_episode": {
                "active_seconds": self.snapshot.active_seconds,
                "activity_rate": self.snapshot.activity_rate,
                "source": self.snapshot.source,
                "level_id": self.snapshot.level_id,
            },
            "estimator": {
                "idle_rate": self.idle_rate,
                "translation_rate": self.translation_rate,
                "mouse_full_speed_px_s": self.mouse_full_speed_px_s,
                "attack_rate": self.attack_rate,
                "visual_motion_gain": self.visual_motion_gain,
                "visual_progress_gain": self.visual_progress_gain,
            },
            "saved_at": time.time(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        self._last_saved_at = time.perf_counter()

    def reset_episode(self, reason: str, *, level_id: str = "unknown", keep_index: bool = False) -> None:
        previous = float(self.snapshot.active_seconds)
        if not keep_index:
            self.snapshot.episode_index += 1
        self.snapshot.active_seconds = 0.0
        self.snapshot.delta_seconds = 0.0
        self.snapshot.activity_rate = 0.0
        self.snapshot.command_rate = 0.0
        self.snapshot.visual_rate = 0.0
        self.snapshot.source = "reset"
        self.snapshot.level_id = str(level_id or "unknown")
        self.snapshot.updated_at = time.perf_counter()
        self._last_timestamp = 0.0
        self._command_rate = 0.0
        self._command_until = -1e9
        self._command_source = "idle"
        self._append_log("episode_reset", reason=str(reason), previous_active_seconds=previous)
        self.save()

    def report_plan(self, plan: ActionPlan, executed: bool, now: float | None = None) -> None:
        if not self.enabled or not executed:
            return
        now = time.perf_counter() if now is None else float(now)
        keys = {str(k).lower() for k in plan.key_taps}
        keys.update(str(k).lower() for k in plan.hold_keys)
        keys.update(str(k.key).lower() for k in plan.key_pulses)
        keys.update(str(k).lower() for k in plan.combo_pulse_keys)

        translation_keys = {"w", "a", "s", "d", "up", "down", "left", "right"}
        translation = bool(keys.intersection(translation_keys))
        jump = "space" in keys
        hotswitch = plan.state == BrainState.HOTSWITCHING or "e" in keys
        attack = bool(plan.left_click or plan.right_click)
        mouse_distance = math.hypot(float(plan.mouse_dx), float(plan.mouse_dy))

        rate = 0.0
        duration = 0.0
        source = "idle"
        if translation or jump:
            rate = self.translation_rate
            pulse_ms = max([int(p.milliseconds) for p in plan.key_pulses] + [int(plan.combo_pulse_ms or 0), 90])
            duration = max(duration, pulse_ms / 1000.0)
            source = "translation" if translation else "jump"
        if mouse_distance > 0.0:
            mouse_duration = max(0.12, mouse_distance / self.mouse_full_speed_px_s)
            mouse_rate = min(1.0, max(0.08, mouse_distance / max(1.0, self.mouse_full_speed_px_s * self.max_sample_seconds)))
            if mouse_rate >= rate:
                source = "camera"
            rate = max(rate, mouse_rate)
            duration = max(duration, mouse_duration)
        if attack:
            if self.attack_rate >= rate:
                source = "attack"
            rate = max(rate, self.attack_rate)
            duration = max(duration, self.attack_pulse_seconds)
        if hotswitch:
            if 0.90 >= rate:
                source = "hotswitch"
            rate = max(rate, 0.90)
            duration = max(duration, 0.18)
        if plan.state in {BrainState.RESTARTING, BrainState.LEVEL_COMPLETE, BrainState.CAMPAIGN, BrainState.PAUSED}:
            rate = 0.0
            duration = 0.0
            source = "paused"

        if rate > 0.0:
            self._command_rate = max(self._command_rate if now < self._command_until else 0.0, rate)
            self._command_until = max(self._command_until, now + min(0.75, duration + 0.03))
            self._command_source = source

    def _visual_rate(self, world: WorldState) -> float:
        motion = max(0.0, float(getattr(world, "motion_fraction", 0.0)))
        progress = max(0.0, float(getattr(world, "forward_progress_score", 0.0)))
        enemy_motion = max((max(0.0, float(enemy.motion_score)) for enemy in world.enemies), default=0.0)
        projectile_motion = 0.0
        if world.bullets:
            projectile_motion = min(1.0, max(math.hypot(float(b.vx), float(b.vy)) for b in world.bullets) / 900.0)
        return min(
            1.0,
            max(
                motion * self.visual_motion_gain,
                progress * self.visual_progress_gain,
                enemy_motion * 0.55,
                projectile_motion * 0.70,
            ),
        )

    @staticmethod
    def _paused(world: WorldState) -> bool:
        transition = str(getattr(world, "transition_state", "none") or "none").lower()
        phase = str(getattr(world, "campaign_phase", "combat") or "combat").lower()
        return (
            transition in ActiveGameTimeTracker.TERMINAL_STATES
            or phase in ActiveGameTimeTracker.PAUSED_PHASES
            or float(getattr(world, "death_confidence", 0.0)) >= 0.70
            or float(getattr(world, "level_complete_confidence", 0.0)) >= 0.70
        )

    def observe(self, world: WorldState, now: float | None = None) -> ActiveGameTimeSnapshot:
        if not self.enabled:
            return self.snapshot
        timestamp = float(world.timestamp if now is None else now)
        level_id = self._level_id(world)
        if self.snapshot.level_id in {"", "unknown", "UNIDENTIFIED"} and level_id not in {"", "unknown", "UNIDENTIFIED"}:
            self.snapshot.level_id = level_id
        elif level_id not in {"", "unknown", "UNIDENTIFIED"}:
            self.snapshot.level_id = level_id

        if self._last_timestamp <= 0.0:
            self._last_timestamp = timestamp
            self.snapshot.delta_seconds = 0.0
            self.snapshot.updated_at = timestamp
            self.annotate(world)
            return self.snapshot

        raw_dt = timestamp - self._last_timestamp
        if raw_dt <= 0.0:
            self.snapshot.delta_seconds = 0.0
            self.annotate(world)
            return self.snapshot
        dt = min(self.max_sample_seconds, raw_dt)
        self._last_timestamp = timestamp

        command_rate = self._command_rate if timestamp <= self._command_until else 0.0
        if command_rate <= 0.0:
            self._command_rate = 0.0
            self._command_source = "idle"
        visual_rate = self._visual_rate(world)
        paused = self._paused(world)
        baseline = 0.0 if paused else self.idle_rate
        activity = 0.0 if paused else min(1.0, max(baseline, command_rate, visual_rate))
        delta = dt * activity
        self.snapshot.active_seconds += delta
        self.snapshot.delta_seconds = delta
        self.snapshot.command_rate = command_rate
        self.snapshot.visual_rate = visual_rate
        self.snapshot.idle_rate = baseline
        # Smooth only telemetry; accounting above uses the unsmoothed conservative maximum.
        self.snapshot.activity_rate = 0.72 * self.snapshot.activity_rate + 0.28 * activity
        if paused:
            source = "paused"
        elif command_rate >= max(visual_rate, baseline) and command_rate > 0.0:
            source = self._command_source
        elif visual_rate >= max(command_rate, baseline) and visual_rate > baseline:
            source = "visual"
        else:
            source = "idle"
        self.snapshot.source = source
        self.snapshot.updated_at = timestamp
        self.annotate(world)

        now_perf = time.perf_counter()
        if now_perf - self._last_saved_at >= self.save_interval_seconds:
            self.save()
        return self.snapshot

    def annotate(self, world: WorldState) -> None:
        world.active_game_elapsed_seconds = float(self.snapshot.active_seconds)
        world.active_game_delta_seconds = float(self.snapshot.delta_seconds)
        world.active_game_activity_rate = float(self.snapshot.activity_rate)
        world.active_game_command_rate = float(self.snapshot.command_rate)
        world.active_game_visual_rate = float(self.snapshot.visual_rate)
        world.active_game_target_seconds = float(self.target_seconds)
        world.active_game_pace = min(2.0, self.snapshot.active_seconds / max(1.0, self.target_seconds))
        world.active_game_source = str(self.snapshot.source)

    def terminal(self, reason: str, world: WorldState | None = None) -> float:
        active = float(self.snapshot.active_seconds)
        self._append_log(
            "terminal",
            reason=str(reason),
            active_seconds=active,
            level_id=self._level_id(world) if world is not None else self.snapshot.level_id,
        )
        self.save()
        return active
