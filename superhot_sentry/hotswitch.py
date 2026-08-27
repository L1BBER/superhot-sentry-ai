from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from .campaign import CampaignPhase, CampaignSnapshot
from .config import AppConfig
from .models import ActionPlan, Blob, BrainState, WorldState


class HotswitchState(str, Enum):
    LOCKED = "locked"
    SEARCHING = "searching"
    READY = "ready"
    AIMING = "aiming"
    ACTIVATING = "activating"
    TRANSITION = "transition"
    RECHARGING = "recharging"
    CORE_UPLOAD = "core_upload"
    GAZE_MODE = "gaze_mode"


@dataclass(slots=True)
class HotswitchStatus:
    state: HotswitchState = HotswitchState.LOCKED
    confidence: float = 0.0
    cooldown_estimate_seconds: float = 5.0
    cooldown_remaining_seconds: float = 0.0
    target_track_id: int = 0
    target_kind: str = "none"
    activations: int = 0
    successful_switches: int = 0
    failed_switches: int = 0
    last_activation_at: float = -1e9
    last_success_at: float = -1e9
    last_failure_at: float = -1e9
    event_id: str = ""


class HotswitchController:
    """Closed-loop controller for the original SUPERHOT E-key body switch."""

    def __init__(self, config: AppConfig, logger=None) -> None:
        self.config = config
        self.log = logger
        self.path = Path(config.campaign.hotswitch_state_path)
        self.event_log_path = Path(config.campaign.hotswitch_log_path)
        self.status = HotswitchStatus(cooldown_estimate_seconds=float(config.campaign.hotswitch_initial_cooldown_seconds))
        self._pending_target_point: tuple[float, float] | None = None
        self._pending_target_track = 0
        self._pending_since = -1e9
        self._pending_executed = False
        self._previous_prompt = 0.0
        self._previous_enemy_ids: set[int] = set()
        self._previous_scene_change = 0.0
        self._observed_cooldowns: list[float] = []
        self._cooldown_recorded_for_success_at = -1e9
        self._event_counter = 0
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.status.cooldown_estimate_seconds = float(raw.get("cooldown_estimate_seconds", self.status.cooldown_estimate_seconds))
        self.status.activations = int(raw.get("activations", 0) or 0)
        self.status.successful_switches = int(raw.get("successful_switches", 0) or 0)
        self.status.failed_switches = int(raw.get("failed_switches", 0) or 0)
        # perf_counter values are process-local and cannot be restored after a restart.
        self.status.last_success_at = -1e9
        self._observed_cooldowns = [float(v) for v in raw.get("observed_cooldowns", [])[-20:] if float(v) > 0]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self.status)
        payload["state"] = self.status.state.value
        payload["observed_cooldowns"] = self._observed_cooldowns[-20:]
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(self.path)
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except Exception:
                pass

    def _emit(self, kind: str, now: float) -> None:
        self._event_counter += 1
        self.status.event_id = f"hotswitch-{kind}-{int(now * 1000)}-{self._event_counter}"
        payload = {
            "epoch": time.time(),
            "event_id": self.status.event_id,
            "event": kind,
            "state": self.status.state.value,
            "target_track_id": self.status.target_track_id,
            "target_kind": self.status.target_kind,
            "activations": self.status.activations,
            "successful_switches": self.status.successful_switches,
            "failed_switches": self.status.failed_switches,
            "cooldown_estimate_seconds": self.status.cooldown_estimate_seconds,
        }
        try:
            self.event_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _success(self, now: float) -> None:
        self.status.state = HotswitchState.RECHARGING
        self.status.confidence = 0.95
        self.status.successful_switches += 1
        self.status.last_success_at = now
        self._pending_target_point = None
        self._pending_target_track = 0
        self._pending_executed = False
        self._emit("success", now)
        self._save()

    def _failure(self, now: float) -> None:
        self.status.state = HotswitchState.SEARCHING
        self.status.confidence = 0.35
        self.status.failed_switches += 1
        self.status.last_failure_at = now
        self._pending_target_point = None
        self._pending_target_track = 0
        self._pending_executed = False
        self._emit("failed", now)
        self._save()

    def observe(self, world: WorldState, campaign: CampaignSnapshot) -> HotswitchStatus:
        now = float(world.timestamp)
        unlocked = bool(campaign.hotswitch_unlocked)
        prompt_ready = world.hotswitch_prompt_score >= float(self.config.vision.hotswitch_prompt_threshold)
        current_enemy_ids = {int(e.track_id) for e in world.enemies if int(e.track_id) > 0}

        if not unlocked:
            self.status.state = HotswitchState.LOCKED
            self.status.confidence = 1.0
        elif campaign.phase == CampaignPhase.CORE_UPLOAD:
            self.status.state = HotswitchState.CORE_UPLOAD
            self.status.confidence = max(self.status.confidence, campaign.confidence)
        elif campaign.phase == CampaignPhase.CORE_GAZE:
            self.status.state = HotswitchState.GAZE_MODE
            self.status.confidence = max(self.status.confidence, campaign.confidence)
        elif self._pending_executed:
            elapsed = now - self._pending_since
            target_disappeared = bool(self._pending_target_track and self._pending_target_track not in current_enemy_ids)
            large_scene_change = world.scene_change_score >= float(self.config.campaign.hotswitch_success_scene_change)
            prompt_dropped = self._previous_prompt >= float(self.config.vision.hotswitch_prompt_threshold) and not prompt_ready
            core_entered = campaign.phase == CampaignPhase.CORE_UPLOAD
            if core_entered or large_scene_change or (elapsed >= 0.14 and target_disappeared and prompt_dropped):
                self._success(now)
            elif elapsed >= float(self.config.campaign.hotswitch_activation_timeout_seconds):
                self._failure(now)
            else:
                self.status.state = HotswitchState.TRANSITION
                self.status.confidence = min(0.92, 0.55 + elapsed * 0.18)
        elif prompt_ready:
            if (
                self.status.last_success_at > -1e8
                and self._cooldown_recorded_for_success_at != self.status.last_success_at
            ):
                observed = now - self.status.last_success_at
                if observed >= float(self.config.campaign.hotswitch_min_observed_cooldown_seconds):
                    self._observed_cooldowns.append(observed)
                    self._observed_cooldowns = self._observed_cooldowns[-20:]
                    median = float(np.median(np.asarray(self._observed_cooldowns, dtype=np.float32)))
                    self.status.cooldown_estimate_seconds = float(np.clip(median, 1.0, 20.0))
                    self._cooldown_recorded_for_success_at = self.status.last_success_at
                    self._save()
            self.status.state = HotswitchState.READY
            self.status.confidence = max(0.72, float(world.hotswitch_prompt_score))
        else:
            elapsed = now - self.status.last_success_at
            remaining = max(0.0, self.status.cooldown_estimate_seconds - elapsed) if self.status.last_success_at > -1e8 else 0.0
            self.status.cooldown_remaining_seconds = remaining
            self.status.state = HotswitchState.RECHARGING if self.status.last_success_at > -1e8 and remaining > 0 else HotswitchState.SEARCHING
            self.status.confidence = 0.62 if self.status.state == HotswitchState.RECHARGING else 0.42

        if self.status.last_success_at > -1e8:
            self.status.cooldown_remaining_seconds = max(0.0, self.status.cooldown_estimate_seconds - (now - self.status.last_success_at))
        else:
            self.status.cooldown_remaining_seconds = 0.0
        self.status.target_track_id = int(self._pending_target_track)
        self._annotate(world)
        self._previous_prompt = float(world.hotswitch_prompt_score)
        self._previous_enemy_ids = current_enemy_ids
        self._previous_scene_change = float(world.scene_change_score)
        return self.status

    def _annotate(self, world: WorldState) -> None:
        s = self.status
        world.hotswitch_state = s.state.value
        world.hotswitch_confidence = s.confidence
        world.hotswitch_cooldown_estimate_seconds = s.cooldown_estimate_seconds
        world.hotswitch_cooldown_remaining_seconds = s.cooldown_remaining_seconds
        world.hotswitch_target_track_id = s.target_track_id
        world.hotswitch_target_kind = s.target_kind
        world.hotswitch_activations = s.activations
        world.hotswitch_successes = s.successful_switches
        world.hotswitch_failures = s.failed_switches
        world.hotswitch_event_id = s.event_id

    def _enemy_score(self, enemy: Blob, world: WorldState) -> float:
        cx, cy = world.center
        x, y = enemy.aim_point
        diag = max(1.0, math.hypot(world.frame_width, world.frame_height))
        center = max(0.0, 1.0 - math.dist((x, y), (cx, cy)) / (diag * 0.55))
        edge_margin = min(x / max(1.0, world.frame_width), (world.frame_width - x) / max(1.0, world.frame_width), y / max(1.0, world.frame_height), (world.frame_height - y) / max(1.0, world.frame_height))
        safe_edge = min(1.0, max(0.0, edge_margin / 0.12))
        nearby_bullets = sum(1 for b in world.bullets if math.dist(b.point, enemy.center) < diag * 0.14)
        bullet_safety = max(0.0, 1.0 - nearby_bullets * 0.30)
        # Switching disarms the target, so a dangerous armed enemy can be a valuable escape target,
        # but avoid half-spawned/edge bodies which can place the player outside usable geometry.
        return (
            0.28 * float(enemy.live_probability)
            + 0.20 * float(enemy.confidence)
            + 0.18 * safe_edge
            + 0.14 * center
            + 0.12 * bullet_safety
            + 0.08 * min(1.0, float(enemy.threat_score))
        )

    def _select_enemy(self, world: WorldState) -> Blob | None:
        candidates = [e for e in world.enemies if e.live_probability >= 0.38 and e.confidence >= 0.32]
        if not candidates:
            return None
        return max(candidates, key=lambda e: self._enemy_score(e, world))

    def _aim(self, target: tuple[float, float], world: WorldState) -> tuple[int, int, bool]:
        dx_raw = (target[0] - world.center[0]) * float(self.config.strategy.aim_gain_x)
        dy_raw = (target[1] - world.center[1]) * float(self.config.strategy.aim_gain_y)
        if bool(self.config.strategy.invert_y):
            dy_raw = -dy_raw
        max_step = max(20, int(self.config.strategy.max_mouse_step_px))
        dx = int(np.clip(dx_raw, -max_step, max_step))
        dy = int(np.clip(dy_raw, -max_step, max_step))
        tolerance = max(12, int(self.config.campaign.hotswitch_aim_tolerance_px))
        aligned = abs(target[0] - world.center[0]) <= tolerance and abs(target[1] - world.center[1]) <= tolerance
        return dx, dy, aligned

    def plan(self, world: WorldState, campaign: CampaignSnapshot) -> ActionPlan | None:
        if not bool(self.config.campaign.hotswitch_enabled):
            return None
        if world.transition_state in {"glitch", "classifying", "death"} or world.death_confidence >= float(self.config.vision.death_template_threshold):
            return None
        if self.status.state in {HotswitchState.LOCKED, HotswitchState.ACTIVATING, HotswitchState.TRANSITION, HotswitchState.CORE_UPLOAD, HotswitchState.GAZE_MODE}:
            return None
        if float(world.timestamp) - self.status.last_failure_at < float(self.config.campaign.hotswitch_failure_retry_seconds):
            return None

        target_point: tuple[float, float] | None = None
        target_track = 0
        target_kind = "none"
        mandatory = False

        if campaign.phase == CampaignPhase.CORE_APPROACH and campaign.core_score >= float(self.config.campaign.core_score_threshold):
            target_point = (campaign.core_center_x, campaign.core_center_y)
            target_kind = "core"
            mandatory = True
        elif campaign.phase == CampaignPhase.HOTSWITCH_TUTORIAL:
            target = self._select_enemy(world)
            if target is not None:
                target_point = target.aim_point
                target_track = int(target.track_id)
                target_kind = "enemy"
                mandatory = True
        estimated_ready = (
            self.status.state == HotswitchState.READY
            or self.status.last_success_at <= -1e8
            or self.status.cooldown_remaining_seconds <= 0.0
        )
        if target_point is None and (
            campaign.hotswitch_unlocked
            and world.projectile_imminent
            and world.projectile_time_to_impact <= float(self.config.campaign.hotswitch_emergency_tti_seconds)
            and estimated_ready
        ):
            target = self._select_enemy(world)
            if target is not None:
                target_point = target.aim_point
                target_track = int(target.track_id)
                target_kind = "enemy_escape"
        if (
            target_point is None
            and campaign.phase == CampaignPhase.CORE_COMBAT
            and estimated_ready
            and campaign.core_score >= float(self.config.campaign.core_score_threshold)
        ):
            target_point = (campaign.core_center_x, campaign.core_center_y)
            target_kind = "core"
            mandatory = True

        if target_point is None:
            return None
        dx, dy, aligned = self._aim(target_point, world)
        prompt_ready = world.hotswitch_prompt_score >= float(self.config.vision.hotswitch_prompt_threshold)
        core_ready = target_kind == "core" and campaign.core_score >= float(self.config.campaign.core_activation_score)
        can_activate = aligned and (prompt_ready or core_ready) and (self.status.state == HotswitchState.READY or mandatory)
        # ACTIVATING is entered only after InputController confirms that E was sent.  Otherwise a
        # foreground/focus failure would leave the controller permanently stuck in ACTIVATING.
        self.status.state = HotswitchState.AIMING if not can_activate else HotswitchState.READY
        self.status.target_track_id = target_track
        self.status.target_kind = target_kind
        self.status.confidence = max(self.status.confidence, campaign.confidence if mandatory else world.hotswitch_prompt_score)
        self._annotate(world)
        if can_activate:
            return ActionPlan(
                BrainState.HOTSWITCHING,
                f"HOTSWITCH {target_kind}: aligned, E activation",
                key_taps=[self.config.controls.hotswitch],
                target=target_point,
                sleep_after_ms=max(0, int(self.config.campaign.hotswitch_post_activation_freeze_ms)),
            )
        return ActionPlan(
            BrainState.HOTSWITCHING,
            f"HOTSWITCH {target_kind}: acquire target #{target_track or 'core'}",
            mouse_dx=dx,
            mouse_dy=dy,
            target=target_point,
        )

    def report_executed(self, plan: ActionPlan, world: WorldState) -> None:
        if plan.state != BrainState.HOTSWITCHING:
            return
        if self.config.controls.hotswitch not in [str(k).lower() for k in plan.key_taps]:
            return
        now = float(world.timestamp)
        self.status.state = HotswitchState.ACTIVATING
        self.status.activations += 1
        self.status.last_activation_at = now
        self._pending_since = now
        self._pending_target_point = plan.target
        self._pending_target_track = int(self.status.target_track_id)
        self._pending_executed = True
        self._emit("activation", now)
        self._save()
