from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from .config import AppConfig
from .models import ActionPlan, BrainState, BulletTrack, KeyPulse, WeaponKind, WeaponVariant, WorldState


class BulletInteractionMode(str, Enum):
    NONE = "none"
    SLICE = "slice"
    PARRY = "parry"
    COVER_LEFT = "cover_left"
    COVER_RIGHT = "cover_right"
    COVER_BACK = "cover_back"


@dataclass(slots=True)
class BulletInteractionDecision:
    mode: str = BulletInteractionMode.NONE.value
    confidence: float = 0.0
    bullet_track_id: int = 0
    tti_seconds: float = 99.0
    intercept_x: float = 0.0
    intercept_y: float = 0.0
    aim_error_px: float = 0.0
    cover_score: float = 0.0
    reason: str = "no suitable interaction"


@dataclass(slots=True)
class _PendingInteraction:
    mode: str
    bullet_track_id: int
    started_at: float
    initial_tti: float
    initial_threat: float
    event_id: str


class BulletInteractionPlanner:
    """Choose a weapon interaction or physical cover before falling back to dodge.

    The planner is deliberately conservative. A visually uncertain projectile or an interaction
    that cannot be aligned before impact returns ``None`` so the existing dodge override remains
    the final safety net. Katana slice is preferred, ordinary melee parry comes second, and local
    cover is used only when the scene detector sees a strong nearby barrier in the selected lane.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        strategy = config.strategy
        self.enabled = bool(strategy.bullet_interaction_enabled)
        self.state_path = Path(strategy.bullet_interaction_state_path)
        self.log_path = Path(strategy.bullet_interaction_log_path)
        self.pending: _PendingInteraction | None = None
        self.last_decision = BulletInteractionDecision()
        self.last_result = "none"
        self.total_attempts = 0
        self.total_successes = 0
        self.total_failures = 0
        self.slice_attempts = 0
        self.parry_attempts = 0
        self.cover_attempts = 0
        self.episode_id = 1
        self._last_action_at = -1e9
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.total_attempts = int(raw.get("total_attempts", 0))
        self.total_successes = int(raw.get("total_successes", 0))
        self.total_failures = int(raw.get("total_failures", 0))
        self.slice_attempts = int(raw.get("slice_attempts", 0))
        self.parry_attempts = int(raw.get("parry_attempts", 0))
        self.cover_attempts = int(raw.get("cover_attempts", 0))
        self.episode_id = max(1, int(raw.get("episode_id", 1)))

    def _save(self) -> None:
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "episode_id": self.episode_id,
            "total_attempts": self.total_attempts,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "slice_attempts": self.slice_attempts,
            "parry_attempts": self.parry_attempts,
            "cover_attempts": self.cover_attempts,
            "last_result": self.last_result,
            "last_decision": asdict(self.last_decision),
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log(self, event: str, now: float, **extra) -> None:
        payload = {
            "t": float(now),
            "event": str(event),
            "episode_id": self.episode_id,
            "last_result": self.last_result,
            "decision": asdict(self.last_decision),
            **extra,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._save()

    def reset_episode(self, reason: str, now: float) -> None:
        self.pending = None
        self.last_decision = BulletInteractionDecision(reason=f"reset: {reason}")
        self.last_result = "none"
        self.episode_id += 1
        self._last_action_at = -1e9
        self._log("episode_reset", now, reason=reason)

    @staticmethod
    def _weapon_kind(world: WorldState) -> WeaponKind:
        try:
            return WeaponKind(str(world.held_weapon_kind))
        except Exception:
            return WeaponKind.UNKNOWN

    @staticmethod
    def _weapon_variant(world: WorldState) -> WeaponVariant:
        try:
            return WeaponVariant(str(world.held_weapon_variant))
        except Exception:
            return WeaponVariant.UNKNOWN

    def _projected_intercept(self, threat: BulletTrack, world: WorldState) -> tuple[float, float]:
        # Aim somewhat ahead of the visible head, but never beyond the point where the projectile
        # should cross the player's plane. The asynchronous predictor stores velocity in px/s.
        lead = min(
            max(0.0, float(threat.time_to_impact)) * float(self.config.strategy.bullet_interaction_lead_fraction),
            float(self.config.strategy.bullet_interaction_max_lead_seconds),
        )
        x = float(threat.x) + float(threat.vx) * lead
        y = float(threat.y) + float(threat.vy) * lead
        margin = 8.0
        return (
            max(margin, min(float(world.frame_width) - margin, x)),
            max(margin, min(float(world.frame_height) - margin, y)),
        )

    def _cover_decision(self, world: WorldState, threat: BulletTrack) -> BulletInteractionDecision | None:
        if not bool(self.config.strategy.bullet_interaction_cover_enabled):
            return None
        tti = float(threat.time_to_impact)
        if tti < float(self.config.strategy.bullet_interaction_cover_min_tti_seconds):
            return None
        left = float(world.cover_left_score)
        right = float(world.cover_right_score)
        center = float(world.cover_center_score)
        minimum = float(self.config.strategy.bullet_interaction_cover_min_score)

        # Prefer the side opposite the bullet's lateral approach, but allow a substantially stronger
        # physical barrier on the other side to win. ``cover_back`` is a conservative last option
        # when a strong central barrier is already close and side lanes are poor.
        cx, _cy = world.center
        preferred = "left" if float(threat.x) >= cx else "right"
        utility_left = left + (0.10 if preferred == "left" else 0.0)
        utility_right = right + (0.10 if preferred == "right" else 0.0)
        choices = [(utility_left, BulletInteractionMode.COVER_LEFT), (utility_right, BulletInteractionMode.COVER_RIGHT)]
        if center >= minimum + 0.10 and max(left, right) < minimum:
            choices.append((center - 0.02, BulletInteractionMode.COVER_BACK))
        score, mode = max(choices, key=lambda item: item[0])
        if score < minimum:
            return None
        confidence = min(1.0, 0.55 * score + 0.25 * float(threat.trajectory_confidence) + 0.20 * min(1.0, tti / 0.8))
        return BulletInteractionDecision(
            mode=mode.value,
            confidence=confidence,
            bullet_track_id=int(threat.track_id),
            tti_seconds=tti,
            cover_score=float(score),
            reason=f"local barrier {mode.value} score {score:.2f}",
        )

    def decide(self, world: WorldState, threat: BulletTrack) -> BulletInteractionDecision:
        decision = BulletInteractionDecision(
            bullet_track_id=int(threat.track_id),
            tti_seconds=float(threat.time_to_impact),
            reason="interaction unavailable; keep dodge fallback",
        )
        if not self.enabled:
            self.last_decision = decision
            return decision
        if float(threat.trajectory_confidence) < float(self.config.strategy.bullet_interaction_min_trajectory_confidence):
            decision.reason = "projectile trajectory confidence too low"
            self.last_decision = decision
            return decision
        if float(threat.time_to_impact) <= 0.0 or float(threat.time_to_impact) >= 90.0:
            decision.reason = "projectile has no positive impact solution"
            self.last_decision = decision
            return decision
        if float(threat.closest_approach_px) > min(world.frame_width, world.frame_height) * float(self.config.strategy.bullet_interaction_max_closest_fraction):
            decision.reason = "projectile ray misses interaction radius"
            self.last_decision = decision
            return decision

        kind = self._weapon_kind(world)
        variant = self._weapon_variant(world)
        intercept_x, intercept_y = self._projected_intercept(threat, world)
        cx, cy = world.center
        aim_error = math.dist((cx, cy), (intercept_x, intercept_y))
        tti = float(threat.time_to_impact)
        weapon_ready = bool(world.weapon_attack_ready)
        min_tti = float(self.config.strategy.bullet_interaction_min_tti_seconds)

        if (
            bool(self.config.strategy.bullet_interaction_slice_enabled)
            and variant == WeaponVariant.KATANA
            and bool(world.weapon_can_slice_bullets)
            and weapon_ready
            and tti >= min_tti
        ):
            confidence = min(
                1.0,
                0.42 * float(threat.trajectory_confidence)
                + 0.28 * float(world.held_weapon_variant_confidence)
                + 0.20 * max(0.0, 1.0 - aim_error / max(1.0, float(self.config.strategy.bullet_interaction_max_aim_error_px)))
                + 0.10 * min(1.0, tti / 0.55),
            )
            decision = BulletInteractionDecision(
                mode=BulletInteractionMode.SLICE.value,
                confidence=confidence,
                bullet_track_id=int(threat.track_id),
                tti_seconds=tti,
                intercept_x=intercept_x,
                intercept_y=intercept_y,
                aim_error_px=aim_error,
                reason="katana can slice the predicted projectile path",
            )
            self.last_decision = decision
            return decision

        parry_variants = {WeaponVariant.PIPE, WeaponVariant.BASEBALL_BAT, WeaponVariant.KATANA}
        empty_shotgun_melee = variant == WeaponVariant.SHOTGUN and str(world.weapon_state) == "shotgun_empty_melee"
        can_parry = (
            bool(self.config.strategy.bullet_interaction_parry_enabled)
            and weapon_ready
            and tti >= min_tti
            and ((kind == WeaponKind.MELEE and variant in parry_variants) or empty_shotgun_melee)
        )
        if can_parry:
            confidence = min(
                1.0,
                0.46 * float(threat.trajectory_confidence)
                + 0.24 * max(float(world.held_weapon_confidence), float(world.held_weapon_variant_confidence))
                + 0.20 * max(0.0, 1.0 - aim_error / max(1.0, float(self.config.strategy.bullet_interaction_max_aim_error_px)))
                + 0.10 * min(1.0, tti / 0.65),
            )
            decision = BulletInteractionDecision(
                mode=BulletInteractionMode.PARRY.value,
                confidence=confidence,
                bullet_track_id=int(threat.track_id),
                tti_seconds=tti,
                intercept_x=intercept_x,
                intercept_y=intercept_y,
                aim_error_px=aim_error,
                reason=f"{variant.value} melee parry against predicted projectile path",
            )
            self.last_decision = decision
            return decision

        cover = self._cover_decision(world, threat)
        if cover is not None:
            self.last_decision = cover
            return cover

        self.last_decision = decision
        return decision

    def build_plan(self, world: WorldState, threat: BulletTrack) -> ActionPlan | None:
        decision = self.decide(world, threat)
        world.bullet_interaction_mode = decision.mode
        world.bullet_interaction_confidence = float(decision.confidence)
        world.bullet_interaction_target_id = int(decision.bullet_track_id)
        world.bullet_interaction_tti_seconds = float(decision.tti_seconds)
        world.bullet_interaction_intercept_x = float(decision.intercept_x)
        world.bullet_interaction_intercept_y = float(decision.intercept_y)
        world.bullet_interaction_cover_score = float(decision.cover_score)
        world.bullet_interaction_last_result = self.last_result

        if decision.mode == BulletInteractionMode.NONE.value:
            return None
        now = float(world.timestamp)
        cooldown = max(0.05, float(self.config.strategy.bullet_interaction_cooldown_ms) / 1000.0)
        if now - self._last_action_at < cooldown:
            return None

        if decision.mode in {BulletInteractionMode.SLICE.value, BulletInteractionMode.PARRY.value}:
            max_error = max(8.0, float(self.config.strategy.bullet_interaction_attack_tolerance_px))
            max_step = max(20, int(self.config.strategy.bullet_interaction_max_mouse_step_px))
            error_x = decision.intercept_x - world.center[0]
            error_y = decision.intercept_y - world.center[1]
            if decision.aim_error_px > max_error:
                # Do not spend the remaining safety window on a long aim correction. Returning None
                # lets the existing dodge override act immediately.
                estimated_aim_s = decision.aim_error_px / max(1.0, float(self.config.strategy.bullet_interaction_aim_speed_px_s))
                if estimated_aim_s + float(self.config.strategy.bullet_interaction_attack_reserve_seconds) >= decision.tti_seconds:
                    return None
                return ActionPlan(
                    BrainState.DEFENDING,
                    f"{decision.mode} align to projectile #{decision.bullet_track_id}; error {decision.aim_error_px:.0f}px TTC {decision.tti_seconds:.2f}s",
                    mouse_dx=int(max(-max_step, min(max_step, round(error_x * float(self.config.strategy.bullet_interaction_aim_gain))))),
                    mouse_dy=int(max(-max_step, min(max_step, round(error_y * float(self.config.strategy.bullet_interaction_aim_gain))))),
                    target=(decision.intercept_x, decision.intercept_y),
                )
            self._start_pending(decision, threat, now)
            return ActionPlan(
                BrainState.DEFENDING,
                f"{decision.mode} projectile #{decision.bullet_track_id} TTC {decision.tti_seconds:.2f}s confidence {decision.confidence:.2f}",
                left_click=True,
                target=(decision.intercept_x, decision.intercept_y),
                sleep_after_ms=max(0, int(self.config.strategy.bullet_interaction_attack_recovery_ms)),
            )

        key_map = {
            BulletInteractionMode.COVER_LEFT.value: self.config.controls.left,
            BulletInteractionMode.COVER_RIGHT.value: self.config.controls.right,
            BulletInteractionMode.COVER_BACK.value: self.config.controls.backward,
        }
        key = key_map.get(decision.mode)
        if key is None:
            return None
        self._start_pending(decision, threat, now)
        return ActionPlan(
            BrainState.DEFENDING,
            f"use {decision.mode} against projectile #{decision.bullet_track_id}; cover {decision.cover_score:.2f} TTC {decision.tti_seconds:.2f}s",
            key_pulses=[KeyPulse(key, int(self.config.strategy.bullet_interaction_cover_pulse_ms))],
        )

    def _start_pending(self, decision: BulletInteractionDecision, threat: BulletTrack, now: float) -> None:
        event_id = f"bullet-{decision.mode}-{int(now * 1000)}-{decision.bullet_track_id}"
        self.pending = _PendingInteraction(
            mode=decision.mode,
            bullet_track_id=int(decision.bullet_track_id),
            started_at=now,
            initial_tti=float(decision.tti_seconds),
            initial_threat=float(threat.threat),
            event_id=event_id,
        )
        self._last_action_at = now
        self.total_attempts += 1
        if decision.mode == BulletInteractionMode.SLICE.value:
            self.slice_attempts += 1
        elif decision.mode == BulletInteractionMode.PARRY.value:
            self.parry_attempts += 1
        else:
            self.cover_attempts += 1
        self.last_result = "pending"
        self._log("interaction_started", now, event_id=event_id)

    def observe_outcome(self, world: WorldState) -> str | None:
        world.bullet_interaction_last_result = self.last_result
        if self.pending is None:
            return None
        world.bullet_interaction_mode = self.pending.mode
        world.bullet_interaction_target_id = int(self.pending.bullet_track_id)
        world.bullet_interaction_tti_seconds = float(self.pending.initial_tti)
        now = float(world.timestamp)
        elapsed = now - self.pending.started_at
        matching = next((b for b in world.bullets if int(b.track_id) == int(self.pending.bullet_track_id)), None)
        success = False
        reason = ""
        if elapsed >= float(self.config.strategy.bullet_interaction_outcome_min_seconds):
            if matching is None:
                success = True
                reason = "projectile track disappeared after interaction"
            elif float(matching.time_to_impact) > self.pending.initial_tti + float(self.config.strategy.bullet_interaction_success_tti_gain_seconds):
                success = True
                reason = "projectile time-to-impact increased"
            elif float(matching.threat) < self.pending.initial_threat * float(self.config.strategy.bullet_interaction_success_threat_ratio):
                success = True
                reason = "projectile threat collapsed"
            elif not bool(world.projectile_imminent) and elapsed >= 0.24:
                success = True
                reason = "projectile no longer intersects player"
        if success:
            mode = self.pending.mode
            event_id = self.pending.event_id
            self.pending = None
            self.total_successes += 1
            self.last_result = f"success:{mode}"
            world.bullet_interaction_last_result = self.last_result
            self._log("interaction_success", now, event_id=event_id, reason=reason)
            return self.last_result

        timeout = max(0.25, float(self.config.strategy.bullet_interaction_outcome_timeout_seconds))
        if elapsed >= timeout:
            mode = self.pending.mode
            event_id = self.pending.event_id
            self.pending = None
            self.total_failures += 1
            self.last_result = f"failed:{mode}"
            world.bullet_interaction_last_result = self.last_result
            self._log("interaction_failed", now, event_id=event_id, reason="outcome timeout")
            return self.last_result
        return None
