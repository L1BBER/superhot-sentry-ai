from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from .config import AppConfig
from .models import WeaponKind, WeaponVariant, WorldState
from .weapon_profiles import WeaponProfile, WeaponProfileRegistry


class WeaponPhase(str, Enum):
    FISTS = "fists"
    PISTOL_READY = "pistol_ready"
    PISTOL_RELOADING = "pistol_reloading"
    PISTOL_EMPTY = "pistol_empty"
    SHOTGUN_READY = "shotgun_ready"
    SHOTGUN_RELOADING = "shotgun_reloading"
    SHOTGUN_EMPTY = "shotgun_empty"
    SHOTGUN_EMPTY_MELEE = "shotgun_empty_melee"
    SHOTGUN_SPENT = "shotgun_spent"
    RIFLE_READY = "rifle_ready"
    RIFLE_BURST_ACTIVE = "rifle_burst_active"
    RIFLE_RELOADING = "rifle_reloading"
    RIFLE_EMPTY = "rifle_empty"
    KATANA_READY = "katana_ready"
    BAT_READY = "bat_ready"
    BAT_AUTO_THROW_READY = "bat_auto_throw_ready"
    MELEE_READY = "melee_ready"
    MELEE_SPENT = "melee_spent"
    THROWABLE_READY = "throwable_ready"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class WeaponStateSnapshot:
    phase: WeaponPhase = WeaponPhase.FISTS
    kind: WeaponKind = WeaponKind.FIST
    variant: WeaponVariant = WeaponVariant.FIST
    confidence: float = 1.0
    ammo_min: int = 0
    ammo_max: int = 0
    melee_uses_remaining: int = -1
    shots_fired: int = 0
    attacks_registered: int = 0
    last_transition_at: float = 0.0
    last_feedback: str = "none"
    profile_name: str = "fists"
    pellets_per_shot: int = 1
    spread_degrees: float = 0.0
    burst_size: int = 1
    burst_shots_remaining: int = 0
    burst_until: float = 0.0
    special_action: str = "none"
    can_slice_bullets: bool = False
    melee_lethal: bool = False
    throw_lethal: bool = False
    can_hit_multiple: bool = False

    @property
    def ready(self) -> bool:
        return self.phase in {
            WeaponPhase.FISTS,
            WeaponPhase.PISTOL_READY,
            WeaponPhase.SHOTGUN_READY,
            WeaponPhase.SHOTGUN_EMPTY_MELEE,
            WeaponPhase.RIFLE_READY,
            WeaponPhase.KATANA_READY,
            WeaponPhase.BAT_READY,
            WeaponPhase.BAT_AUTO_THROW_READY,
            WeaponPhase.MELEE_READY,
            WeaponPhase.THROWABLE_READY,
        }

    @property
    def empty(self) -> bool:
        return self.phase in {
            WeaponPhase.PISTOL_EMPTY,
            WeaponPhase.SHOTGUN_EMPTY,
            WeaponPhase.SHOTGUN_SPENT,
            WeaponPhase.RIFLE_EMPTY,
            WeaponPhase.MELEE_SPENT,
        }


class WeaponStateMachine:
    """Variant-specific first-person weapon lifecycle for the original Steam game.

    Visual identity and reticle orientation remain authoritative, while a dedicated profile controls
    structural rules that must not be shared between weapons: katana durability, shotgun pellet and
    empty-melee modes, rifle burst lock, and the baseball bat's fifth-attack auto throw.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.profiles = WeaponProfileRegistry(config)
        self.state = WeaponStateSnapshot(last_transition_at=time.perf_counter())
        self._visual_candidate: tuple[WeaponKind, WeaponVariant] | None = None
        self._visual_hits = 0
        self._dry_fire_streak = 0
        self._last_action_at = -1e9
        self._apply_profile(self.profiles.get(WeaponVariant.FIST, WeaponKind.FIST), initialize=True)

    def reset(self) -> None:
        self.state = WeaponStateSnapshot(last_transition_at=time.perf_counter())
        self._visual_candidate = None
        self._visual_hits = 0
        self._dry_fire_streak = 0
        self._last_action_at = -1e9
        self._apply_profile(self.profiles.get(WeaponVariant.FIST, WeaponKind.FIST), initialize=True)

    @staticmethod
    def _safe_kind(raw: str) -> WeaponKind:
        try:
            return WeaponKind(str(raw))
        except Exception:
            return WeaponKind.UNKNOWN

    @staticmethod
    def _safe_variant(raw: str) -> WeaponVariant:
        try:
            return WeaponVariant(str(raw))
        except Exception:
            return WeaponVariant.UNKNOWN

    def _profile(self, variant: WeaponVariant, kind: WeaponKind | None = None) -> WeaponProfile:
        return self.profiles.get(variant, kind)

    def _apply_profile(self, profile: WeaponProfile, initialize: bool) -> None:
        self.state.profile_name = profile.display_name
        self.state.pellets_per_shot = int(profile.pellets_per_shot)
        self.state.spread_degrees = float(profile.spread_degrees)
        self.state.burst_size = int(profile.burst_size)
        self.state.can_slice_bullets = bool(profile.can_slice_bullets)
        self.state.melee_lethal = bool(profile.melee_lethal)
        self.state.throw_lethal = bool(profile.throw_lethal)
        self.state.can_hit_multiple = bool(profile.can_hit_multiple)
        if initialize:
            if self.state.kind == WeaponKind.EMPTY_FIREARM:
                self.state.ammo_min = 0
                self.state.ammo_max = 0
            else:
                self.state.ammo_min = max(0, int(profile.ammo_min))
                self.state.ammo_max = max(0, int(profile.ammo_max))
            if self.state.kind == WeaponKind.EMPTY_FIREARM and profile.variant == WeaponVariant.SHOTGUN:
                self.state.melee_uses_remaining = max(0, int(profile.empty_melee_uses))
            elif self.state.kind == WeaponKind.EMPTY_FIREARM:
                self.state.melee_uses_remaining = 0
            else:
                self.state.melee_uses_remaining = int(profile.initial_melee_uses)
            self.state.shots_fired = 0
            self.state.attacks_registered = 0
            self.state.burst_shots_remaining = 0
            self.state.burst_until = 0.0
            self.state.special_action = "none"

    def _phase_for(self, kind: WeaponKind, variant: WeaponVariant, crosshair: str, now: float) -> WeaponPhase:
        if kind in {WeaponKind.FIST, WeaponKind.UNKNOWN} and variant in {WeaponVariant.FIST, WeaponVariant.UNKNOWN}:
            return WeaponPhase.FISTS if kind == WeaponKind.FIST else WeaponPhase.UNKNOWN
        if kind == WeaponKind.EMPTY_FIREARM:
            if variant == WeaponVariant.SHOTGUN:
                if self.state.melee_uses_remaining > 0:
                    return WeaponPhase.SHOTGUN_EMPTY_MELEE
                return WeaponPhase.SHOTGUN_SPENT if self.state.attacks_registered > 0 else WeaponPhase.SHOTGUN_EMPTY
            if variant == WeaponVariant.RIFLE:
                return WeaponPhase.RIFLE_EMPTY
            return WeaponPhase.PISTOL_EMPTY
        if kind == WeaponKind.FIREARM:
            if variant == WeaponVariant.RIFLE and now < self.state.burst_until:
                return WeaponPhase.RIFLE_BURST_ACTIVE
            reloading = crosshair == "reloading"
            if variant == WeaponVariant.SHOTGUN:
                return WeaponPhase.SHOTGUN_RELOADING if reloading else WeaponPhase.SHOTGUN_READY
            if variant == WeaponVariant.RIFLE:
                return WeaponPhase.RIFLE_RELOADING if reloading else WeaponPhase.RIFLE_READY
            return WeaponPhase.PISTOL_RELOADING if reloading else WeaponPhase.PISTOL_READY
        if kind == WeaponKind.MELEE:
            if variant == WeaponVariant.THROWABLE:
                return WeaponPhase.THROWABLE_READY
            if variant == WeaponVariant.KATANA:
                return WeaponPhase.KATANA_READY
            if variant == WeaponVariant.BASEBALL_BAT:
                if self.state.melee_uses_remaining <= 0 and self.state.attacks_registered > 0:
                    return WeaponPhase.BAT_AUTO_THROW_READY
                return WeaponPhase.BAT_READY
            return WeaponPhase.MELEE_SPENT if self.state.melee_uses_remaining == 0 and self.state.attacks_registered > 0 else WeaponPhase.MELEE_READY
        return WeaponPhase.UNKNOWN

    def _transition(self, kind: WeaponKind, variant: WeaponVariant, confidence: float, crosshair: str, now: float) -> None:
        changed_identity = kind != self.state.kind or variant != self.state.variant
        if changed_identity:
            self.state.kind = kind
            self.state.variant = variant
            self._apply_profile(self._profile(variant, kind), initialize=True)
            self._dry_fire_streak = 0
        else:
            self._apply_profile(self._profile(variant, kind), initialize=False)
        phase = self._phase_for(kind, variant, crosshair, now)
        if phase != self.state.phase or changed_identity:
            self.state.phase = phase
            self.state.last_transition_at = now
        self.state.confidence = max(0.0, min(1.0, confidence))
        self._refresh_special_action()

    def _refresh_special_action(self) -> None:
        if self.state.phase == WeaponPhase.BAT_AUTO_THROW_READY:
            self.state.special_action = "bat_auto_throw"
        elif self.state.phase == WeaponPhase.SHOTGUN_EMPTY_MELEE:
            self.state.special_action = "empty_shotgun_melee"
        elif self.state.phase == WeaponPhase.RIFLE_BURST_ACTIVE:
            self.state.special_action = "hold_burst"
        elif self.state.phase == WeaponPhase.KATANA_READY and self.state.can_slice_bullets:
            self.state.special_action = "katana_slice_available"
        else:
            self.state.special_action = "none"

    def _write_world(self, world: WorldState, now: float) -> None:
        self._refresh_special_action()
        world.weapon_state = self.state.phase.value
        world.weapon_ammo_min = int(self.state.ammo_min)
        world.weapon_ammo_max = int(self.state.ammo_max)
        world.weapon_melee_uses = int(self.state.melee_uses_remaining)
        world.weapon_attack_ready = bool(self.state.ready)
        world.weapon_profile = str(self.state.profile_name)
        world.weapon_special_action = str(self.state.special_action)
        world.weapon_pellets_per_shot = int(self.state.pellets_per_shot)
        world.weapon_spread_degrees = float(self.state.spread_degrees)
        world.weapon_burst_size = int(self.state.burst_size)
        world.weapon_burst_remaining = int(self.state.burst_shots_remaining)
        world.weapon_burst_seconds_left = max(0.0, float(self.state.burst_until - now))
        world.weapon_can_slice_bullets = bool(self.state.can_slice_bullets)
        world.weapon_melee_lethal = bool(self.state.melee_lethal)
        world.weapon_throw_lethal = bool(self.state.throw_lethal)
        world.weapon_can_hit_multiple = bool(self.state.can_hit_multiple)

    def observe(self, world: WorldState) -> WeaponStateSnapshot:
        now = float(world.timestamp or time.perf_counter())
        kind = self._safe_kind(world.held_weapon_kind)
        variant = self._safe_variant(world.held_weapon_variant)
        confidence = max(float(world.held_weapon_confidence), float(world.held_weapon_variant_confidence))

        # A rifle trigger commits the full burst. Do not let one clean reticle frame make the planner
        # fire again before the burst window is over.
        if self.state.variant == WeaponVariant.RIFLE and self.state.phase == WeaponPhase.RIFLE_BURST_ACTIVE:
            if now < self.state.burst_until:
                self._write_world(world, now)
                return self.state
            self.state.burst_shots_remaining = 0
            self.state.phase = self._phase_for(self.state.kind, self.state.variant, world.crosshair_state, now)
            self.state.last_transition_at = now

        if str(getattr(world, "held_watchdog_state", "")) == "uncertain" and kind == WeaponKind.UNKNOWN:
            self.state.phase = WeaponPhase.UNKNOWN
            self.state.confidence = min(0.34, max(0.0, confidence))
            self.state.last_transition_at = now
            self._write_world(world, now)
            world.weapon_attack_ready = False
            return self.state

        candidate = (kind, variant)
        if candidate == self._visual_candidate:
            self._visual_hits += 1
        else:
            self._visual_candidate = candidate
            self._visual_hits = 1

        required = 2 if kind == WeaponKind.FIST else 1
        strong = confidence >= (0.72 if kind == WeaponKind.FIST else 0.58)
        if strong and self._visual_hits >= required:
            self._transition(kind, variant, confidence, world.crosshair_state, now)
        elif self.state.kind == WeaponKind.FIREARM:
            phase = self._phase_for(self.state.kind, self.state.variant, world.crosshair_state, now)
            if phase != self.state.phase and float(world.crosshair_confidence) >= 0.23:
                self.state.phase = phase
                self.state.last_transition_at = now
            elif self.state.phase in {
                WeaponPhase.PISTOL_RELOADING, WeaponPhase.SHOTGUN_RELOADING, WeaponPhase.RIFLE_RELOADING
            } and world.crosshair_state == "unknown":
                fallback_s = max(0.45, float(self.config.vision.crosshair_reload_hold_ms) / 1000.0 * 1.35)
                if now - self.state.last_transition_at >= fallback_s:
                    self.state.phase = self._phase_for(self.state.kind, self.state.variant, "ready", now)
                    self.state.last_transition_at = now

        self._write_world(world, now)
        return self.state

    def register_action(self, action_kind: str, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else float(now)
        action = str(action_kind)
        self._last_action_at = now
        if action in {"shoot", "melee", "punch", "strike", "throw", "bat_auto_throw"}:
            self.state.attacks_registered += 1

        if action in {"throw", "bat_auto_throw"}:
            self.state.last_feedback = "auto_thrown" if action == "bat_auto_throw" else "thrown"
            self._transition(WeaponKind.FIST, WeaponVariant.FIST, 1.0, "ready", now)
            return

        if action == "shoot" and self.state.kind == WeaponKind.FIREARM:
            profile = self._profile(self.state.variant, self.state.kind)
            if self.state.variant == WeaponVariant.RIFLE:
                available = max(0, int(self.state.ammo_max))
                if profile.partial_final_burst:
                    spent = min(max(1, int(profile.burst_size)), available) if available > 0 else max(1, int(profile.burst_size))
                else:
                    spent = max(1, int(profile.burst_size))
                self.state.burst_shots_remaining = max(0, spent - 1)
                self.state.burst_until = now + max(0.0, float(profile.burst_duration_ms) / 1000.0)
            else:
                spent = 1
            self.state.shots_fired += spent
            self.state.ammo_min = max(0, self.state.ammo_min - spent)
            self.state.ammo_max = max(0, self.state.ammo_max - spent)
            if self.state.variant == WeaponVariant.SHOTGUN:
                self.state.phase = WeaponPhase.SHOTGUN_RELOADING
            elif self.state.variant == WeaponVariant.RIFLE:
                self.state.phase = WeaponPhase.RIFLE_BURST_ACTIVE if self.state.burst_until > now else WeaponPhase.RIFLE_RELOADING
            else:
                self.state.phase = WeaponPhase.PISTOL_RELOADING
            self.state.last_transition_at = now

        elif action in {"melee", "strike"}:
            if self.state.variant == WeaponVariant.KATANA:
                # Explicitly infinite: no durability decrement and no generic MELEE_SPENT phase.
                self.state.phase = WeaponPhase.KATANA_READY
            elif self.state.kind == WeaponKind.EMPTY_FIREARM and self.state.variant == WeaponVariant.SHOTGUN:
                if self.state.melee_uses_remaining > 0:
                    self.state.melee_uses_remaining -= 1
                self.state.phase = (
                    WeaponPhase.SHOTGUN_EMPTY_MELEE if self.state.melee_uses_remaining > 0 else WeaponPhase.SHOTGUN_SPENT
                )
            elif self.state.variant == WeaponVariant.BASEBALL_BAT:
                if self.state.melee_uses_remaining > 0:
                    self.state.melee_uses_remaining -= 1
                self.state.phase = (
                    WeaponPhase.BAT_READY if self.state.melee_uses_remaining > 0 else WeaponPhase.BAT_AUTO_THROW_READY
                )
            elif self.state.kind == WeaponKind.MELEE:
                if self.state.melee_uses_remaining > 0:
                    self.state.melee_uses_remaining -= 1
                if self.state.melee_uses_remaining == 0:
                    self.state.phase = WeaponPhase.MELEE_SPENT
            self.state.last_transition_at = now
        self._refresh_special_action()

    def register_feedback(self, outcome: str, confidence: float = 1.0, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else float(now)
        outcome = str(outcome)
        self.state.last_feedback = outcome
        if outcome in {"shot_fired", "hit", "kill", "disarm"}:
            self._dry_fire_streak = 0
        elif outcome == "dry_fire":
            self._dry_fire_streak += 1
            if self._dry_fire_streak >= max(1, int(self.config.strategy.full_dry_fire_confirm_attempts)):
                variant = self.state.variant
                self._transition(WeaponKind.EMPTY_FIREARM, variant, max(self.state.confidence, float(confidence)), "ready", now)
        elif outcome == "weapon_broken":
            if self.state.variant == WeaponVariant.KATANA and bool(self.config.strategy.weapon_katana_infinite_durability):
                # A visual false positive must not poison the katana profile.
                self.state.last_feedback = "ignored_katana_break_signal"
                self.state.phase = WeaponPhase.KATANA_READY
            else:
                self._transition(WeaponKind.FIST, WeaponVariant.FIST, max(0.7, float(confidence)), "ready", now)
        self._refresh_special_action()

    def can_attack(self, action_kind: str | None = None) -> bool:
        action = str(action_kind or "")
        if self.state.phase == WeaponPhase.RIFLE_BURST_ACTIVE:
            return False
        if action == "shoot":
            return self.state.phase in {
                WeaponPhase.PISTOL_READY, WeaponPhase.SHOTGUN_READY, WeaponPhase.RIFLE_READY
            }
        if action in {"melee", "strike"}:
            return self.state.phase in {
                WeaponPhase.KATANA_READY, WeaponPhase.BAT_READY, WeaponPhase.MELEE_READY,
                WeaponPhase.SHOTGUN_EMPTY_MELEE,
            }
        if action == "bat_auto_throw":
            return self.state.phase == WeaponPhase.BAT_AUTO_THROW_READY
        if action == "throw":
            return self.state.phase not in {WeaponPhase.UNKNOWN, WeaponPhase.RIFLE_BURST_ACTIVE, WeaponPhase.FISTS}
        return bool(self.state.ready)

    def suggested_action(self) -> str:
        if self.state.phase == WeaponPhase.BAT_AUTO_THROW_READY:
            return "bat_auto_throw"
        if self.state.phase == WeaponPhase.SHOTGUN_EMPTY_MELEE:
            return "melee"
        if self.state.phase in {WeaponPhase.PISTOL_READY, WeaponPhase.SHOTGUN_READY, WeaponPhase.RIFLE_READY}:
            return "shoot"
        if self.state.phase in {WeaponPhase.KATANA_READY, WeaponPhase.BAT_READY, WeaponPhase.MELEE_READY}:
            return "melee"
        if self.state.phase == WeaponPhase.THROWABLE_READY:
            return "throw"
        return "wait"

    def should_throw(self) -> bool:
        # A spent bat does not use RMB: the next primary attack is the game's automatic throw.
        if self.state.phase == WeaponPhase.BAT_AUTO_THROW_READY:
            return False
        return bool(self.state.empty or self.state.phase in {WeaponPhase.MELEE_SPENT, WeaponPhase.SHOTGUN_SPENT})
