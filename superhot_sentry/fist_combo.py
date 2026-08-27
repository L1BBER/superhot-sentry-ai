from __future__ import annotations

import math
from dataclasses import dataclass

from .models import Blob, WorldState
from .attack_outcomes import AttackOutcome


@dataclass(slots=True)
class FistComboSnapshot:
    state: str = "idle"  # idle | engaging | confirming | reacquiring | complete | failed
    target_track_id: int = 0
    confirmed_hits: int = 0
    attempted_punches: int = 0
    required_hits: int = 3
    started_at: float = 0.0
    last_punch_at: float = -1e9
    last_hit_at: float = -1e9
    last_seen_at: float = -1e9
    deadline: float = -1e9
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    completion_hold_until: float = -1e9
    reset_reason: str = "init"

    @property
    def active(self) -> bool:
        return self.state in {"engaging", "confirming", "reacquiring"}


class FistComboController:
    """Keeps a single red enemy locked until a three-punch sequence is resolved.

    The controller is deliberately deterministic. The RL policy may choose how to approach an
    enemy before contact, but once a punch lands the bot must not forget that the target survived,
    switch to pickup logic or wait for a nonexistent weapon reload. Projectile dodge remains a
    higher-priority safety override in BotBrain.
    """

    def __init__(
        self,
        required_hits: int = 3,
        combo_timeout_ms: int = 4600,
        target_lost_grace_ms: int = 1050,
        kill_confirm_grace_ms: int = 520,
        reacquire_radius_fraction: float = 0.24,
        max_insurance_punches: int = 2,
    ) -> None:
        self.required_hits = max(1, int(required_hits))
        self.combo_timeout_s = max(0.8, float(combo_timeout_ms) / 1000.0)
        self.target_lost_grace_s = max(0.15, float(target_lost_grace_ms) / 1000.0)
        self.kill_confirm_grace_s = max(0.15, float(kill_confirm_grace_ms) / 1000.0)
        self.reacquire_radius_fraction = max(0.05, min(0.55, float(reacquire_radius_fraction)))
        self.max_insurance_punches = max(0, int(max_insurance_punches))
        self.state = FistComboSnapshot(required_hits=self.required_hits)

    def reset(self, reason: str = "reset", now: float = 0.0) -> None:
        self.state = FistComboSnapshot(
            state="idle",
            required_hits=self.required_hits,
            started_at=float(now),
            reset_reason=str(reason),
        )

    def _same_target(self, target: Blob | None) -> bool:
        if target is None:
            return False
        s = self.state
        if s.target_track_id and target.track_id:
            return int(target.track_id) == int(s.target_track_id)
        return math.dist(target.aim_point, (s.anchor_x, s.anchor_y)) <= 150.0

    def arm(self, target: Blob, now: float) -> None:
        if not self.state.active or not self._same_target(target):
            self.state = FistComboSnapshot(
                state="engaging",
                target_track_id=int(target.track_id),
                required_hits=self.required_hits,
                started_at=float(now),
                last_seen_at=float(now),
                deadline=float(now) + self.combo_timeout_s,
                anchor_x=float(target.aim_point[0]),
                anchor_y=float(target.aim_point[1]),
                reset_reason="armed",
            )
        else:
            self.observe_target(target, now)

    def note_punch(self, target: Blob, now: float) -> None:
        self.arm(target, now)
        self.state.attempted_punches += 1
        self.state.last_punch_at = float(now)
        self.state.deadline = max(self.state.deadline, float(now) + self.combo_timeout_s)
        if self.state.confirmed_hits >= self.required_hits:
            self.state.state = "confirming"
        else:
            self.state.state = "engaging"

    def seed_confirmed_hits(self, target: Blob, hits: int, now: float) -> None:
        """Continue a mixed throw/melee/punch takedown with fists without losing prior hits."""
        self.arm(target, now)
        incoming = max(0, min(self.required_hits, int(hits)))
        if incoming > self.state.confirmed_hits:
            self.state.confirmed_hits = incoming
            self.state.last_hit_at = float(now)
            self.state.deadline = float(now) + self.combo_timeout_s
            self.state.state = "confirming" if incoming >= self.required_hits else "engaging"

    def observe_target(self, target: Blob, now: float) -> None:
        s = self.state
        if not s.active:
            return
        if target.track_id:
            s.target_track_id = int(target.track_id)
        s.anchor_x, s.anchor_y = map(float, target.aim_point)
        s.last_seen_at = float(now)
        if s.state == "reacquiring":
            s.state = "confirming" if s.confirmed_hits >= self.required_hits else "engaging"

    def on_outcome(self, outcome: AttackOutcome, now: float) -> None:
        if str(getattr(outcome, "action_kind", "")) != "punch":
            return
        if not self.state.active:
            return
        if outcome.target_track_id and self.state.target_track_id and int(outcome.target_track_id) != int(self.state.target_track_id):
            return
        if outcome.label == "hit":
            self.state.confirmed_hits = min(
                self.required_hits,
                self.state.confirmed_hits + 1,
            )
            self.state.last_hit_at = float(now)
            self.state.deadline = float(now) + self.combo_timeout_s
            self.state.state = "confirming" if self.state.confirmed_hits >= self.required_hits else "engaging"
        elif outcome.label == "kill":
            self.state.state = "complete"
            self.state.completion_hold_until = float(now) + 0.75
            self.state.reset_reason = "verified_kill"
        elif outcome.label in {"miss", "blocked"}:
            # Do not erase already-confirmed hits. Continue tracking the same enemy and correct
            # spacing/aim on the next frame instead of abandoning the combo.
            self.state.state = "engaging"
            self.state.deadline = float(now) + self.combo_timeout_s

    def _debris_near_anchor(self, world: WorldState) -> float:
        radius = min(world.frame_width, world.frame_height) * 0.20
        best = 0.0
        anchor = (self.state.anchor_x, self.state.anchor_y)
        for blob in world.ignored_red:
            distance = math.dist(blob.center, anchor)
            if distance > radius:
                continue
            proximity = 1.0 - distance / max(1.0, radius)
            corpse = max(float(blob.fragmentation), 1.0 - float(blob.live_probability))
            best = max(best, 0.60 * proximity + 0.40 * corpse)
        return max(0.0, min(1.0, best))

    def update(self, world: WorldState) -> None:
        now = float(world.timestamp)
        s = self.state
        if s.state == "complete":
            if now >= s.completion_hold_until:
                self.reset("complete_hold_elapsed", now)
            return
        if not s.active:
            return
        target = self.reacquire(world, None, mutate=False)
        if target is not None:
            self.observe_target(target, now)
            return
        if self._debris_near_anchor(world) >= 0.56:
            s.state = "complete"
            s.completion_hold_until = now + 0.75
            s.reset_reason = "debris_kill"
            return
        if now - s.last_seen_at <= self.target_lost_grace_s:
            s.state = "reacquiring"
            return
        if now >= s.deadline:
            self.reset("combo_timeout", now)
        else:
            s.state = "reacquiring"

    def reacquire(self, world: WorldState, suggested: Blob | None, *, mutate: bool = True) -> Blob | None:
        s = self.state
        if not s.active:
            return suggested
        exact = next(
            (enemy for enemy in world.enemies if s.target_track_id and enemy.track_id == s.target_track_id),
            None,
        )
        chosen = exact
        if chosen is None:
            anchor = (s.anchor_x, s.anchor_y)
            radius = min(world.frame_width, world.frame_height) * self.reacquire_radius_fraction
            candidates = [
                enemy for enemy in world.enemies
                if math.dist(enemy.aim_point, anchor) <= radius
                and enemy.live_probability >= 0.28
                and enemy.fragmentation <= 0.68
            ]
            if candidates:
                chosen = min(candidates, key=lambda enemy: math.dist(enemy.aim_point, anchor))
        if chosen is None and suggested is not None:
            radius = min(world.frame_width, world.frame_height) * self.reacquire_radius_fraction
            if math.dist(suggested.aim_point, (s.anchor_x, s.anchor_y)) <= radius:
                chosen = suggested
        if chosen is not None and mutate:
            self.observe_target(chosen, float(world.timestamp))
        return chosen

    def should_continue(self, now: float) -> bool:
        s = self.state
        if not s.active:
            return False
        if s.confirmed_hits < self.required_hits:
            return True
        # After the nominal third hit, wait briefly for shatter/kill evidence. If the target is
        # still alive, allow a small number of insurance punches because visual hit accounting can
        # miss one impact during motion blur.
        if float(now) - s.last_hit_at < self.kill_confirm_grace_s:
            return False
        extra = max(0, s.attempted_punches - self.required_hits)
        return extra < self.max_insurance_punches

    def annotate(self, world: WorldState) -> None:
        s = self.state
        world.fist_combo_state = s.state
        world.fist_combo_target_id = int(s.target_track_id)
        world.fist_combo_hits = int(s.confirmed_hits)
        world.fist_combo_attempts = int(s.attempted_punches)
        world.fist_combo_required_hits = int(s.required_hits)
        world.fist_combo_seconds_left = max(0.0, float(s.deadline) - float(world.timestamp)) if s.active else 0.0
