from __future__ import annotations

import math
from dataclasses import dataclass

from .models import Blob, WorldState


@dataclass(slots=True)
class PendingAttackEvidence:
    timestamp: float
    action_kind: str
    weapon_state: str
    target: tuple[float, float]
    target_track_id: int
    target_live_before: float
    target_fragmentation_before: float
    bullet_count_before: int
    item_count_before: int
    gunshot_before: float


@dataclass(slots=True)
class AttackOutcome:
    label: str
    confidence: float
    elapsed_ms: int
    target_track_id: int
    reason: str
    action_kind: str = "unknown"
    weapon_state: str = "unknown"


class AttackOutcomeVerifier:
    """Turns an attack into a cause -> consequence event.

    It observes several subsequent worlds instead of judging from the click frame. The verifier is
    conservative and leaves the existing kill counter as the authority; its main role is to
    distinguish fired/hit/miss/dry-fire/blocked/disarm and to produce precise learning metadata.
    """

    def __init__(self, min_wait_ms: int = 220, max_wait_ms: int = 1150) -> None:
        self.min_wait_ms = max(100, int(min_wait_ms))
        self.max_wait_ms = max(self.min_wait_ms + 100, int(max_wait_ms))
        self.pending: PendingAttackEvidence | None = None
        self.last_outcome = AttackOutcome("none", 0.0, 0, 0, "no attack", "unknown", "unknown")

    def reset(self) -> None:
        self.pending = None
        self.last_outcome = AttackOutcome("none", 0.0, 0, 0, "reset", "unknown", "unknown")

    def begin(self, world: WorldState, target: Blob | None, action_kind: str, weapon_state: str) -> None:
        point = target.aim_point if target is not None else world.center
        self.pending = PendingAttackEvidence(
            timestamp=float(world.timestamp),
            action_kind=str(action_kind),
            weapon_state=str(weapon_state),
            target=(float(point[0]), float(point[1])),
            target_track_id=int(target.track_id if target is not None else 0),
            target_live_before=float(target.live_probability if target is not None else 0.0),
            target_fragmentation_before=float(target.fragmentation if target is not None else 0.0),
            bullet_count_before=len(world.bullets),
            item_count_before=len(world.items),
            gunshot_before=float(world.audio.gunshot_score),
        )

    @staticmethod
    def _nearest_enemy(world: WorldState, point: tuple[float, float]) -> Blob | None:
        return min(world.enemies, key=lambda e: math.dist(e.aim_point, point), default=None)

    @staticmethod
    def _debris_score(world: WorldState, point: tuple[float, float]) -> float:
        radius = min(world.frame_width, world.frame_height) * 0.21
        best = 0.0
        for blob in world.ignored_red:
            distance = math.dist(blob.center, point)
            if distance > radius:
                continue
            proximity = 1.0 - distance / max(1.0, radius)
            corpse = max(float(blob.fragmentation), 1.0 - float(blob.live_probability))
            best = max(best, 0.58 * proximity + 0.42 * corpse)
        return max(0.0, min(1.0, best))

    @staticmethod
    def _disarm_score(world: WorldState, point: tuple[float, float], previous_items: int) -> float:
        if len(world.items) <= previous_items:
            return 0.0
        radius = min(world.frame_width, world.frame_height) * 0.18
        return max((1.0 - math.dist(item.center, point) / radius for item in world.items if math.dist(item.center, point) < radius), default=0.0)

    def observe(self, world: WorldState) -> AttackOutcome | None:
        pending = self.pending
        if pending is None:
            return None
        elapsed_ms = int(round((float(world.timestamp) - pending.timestamp) * 1000.0))
        if elapsed_ms < self.min_wait_ms:
            return None

        same = next((e for e in world.enemies if pending.target_track_id and e.track_id == pending.target_track_id), None)
        nearest = self._nearest_enemy(world, pending.target)
        target_radius = min(world.frame_width, world.frame_height) * 0.14
        target_gone = same is None and (nearest is None or math.dist(nearest.aim_point, pending.target) > target_radius)
        debris = self._debris_score(world, pending.target)
        disarm = self._disarm_score(world, pending.target, pending.item_count_before)
        projectile = len(world.bullets) > pending.bullet_count_before or any(
            b.visual_confidence >= 0.50 and math.dist(b.point, pending.target) < min(world.frame_width, world.frame_height) * 0.34
            for b in world.bullets
        )
        audio_shot = float(world.audio.gunshot_score) >= max(0.48, pending.gunshot_before + 0.08)
        shot_feedback = bool(projectile or audio_shot)

        outcome: AttackOutcome | None = None
        if target_gone and debris >= 0.56:
            outcome = AttackOutcome("kill", min(0.99, 0.70 + debris * 0.29), elapsed_ms, pending.target_track_id, "target disappeared into nearby red debris", pending.action_kind, pending.weapon_state)
        elif disarm >= 0.45:
            outcome = AttackOutcome("disarm", min(0.96, 0.60 + disarm * 0.34), elapsed_ms, pending.target_track_id, "new floor weapon appeared beside target", pending.action_kind, pending.weapon_state)
        elif same is not None:
            live_drop = pending.target_live_before - float(same.live_probability)
            fragmentation_rise = float(same.fragmentation) - pending.target_fragmentation_before
            if live_drop >= 0.16 or fragmentation_rise >= 0.18 or float(same.motion_score) >= 0.45:
                outcome = AttackOutcome("hit", min(0.92, 0.58 + max(live_drop, fragmentation_rise, same.motion_score * 0.35)), elapsed_ms, pending.target_track_id, "target visual state changed after attack", pending.action_kind, pending.weapon_state)
        if outcome is None and elapsed_ms >= self.max_wait_ms:
            if pending.action_kind == "shoot" and not shot_feedback:
                outcome = AttackOutcome("dry_fire", 0.86, elapsed_ms, pending.target_track_id, "no projectile or gunshot feedback", pending.action_kind, pending.weapon_state)
            elif float(world.wall_ahead_score) >= 0.82 and nearest is not None:
                outcome = AttackOutcome("blocked", 0.72, elapsed_ms, pending.target_track_id, "target remains while wall/obstacle dominates center", pending.action_kind, pending.weapon_state)
            elif shot_feedback:
                outcome = AttackOutcome("miss", 0.78, elapsed_ms, pending.target_track_id, "shot confirmed but target remained unchanged", pending.action_kind, pending.weapon_state)
            else:
                outcome = AttackOutcome("miss", 0.68, elapsed_ms, pending.target_track_id, "no target consequence observed", pending.action_kind, pending.weapon_state)

        if outcome is not None:
            self.pending = None
            self.last_outcome = outcome
            world.last_attack_outcome = outcome.label
            world.last_attack_outcome_confidence = outcome.confidence
            return outcome
        return None
