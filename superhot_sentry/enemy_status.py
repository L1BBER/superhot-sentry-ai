from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from .attack_outcomes import AttackOutcome
from .models import Blob, WorldState


class EnemyCondition(str, Enum):
    UNKNOWN = "unknown"
    ACTIVE = "active"
    STUNNED = "stunned"
    DISARMED = "disarmed"
    RECOVERING = "recovering"
    RECOVERED = "recovered"
    DEAD = "dead"
    LOST = "lost"


@dataclass(slots=True)
class EnemyStatusRecord:
    track_id: int
    condition: str = EnemyCondition.ACTIVE.value
    confidence: float = 0.45
    first_seen_at: float = 0.0
    last_seen_at: float = 0.0
    last_hit_at: float = -1e9
    last_state_change_at: float = 0.0
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    mixed_hits_total: int = 0
    combo_hits: int = 0
    combo_started_at: float = -1e9
    combo_deadline: float = -1e9
    hit_sources: dict[str, int] = field(default_factory=dict)
    last_damage_source: str = "none"
    stunned_until: float = -1e9
    recovery_probability: float = 0.0
    recovered_count: int = 0
    disarmed: bool = False
    disarm_confidence: float = 0.0
    weapon_before: str = "unknown"
    weapon_after: str = "unknown"
    kill_confirmed: bool = False
    lost_since: float = -1e9
    event_id: str = ""

    @property
    def combo_active(self) -> bool:
        return (
            not self.kill_confirmed
            and self.combo_hits > 0
            and self.condition in {
                EnemyCondition.STUNNED.value,
                EnemyCondition.DISARMED.value,
                EnemyCondition.RECOVERING.value,
            }
        )


class EnemyStatusTracker:
    """Track stun, mixed non-lethal hits, disarm and recovery per red enemy.

    The tracker consumes verified attack outcomes rather than trusting a single animation frame.
    Punches, melee strikes and thrown objects share one combo counter. A surviving enemy that
    visibly resumes movement is marked recovered and its short combo resets, while lifetime
    evidence remains available for diagnostics.
    """

    NONLETHAL_COMBO_ACTIONS = {"punch", "melee", "strike", "throw"}

    def __init__(self, config) -> None:
        strategy = config.strategy
        self.enabled = bool(strategy.enemy_status_tracker_enabled)
        self.combo_required_hits = max(1, int(strategy.enemy_status_combo_required_hits))
        self.combo_window_s = max(0.45, float(strategy.enemy_status_combo_window_ms) / 1000.0)
        self.base_stun_s = max(0.20, float(strategy.enemy_status_initial_stun_ms) / 1000.0)
        self.recovery_grace_s = max(0.10, float(strategy.enemy_status_recovery_grace_ms) / 1000.0)
        self.lost_memory_s = max(0.30, float(strategy.enemy_status_lost_memory_ms) / 1000.0)
        self.reacquire_radius_fraction = max(
            0.04, min(0.45, float(strategy.enemy_status_reacquire_radius_fraction))
        )
        self.motion_recovery_threshold = max(
            0.05, min(1.0, float(strategy.enemy_status_motion_recovery_threshold))
        )
        self.disarm_confidence_threshold = max(
            0.05, min(1.0, float(strategy.enemy_status_disarm_confidence_threshold))
        )
        self.state_path = Path(strategy.enemy_status_state_path)
        self.log_path = Path(strategy.enemy_status_log_path)
        self.records: dict[int, EnemyStatusRecord] = {}
        self.track_aliases: dict[int, int] = {}
        self.learned_stun_seconds = self.base_stun_s
        self.total_events = 0
        self.total_stuns = 0
        self.total_disarms = 0
        self.total_recoveries = 0
        self.total_mixed_hits = 0
        self.episode_id = 1
        self.last_reset_reason = "init"
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.learned_stun_seconds = max(
            0.20, min(6.0, float(raw.get("learned_stun_seconds", self.base_stun_s)))
        )
        self.total_events = int(raw.get("total_events", 0))
        self.total_stuns = int(raw.get("total_stuns", 0))
        self.total_disarms = int(raw.get("total_disarms", 0))
        self.total_recoveries = int(raw.get("total_recoveries", 0))
        self.total_mixed_hits = int(raw.get("total_mixed_hits", 0))
        self.episode_id = max(1, int(raw.get("episode_id", 1)))

    def _save(self) -> None:
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "learned_stun_seconds": round(float(self.learned_stun_seconds), 4),
            "total_events": int(self.total_events),
            "total_stuns": int(self.total_stuns),
            "total_disarms": int(self.total_disarms),
            "total_recoveries": int(self.total_recoveries),
            "total_mixed_hits": int(self.total_mixed_hits),
            "episode_id": int(self.episode_id),
            "last_reset_reason": self.last_reset_reason,
            "active_records": [
                asdict(record)
                for record in self.records.values()
                if record.condition not in {EnemyCondition.DEAD.value, EnemyCondition.LOST.value}
            ][:32],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log(self, event: str, record: EnemyStatusRecord, now: float, **extra) -> None:
        self.total_events += 1
        record.event_id = f"enemy-{record.track_id}-{event}-{int(now * 1000)}"
        payload = {
            "t": float(now),
            "event": str(event),
            "event_id": record.event_id,
            "episode_id": self.episode_id,
            "record": asdict(record),
            **extra,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._save()

    def reset_episode(self, reason: str, now: float) -> None:
        if not self.enabled:
            return
        self.records.clear()
        self.track_aliases.clear()
        self.episode_id += 1
        self.last_reset_reason = str(reason)
        placeholder = EnemyStatusRecord(track_id=0, first_seen_at=now, last_seen_at=now)
        self._log("episode_reset", placeholder, now, reason=reason)

    @staticmethod
    def _normalize_source(action_kind: str) -> str:
        source = str(action_kind or "unknown").lower()
        if source == "strike":
            return "melee"
        if source == "bat_auto_throw":
            return "throw"
        return source

    def _make_record(self, enemy: Blob, now: float) -> EnemyStatusRecord:
        record = EnemyStatusRecord(
            track_id=int(enemy.track_id),
            condition=EnemyCondition.ACTIVE.value,
            confidence=max(0.35, min(0.95, float(enemy.live_probability))),
            first_seen_at=now,
            last_seen_at=now,
            last_state_change_at=now,
            anchor_x=float(enemy.aim_point[0]),
            anchor_y=float(enemy.aim_point[1]),
            weapon_before=str(enemy.enemy_weapon_variant or "unknown"),
            weapon_after=str(enemy.enemy_weapon_variant or "unknown"),
        )
        self.records[record.track_id] = record
        return record

    def _transfer_recent_record(self, enemy: Blob, world: WorldState) -> EnemyStatusRecord | None:
        if not enemy.track_id:
            return None
        now = float(world.timestamp)
        radius = min(world.frame_width, world.frame_height) * self.reacquire_radius_fraction
        candidates = [
            record for record in self.records.values()
            if record.track_id != int(enemy.track_id)
            and record.combo_active
            and now - record.last_seen_at <= self.lost_memory_s
            and math.dist((record.anchor_x, record.anchor_y), enemy.aim_point) <= radius
        ]
        if not candidates:
            return None
        record = min(candidates, key=lambda r: math.dist((r.anchor_x, r.anchor_y), enemy.aim_point))
        old_id = record.track_id
        self.records.pop(old_id, None)
        self.track_aliases[int(old_id)] = int(enemy.track_id)
        record.track_id = int(enemy.track_id)
        record.last_seen_at = now
        record.anchor_x, record.anchor_y = map(float, enemy.aim_point)
        self.records[record.track_id] = record
        self._log("track_reacquired", record, now, old_track_id=old_id)
        return record

    def _record_for_enemy(self, enemy: Blob, world: WorldState) -> EnemyStatusRecord:
        track_id = int(enemy.track_id)
        record = self.records.get(track_id)
        if record is None:
            record = self._transfer_recent_record(enemy, world)
        if record is None:
            record = self._make_record(enemy, float(world.timestamp))
        return record

    @staticmethod
    def _debris_near(world: WorldState, point: tuple[float, float]) -> float:
        radius = min(world.frame_width, world.frame_height) * 0.20
        best = 0.0
        for blob in world.ignored_red:
            distance = math.dist(blob.center, point)
            if distance > radius:
                continue
            proximity = 1.0 - distance / max(1.0, radius)
            corpse = max(float(blob.fragmentation), 1.0 - float(blob.live_probability))
            best = max(best, 0.60 * proximity + 0.40 * corpse)
        return max(0.0, min(1.0, best))

    def _mark_recovered(self, record: EnemyStatusRecord, now: float, reason: str) -> None:
        observed = max(0.20, min(6.0, now - record.last_hit_at))
        self.learned_stun_seconds = self.learned_stun_seconds * 0.82 + observed * 0.18
        record.condition = EnemyCondition.RECOVERED.value
        record.confidence = max(record.confidence, 0.72)
        record.recovery_probability = 1.0
        record.recovered_count += 1
        record.combo_hits = 0
        record.combo_started_at = -1e9
        record.combo_deadline = -1e9
        record.stunned_until = -1e9
        record.last_state_change_at = now
        self.total_recoveries += 1
        self._log("recovered", record, now, reason=reason, observed_stun_seconds=observed)

    def update(self, world: WorldState) -> None:
        if not self.enabled:
            return
        now = float(world.timestamp)
        visible_ids: set[int] = set()
        for enemy in world.enemies:
            if not enemy.track_id:
                continue
            record = self._record_for_enemy(enemy, world)
            visible_ids.add(record.track_id)
            record.last_seen_at = now
            record.lost_since = -1e9
            record.anchor_x, record.anchor_y = map(float, enemy.aim_point)
            current_weapon = str(enemy.enemy_weapon_variant or "unknown")
            if current_weapon != "unknown" and not record.disarmed:
                record.weapon_after = current_weapon

            if record.kill_confirmed:
                record.condition = EnemyCondition.DEAD.value
            elif record.condition in {EnemyCondition.STUNNED.value, EnemyCondition.DISARMED.value}:
                elapsed = max(0.0, now - record.last_hit_at)
                duration = max(self.learned_stun_seconds, record.stunned_until - record.last_hit_at)
                record.recovery_probability = max(0.0, min(1.0, elapsed / max(0.20, duration + self.recovery_grace_s)))
                weapon_reacquired = bool(
                    record.disarmed
                    and record.weapon_after == "unknown"
                    and now >= record.stunned_until
                    and current_weapon != "unknown"
                    and float(enemy.enemy_weapon_confidence) >= 0.58
                )
                if weapon_reacquired:
                    record.weapon_after = current_weapon
                    record.disarmed = False
                    record.disarm_confidence *= 0.55
                visually_recovered = bool(
                    now >= record.stunned_until
                    and (
                        float(enemy.motion_score) >= self.motion_recovery_threshold
                        or float(enemy.threat_score) >= 0.72
                        or weapon_reacquired
                    )
                )
                if visually_recovered:
                    self._mark_recovered(record, now, "motion/threat/weapon resumed")
                elif now >= record.stunned_until:
                    record.condition = EnemyCondition.RECOVERING.value
                    record.confidence = max(record.confidence, 0.62)
                    record.last_state_change_at = now
            elif record.condition == EnemyCondition.RECOVERING.value:
                elapsed_after = now - record.stunned_until
                record.recovery_probability = max(0.55, min(1.0, 0.55 + elapsed_after / max(0.3, self.recovery_grace_s * 3.0)))
                if (
                    float(enemy.motion_score) >= self.motion_recovery_threshold
                    or float(enemy.threat_score) >= 0.68
                    or elapsed_after >= self.recovery_grace_s * 2.5
                ):
                    self._mark_recovered(record, now, "recovery grace elapsed")
            elif record.condition == EnemyCondition.RECOVERED.value:
                record.condition = EnemyCondition.ACTIVE.value
                record.confidence = max(0.55, float(enemy.live_probability))
                record.recovery_probability = 0.0
                record.last_state_change_at = now

            if record.combo_hits > 0 and now > record.combo_deadline and record.condition not in {
                EnemyCondition.DEAD.value,
                EnemyCondition.RECOVERED.value,
            }:
                self._mark_recovered(record, now, "mixed combo window expired")

            self._annotate_blob(enemy, record, now)

        for track_id, record in list(self.records.items()):
            if track_id == 0 or track_id in visible_ids or record.kill_confirmed:
                continue
            if self._debris_near(world, (record.anchor_x, record.anchor_y)) >= 0.56:
                record.kill_confirmed = True
                record.condition = EnemyCondition.DEAD.value
                record.confidence = 0.92
                record.last_state_change_at = now
                self._log("death_from_debris", record, now)
                continue
            if record.lost_since < -1e8:
                record.lost_since = now
            if now - record.last_seen_at > self.lost_memory_s:
                record.condition = EnemyCondition.LOST.value
                record.confidence = max(0.20, record.confidence * 0.75)

        self.annotate(world)

    def on_attack_outcome(self, outcome: AttackOutcome, world: WorldState) -> EnemyStatusRecord | None:
        if not self.enabled:
            return None
        original_track_id = int(outcome.target_track_id or 0)
        track_id = int(self.track_aliases.get(original_track_id, original_track_id))
        enemy = next((e for e in world.enemies if int(e.track_id) == track_id), None)
        record = self.records.get(track_id)
        if record is None and enemy is not None:
            record = self._record_for_enemy(enemy, world)
        if record is None:
            return None
        now = float(world.timestamp)
        source = self._normalize_source(outcome.action_kind)

        if outcome.label == "kill":
            record.kill_confirmed = True
            record.condition = EnemyCondition.DEAD.value
            record.confidence = max(0.88, float(outcome.confidence))
            record.last_state_change_at = now
            record.last_damage_source = source
            self._log("kill", record, now, outcome=asdict(outcome))
        elif outcome.label in {"hit", "disarm"}:
            if source in self.NONLETHAL_COMBO_ACTIONS:
                if now <= record.combo_deadline and record.condition != EnemyCondition.RECOVERED.value:
                    record.combo_hits += 1
                else:
                    record.combo_hits = 1
                    record.combo_started_at = now
                record.combo_hits = min(99, record.combo_hits)
                record.combo_deadline = now + self.combo_window_s
                record.mixed_hits_total += 1
                record.hit_sources[source] = int(record.hit_sources.get(source, 0)) + 1
                self.total_mixed_hits += 1
            record.last_hit_at = now
            record.last_damage_source = source
            record.stunned_until = now + max(self.base_stun_s, self.learned_stun_seconds)
            record.recovery_probability = 0.0
            record.condition = EnemyCondition.STUNNED.value
            record.confidence = max(0.68, float(outcome.confidence))
            record.last_state_change_at = now
            self.total_stuns += 1
            event = "stun"
            if outcome.label == "disarm" and float(outcome.confidence) >= self.disarm_confidence_threshold:
                record.disarmed = True
                record.weapon_after = "unknown"
                record.disarm_confidence = max(record.disarm_confidence, float(outcome.confidence))
                record.condition = EnemyCondition.DISARMED.value
                self.total_disarms += 1
                event = "disarm"
            self._log(event, record, now, outcome=asdict(outcome))
        elif outcome.label in {"miss", "blocked", "dry_fire"}:
            self._log("attack_no_status_change", record, now, outcome=asdict(outcome))

        if enemy is not None:
            self._annotate_blob(enemy, record, now)
        self.annotate(world)
        return record

    def _annotate_blob(self, enemy: Blob, record: EnemyStatusRecord, now: float) -> None:
        enemy.enemy_status = record.condition
        enemy.enemy_status_confidence = float(record.confidence)
        enemy.enemy_stunned = record.condition in {
            EnemyCondition.STUNNED.value,
            EnemyCondition.DISARMED.value,
            EnemyCondition.RECOVERING.value,
        }
        enemy.enemy_disarmed = bool(record.disarmed)
        enemy.enemy_recovery_probability = float(record.recovery_probability)
        enemy.enemy_mixed_hits = int(record.mixed_hits_total)
        enemy.enemy_combo_hits = int(record.combo_hits)
        enemy.enemy_combo_required_hits = int(self.combo_required_hits)
        enemy.enemy_combo_seconds_left = max(0.0, record.combo_deadline - now) if record.combo_hits else 0.0
        enemy.enemy_last_damage_source = str(record.last_damage_source)

    def priority_target(self, world: WorldState) -> Blob | None:
        visible = {int(enemy.track_id): enemy for enemy in world.enemies if enemy.track_id}
        candidates: list[tuple[float, Blob]] = []
        for track_id, record in self.records.items():
            enemy = visible.get(track_id)
            if enemy is None or record.kill_confirmed:
                continue
            score = 0.0
            status_priority = False
            if record.combo_active:
                score += 8.0 + record.combo_hits * 2.5
                status_priority = True
            if record.disarmed:
                score += 2.0
                status_priority = True
            if record.condition == EnemyCondition.RECOVERING.value:
                score += 3.0
                status_priority = True
            if status_priority:
                score += max(0.0, 1.0 - record.recovery_probability)
                candidates.append((score, enemy))
        return max(candidates, key=lambda pair: pair[0], default=(0.0, None))[1]

    def confirm_priority_kill(self, world: WorldState, reason: str = "kill_counter") -> EnemyStatusRecord | None:
        target = self.priority_target(world)
        record = self.records.get(int(target.track_id)) if target is not None else None
        if record is None:
            active = [
                r for r in self.records.values()
                if r.condition not in {EnemyCondition.DEAD.value, EnemyCondition.LOST.value}
            ]
            record = max(active, key=lambda r: (r.combo_hits, r.last_hit_at), default=None)
        if record is None:
            return None
        now = float(world.timestamp)
        record.kill_confirmed = True
        record.condition = EnemyCondition.DEAD.value
        record.confidence = max(record.confidence, 0.90)
        record.last_state_change_at = now
        self._log("kill_confirmed", record, now, reason=reason)
        self.annotate(world)
        return record

    def get(self, track_id: int) -> EnemyStatusRecord | None:
        resolved = int(self.track_aliases.get(int(track_id), int(track_id)))
        return self.records.get(resolved)

    def annotate(self, world: WorldState) -> None:
        priority = self.priority_target(world)
        record = self.records.get(int(priority.track_id)) if priority is not None else None
        if record is None:
            active_records = [
                r for r in self.records.values()
                if r.condition not in {EnemyCondition.DEAD.value, EnemyCondition.LOST.value}
            ]
            record = max(
                active_records,
                key=lambda r: (r.combo_hits, r.disarmed, r.last_hit_at),
                default=None,
            )
        world.enemy_status_target_id = int(record.track_id) if record else 0
        world.enemy_status_state = str(record.condition) if record else EnemyCondition.UNKNOWN.value
        world.enemy_status_confidence = float(record.confidence) if record else 0.0
        world.enemy_status_combo_hits = int(record.combo_hits) if record else 0
        world.enemy_status_combo_required_hits = int(self.combo_required_hits)
        world.enemy_status_combo_seconds_left = (
            max(0.0, record.combo_deadline - float(world.timestamp)) if record and record.combo_hits else 0.0
        )
        world.enemy_status_disarmed = bool(record.disarmed) if record else False
        world.enemy_status_recovery_probability = float(record.recovery_probability) if record else 0.0
        world.enemy_status_last_damage_source = str(record.last_damage_source) if record else "none"
        world.enemy_status_learned_stun_seconds = float(self.learned_stun_seconds)
        world.enemy_status_active_stuns = sum(
            1 for r in self.records.values()
            if r.condition in {
                EnemyCondition.STUNNED.value,
                EnemyCondition.DISARMED.value,
                EnemyCondition.RECOVERING.value,
            }
        )
        world.enemy_status_event_id = str(record.event_id) if record else ""
