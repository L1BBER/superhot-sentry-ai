from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from .models import Blob, BulletTrack, WorldState


class EnemyWeaponState(str, Enum):
    UNKNOWN = "unknown"
    UNARMED = "unarmed"
    ARMED_IDLE = "armed_idle"
    AIMING = "aiming"
    FIRING = "firing"
    BURST_ACTIVE = "burst_active"
    RELOADING = "reloading"
    STUNNED = "stunned"
    DISARMED = "disarmed"
    RUNNING_TO_WEAPON = "running_to_weapon"
    REARMING = "rearming"
    LOST = "lost"


FIREARMS = {"pistol", "shotgun", "rifle", "unknown_firearm"}
MELEE = {"baseball_bat", "katana", "pipe", "unknown_melee"}
ARMED = FIREARMS | MELEE


@dataclass(slots=True)
class EnemyWeaponRecord:
    track_id: int
    state: str = EnemyWeaponState.UNKNOWN.value
    weapon_variant: str = "unknown"
    confidence: float = 0.0
    first_seen_at: float = 0.0
    last_seen_at: float = 0.0
    last_state_change_at: float = 0.0
    raw_variant: str = "unknown"
    raw_confidence: float = 0.0
    raw_state_hint: str = "unknown"
    raw_state_confidence: float = 0.0
    aiming_score: float = 0.0
    firing_score: float = 0.0
    shots_observed: int = 0
    last_shot_at: float = -1e9
    expected_ready_at: float = -1e9
    burst_until: float = -1e9
    reload_seconds_estimate: float = 0.0
    nearest_item_track_id: int = 0
    nearest_item_distance: float = 1e9
    previous_item_distance: float = 1e9
    pursuit_score: float = 0.0
    rearmed_count: int = 0
    disarmed_count: int = 0
    variant_votes: list[str] = field(default_factory=list)
    state_votes: list[str] = field(default_factory=list)
    event_id: str = ""

    @property
    def armed(self) -> bool:
        return self.weapon_variant in ARMED


class EnemyWeaponStateTracker:
    """Temporal enemy weapon state for target selection and pre-shot threat prediction.

    The visual classifier is deliberately a weak prior. Stable weapon identity comes from a short
    vote window, verified bullets are associated back to their likely shooter, and disarm/stun
    evidence from EnemyStatusTracker overrides any single black silhouette frame.
    """

    def __init__(self, config) -> None:
        strategy = config.strategy
        self.enabled = bool(strategy.enemy_weapon_tracker_enabled)
        self.state_path = Path(strategy.enemy_weapon_state_path)
        self.log_path = Path(strategy.enemy_weapon_log_path)
        self.weapon_confirm_frames = max(1, int(strategy.enemy_weapon_confirm_frames))
        self.unarmed_confirm_frames = max(1, int(strategy.enemy_weapon_unarmed_confirm_frames))
        self.vote_window = max(3, int(strategy.enemy_weapon_vote_window_frames))
        self.raw_min_confidence = max(0.05, min(1.0, float(strategy.enemy_weapon_min_confidence)))
        self.aiming_threshold = max(0.05, min(1.0, float(strategy.enemy_weapon_aiming_threshold)))
        self.firing_threshold = max(0.05, min(1.0, float(strategy.enemy_weapon_firing_threshold)))
        self.lost_grace_s = max(0.2, float(strategy.enemy_weapon_lost_grace_ms) / 1000.0)
        self.shot_radius_fraction = max(0.04, min(0.45, float(strategy.enemy_weapon_shot_source_radius_fraction)))
        self.pursuit_progress_threshold = max(0.001, float(strategy.enemy_weapon_pursuit_progress_threshold))
        self.pursuit_item_radius_fraction = max(0.04, min(0.5, float(strategy.enemy_weapon_pursuit_item_radius_fraction)))
        self.rearm_radius_fraction = max(0.02, min(0.25, float(strategy.enemy_weapon_rearm_radius_fraction)))
        self.rifle_burst_s = max(0.10, float(strategy.enemy_weapon_rifle_burst_ms) / 1000.0)
        self.initial_cycles = {
            "pistol": max(0.15, float(strategy.enemy_weapon_pistol_cycle_ms) / 1000.0),
            "shotgun": max(0.15, float(strategy.enemy_weapon_shotgun_cycle_ms) / 1000.0),
            "rifle": max(0.15, float(strategy.enemy_weapon_rifle_cycle_ms) / 1000.0),
            "unknown_firearm": max(0.15, float(strategy.enemy_weapon_unknown_firearm_cycle_ms) / 1000.0),
        }
        self.learned_cycles = dict(self.initial_cycles)
        self.records: dict[int, EnemyWeaponRecord] = {}
        self.seen_bullet_ids: set[int] = set()
        self.total_shots = 0
        self.total_disarms = 0
        self.total_rearms = 0
        self.total_pursuits = 0
        self.episode_id = 1
        self.last_reset_reason = "init"
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        learned = raw.get("learned_cycles", {}) or {}
        for variant, default in self.initial_cycles.items():
            try:
                self.learned_cycles[variant] = max(0.15, min(4.0, float(learned.get(variant, default))))
            except Exception:
                self.learned_cycles[variant] = default
        self.total_shots = int(raw.get("total_shots", 0))
        self.total_disarms = int(raw.get("total_disarms", 0))
        self.total_rearms = int(raw.get("total_rearms", 0))
        self.total_pursuits = int(raw.get("total_pursuits", 0))
        self.episode_id = max(1, int(raw.get("episode_id", 1)))

    def _save(self) -> None:
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "episode_id": self.episode_id,
            "last_reset_reason": self.last_reset_reason,
            "learned_cycles": {k: round(float(v), 4) for k, v in self.learned_cycles.items()},
            "total_shots": self.total_shots,
            "total_disarms": self.total_disarms,
            "total_rearms": self.total_rearms,
            "total_pursuits": self.total_pursuits,
            "active_records": [asdict(r) for r in self.records.values() if r.state != EnemyWeaponState.LOST.value][:32],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log(self, event: str, record: EnemyWeaponRecord, now: float, **extra) -> None:
        record.event_id = f"enemy-weapon-{record.track_id}-{event}-{int(now * 1000)}"
        payload = {
            "t": float(now), "event": event, "event_id": record.event_id,
            "episode_id": self.episode_id, "record": asdict(record), **extra,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._save()

    def reset_episode(self, reason: str, now: float) -> None:
        if not self.enabled:
            return
        self.records.clear()
        self.seen_bullet_ids.clear()
        self.episode_id += 1
        self.last_reset_reason = str(reason)
        placeholder = EnemyWeaponRecord(0, first_seen_at=now, last_seen_at=now)
        self._log("episode_reset", placeholder, now, reason=reason)

    def _record(self, enemy: Blob, now: float) -> EnemyWeaponRecord:
        record = self.records.get(int(enemy.track_id))
        if record is None:
            record = EnemyWeaponRecord(
                track_id=int(enemy.track_id), first_seen_at=now, last_seen_at=now,
                last_state_change_at=now,
            )
            self.records[record.track_id] = record
        return record

    @staticmethod
    def _vote(values: list[str], minimum: int) -> tuple[str, int]:
        counts: dict[str, int] = {}
        for value in values:
            if value == "unknown":
                continue
            counts[value] = counts.get(value, 0) + 1
        if not counts:
            return "unknown", 0
        value, count = max(counts.items(), key=lambda row: row[1])
        return (value, count) if count >= minimum else ("unknown", count)

    def _update_visual_identity(self, record: EnemyWeaponRecord, enemy: Blob, now: float) -> None:
        raw_variant = str(enemy.enemy_weapon_variant or "unknown")
        raw_conf = float(enemy.enemy_weapon_confidence)
        raw_hint = str(enemy.enemy_weapon_visual_state or "unknown")
        raw_hint_conf = float(enemy.enemy_weapon_state_confidence)
        record.raw_variant = raw_variant
        record.raw_confidence = raw_conf
        record.raw_state_hint = raw_hint
        record.raw_state_confidence = raw_hint_conf
        record.aiming_score = float(enemy.enemy_aiming_score)
        record.firing_score = float(enemy.enemy_firing_score)

        vote_variant = raw_variant if raw_conf >= self.raw_min_confidence else "unknown"
        record.variant_votes.append(vote_variant)
        del record.variant_votes[:-self.vote_window]
        minimum = self.unarmed_confirm_frames if vote_variant == "unarmed" else self.weapon_confirm_frames
        consecutive = 0
        if vote_variant != "unknown":
            for value in reversed(record.variant_votes):
                if value != vote_variant:
                    break
                consecutive += 1
        if consecutive >= minimum:
            confirmed, count = vote_variant, consecutive
        else:
            confirmed, count = self._vote(record.variant_votes, minimum)
        if confirmed != "unknown":
            old = record.weapon_variant
            record.weapon_variant = confirmed
            record.confidence = max(record.confidence * 0.72, min(0.99, raw_conf * (0.72 + 0.08 * count)))
            if old in {"unarmed", "unknown"} and confirmed in ARMED:
                record.rearmed_count += 1
                self.total_rearms += 1
                self._log("rearmed", record, now, old_variant=old, new_variant=confirmed)
        elif record.weapon_variant == "unknown":
            record.confidence = max(record.confidence * 0.9, raw_conf * 0.55)

        vote_state = raw_hint if raw_hint_conf >= self.raw_min_confidence else "unknown"
        record.state_votes.append(vote_state)
        del record.state_votes[:-self.vote_window]

    @staticmethod
    def _distance_to_ray(point: tuple[float, float], origin: tuple[float, float], direction: tuple[float, float]) -> tuple[float, float]:
        dx, dy = direction
        norm = math.hypot(dx, dy)
        if norm <= 1e-6:
            return 1e9, -1.0
        ux, uy = dx / norm, dy / norm
        px, py = point[0] - origin[0], point[1] - origin[1]
        along = px * ux + py * uy
        nearest = (origin[0] + ux * along, origin[1] + uy * along)
        return math.dist(point, nearest), along

    def _associate_shots(self, world: WorldState) -> dict[int, list[BulletTrack]]:
        associations: dict[int, list[BulletTrack]] = {}
        if not world.enemies:
            return associations
        radius = min(world.frame_width, world.frame_height) * self.shot_radius_fraction
        for bullet in world.bullets:
            bullet_id = int(bullet.track_id)
            if bullet_id <= 0 or bullet_id in self.seen_bullet_ids:
                continue
            best: tuple[float, Blob] | None = None
            # The shooter lies behind the projectile along the inverse velocity ray.
            inverse = (-float(bullet.vx), -float(bullet.vy))
            for enemy in world.enemies:
                if not enemy.track_id:
                    continue
                perpendicular, along = self._distance_to_ray(enemy.aim_point, bullet.point, inverse)
                if along < -radius * 0.15 or along > radius * 4.5 or perpendicular > radius:
                    continue
                score = perpendicular + max(0.0, along) * 0.06
                if best is None or score < best[0]:
                    best = (score, enemy)
            if best is not None:
                associations.setdefault(int(best[1].track_id), []).append(bullet)
                self.seen_bullet_ids.add(bullet_id)
        if len(self.seen_bullet_ids) > 4096:
            self.seen_bullet_ids.clear()
        return associations

    def _nearest_weapon_item(self, enemy: Blob, world: WorldState) -> tuple[int, float]:
        candidates = [
            item for item in world.items
            if item.item_kind in {"firearm", "melee", "unknown"}
            or item.item_variant in ARMED
        ]
        if not candidates:
            return 0, 1e9
        item = min(candidates, key=lambda b: math.dist(enemy.center, b.center))
        return int(item.track_id), float(math.dist(enemy.center, item.center))

    def _set_state(self, record: EnemyWeaponRecord, state: str, now: float, reason: str) -> None:
        if record.state == state:
            return
        old = record.state
        record.state = state
        record.last_state_change_at = now
        if state == EnemyWeaponState.DISARMED.value:
            record.disarmed_count += 1
            self.total_disarms += 1
        if state == EnemyWeaponState.RUNNING_TO_WEAPON.value:
            self.total_pursuits += 1
        self._log("state_change", record, now, old_state=old, new_state=state, reason=reason)

    def _register_shot(self, record: EnemyWeaponRecord, now: float, count: int) -> None:
        if count <= 0:
            return
        interval = now - record.last_shot_at
        variant = record.weapon_variant if record.weapon_variant in FIREARMS else "unknown_firearm"
        # Learn the cycle only from plausible separate trigger events, not bullets within one burst.
        if 0.18 <= interval <= 4.0 and not (variant == "rifle" and interval <= self.rifle_burst_s * 1.25):
            previous = self.learned_cycles.get(variant, self.initial_cycles["unknown_firearm"])
            self.learned_cycles[variant] = previous * 0.82 + interval * 0.18
        record.last_shot_at = now
        record.shots_observed += count
        self.total_shots += count
        cycle = self.learned_cycles.get(variant, self.initial_cycles["unknown_firearm"])
        record.reload_seconds_estimate = cycle
        record.expected_ready_at = now + cycle
        if variant == "rifle":
            record.burst_until = now + self.rifle_burst_s
        self._log("shot_observed", record, now, bullet_count=count, cycle_seconds=cycle)

    @staticmethod
    def _state_threat(state: str) -> float:
        return {
            EnemyWeaponState.FIRING.value: 1.00,
            EnemyWeaponState.BURST_ACTIVE.value: 1.00,
            EnemyWeaponState.AIMING.value: 0.90,
            EnemyWeaponState.ARMED_IDLE.value: 0.66,
            EnemyWeaponState.RUNNING_TO_WEAPON.value: 0.64,
            EnemyWeaponState.REARMING.value: 0.52,
            EnemyWeaponState.RELOADING.value: 0.30,
            EnemyWeaponState.UNARMED.value: 0.18,
            EnemyWeaponState.STUNNED.value: 0.08,
            EnemyWeaponState.DISARMED.value: 0.06,
            EnemyWeaponState.UNKNOWN.value: 0.42,
            EnemyWeaponState.LOST.value: 0.0,
        }.get(state, 0.42)

    def update(self, world: WorldState) -> None:
        if not self.enabled:
            return
        now = float(world.timestamp)
        shot_map = self._associate_shots(world)
        visible_ids: set[int] = set()
        min_dim = max(1.0, min(world.frame_width, world.frame_height))
        pursuit_radius = min_dim * self.pursuit_item_radius_fraction
        rearm_radius = min_dim * self.rearm_radius_fraction

        for enemy in world.enemies:
            if not enemy.track_id:
                continue
            visible_ids.add(int(enemy.track_id))
            record = self._record(enemy, now)
            record.last_seen_at = now
            self._update_visual_identity(record, enemy, now)
            shots = shot_map.get(int(enemy.track_id), [])
            if shots:
                self._register_shot(record, now, len(shots))

            status = str(enemy.enemy_status or "unknown")
            if enemy.enemy_disarmed or status == "disarmed":
                record.weapon_variant = "unarmed"
                record.confidence = max(record.confidence, float(enemy.enemy_status_confidence), 0.78)
                self._set_state(record, EnemyWeaponState.DISARMED.value, now, "Enemy Status Tracker disarm")
            elif enemy.enemy_stunned or status in {"stunned", "recovering"}:
                self._set_state(record, EnemyWeaponState.STUNNED.value, now, "enemy stunned/recovering")
            elif shots or record.firing_score >= self.firing_threshold or record.raw_state_hint == "firing":
                state = EnemyWeaponState.BURST_ACTIVE.value if record.weapon_variant == "rifle" else EnemyWeaponState.FIRING.value
                self._set_state(record, state, now, "bullet/source firing evidence")
            elif now < record.burst_until:
                self._set_state(record, EnemyWeaponState.BURST_ACTIVE.value, now, "rifle burst still active")
            elif now < record.expected_ready_at and record.weapon_variant in FIREARMS:
                self._set_state(record, EnemyWeaponState.RELOADING.value, now, "post-shot cycle")
            else:
                item_id, item_distance = self._nearest_weapon_item(enemy, world)
                record.nearest_item_track_id = item_id
                record.previous_item_distance, previous = item_distance, record.nearest_item_distance
                record.nearest_item_distance = item_distance
                progress = 0.0 if previous >= 1e8 else max(0.0, previous - item_distance) / min_dim
                record.pursuit_score = record.pursuit_score * 0.68 + progress * 0.32
                explicit_pursuit = record.raw_state_hint == "running_to_weapon" and record.raw_state_confidence >= self.raw_min_confidence
                unarmed = record.weapon_variant == "unarmed"
                if unarmed and item_id and item_distance <= rearm_radius:
                    self._set_state(record, EnemyWeaponState.REARMING.value, now, "reached floor weapon")
                elif unarmed and item_id and item_distance <= pursuit_radius and (
                    explicit_pursuit or record.pursuit_score >= self.pursuit_progress_threshold
                ):
                    self._set_state(record, EnemyWeaponState.RUNNING_TO_WEAPON.value, now, "distance to weapon decreasing")
                elif unarmed:
                    self._set_state(record, EnemyWeaponState.UNARMED.value, now, "stable unarmed visual")
                elif record.weapon_variant in ARMED:
                    aiming = max(record.aiming_score, 1.0 if record.raw_state_hint == "aiming" else 0.0)
                    if aiming >= self.aiming_threshold:
                        self._set_state(record, EnemyWeaponState.AIMING.value, now, "weapon aligned toward player")
                    else:
                        self._set_state(record, EnemyWeaponState.ARMED_IDLE.value, now, "armed but not firing")
                else:
                    self._set_state(record, EnemyWeaponState.UNKNOWN.value, now, "insufficient stable weapon evidence")

            # State-aware threat replaces the old black-pixel-only estimate while retaining visual proximity.
            state_threat = self._state_threat(record.state)
            variant_bonus = {"rifle": 0.08, "shotgun": 0.07, "pistol": 0.05}.get(record.weapon_variant, 0.0)
            enemy.threat_score = max(0.0, min(1.0, 0.36 * float(enemy.threat_score) + 0.64 * state_threat + variant_bonus))
            self._annotate_blob(enemy, record, now)

        for track_id, record in list(self.records.items()):
            if track_id in visible_ids or track_id == 0:
                continue
            if now - record.last_seen_at > self.lost_grace_s:
                self._set_state(record, EnemyWeaponState.LOST.value, now, "track not visible")

        self.annotate(world)

    def _annotate_blob(self, enemy: Blob, record: EnemyWeaponRecord, now: float) -> None:
        enemy.enemy_weapon_state = record.state
        enemy.enemy_weapon_state_confidence = float(record.confidence)
        enemy.enemy_weapon_ready_in_seconds = max(0.0, record.expected_ready_at - now)
        enemy.enemy_weapon_aiming = record.state == EnemyWeaponState.AIMING.value
        enemy.enemy_weapon_firing = record.state in {EnemyWeaponState.FIRING.value, EnemyWeaponState.BURST_ACTIVE.value}
        enemy.enemy_weapon_reloading = record.state == EnemyWeaponState.RELOADING.value
        enemy.enemy_weapon_running_to_item = record.state in {
            EnemyWeaponState.RUNNING_TO_WEAPON.value, EnemyWeaponState.REARMING.value,
        }
        enemy.enemy_weapon_target_item_id = int(record.nearest_item_track_id)
        enemy.enemy_weapon_shots_observed = int(record.shots_observed)

    def priority_target(self, world: WorldState) -> Blob | None:
        candidates: list[tuple[float, Blob]] = []
        for enemy in world.enemies:
            record = self.records.get(int(enemy.track_id))
            if record is None:
                continue
            score = self._state_threat(record.state) * 8.0 + float(enemy.threat_score) * 3.0
            if record.weapon_variant == "rifle":
                score += 0.8
            elif record.weapon_variant == "shotgun":
                score += 0.65
            if record.state in {EnemyWeaponState.STUNNED.value, EnemyWeaponState.DISARMED.value, EnemyWeaponState.RELOADING.value}:
                score -= 2.4
            if enemy.enemy_combo_hits > 0:
                score -= 5.0  # EnemyStatusTracker owns unfinished takedown priority.
            candidates.append((score, enemy))
        score, target = max(candidates, key=lambda pair: pair[0], default=(-1e9, None))
        return target if target is not None and score >= 4.0 else None

    def get(self, track_id: int) -> EnemyWeaponRecord | None:
        return self.records.get(int(track_id))

    def annotate(self, world: WorldState) -> None:
        target = self.priority_target(world)
        record = self.records.get(int(target.track_id)) if target is not None else None
        if record is None:
            visible = [self.records.get(int(e.track_id)) for e in world.enemies if e.track_id]
            visible = [r for r in visible if r is not None]
            record = max(visible, key=lambda r: self._state_threat(r.state), default=None)
        world.enemy_weapon_target_id = int(record.track_id) if record else 0
        world.enemy_weapon_state = str(record.state) if record else EnemyWeaponState.UNKNOWN.value
        world.enemy_weapon_variant = str(record.weapon_variant) if record else "unknown"
        world.enemy_weapon_state_confidence = float(record.confidence) if record else 0.0
        world.enemy_weapon_ready_in_seconds = max(0.0, record.expected_ready_at - float(world.timestamp)) if record else 0.0
        world.enemy_weapon_aiming_score = float(record.aiming_score) if record else 0.0
        world.enemy_weapon_firing_score = float(record.firing_score) if record else 0.0
        world.enemy_weapon_target_item_id = int(record.nearest_item_track_id) if record else 0
        world.enemy_weapon_shots_observed = int(record.shots_observed) if record else 0
        world.enemy_weapon_armed_count = sum(1 for r in self.records.values() if r.armed and r.state != EnemyWeaponState.LOST.value)
        world.enemy_weapon_aiming_count = sum(
            1 for r in self.records.values()
            if r.state in {EnemyWeaponState.AIMING.value, EnemyWeaponState.FIRING.value, EnemyWeaponState.BURST_ACTIVE.value}
        )
        world.enemy_weapon_event_id = str(record.event_id) if record else ""
