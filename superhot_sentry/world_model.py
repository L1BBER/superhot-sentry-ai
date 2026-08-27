from __future__ import annotations

import math
from dataclasses import dataclass

from .config import AppConfig
from .models import Blob, WorldState


@dataclass(slots=True)
class _Track:
    track_id: int
    category: str
    center_x: float
    center_y: float
    w: float
    h: float
    area: float
    confidence: float
    live_probability: float
    item_kind: str
    item_kind_confidence: float
    item_variant: str
    item_variant_confidence: float
    enemy_weapon_variant: str
    enemy_weapon_confidence: float
    zone: str
    aim_x: float
    aim_y: float
    threat_score: float
    first_seen: float
    last_seen: float
    seen_count: int = 1
    missed_frames: int = 0
    vx: float = 0.0
    vy: float = 0.0

    def predicted_center(self, timestamp: float) -> tuple[float, float]:
        dt = max(0.0, min(0.7, timestamp - self.last_seen))
        return self.center_x + self.vx * dt, self.center_y + self.vy * dt


class PersistentWorldModel:
    """Assign stable identities to enemies and floor weapons.

    Vision detections are intentionally conservative and can disappear for a frame while the
    camera turns or an object is partly occluded. The old controller treated every frame as a new
    world, which made it abandon a gun or switch enemies. This tracker keeps identity and short
    memory, while never promoting an invisible memory to an attackable LIVE target.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._next_id = 1
        self._enemy_tracks: dict[int, _Track] = {}
        self._item_tracks: dict[int, _Track] = {}

    def reset_level(self) -> None:
        self._enemy_tracks.clear()
        self._item_tracks.clear()

    @staticmethod
    def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.dist(a, b)

    def _match(
        self,
        blobs: list[Blob],
        tracks: dict[int, _Track],
        timestamp: float,
        width: int,
        height: int,
        category: str,
    ) -> None:
        diag = max(1.0, math.hypot(width, height))
        max_fraction = (
            float(self.config.strategy.full_enemy_track_match_fraction)
            if category == "enemy"
            else float(self.config.strategy.full_item_track_match_fraction)
        )
        max_distance = max(80.0, diag * max_fraction)
        unmatched_tracks = set(tracks)

        # Most confident / largest detections claim tracks first.
        for blob in sorted(blobs, key=lambda b: (b.confidence, b.area), reverse=True):
            best_id: int | None = None
            best_cost = float("inf")
            for track_id in unmatched_tracks:
                track = tracks[track_id]
                px, py = track.predicted_center(timestamp)
                distance = self._distance(blob.center, (px, py))
                if distance > max_distance:
                    continue
                area_ratio = abs(math.log(max(1.0, blob.area) / max(1.0, track.area)))
                kind_penalty = 0.0
                if category == "item" and blob.item_kind != "unknown" and track.item_kind != "unknown":
                    kind_penalty = 0.0 if blob.item_kind == track.item_kind else max_distance * 0.45
                cost = distance + min(max_distance, area_ratio * 55.0) + kind_penalty
                if cost < best_cost:
                    best_cost = cost
                    best_id = track_id

            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
                cx, cy = blob.center
                ax, ay = blob.aim_point
                tracks[best_id] = _Track(
                    best_id, category, cx, cy, blob.w, blob.h, blob.area, blob.confidence,
                    blob.live_probability, blob.item_kind, blob.item_kind_confidence,
                    blob.item_variant, blob.item_variant_confidence,
                    blob.enemy_weapon_variant, blob.enemy_weapon_confidence, blob.zone,
                    ax, ay, blob.threat_score, timestamp, timestamp,
                )
            else:
                track = tracks[best_id]
                dt = max(1e-3, timestamp - track.last_seen)
                cx, cy = blob.center
                raw_vx = (cx - track.center_x) / dt
                raw_vy = (cy - track.center_y) / dt
                alpha = 0.58
                track.vx = track.vx * (1.0 - alpha) + raw_vx * alpha
                track.vy = track.vy * (1.0 - alpha) + raw_vy * alpha
                track.center_x = cx
                track.center_y = cy
                track.w = blob.w
                track.h = blob.h
                track.area = blob.area
                track.confidence = max(blob.confidence, track.confidence * 0.88)
                track.live_probability = blob.live_probability
                if blob.item_kind != "unknown" or track.item_kind == "unknown":
                    track.item_kind = blob.item_kind
                    track.item_kind_confidence = max(
                        blob.item_kind_confidence, track.item_kind_confidence * 0.92
                    )
                if blob.item_variant != "unknown" or track.item_variant == "unknown":
                    if blob.item_variant_confidence >= track.item_variant_confidence * 0.82:
                        track.item_variant = blob.item_variant
                    track.item_variant_confidence = max(
                        blob.item_variant_confidence, track.item_variant_confidence * 0.92
                    )
                if blob.enemy_weapon_variant != "unknown" or track.enemy_weapon_variant == "unknown":
                    if blob.enemy_weapon_confidence >= track.enemy_weapon_confidence * 0.82:
                        track.enemy_weapon_variant = blob.enemy_weapon_variant
                    track.enemy_weapon_confidence = max(
                        blob.enemy_weapon_confidence, track.enemy_weapon_confidence * 0.92
                    )
                track.zone = blob.zone
                track.aim_x, track.aim_y = blob.aim_point
                track.threat_score = blob.threat_score
                track.last_seen = timestamp
                track.seen_count += 1
                track.missed_frames = 0
                unmatched_tracks.discard(best_id)

            track = tracks[best_id]
            blob.track_id = best_id
            blob.track_age = max(blob.track_age, track.seen_count)
            blob.missed_frames = 0
            blob.stable_score = min(1.0, track.seen_count / 5.0) * max(blob.confidence, 0.2)

        for track_id in unmatched_tracks:
            tracks[track_id].missed_frames += 1

    @staticmethod
    def _remembered_blob(track: _Track, timestamp: float, lifetime: float) -> Blob:
        px, py = track.predicted_center(timestamp)
        decay = max(0.0, 1.0 - (timestamp - track.last_seen) / max(0.01, lifetime))
        return Blob(
            int(round(px - track.w / 2.0)),
            int(round(py - track.h / 2.0)),
            int(round(track.w)),
            int(round(track.h)),
            float(track.area),
            confidence=float(track.confidence * decay),
            zone=track.zone,
            aim_x=float(track.aim_x + track.vx * min(0.35, timestamp - track.last_seen)),
            aim_y=float(track.aim_y + track.vy * min(0.35, timestamp - track.last_seen)),
            live_probability=float(track.live_probability * decay),
            track_age=track.seen_count,
            item_kind=track.item_kind,
            item_kind_confidence=float(track.item_kind_confidence * decay),
            item_variant=track.item_variant,
            item_variant_confidence=float(track.item_variant_confidence * decay),
            enemy_weapon_variant=track.enemy_weapon_variant,
            enemy_weapon_confidence=float(track.enemy_weapon_confidence * decay),
            track_id=track.track_id,
            missed_frames=track.missed_frames,
            stable_score=float(decay),
            threat_score=float(track.threat_score * decay),
        )

    def update(self, world: WorldState) -> WorldState:
        timestamp = world.timestamp
        self._match(
            world.enemies, self._enemy_tracks, timestamp,
            world.frame_width, world.frame_height, "enemy",
        )
        self._match(
            world.items, self._item_tracks, timestamp,
            world.frame_width, world.frame_height, "item",
        )

        enemy_lifetime = max(0.25, float(self.config.strategy.full_enemy_memory_ms) / 1000.0)
        item_lifetime = max(0.5, float(self.config.strategy.full_item_memory_ms) / 1000.0)

        remembered_enemies: list[Blob] = []
        remembered_items: list[Blob] = []
        for track_id, track in list(self._enemy_tracks.items()):
            age = timestamp - track.last_seen
            if age > enemy_lifetime:
                del self._enemy_tracks[track_id]
            elif track.missed_frames > 0:
                remembered_enemies.append(self._remembered_blob(track, timestamp, enemy_lifetime))
        for track_id, track in list(self._item_tracks.items()):
            age = timestamp - track.last_seen
            if age > item_lifetime:
                del self._item_tracks[track_id]
            elif track.missed_frames > 0:
                remembered_items.append(self._remembered_blob(track, timestamp, item_lifetime))

        world.remembered_enemies = remembered_enemies
        world.remembered_items = remembered_items
        return world
