from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .campaign import CampaignPhase, CampaignSnapshot
from .models import WorldState


_LEVEL_RE = re.compile(r"\b(\d{2}[A-Z]{3,12})\b")


def sanitize_level_id(value: str | None) -> str:
    text = str(value or "").upper().strip()
    match = _LEVEL_RE.fullmatch(text)
    return match.group(1) if match else "unknown"


@dataclass(slots=True)
class LevelFingerprint:
    descriptor: list[float]
    observations: int = 1
    start_scene: bool = False
    last_seen: float = 0.0


@dataclass(slots=True)
class LevelRecord:
    level_id: str
    fingerprints: list[LevelFingerprint] = field(default_factory=list)
    explicit_observations: int = 0
    scene_observations: int = 0
    completions: int = 0
    deaths: int = 0
    best_scene_similarity: float = 0.0
    last_seen: float = 0.0


@dataclass(slots=True)
class LevelIdentitySnapshot:
    level_id: str = "unknown"
    confidence: float = 0.0
    source: str = "unknown"  # explicit_ocr | scene_fingerprint | sequence_hint | carried | unknown
    candidate_level_id: str = "unknown"
    candidate_confidence: float = 0.0
    stable_for_seconds: float = 0.0
    scene_similarity: float = 0.0
    transition_pending: bool = False
    previous_level_id: str = "unknown"
    expected_next_level_id: str = "unknown"
    updated_at: float = 0.0


class LevelIdentifier:
    """Identify the current original-campaign level from explicit text and learned scene fingerprints.

    Explicit OCR remains authoritative.  Scene fingerprints are learned only while a level identity is
    already strongly confirmed, then reused on later attempts where the level title is no longer visible.
    A temporal confirmation gate prevents a single look-alike room from switching route memories.
    """

    def __init__(self, config, logger=None) -> None:
        self.config = config
        self.log = logger
        self.path = Path(config.campaign.level_identity_state_path)
        self.log_path = Path(config.campaign.level_identity_log_path)
        self.snapshot = LevelIdentitySnapshot(updated_at=time.perf_counter())
        self.records: dict[str, LevelRecord] = {}
        self.transitions: dict[str, dict[str, int]] = {}
        self._candidate = "unknown"
        self._candidate_hits = 0
        self._confirmed_at = -1e9
        self._last_descriptor_at = -1e9
        self._last_logged_identity = "unknown"
        self._load()

    @staticmethod
    def descriptor(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        # Ignore the very top/bottom where level titles, subtitles, hands and the overlay are most variable.
        h, w = gray.shape[:2]
        y1, y2 = int(h * 0.10), int(h * 0.82)
        x1, x2 = int(w * 0.04), int(w * 0.96)
        crop = gray[y1:y2, x1:x2]
        small = cv2.resize(crop, (40, 24), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32) / 255.0
        edges = cv2.Canny((small * 255).astype(np.uint8), 32, 104).astype(np.float32) / 255.0
        # Horizontal/vertical projection helps distinguish corridors from open arenas without requiring SLAM.
        gx = cv2.Sobel((small * 255).astype(np.uint8), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel((small * 255).astype(np.uint8), cv2.CV_32F, 0, 1, ksize=3)
        projections = np.concatenate([
            np.mean(np.abs(gx), axis=0) / 255.0,
            np.mean(np.abs(gy), axis=1) / 255.0,
        ]).astype(np.float32)
        vector = np.concatenate([small.reshape(-1), edges.reshape(-1) * 0.65, projections * 0.35])
        vector -= float(vector.mean())
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-8 else vector

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0

    @staticmethod
    def _explicit_level(text: str, snapshot: CampaignSnapshot) -> tuple[str, float]:
        match = _LEVEL_RE.search(str(text or "").upper())
        if match:
            return match.group(1), max(0.82, float(snapshot.text_confidence))
        return "unknown", 0.0

    def _best_scene_match(self, descriptor: np.ndarray) -> tuple[str, float]:
        best_level = "unknown"
        best_score = -1.0
        second = -1.0
        for level_id, record in self.records.items():
            local = max(
                (self._cosine(descriptor, np.asarray(fp.descriptor, dtype=np.float32)) for fp in record.fingerprints),
                default=-1.0,
            )
            if local > best_score:
                second = best_score
                best_level, best_score = level_id, local
            elif local > second:
                second = local
        # Require not only an absolute match but some separation from the next best level.
        margin = best_score - second if second >= -0.5 else 1.0
        if best_score < float(self.config.campaign.level_identity_scene_similarity):
            return "unknown", max(0.0, best_score)
        if margin < float(self.config.campaign.level_identity_scene_margin):
            return "unknown", max(0.0, best_score)
        return best_level, max(0.0, min(1.0, best_score))

    def _expected_next(self, level_id: str) -> tuple[str, float]:
        options = self.transitions.get(level_id, {})
        if not options:
            return "unknown", 0.0
        total = max(1, sum(max(0, int(v)) for v in options.values()))
        nxt, count = max(options.items(), key=lambda item: int(item[1]))
        return sanitize_level_id(nxt), float(count) / total

    def _write_log(self, event: str, **extra: Any) -> None:
        payload = {
            "epoch": time.time(),
            "event": str(event),
            "level_id": self.snapshot.level_id,
            "confidence": self.snapshot.confidence,
            "source": self.snapshot.source,
            **extra,
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _accept(self, level_id: str, confidence: float, source: str, now: float, similarity: float = 0.0) -> None:
        level_id = sanitize_level_id(level_id)
        if level_id == "unknown":
            return
        previous = self.snapshot.level_id
        changed = previous != level_id
        if changed and previous != "unknown":
            row = self.transitions.setdefault(previous, {})
            row[level_id] = int(row.get(level_id, 0)) + 1
        self.snapshot.previous_level_id = previous if changed else self.snapshot.previous_level_id
        self.snapshot.level_id = level_id
        self.snapshot.confidence = max(0.0, min(1.0, float(confidence)))
        self.snapshot.source = str(source)
        self.snapshot.scene_similarity = float(similarity)
        self.snapshot.transition_pending = False
        self.snapshot.updated_at = now
        self._confirmed_at = now if changed else self._confirmed_at
        record = self.records.setdefault(level_id, LevelRecord(level_id=level_id))
        record.last_seen = time.time()
        if source == "explicit_ocr":
            record.explicit_observations += 1
        else:
            record.scene_observations += 1
            record.best_scene_similarity = max(record.best_scene_similarity, float(similarity))
        expected, expected_conf = self._expected_next(level_id)
        self.snapshot.expected_next_level_id = expected if expected_conf >= 0.55 else "unknown"
        if changed or level_id != self._last_logged_identity:
            self._last_logged_identity = level_id
            self._write_log("identity_confirmed", previous=previous, current=level_id, source=source, similarity=similarity)

    def _learn_fingerprint(self, descriptor: np.ndarray, world: WorldState, now: float) -> None:
        level_id = self.snapshot.level_id
        if level_id == "unknown" or self.snapshot.confidence < float(self.config.campaign.level_identity_learn_confidence):
            return
        allowed = {
            CampaignPhase.COMBAT.value,
            CampaignPhase.HOTSWITCH_TUTORIAL.value,
            CampaignPhase.HOTSWITCH_COMBAT.value,
            CampaignPhase.CORE_APPROACH.value,
            CampaignPhase.CORE_COMBAT.value,
            CampaignPhase.CORE_GAZE.value,
        }
        if str(world.campaign_phase) not in allowed:
            return
        if world.transition_state != "none" or world.death_confidence > 0.25 or world.level_complete_confidence > 0.25:
            return
        if now - self._last_descriptor_at < float(self.config.campaign.level_identity_learn_interval_seconds):
            return
        self._last_descriptor_at = now
        record = self.records.setdefault(level_id, LevelRecord(level_id=level_id))
        scores = [self._cosine(descriptor, np.asarray(fp.descriptor, dtype=np.float32)) for fp in record.fingerprints]
        if scores:
            idx = int(np.argmax(scores))
            if scores[idx] >= float(self.config.campaign.level_identity_fingerprint_merge_similarity):
                fp = record.fingerprints[idx]
                old = np.asarray(fp.descriptor, dtype=np.float32)
                rate = min(0.08, 1.0 / max(12.0, fp.observations + 1.0))
                merged = old * (1.0 - rate) + descriptor * rate
                norm = float(np.linalg.norm(merged))
                fp.descriptor = (merged / norm if norm > 1e-8 else merged).astype(float).tolist()
                fp.observations += 1
                fp.last_seen = time.time()
                fp.start_scene = fp.start_scene or float(world.level_elapsed_seconds) <= float(self.config.campaign.level_identity_start_scene_seconds)
                return
        limit = max(4, int(self.config.campaign.level_identity_max_fingerprints_per_level))
        if len(record.fingerprints) >= limit:
            victim = min(
                range(len(record.fingerprints)),
                key=lambda i: (record.fingerprints[i].observations + (3 if record.fingerprints[i].start_scene else 0), record.fingerprints[i].last_seen),
            )
            record.fingerprints.pop(victim)
        record.fingerprints.append(LevelFingerprint(
            descriptor=descriptor.astype(float).tolist(),
            observations=1,
            start_scene=float(world.level_elapsed_seconds) <= float(self.config.campaign.level_identity_start_scene_seconds),
            last_seen=time.time(),
        ))
        self._write_log("fingerprint_added", count=len(record.fingerprints), start_scene=record.fingerprints[-1].start_scene)

    def update(self, frame: np.ndarray, world: WorldState, campaign: CampaignSnapshot) -> LevelIdentitySnapshot:
        now = float(world.timestamp)
        if not bool(self.config.campaign.level_identification_enabled):
            self._annotate(world)
            return self.snapshot

        phase = str(campaign.phase.value)
        transitioning = phase == CampaignPhase.LEVEL_TRANSITION.value or world.transition_state in {"glitch", "classifying", "complete"}
        if transitioning:
            self.snapshot.transition_pending = True
            self.snapshot.confidence *= 0.93

        descriptor = self.descriptor(frame)
        explicit, explicit_conf = self._explicit_level(campaign.text, campaign)
        scene_level, scene_score = self._best_scene_match(descriptor)
        expected, expected_conf = self._expected_next(self.snapshot.level_id)
        self.snapshot.expected_next_level_id = expected if expected_conf >= 0.55 else "unknown"

        candidate = "unknown"
        candidate_conf = 0.0
        source = "unknown"
        if explicit != "unknown":
            candidate, candidate_conf, source = explicit, explicit_conf, "explicit_ocr"
        elif not transitioning and scene_level != "unknown":
            candidate = scene_level
            candidate_conf = 0.55 + 0.45 * scene_score
            source = "scene_fingerprint"
            if expected == candidate and expected_conf >= 0.55:
                candidate_conf = min(1.0, candidate_conf + 0.08 * expected_conf)
                source = "sequence_hint"
        elif not transitioning and self.snapshot.level_id != "unknown" and phase not in {
            CampaignPhase.SYSTEM_MENU.value, CampaignPhase.CHAT.value, CampaignPhase.PASSWORD_INPUT.value,
        }:
            candidate = self.snapshot.level_id
            candidate_conf = max(0.38, self.snapshot.confidence * 0.985)
            source = "carried"

        self.snapshot.candidate_level_id = candidate
        self.snapshot.candidate_confidence = float(candidate_conf)
        self.snapshot.scene_similarity = float(scene_score)

        if candidate == self._candidate:
            self._candidate_hits += 1
        else:
            self._candidate = candidate
            self._candidate_hits = 1

        required = 1 if source == "explicit_ocr" else max(2, int(self.config.campaign.level_identity_confirm_frames))
        # Preserve a strongly confirmed identity across ordinary combat frames.  A scene-only switch
        # to another level requires the stricter switch threshold to avoid route cross-contamination.
        switch_required = max(required, int(self.config.campaign.level_identity_switch_confirm_frames))
        changing = candidate not in {"unknown", self.snapshot.level_id}
        enough = self._candidate_hits >= (switch_required if changing and source != "explicit_ocr" else required)
        if candidate != "unknown" and enough:
            if candidate == self.snapshot.level_id and source == "carried":
                # A confirmed identity remains stable throughout the same combat attempt. Confidence
                # is reduced only by an actual transition, not by the number of rendered frames.
                self.snapshot.updated_at = now
            else:
                self._accept(candidate, candidate_conf, source, now, scene_score)
        elif transitioning and explicit == "unknown":
            self.snapshot.source = "transition"
            self.snapshot.updated_at = now

        self.snapshot.stable_for_seconds = max(0.0, now - self._confirmed_at) if self.snapshot.level_id != "unknown" else 0.0
        self._learn_fingerprint(descriptor, world, now)
        self._annotate(world)
        self._save()
        return self.snapshot

    def report_terminal(self, reason: str) -> None:
        level_id = self.snapshot.level_id
        record = self.records.get(level_id)
        if record is not None:
            if reason == "level_complete":
                record.completions += 1
                self.snapshot.transition_pending = True
            elif reason == "death":
                record.deaths += 1
        self._write_log("terminal", reason=reason)
        self._save()

    def _annotate(self, world: WorldState) -> None:
        s = self.snapshot
        world.level_identity_id = s.level_id
        world.level_identity_confidence = float(s.confidence)
        world.level_identity_source = s.source
        world.level_identity_candidate = s.candidate_level_id
        world.level_identity_candidate_confidence = float(s.candidate_confidence)
        world.level_identity_scene_similarity = float(s.scene_similarity)
        world.level_identity_stable_for_seconds = float(s.stable_for_seconds)
        world.level_identity_transition_pending = bool(s.transition_pending)
        world.level_identity_expected_next = s.expected_next_level_id

    def _save(self) -> None:
        payload = {
            "version": 1,
            "snapshot": asdict(self.snapshot),
            "records": {
                level_id: {
                    **{k: v for k, v in asdict(record).items() if k != "fingerprints"},
                    "fingerprints": [asdict(fp) for fp in record.fingerprints],
                }
                for level_id, record in self.records.items()
            },
            "transitions": self.transitions,
            "saved_at": time.time(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if int(raw.get("version", 0)) != 1:
                return
            snapshot = raw.get("snapshot") or {}
            self.snapshot = LevelIdentitySnapshot(**{
                key: value for key, value in snapshot.items() if key in LevelIdentitySnapshot.__dataclass_fields__
            })
            self.snapshot.level_id = sanitize_level_id(self.snapshot.level_id)
            self._confirmed_at = float(self.snapshot.updated_at or time.perf_counter())
            for level_id, row in (raw.get("records") or {}).items():
                clean_id = sanitize_level_id(level_id)
                if clean_id == "unknown":
                    continue
                fingerprints = [LevelFingerprint(**fp) for fp in row.get("fingerprints", [])]
                clean = {k: v for k, v in row.items() if k != "fingerprints" and k in LevelRecord.__dataclass_fields__}
                clean["level_id"] = clean_id
                self.records[clean_id] = LevelRecord(**clean, fingerprints=fingerprints)
            self.transitions = {
                sanitize_level_id(src): {sanitize_level_id(dst): int(count) for dst, count in row.items() if sanitize_level_id(dst) != "unknown"}
                for src, row in (raw.get("transitions") or {}).items()
                if sanitize_level_id(src) != "unknown"
            }
        except Exception:
            self.records = {}
            self.transitions = {}
            self.snapshot = LevelIdentitySnapshot(updated_at=time.perf_counter())
