from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .models import WeaponKind, WeaponVariant


@dataclass(slots=True)
class HeldWeaponObservation:
    timestamp: float
    kind: str
    kind_confidence: float
    variant: str
    variant_confidence: float
    crosshair_state: str = "unknown"
    crosshair_confidence: float = 0.0


@dataclass(slots=True)
class HeldWeaponSnapshot:
    timestamp: float = 0.0
    state: str = "initializing"  # initializing | stable | occluded | uncertain | forced
    presence: str = "unknown"  # fists | held_object | unknown
    kind: str = WeaponKind.UNKNOWN.value
    confidence: float = 0.0
    variant: str = WeaponVariant.UNKNOWN.value
    variant_confidence: float = 0.0
    stable_for_seconds: float = 0.0
    raw_kind: str = WeaponKind.UNKNOWN.value
    raw_variant: str = WeaponVariant.UNKNOWN.value
    raw_confidence: float = 0.0
    evidence_frames: int = 0
    unknown_frames: int = 0
    last_action: str = "none"


class HeldWeaponWatchdog:
    """Temporal first-person held-item stabilizer.

    The raw vision classifier is intentionally allowed to return UNKNOWN. This watchdog turns the
    noisy per-frame stream into a conservative tactical state. Fists are a positive visual class,
    not a fallback for failed recognition. A single occluded frame never erases a confirmed weapon.
    """

    def __init__(self, config: AppConfig, log_path: str | Path | None = None) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._history: deque[HeldWeaponObservation] = deque(
            maxlen=max(3, int(config.vision.held_watchdog_window_frames))
        )
        self._snapshot = HeldWeaponSnapshot(timestamp=time.perf_counter())
        self._stable_since = self._snapshot.timestamp
        self._last_confirmed_at = -1e9
        self._force_fists_until = -1e9
        self._preserve_weapon_until = -1e9
        self._expected_pickup_until = -1e9
        self._last_action = "none"
        self._last_logged_signature: tuple[str, str, str] | None = None
        self._log_path = Path(log_path or config.vision.held_watchdog_log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_kind(raw: str) -> str:
        try:
            return WeaponKind(str(raw)).value
        except Exception:
            return WeaponKind.UNKNOWN.value

    @staticmethod
    def _safe_variant(raw: str) -> str:
        try:
            return WeaponVariant(str(raw)).value
        except Exception:
            return WeaponVariant.UNKNOWN.value

    @staticmethod
    def _presence(kind: str) -> str:
        if kind == WeaponKind.FIST.value:
            return "fists"
        if kind in {WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value, WeaponKind.MELEE.value}:
            return "held_object"
        return "unknown"

    def reset(self, *, assume_fists: bool = True, reason: str = "reset") -> None:
        now = time.perf_counter()
        with self._lock:
            self._history.clear()
            kind = WeaponKind.FIST.value if assume_fists else WeaponKind.UNKNOWN.value
            variant = WeaponVariant.FIST.value if assume_fists else WeaponVariant.UNKNOWN.value
            confidence = 1.0 if assume_fists else 0.0
            self._snapshot = HeldWeaponSnapshot(
                timestamp=now,
                state="forced" if assume_fists else "initializing",
                presence=self._presence(kind),
                kind=kind,
                confidence=confidence,
                variant=variant,
                variant_confidence=confidence,
                stable_for_seconds=0.0,
                last_action=reason,
            )
            self._stable_since = now
            self._last_confirmed_at = now if assume_fists else -1e9
            self._force_fists_until = -1e9
            self._preserve_weapon_until = -1e9
            self._expected_pickup_until = -1e9
            self._last_action = reason
            self._write_transition("reset")

    def report_action(self, action: str, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else float(now)
        action = str(action or "none")
        with self._lock:
            self._last_action = action
            self._snapshot.last_action = action
            cfg = self.config.vision
            if action == "throw":
                self._force_fists_until = max(
                    self._force_fists_until,
                    now + max(0.10, float(cfg.held_watchdog_throw_fist_lock_ms) / 1000.0),
                )
                self._preserve_weapon_until = -1e9
                self._expected_pickup_until = -1e9
            elif action == "pickup":
                self._expected_pickup_until = max(
                    self._expected_pickup_until,
                    now + max(0.20, float(cfg.held_watchdog_pickup_expect_ms) / 1000.0),
                )
                # The pre-pickup fist pose must not outvote the newly acquired object. Start a fresh
                # temporal window and expose UNKNOWN during the animation until positive evidence
                # confirms the item or positive fist evidence later proves the click failed.
                self._history.clear()
                self._snapshot.state = "uncertain"
                self._snapshot.presence = "unknown"
                self._snapshot.kind = WeaponKind.UNKNOWN.value
                self._snapshot.variant = WeaponVariant.UNKNOWN.value
                self._snapshot.confidence = 0.20
                self._snapshot.variant_confidence = 0.0
                self._snapshot.stable_for_seconds = 0.0
                self._preserve_weapon_until = max(self._preserve_weapon_until, self._expected_pickup_until)
                self._write_transition("pickup_expected")
            elif action in {"shoot", "melee", "punch"}:
                self._preserve_weapon_until = max(
                    self._preserve_weapon_until,
                    now + max(0.10, float(cfg.held_watchdog_attack_occlusion_ms) / 1000.0),
                )
            elif action in {"death", "restart", "level_complete"}:
                self.reset(assume_fists=True, reason=action)

    def _window_scores(self, now: float) -> tuple[dict[str, float], dict[str, float], int, int]:
        cfg = self.config.vision
        kind_scores: dict[str, float] = Counter()
        variant_scores: dict[str, float] = Counter()
        known_frames = 0
        unknown_frames = 0
        recent = list(self._history)
        for idx, obs in enumerate(recent):
            age_weight = 0.72 + 0.28 * ((idx + 1) / max(1, len(recent)))
            kind = self._safe_kind(obs.kind)
            variant = self._safe_variant(obs.variant)
            kconf = max(0.0, min(1.0, float(obs.kind_confidence)))
            vconf = max(0.0, min(1.0, float(obs.variant_confidence)))
            if kind == WeaponKind.UNKNOWN.value:
                unknown_frames += 1
                continue
            known_frames += 1
            kind_scores[kind] += age_weight * kconf
            if variant != WeaponVariant.UNKNOWN.value:
                variant_scores[variant] += age_weight * max(vconf, kconf * 0.68)
            # A confident ready/reloading reticle is independent evidence that a firearm remains held.
            if (
                obs.crosshair_state in {"ready", "reloading"}
                and float(obs.crosshair_confidence) >= float(cfg.held_watchdog_crosshair_min_confidence)
            ):
                kind_scores[WeaponKind.FIREARM.value] += age_weight * min(0.55, float(obs.crosshair_confidence) * 0.48)
        return dict(kind_scores), dict(variant_scores), known_frames, unknown_frames

    @staticmethod
    def _rank(scores: dict[str, float]) -> tuple[str, float, float]:
        if not scores:
            return "unknown", 0.0, 0.0
        ranked = sorted(scores.items(), key=lambda row: row[1], reverse=True)
        label, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return label, float(top), float(top - second)

    def _set_stable(self, now: float, kind: str, confidence: float, variant: str, variant_confidence: float, state: str) -> None:
        changed = kind != self._snapshot.kind or variant != self._snapshot.variant
        if changed:
            self._stable_since = now
        self._snapshot.timestamp = now
        self._snapshot.state = state
        self._snapshot.presence = self._presence(kind)
        self._snapshot.kind = kind
        self._snapshot.confidence = max(0.0, min(1.0, confidence))
        self._snapshot.variant = variant
        self._snapshot.variant_confidence = max(0.0, min(1.0, variant_confidence))
        self._snapshot.stable_for_seconds = max(0.0, now - self._stable_since)
        self._last_confirmed_at = now
        self._write_transition("stable")

    def _write_transition(self, event: str) -> None:
        signature = (self._snapshot.state, self._snapshot.kind, self._snapshot.variant)
        if signature == self._last_logged_signature and event != "reset":
            return
        self._last_logged_signature = signature
        payload = {
            "t": time.time(),
            "event": event,
            "state": self._snapshot.state,
            "presence": self._snapshot.presence,
            "kind": self._snapshot.kind,
            "variant": self._snapshot.variant,
            "confidence": round(self._snapshot.confidence, 4),
            "raw_kind": self._snapshot.raw_kind,
            "raw_variant": self._snapshot.raw_variant,
            "last_action": self._last_action,
        }
        try:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def observe(
        self,
        timestamp: float,
        kind: str,
        kind_confidence: float,
        variant: str,
        variant_confidence: float,
        crosshair_state: str = "unknown",
        crosshair_confidence: float = 0.0,
    ) -> HeldWeaponSnapshot:
        now = float(timestamp or time.perf_counter())
        raw_kind = self._safe_kind(kind)
        raw_variant = self._safe_variant(variant)
        observation = HeldWeaponObservation(
            timestamp=now,
            kind=raw_kind,
            kind_confidence=max(0.0, min(1.0, float(kind_confidence))),
            variant=raw_variant,
            variant_confidence=max(0.0, min(1.0, float(variant_confidence))),
            crosshair_state=str(crosshair_state),
            crosshair_confidence=max(0.0, min(1.0, float(crosshair_confidence))),
        )
        cfg = self.config.vision
        with self._lock:
            # Once a real held object appears during the pickup window, discard the fist-only
            # pickup animation from the vote window. Otherwise four pre-pickup fist frames can
            # outvote the newly acquired item and delay recognition by several control cycles.
            weapon_kinds = {
                WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value, WeaponKind.MELEE.value
            }
            if now <= self._expected_pickup_until and raw_kind in weapon_kinds:
                prior_weapon_evidence = any(self._safe_kind(item.kind) in weapon_kinds for item in self._history)
                if not prior_weapon_evidence:
                    self._history.clear()
            self._history.append(observation)
            self._snapshot.raw_kind = raw_kind
            self._snapshot.raw_variant = raw_variant
            self._snapshot.raw_confidence = max(observation.kind_confidence, observation.variant_confidence)
            self._snapshot.timestamp = now
            self._snapshot.last_action = self._last_action

            if now <= self._force_fists_until:
                self._set_stable(now, WeaponKind.FIST.value, 1.0, WeaponVariant.FIST.value, 1.0, "forced")
                return self.snapshot()

            kind_scores, variant_scores, known_frames, unknown_frames = self._window_scores(now)
            candidate_kind, top_score, kind_margin = self._rank(kind_scores)
            candidate_variant, variant_score, variant_margin = self._rank(variant_scores)
            self._snapshot.evidence_frames = known_frames
            self._snapshot.unknown_frames = unknown_frames

            current_is_weapon = self._snapshot.kind in {
                WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value, WeaponKind.MELEE.value
            }
            candidate_is_weapon = candidate_kind in {
                WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value, WeaponKind.MELEE.value
            }
            window_len = max(1, len(self._history))
            candidate_support = sum(1 for item in self._history if self._safe_kind(item.kind) == candidate_kind)
            mean_conf = top_score / max(1.0, float(candidate_support))

            # Strong reticle evidence protects a firearm through an attack/reload animation even when
            # the lower silhouette briefly disappears.
            latest_crosshair_firearm = (
                observation.crosshair_state in {"ready", "reloading"}
                and observation.crosshair_confidence >= float(cfg.held_watchdog_crosshair_min_confidence)
            )
            if latest_crosshair_firearm and current_is_weapon and self._snapshot.kind in {
                WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value
            }:
                self._preserve_weapon_until = max(
                    self._preserve_weapon_until,
                    now + max(0.10, float(cfg.held_watchdog_firearm_grace_ms) / 1000.0),
                )

            required = int(cfg.held_watchdog_weapon_confirm_frames)
            min_conf = float(cfg.held_watchdog_weapon_min_confidence)
            if candidate_kind == WeaponKind.FIST.value:
                required = int(cfg.held_watchdog_fist_confirm_frames)
                min_conf = float(cfg.held_watchdog_fist_min_confidence)
                # Fists are not a fallback. During pickup/attack animation they require stronger,
                # longer evidence; after a confirmed held item they must win by a real margin.
                if now <= max(self._expected_pickup_until, self._preserve_weapon_until):
                    required += 2
                    min_conf += 0.08
                if current_is_weapon:
                    required += 1

            latest_support = raw_kind == candidate_kind or (
                candidate_kind in {WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value}
                and latest_crosshair_firearm
            )
            enough = (
                candidate_kind != WeaponKind.UNKNOWN.value
                and latest_support
                and candidate_support >= max(1, required)
                and mean_conf >= min_conf
                and kind_margin >= float(cfg.held_watchdog_min_vote_margin)
            )
            if enough:
                if candidate_kind == WeaponKind.FIST.value:
                    candidate_variant = WeaponVariant.FIST.value
                    variant_confidence = max(mean_conf, observation.variant_confidence)
                else:
                    allowed_variant = candidate_variant
                    if candidate_kind in {WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value}:
                        if allowed_variant not in {
                            WeaponVariant.PISTOL.value, WeaponVariant.SHOTGUN.value,
                            WeaponVariant.RIFLE.value, WeaponVariant.UNKNOWN_FIREARM.value,
                        }:
                            allowed_variant = WeaponVariant.UNKNOWN_FIREARM.value
                    elif candidate_kind == WeaponKind.MELEE.value:
                        if allowed_variant not in {
                            WeaponVariant.BASEBALL_BAT.value, WeaponVariant.KATANA.value,
                            WeaponVariant.PIPE.value, WeaponVariant.THROWABLE.value,
                            WeaponVariant.UNKNOWN_MELEE.value,
                        }:
                            allowed_variant = WeaponVariant.UNKNOWN_MELEE.value
                    candidate_variant = allowed_variant
                    variant_confidence = min(1.0, max(mean_conf * 0.78, variant_score / max(1.0, candidate_support)))
                    if variant_margin < float(cfg.held_watchdog_variant_vote_margin):
                        # Preserve an already-confirmed compatible subtype rather than oscillating.
                        current_variant = self._snapshot.variant
                        compatible = (
                            candidate_kind in {WeaponKind.FIREARM.value, WeaponKind.EMPTY_FIREARM.value}
                            and current_variant in {WeaponVariant.PISTOL.value, WeaponVariant.SHOTGUN.value, WeaponVariant.RIFLE.value}
                        ) or (
                            candidate_kind == WeaponKind.MELEE.value
                            and current_variant in {
                                WeaponVariant.BASEBALL_BAT.value, WeaponVariant.KATANA.value,
                                WeaponVariant.PIPE.value, WeaponVariant.THROWABLE.value,
                            }
                        )
                        if compatible:
                            candidate_variant = current_variant
                            variant_confidence = max(0.50, self._snapshot.variant_confidence * 0.96)
                self._set_stable(
                    now,
                    candidate_kind,
                    min(1.0, max(mean_conf, observation.kind_confidence)),
                    candidate_variant,
                    variant_confidence,
                    "stable",
                )
                if candidate_is_weapon:
                    self._expected_pickup_until = -1e9
                return self.snapshot()

            grace = max(0.08, float(cfg.held_watchdog_unknown_grace_ms) / 1000.0)
            since_confirm = now - self._last_confirmed_at
            if self._snapshot.kind != WeaponKind.UNKNOWN.value and (
                since_confirm <= grace or now <= self._preserve_weapon_until or latest_crosshair_firearm
            ):
                self._snapshot.state = "occluded"
                self._snapshot.confidence = max(0.35, self._snapshot.confidence * 0.985)
                self._snapshot.variant_confidence = max(0.30, self._snapshot.variant_confidence * 0.985)
                self._snapshot.stable_for_seconds = max(0.0, now - self._stable_since)
                return self.snapshot()

            # Crucially, exhausted grace becomes UNKNOWN, never implicit fists.
            if unknown_frames >= max(2, int(cfg.held_watchdog_unknown_confirm_frames)) or len(self._history) >= max(3, required):
                self._snapshot.state = "uncertain"
                self._snapshot.presence = "unknown"
                self._snapshot.kind = WeaponKind.UNKNOWN.value
                self._snapshot.variant = WeaponVariant.UNKNOWN.value
                self._snapshot.confidence = min(0.34, self._snapshot.raw_confidence)
                self._snapshot.variant_confidence = 0.0
                self._snapshot.stable_for_seconds = 0.0
                self._write_transition("uncertain")
            return self.snapshot()

    def snapshot(self) -> HeldWeaponSnapshot:
        with self._lock:
            s = self._snapshot
            return HeldWeaponSnapshot(
                timestamp=s.timestamp,
                state=s.state,
                presence=s.presence,
                kind=s.kind,
                confidence=s.confidence,
                variant=s.variant,
                variant_confidence=s.variant_confidence,
                stable_for_seconds=s.stable_for_seconds,
                raw_kind=s.raw_kind,
                raw_variant=s.raw_variant,
                raw_confidence=s.raw_confidence,
                evidence_frames=s.evidence_frames,
                unknown_frames=s.unknown_frames,
                last_action=s.last_action,
            )
