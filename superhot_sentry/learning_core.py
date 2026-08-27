from __future__ import annotations

import json
import math
import random
import shutil
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .models import ActionPlan, BrainState, WeaponKind, WorldState


MACRO_ACTIONS: tuple[str, ...] = (
    "idle",
    "wait_observe",
    "scan_left",
    "scan_right",
    "move_forward",
    "move_backward",
    "move_left",
    "move_right",
    "jump",
    "dodge_left",
    "dodge_right",
    "dodge_back",
    "pickup",
    "aim_track",
    "attack",
    "throw",
    "restart",
)
ACTION_TO_INDEX = {name: index for index, name in enumerate(MACRO_ACTIONS)}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(np.clip(shifted, -50.0, 50.0))
    return exp / max(1e-9, float(exp.sum()))


def macro_from_plan(plan: ActionPlan) -> str:
    if plan.state == BrainState.RESTARTING or any(str(k).lower() == "r" for k in plan.key_taps):
        return "restart"
    if plan.right_click:
        return "throw"
    if plan.left_click:
        return "attack"
    state = plan.state
    keys = {str(k).lower() for k in plan.hold_keys}
    keys.update(str(p.key).lower() for p in plan.key_pulses)
    keys.update(str(k).lower() for k in plan.combo_pulse_keys)
    if state == BrainState.PICKING_UP:
        return "pickup"
    if state == BrainState.DODGING:
        if "a" in keys:
            return "dodge_left"
        if "d" in keys:
            return "dodge_right"
        return "dodge_back"
    if "space" in keys or any(str(k).lower() == "space" for k in plan.key_taps):
        return "jump"
    if "w" in keys:
        return "move_forward"
    if "s" in keys:
        return "move_backward"
    if "a" in keys:
        return "move_left"
    if "d" in keys:
        return "move_right"
    if plan.mouse_dx < -2:
        return "scan_left" if state in {BrainState.EXPLORING, BrainState.LISTENING} else "aim_track"
    if plan.mouse_dx > 2:
        return "scan_right" if state in {BrainState.EXPLORING, BrainState.LISTENING} else "aim_track"
    if plan.mouse_dy or plan.target is not None or state == BrainState.AIMING:
        return "aim_track"
    if state in {BrainState.WAITING, BrainState.RECOVERING, BrainState.LEVEL_COMPLETE}:
        return "wait_observe"
    return "idle"


class StructuredStateEncoder:
    """Compact, stable world representation used by replay and recurrent policy.

    The policy never learns directly from 1920x1080 pixels. Vision produces objects and geometry;
    this encoder turns those facts into a fixed-size vector so learning is data-efficient and
    debuggable.
    """

    FEATURE_NAMES: tuple[str, ...] = (
        "enemy_count", "remembered_enemy_count", "item_count", "remembered_item_count",
        "threat_count", "max_threat", "red_fraction", "motion_fraction", "prompt",
        "death", "complete", "transition", "held_fist", "held_melee", "held_firearm",
        "held_empty", "held_conf", "variant_pistol", "variant_shotgun", "variant_rifle",
        "variant_bat", "variant_katana", "crosshair_ready", "crosshair_reloading",
        "crosshair_angle", "crosshair_conf",
        "enemy_exists", "enemy_x", "enemy_y", "enemy_w", "enemy_h", "enemy_live",
        "enemy_conf", "enemy_threat", "enemy_fragmentation",
        "item_exists", "item_x", "item_y", "item_w", "item_h", "item_firearm",
        "item_melee", "item_conf",
        "bullet_exists", "bullet_x", "bullet_y", "bullet_vx", "bullet_vy", "bullet_threat",
        "bullet_visual_conf",
        "open_left", "open_center", "open_right", "wall_ahead", "forward_progress",
        "scene_novelty", "nav_conf", "pitch_error", "horizon_conf",
        "level_elapsed_fraction", "level_remaining_fraction", "level_urgency",
        "timeout_critical", "idle_seconds", "scan_streak",
        "safe_speed_pace", "safe_speed_urgency", "safe_speed_risk_budget", "safe_speed_best_fraction",
        "active_game_pace", "active_game_activity", "active_game_command", "active_game_visual",
        "active_game_best_fraction", "active_game_wall_ratio",
        "audio_gunshot", "audio_impact", "audio_death", "audio_completion",
        "projectile_tti", "projectile_closest", "projectile_traj_conf",
        "projectile_dodge_left", "projectile_dodge_right", "projectile_imminent",
        "weapon_ready", "weapon_empty", "weapon_ammo_fraction", "weapon_melee_fraction",
        "attack_outcome_hit", "attack_outcome_miss", "attack_outcome_dry", "attack_outcome_kill",
        "map_conf", "map_death_risk", "map_dead_end", "map_prefer_forward",
        "map_prefer_left", "map_prefer_right", "pipeline_fps",
        "temporal_enemy_vx", "temporal_enemy_vy", "temporal_enemy_size_rate",
        "temporal_threat_trend", "temporal_progress_mean", "temporal_recent_attack",
        "temporal_recent_dodge", "temporal_recent_translation", "temporal_history",
    )

    @classmethod
    def upgrade_vector(cls, values: list[float] | np.ndarray) -> list[float]:
        vector = np.asarray(values, dtype=np.float32).reshape(-1)
        target = len(cls.FEATURE_NAMES)
        if vector.size < target:
            vector = np.pad(vector, (0, target - vector.size), mode="constant")
        elif vector.size > target:
            vector = vector[:target]
        return vector.astype(float).tolist()

    @classmethod
    def encode(cls, world: WorldState) -> np.ndarray:
        w = max(1.0, float(world.frame_width))
        h = max(1.0, float(world.frame_height))
        cx, cy = world.center
        enemy = max(
            world.enemies,
            key=lambda e: (float(e.threat_score), float(e.live_probability), -math.dist(e.aim_point, world.center)),
            default=None,
        )
        item = max(
            world.items,
            key=lambda i: (1 if i.item_kind == "firearm" else 0, float(i.item_kind_confidence), -math.dist(i.center, world.center)),
            default=None,
        )
        bullet = max(world.threats, key=lambda b: float(b.threat), default=None)
        held = str(world.held_weapon_kind or "unknown")
        variant = str(world.held_weapon_variant or "unknown")
        if enemy is None:
            enemy_values = [0.0] * 9
        else:
            ex, ey = enemy.aim_point
            enemy_values = [
                1.0,
                float(np.clip((ex - cx) / w, -1.0, 1.0)),
                float(np.clip((ey - cy) / h, -1.0, 1.0)),
                float(np.clip(enemy.w / w, 0.0, 1.0)),
                float(np.clip(enemy.h / h, 0.0, 1.0)),
                float(np.clip(enemy.live_probability, 0.0, 1.0)),
                float(np.clip(enemy.confidence, 0.0, 1.0)),
                float(np.clip(enemy.threat_score, 0.0, 2.0) / 2.0),
                float(np.clip(enemy.fragmentation, 0.0, 1.0)),
            ]
        if item is None:
            item_values = [0.0] * 8
        else:
            ix, iy = item.center
            item_values = [
                1.0,
                float(np.clip((ix - cx) / w, -1.0, 1.0)),
                float(np.clip((iy - cy) / h, -1.0, 1.0)),
                float(np.clip(item.w / w, 0.0, 1.0)),
                float(np.clip(item.h / h, 0.0, 1.0)),
                1.0 if item.item_kind == "firearm" else 0.0,
                1.0 if item.item_kind == "melee" else 0.0,
                float(np.clip(item.item_kind_confidence, 0.0, 1.0)),
            ]
        if bullet is None:
            bullet_values = [0.0] * 7
        else:
            velocity_scale = max(1.0, min(w, h) * 0.12)
            bullet_values = [
                1.0,
                float(np.clip((bullet.x - cx) / w, -1.0, 1.0)),
                float(np.clip((bullet.y - cy) / h, -1.0, 1.0)),
                float(np.clip(bullet.vx / velocity_scale, -1.0, 1.0)),
                float(np.clip(bullet.vy / velocity_scale, -1.0, 1.0)),
                float(np.clip(bullet.threat, 0.0, 1.0)),
                float(np.clip(bullet.visual_confidence, 0.0, 1.0)),
            ]
        values = [
            min(1.0, len(world.enemies) / 5.0),
            min(1.0, len(world.remembered_enemies) / 5.0),
            min(1.0, len(world.items) / 5.0),
            min(1.0, len(world.remembered_items) / 5.0),
            min(1.0, len(world.threats) / 4.0),
            float(np.clip(max((b.threat for b in world.threats), default=0.0), 0.0, 1.0)),
            float(np.clip(world.red_fraction * 10.0, 0.0, 1.0)),
            float(np.clip(world.motion_fraction * 12.0, 0.0, 1.0)),
            float(np.clip(world.hotswitch_prompt_score, 0.0, 1.0)),
            float(np.clip(world.death_confidence, 0.0, 1.0)),
            float(np.clip(world.level_complete_confidence, 0.0, 1.0)),
            1.0 if world.transition_state != "none" else 0.0,
            1.0 if held in {"fist", "unknown"} else 0.0,
            1.0 if held == "melee" else 0.0,
            1.0 if held == "firearm" else 0.0,
            1.0 if held == "empty_firearm" else 0.0,
            float(np.clip(world.held_weapon_confidence, 0.0, 1.0)),
            1.0 if variant == "pistol" else 0.0,
            1.0 if variant == "shotgun" else 0.0,
            1.0 if variant == "rifle" else 0.0,
            1.0 if variant == "baseball_bat" else 0.0,
            1.0 if variant == "katana" else 0.0,
            1.0 if world.crosshair_state == "ready" else 0.0,
            1.0 if world.crosshair_state == "reloading" else 0.0,
            float(np.clip(world.crosshair_orientation_degrees / 45.0, 0.0, 1.0)),
            float(np.clip(world.crosshair_confidence, 0.0, 1.0)),
            *enemy_values,
            *item_values,
            *bullet_values,
            float(np.clip(world.open_left_score, 0.0, 1.0)),
            float(np.clip(world.open_center_score, 0.0, 1.0)),
            float(np.clip(world.open_right_score, 0.0, 1.0)),
            float(np.clip(world.wall_ahead_score, 0.0, 1.0)),
            float(np.clip(world.forward_progress_score * 20.0, 0.0, 1.0)),
            float(np.clip(world.scene_novelty_score * 5.0, 0.0, 1.0)),
            float(np.clip(world.navigation_confidence, 0.0, 1.0)),
            float(np.clip(world.visual_pitch_error_px / max(1.0, h * 0.25), -1.0, 1.0)),
            float(np.clip(world.visual_horizon_confidence, 0.0, 1.0)),
            float(np.clip(world.level_timeout_fraction, 0.0, 1.0)),
            float(np.clip(1.0 - world.level_timeout_fraction, 0.0, 1.0)),
            float(np.clip(world.level_urgency, 0.0, 1.0)),
            1.0 if world.level_timeout_fraction >= 0.82 else 0.0,
            float(np.clip(world.idle_seconds / 5.0, 0.0, 1.0)),
            float(np.clip(world.scan_streak / 4.0, 0.0, 1.0)),
            float(np.clip(world.safe_speed_pace, 0.0, 2.0) / 2.0),
            float(np.clip(world.safe_speed_urgency, 0.0, 1.0)),
            float(np.clip(world.safe_speed_risk_budget / 0.30, 0.0, 1.0)),
            float(np.clip(world.safe_speed_best_seconds / max(1.0, world.safe_speed_target_seconds), 0.0, 2.0) / 2.0),
            float(np.clip(world.active_game_pace, 0.0, 2.0) / 2.0),
            float(np.clip(world.active_game_activity_rate, 0.0, 1.0)),
            float(np.clip(world.active_game_command_rate, 0.0, 1.0)),
            float(np.clip(world.active_game_visual_rate, 0.0, 1.0)),
            float(np.clip(world.active_game_best_seconds / max(1.0, world.active_game_target_seconds), 0.0, 2.0) / 2.0),
            float(np.clip(world.active_game_elapsed_seconds / max(0.1, world.safe_speed_elapsed_seconds), 0.0, 1.0)),
            float(np.clip(world.audio.gunshot_score, 0.0, 1.0)),
            float(np.clip(world.audio.impact_score, 0.0, 1.0)),
            float(np.clip(world.audio.death_score, 0.0, 1.0)),
            float(np.clip(world.audio.completion_score, 0.0, 1.0)),
            float(np.clip(world.projectile_time_to_impact / 1.5, 0.0, 1.0)) if world.projectile_time_to_impact < 90 else 1.0,
            float(np.clip(min((b.closest_approach_px for b in world.threats), default=max(w, h)) / max(1.0, min(w, h) * 0.25), 0.0, 1.0)),
            float(np.clip(world.projectile_prediction_confidence, 0.0, 1.0)),
            1.0 if world.projectile_dodge_direction == "left" else 0.0,
            1.0 if world.projectile_dodge_direction == "right" else 0.0,
            1.0 if world.projectile_imminent else 0.0,
            1.0 if world.weapon_attack_ready else 0.0,
            1.0 if world.weapon_state.endswith("empty") or world.weapon_state in {"melee_spent", "shotgun_spent"} else 0.0,
            float(np.clip(world.weapon_ammo_max / max(1.0, world.weapon_ammo_max + 4.0), 0.0, 1.0)),
            1.0 if world.weapon_melee_uses < 0 else float(np.clip(world.weapon_melee_uses / 4.0, 0.0, 1.0)),
            1.0 if world.last_attack_outcome in {"hit", "disarm"} else 0.0,
            1.0 if world.last_attack_outcome in {"miss", "blocked"} else 0.0,
            1.0 if world.last_attack_outcome == "dry_fire" else 0.0,
            1.0 if world.last_attack_outcome == "kill" else 0.0,
            float(np.clip(world.local_map_confidence, 0.0, 1.0)),
            float(np.clip(world.local_map_death_risk, 0.0, 1.0)),
            float(np.clip(world.local_map_dead_end_score, 0.0, 1.0)),
            1.0 if world.local_map_preferred_action == "move_forward" else 0.0,
            1.0 if world.local_map_preferred_action == "scan_left" else 0.0,
            1.0 if world.local_map_preferred_action == "scan_right" else 0.0,
            float(np.clip(world.combat_pipeline_capture_fps / 45.0, 0.0, 1.0)),
            float(np.clip(world.temporal_enemy_vx / 2.0, -1.0, 1.0)),
            float(np.clip(world.temporal_enemy_vy / 2.0, -1.0, 1.0)),
            float(np.clip(world.temporal_enemy_size_rate, -1.0, 1.0)),
            float(np.clip(world.temporal_threat_trend / 2.0, -1.0, 1.0)),
            float(np.clip(world.temporal_progress_mean * 20.0, 0.0, 1.0)),
            float(np.clip(world.temporal_recent_attack, 0.0, 1.0)),
            float(np.clip(world.temporal_recent_dodge, 0.0, 1.0)),
            float(np.clip(world.temporal_recent_translation, 0.0, 1.0)),
            float(np.clip(world.temporal_history_fraction, 0.0, 1.0)),
        ]
        vector = np.asarray(values, dtype=np.float32)
        if len(vector) != len(cls.FEATURE_NAMES):
            raise RuntimeError(f"state encoder size mismatch: {len(vector)} != {len(cls.FEATURE_NAMES)}")
        return vector


@dataclass(slots=True)
class ExperienceStep:
    timestamp: float
    state: list[float]
    action: str
    old_probability: float = 1.0
    value_estimate: float = 0.0
    reward: float = 0.0
    done: bool = False
    executed: bool = True
    reason: str = ""
    priority: float = 1.0
    source: str = "bot"
    metadata: dict[str, float | int | str | bool] = field(default_factory=dict)


@dataclass(slots=True)
class EpisodeSummary:
    episode_id: int
    started_at: float
    ended_at: float
    role: str
    reward: float
    kills: int
    deaths: int
    completions: int
    steps: int
    terminal_reason: str
    success: bool
    duration_seconds: float = 0.0
    dodges: int = 0
    pickups: int = 0
    terminal_context: str = "unknown"
    attacks: int = 0
    attack_successes: int = 0
    dodge_successes: int = 0
    hard_stuck_events: int = 0
    false_terminal_events: int = 0
    safe_completion: bool = False
    safe_completion_time: float = 0.0
    pace_score: float = 0.0
    active_completion_time: float = 0.0
    active_pace_score: float = 0.0

    @property
    def hit_rate(self) -> float:
        return float(self.attack_successes) / max(1.0, float(self.attacks))

    @property
    def dodge_success_rate(self) -> float:
        return float(self.dodge_successes) / max(1.0, float(self.dodges))


class PrioritizedReplayBuffer:
    def __init__(self, path: str | Path, capacity: int = 50000) -> None:
        self.path = Path(path)
        self.capacity = max(500, int(capacity))
        self.steps: deque[ExperienceStep] = deque(maxlen=self.capacity)
        self._load_tail()

    def _load_tail(self) -> None:
        if not self.path.exists():
            return
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-min(self.capacity, 10000):]
            for line in lines:
                raw = json.loads(line)
                if isinstance(raw.get("state"), list):
                    raw["state"] = StructuredStateEncoder.upgrade_vector(raw["state"])
                self.steps.append(ExperienceStep(**raw))
        except Exception:
            self.steps.clear()

    def append_many(self, items: Iterable[ExperienceStep]) -> None:
        batch = list(items)
        if not batch:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            for item in batch:
                self.steps.append(item)
                stream.write(json.dumps(asdict(item), ensure_ascii=False, separators=(",", ":")) + "\n")
        # Prevent unbounded on-disk growth. Rewrite only when the file is substantially oversized.
        try:
            if self.path.stat().st_size > 180 * 1024 * 1024:
                self.compact()
        except OSError:
            pass

    def compact(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            for item in self.steps:
                stream.write(json.dumps(asdict(item), ensure_ascii=False, separators=(",", ":")) + "\n")
        tmp.replace(self.path)

    def sample(self, count: int, alpha: float = 0.65) -> list[ExperienceStep]:
        if not self.steps:
            return []
        data = list(self.steps)
        count = min(max(1, int(count)), len(data))
        priorities = np.asarray([max(1e-4, float(s.priority)) for s in data], dtype=np.float64) ** float(alpha)
        probs = priorities / max(1e-12, float(priorities.sum()))
        indices = np.random.choice(len(data), size=count, replace=len(data) < count, p=probs)
        return [data[int(i)] for i in indices]


class TemporalGRUPolicy:
    """Numpy recurrent macro-policy with PPO-clipped trainable heads.

    The GRU encoder gives temporal memory across observations. To keep the one-click install small
    and robust on Windows, the recurrent encoder is a stable reservoir while policy/value heads are
    trained online by behavior cloning and PPO-style clipped policy gradients. This is substantially
    safer than installing a multi-hundred-megabyte GPU framework into the game helper.
    """

    def __init__(self, path: str | Path, input_dim: int, hidden_dim: int = 32, seed: int = 1987) -> None:
        self.path = Path(path)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = len(MACRO_ACTIONS)
        self.rng = np.random.default_rng(seed)
        self.hidden = np.zeros(self.hidden_dim, dtype=np.float32)
        self._init_parameters()
        self.load()

    def _init_parameters(self) -> None:
        scale_x = 0.32 / math.sqrt(max(1, self.input_dim))
        scale_h = 0.42 / math.sqrt(max(1, self.hidden_dim))
        self.Wz = self.rng.normal(0.0, scale_x, (self.input_dim, self.hidden_dim)).astype(np.float32)
        self.Wr = self.rng.normal(0.0, scale_x, (self.input_dim, self.hidden_dim)).astype(np.float32)
        self.Wh = self.rng.normal(0.0, scale_x, (self.input_dim, self.hidden_dim)).astype(np.float32)
        self.Uz = self.rng.normal(0.0, scale_h, (self.hidden_dim, self.hidden_dim)).astype(np.float32)
        self.Ur = self.rng.normal(0.0, scale_h, (self.hidden_dim, self.hidden_dim)).astype(np.float32)
        self.Uh = self.rng.normal(0.0, scale_h, (self.hidden_dim, self.hidden_dim)).astype(np.float32)
        self.bz = np.zeros(self.hidden_dim, dtype=np.float32)
        self.br = np.zeros(self.hidden_dim, dtype=np.float32)
        self.bh = np.zeros(self.hidden_dim, dtype=np.float32)
        self.Wp = self.rng.normal(0.0, 0.025, (self.hidden_dim, self.action_dim)).astype(np.float32)
        self.bp = np.zeros(self.action_dim, dtype=np.float32)
        self.Wv = self.rng.normal(0.0, 0.025, self.hidden_dim).astype(np.float32)
        self.bv = np.float32(0.0)
        self.updates = 0

    def reset_hidden(self) -> None:
        self.hidden.fill(0.0)

    def _coerce_state(self, state: np.ndarray) -> np.ndarray:
        """Pad older replay rows or trim future rows without discarding learned policy heads."""
        raw = np.asarray(state, dtype=np.float32).reshape(-1)
        if raw.size == self.input_dim:
            return raw
        out = np.zeros(self.input_dim, dtype=np.float32)
        count = min(self.input_dim, raw.size)
        if count:
            out[:count] = raw[:count]
        return out

    def encode_step(self, state: np.ndarray, update_hidden: bool = True) -> np.ndarray:
        x = self._coerce_state(state)
        h0 = self.hidden
        z = _sigmoid(x @ self.Wz + h0 @ self.Uz + self.bz)
        r = _sigmoid(x @ self.Wr + h0 @ self.Ur + self.br)
        candidate = np.tanh(x @ self.Wh + (r * h0) @ self.Uh + self.bh)
        h = ((1.0 - z) * candidate + z * h0).astype(np.float32)
        if update_hidden:
            self.hidden = h
        return h

    def predict_from_hidden(self, h: np.ndarray, allowed: Iterable[str] | None = None) -> tuple[np.ndarray, float]:
        logits = np.asarray(h, dtype=np.float32) @ self.Wp + self.bp
        if allowed is not None:
            mask = np.full(self.action_dim, -1e9, dtype=np.float32)
            for action in allowed:
                if action in ACTION_TO_INDEX:
                    mask[ACTION_TO_INDEX[action]] = 0.0
            logits = logits + mask
        probs = _softmax(logits)
        value = float(np.asarray(h, dtype=np.float32) @ self.Wv + self.bv)
        return probs.astype(np.float32), value

    def predict(self, state: np.ndarray, allowed: Iterable[str] | None = None, update_hidden: bool = True) -> tuple[np.ndarray, float, np.ndarray]:
        h = self.encode_step(state, update_hidden=update_hidden)
        probs, value = self.predict_from_hidden(h, allowed)
        return probs, value, h

    def train_behavior(self, samples: list[tuple[np.ndarray, str]], epochs: int = 4, lr: float = 0.025) -> int:
        if not samples:
            return 0
        count = 0
        for _ in range(max(1, int(epochs))):
            random.shuffle(samples)
            hidden = np.zeros(self.hidden_dim, dtype=np.float32)
            self.hidden = hidden
            for state, action in samples:
                if action not in ACTION_TO_INDEX:
                    continue
                h = self.encode_step(state, update_hidden=True)
                probs, _ = self.predict_from_hidden(h)
                target = np.zeros(self.action_dim, dtype=np.float32)
                target[ACTION_TO_INDEX[action]] = 1.0
                grad = target - probs
                self.Wp += float(lr) * np.outer(h, grad).astype(np.float32)
                self.bp += float(lr) * grad.astype(np.float32)
                count += 1
        self.updates += count
        self.save()
        return count

    def train_ppo(
        self,
        steps: list[ExperienceStep],
        gamma: float = 0.97,
        gae_lambda: float = 0.92,
        clip_ratio: float = 0.18,
        policy_lr: float = 0.006,
        value_lr: float = 0.012,
        epochs: int = 4,
    ) -> dict[str, float]:
        usable = [s for s in steps if s.action in ACTION_TO_INDEX and s.executed]
        if len(usable) < 8:
            return {"samples": float(len(usable)), "policy_loss": 0.0, "value_loss": 0.0}
        states = [np.asarray(s.state, dtype=np.float32) for s in usable]
        actions = np.asarray([ACTION_TO_INDEX[s.action] for s in usable], dtype=np.int64)
        old_probs = np.asarray([max(1e-5, float(s.old_probability)) for s in usable], dtype=np.float32)
        rewards = np.asarray([float(s.reward) for s in usable], dtype=np.float32)
        dones = np.asarray([1.0 if s.done else 0.0 for s in usable], dtype=np.float32)

        # Reconstruct recurrent features in chronological order.
        self.reset_hidden()
        features: list[np.ndarray] = []
        values: list[float] = []
        for state in states:
            h = self.encode_step(state, update_hidden=True).copy()
            _, value = self.predict_from_hidden(h)
            features.append(h)
            values.append(value)
        hmat = np.vstack(features).astype(np.float32)
        values_arr = np.asarray(values, dtype=np.float32)
        next_values = np.concatenate((values_arr[1:], np.asarray([0.0], dtype=np.float32)))
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for i in range(len(rewards) - 1, -1, -1):
            nonterminal = 1.0 - dones[i]
            delta = rewards[i] + float(gamma) * next_values[i] * nonterminal - values_arr[i]
            gae = float(delta) + float(gamma) * float(gae_lambda) * nonterminal * gae
            advantages[i] = gae
        returns = advantages + values_arr
        if float(np.std(advantages)) > 1e-6:
            advantages = (advantages - float(np.mean(advantages))) / (float(np.std(advantages)) + 1e-6)
        advantages = np.clip(advantages, -5.0, 5.0)

        policy_loss = 0.0
        value_loss = 0.0
        for _ in range(max(1, int(epochs))):
            order = np.arange(len(usable))
            self.rng.shuffle(order)
            for i in order:
                h = hmat[i]
                probs, value = self.predict_from_hidden(h)
                action = int(actions[i])
                new_p = max(1e-6, float(probs[action]))
                ratio = new_p / max(1e-6, float(old_probs[i]))
                adv = float(advantages[i])
                clipped = float(np.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio))
                unclipped_obj = ratio * adv
                clipped_obj = clipped * adv
                # Gradient is zero only when clipping is actively limiting the objective.
                active = not ((adv >= 0.0 and ratio > 1.0 + clip_ratio) or (adv < 0.0 and ratio < 1.0 - clip_ratio))
                if active:
                    target = np.zeros(self.action_dim, dtype=np.float32)
                    target[action] = 1.0
                    grad_logits = (target - probs) * np.float32(adv * ratio)
                    self.Wp += float(policy_lr) * np.outer(h, grad_logits).astype(np.float32)
                    self.bp += float(policy_lr) * grad_logits.astype(np.float32)
                policy_loss += -min(unclipped_obj, clipped_obj)
                error = float(returns[i] - value)
                clipped_error = float(np.clip(error, -10.0, 10.0))
                self.Wv += float(value_lr) * clipped_error * h
                self.bv = np.float32(float(self.bv) + float(value_lr) * clipped_error)
                value_loss += 0.5 * error * error
        self.updates += len(usable) * max(1, int(epochs))
        self.save()
        scale = max(1.0, float(len(usable) * max(1, int(epochs))))
        return {
            "samples": float(len(usable)),
            "policy_loss": float(policy_loss / scale),
            "value_loss": float(value_loss / scale),
        }

    def copy_heads_from(self, other: "TemporalGRUPolicy", noise: float = 0.0) -> None:
        self.Wp = other.Wp.copy()
        self.bp = other.bp.copy()
        self.Wv = other.Wv.copy()
        self.bv = np.float32(other.bv)
        if noise > 0:
            self.Wp += self.rng.normal(0.0, noise, self.Wp.shape).astype(np.float32)
            self.bp += self.rng.normal(0.0, noise, self.bp.shape).astype(np.float32)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path,
            version=np.asarray([1], dtype=np.int32),
            input_dim=np.asarray([self.input_dim], dtype=np.int32),
            hidden_dim=np.asarray([self.hidden_dim], dtype=np.int32),
            actions=np.asarray(MACRO_ACTIONS),
            Wz=self.Wz, Wr=self.Wr, Wh=self.Wh, Uz=self.Uz, Ur=self.Ur, Uh=self.Uh,
            bz=self.bz, br=self.br, bh=self.bh, Wp=self.Wp, bp=self.bp, Wv=self.Wv,
            bv=np.asarray([self.bv], dtype=np.float32), updates=np.asarray([self.updates], dtype=np.int64),
        )

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = np.load(self.path, allow_pickle=False)
            old_input = int(data["input_dim"][0])
            old_hidden = int(data["hidden_dim"][0])
            if old_hidden != self.hidden_dim:
                return
            # Preserve all recurrent and policy/value heads. Only the three input matrices need
            # row-wise migration when new structured features (such as the level timer) are added.
            for name in ("Uz", "Ur", "Uh", "bz", "br", "bh", "Wp", "bp", "Wv"):
                value = np.asarray(data[name], dtype=np.float32)
                if value.shape == getattr(self, name).shape:
                    setattr(self, name, value)
            for name in ("Wz", "Wr", "Wh"):
                old_value = np.asarray(data[name], dtype=np.float32)
                current = getattr(self, name)
                rows = min(current.shape[0], old_value.shape[0], old_input, self.input_dim)
                cols = min(current.shape[1], old_value.shape[1])
                current[:rows, :cols] = old_value[:rows, :cols]
                setattr(self, name, current)
            self.bv = np.float32(data["bv"][0])
            self.updates = int(data.get("updates", np.asarray([0]))[0])
        except Exception:
            self._init_parameters()


class CurriculumManager:
    """Windowed curriculum that advances only after stable, measurable competence.

    Cumulative episode counts previously pushed the bot into ``full_game`` despite zero clears.
    v4.2 evaluates only the most recent control window and can downgrade a stage after regression.
    """

    STAGES: tuple[str, ...] = (
        "combat_basics", "weapon_control", "dodge", "navigation", "full_game"
    )

    def __init__(self, path: str | Path, initial_stage: int = 0, window: int = 20, min_episodes: int = 12) -> None:
        self.path = Path(path)
        self.window = max(8, int(window))
        self.min_episodes = max(6, int(min_episodes))
        self.stage = int(np.clip(initial_stage, 0, len(self.STAGES) - 1))
        self.history: deque[dict[str, float | int | str]] = deque(maxlen=self.window)
        self.metrics: dict[str, float | int] = {
            "episodes": 0, "avg_kills": 0.0, "avg_survival": 0.0,
            "death_rate": 0.0, "completion_rate": 0.0,
            "avg_dodges": 0.0, "avg_pickups": 0.0,
        }
        self.load()

    @property
    def name(self) -> str:
        return self.STAGES[self.stage]

    def _recompute(self) -> None:
        rows = list(self.history)
        count = len(rows)
        if not count:
            self.metrics.update({
                "episodes": 0, "avg_kills": 0.0, "avg_survival": 0.0,
                "death_rate": 0.0, "completion_rate": 0.0,
                "avg_dodges": 0.0, "avg_pickups": 0.0,
            })
            return
        self.metrics = {
            "episodes": count,
            "avg_kills": float(np.mean([float(r.get("kills", 0)) for r in rows])),
            "avg_survival": float(np.mean([float(r.get("duration_seconds", 0.0)) for r in rows])),
            "death_rate": float(np.mean([1.0 if int(r.get("deaths", 0)) > 0 else 0.0 for r in rows])),
            "completion_rate": float(np.mean([1.0 if int(r.get("completions", 0)) > 0 else 0.0 for r in rows])),
            "avg_dodges": float(np.mean([float(r.get("dodges", 0)) for r in rows])),
            "avg_pickups": float(np.mean([float(r.get("pickups", 0)) for r in rows])),
        }

    def update(self, summary: EpisodeSummary) -> bool:
        self.history.append({
            "kills": int(summary.kills), "deaths": int(summary.deaths),
            "completions": int(summary.completions),
            "duration_seconds": float(summary.duration_seconds),
            "dodges": int(summary.dodges), "pickups": int(summary.pickups),
            "terminal_reason": str(summary.terminal_reason),
        })
        self._recompute()
        previous = self.stage
        n = int(self.metrics["episodes"])
        kills = float(self.metrics["avg_kills"])
        survival = float(self.metrics["avg_survival"])
        death_rate = float(self.metrics["death_rate"])
        completion = float(self.metrics["completion_rate"])
        dodges = float(self.metrics["avg_dodges"])
        pickups = float(self.metrics["avg_pickups"])

        # Regression gates run before promotion. No clears means full-game competence was never earned.
        if self.stage >= 4 and completion <= 0.0:
            self.stage = 3
        if n >= self.min_episodes and kills < 0.40 and self.stage > 0:
            self.stage = 0
        elif n >= self.min_episodes and self.stage >= 3 and completion <= 0.0:
            self.stage = 2
        elif n >= self.min_episodes and self.stage >= 2 and dodges < 0.05:
            self.stage = 1

        if n >= self.min_episodes:
            if self.stage == 0 and kills >= 0.75 and survival >= 24.0 and death_rate <= 0.82:
                self.stage = 1
            elif self.stage == 1 and kills >= 1.00 and pickups >= 0.10 and survival >= 28.0:
                self.stage = 2
            elif self.stage == 2 and kills >= 1.10 and dodges >= 0.20 and death_rate <= 0.72:
                self.stage = 3
            elif self.stage == 3 and completion >= 0.10 and kills >= 1.10:
                self.stage = 4
        self.save()
        return self.stage != previous

    def filter_allowed(self, allowed: list[str]) -> list[str]:
        if self.stage == 0:
            preferred = {
                "idle", "wait_observe", "aim_track", "attack",
                "move_forward", "move_backward", "move_left", "move_right",
            }
        elif self.stage == 1:
            preferred = {
                "idle", "wait_observe", "aim_track", "attack", "pickup", "throw",
                "move_forward", "move_backward", "move_left", "move_right",
            }
        elif self.stage == 2:
            preferred = set(MACRO_ACTIONS) - {"jump", "restart"}
        elif self.stage == 3:
            preferred = set(MACRO_ACTIONS) - {"restart"}
        else:
            return allowed
        filtered = [a for a in allowed if a in preferred]
        return filtered or allowed

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2, "stage": self.stage, "name": self.name,
            "window": self.window, "metrics": self.metrics, "history": list(self.history),
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            history = raw.get("history", [])
            if isinstance(history, list):
                self.history.extend(dict(row) for row in history[-self.window:] if isinstance(row, dict))
            self.stage = int(np.clip(int(raw.get("stage", self.stage)), 0, len(self.STAGES) - 1))
            # Legacy cumulative state with zero completions is not evidence for full_game.
            legacy_metrics = raw.get("metrics", {}) if isinstance(raw.get("metrics", {}), dict) else {}
            if not self.history and int(legacy_metrics.get("completions", 0)) <= 0:
                self.stage = 0
            self._recompute()
        except Exception:
            self.stage = 0
            self.history.clear()
            self._recompute()


class ChampionChallenger:
    """Objective champion/challenger gate over a rolling evaluation window.

    A policy is promoted only when recent kills, survival, clears and repeated-death behaviour
    jointly beat the frozen champion. Episode reward alone is intentionally insufficient.
    """

    def __init__(
        self, root: str | Path, input_dim: int, hidden_dim: int = 32, window: int = 20,
        benchmark_path: str | Path | None = None, min_hit_rate: float = 0.18,
        max_false_terminal_rate: float = 0.01, max_stuck_rate: float = 0.35,
        min_dodge_success_rate: float = 0.08, require_non_regression: bool = True,
        min_speed_gain_fraction: float = 0.03, max_death_regression: float = 0.0,
        completion_tolerance: float = 0.0, min_active_gain_fraction: float = 0.03,
        max_active_regression: float = 0.05,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.champion = TemporalGRUPolicy(self.root / "champion_policy.npz", input_dim, hidden_dim, seed=1987)
        self.challenger = TemporalGRUPolicy(self.root / "challenger_policy.npz", input_dim, hidden_dim, seed=1988)
        self.meta_path = self.root / "policy_registry.json"
        self.window = max(8, int(window))
        self.champion_metrics: deque[dict[str, float | int | str]] = deque(maxlen=self.window)
        self.challenger_metrics: deque[dict[str, float | int | str]] = deque(maxlen=self.window)
        self.promotions = 0
        self.rollbacks = 0
        self.candidate_rebuilds = 0
        self.active_role = "champion"
        self.last_comparison: dict[str, object] = {}
        self.benchmark_path = Path(benchmark_path) if benchmark_path else self.root / "benchmark_gate.json"
        self.min_hit_rate = float(min_hit_rate)
        self.max_false_terminal_rate = float(max_false_terminal_rate)
        self.max_stuck_rate = float(max_stuck_rate)
        self.min_dodge_success_rate = float(min_dodge_success_rate)
        self.require_non_regression = bool(require_non_regression)
        self.min_speed_gain_fraction = max(0.0, float(min_speed_gain_fraction))
        self.max_death_regression = max(0.0, float(max_death_regression))
        self.completion_tolerance = max(0.0, float(completion_tolerance))
        self.min_active_gain_fraction = max(0.0, float(min_active_gain_fraction))
        self.max_active_regression = max(0.0, float(max_active_regression))
        self.load()
        if not (self.root / "challenger_policy.npz").exists():
            self.challenger.copy_heads_from(self.champion, noise=0.006)

    @property
    def active(self) -> TemporalGRUPolicy:
        return self.challenger if self.active_role == "challenger" else self.champion

    def start_episode(self, challenger_probability: float = 0.28) -> str:
        self.active_role = "challenger" if random.random() < float(challenger_probability) else "champion"
        self.active.reset_hidden()
        return self.active_role

    @staticmethod
    def _window_stats(rows: Iterable[dict[str, float | int | str]]) -> dict[str, float]:
        data = list(rows)
        if not data:
            return {
                "episodes": 0.0, "avg_kills": 0.0, "avg_survival": 0.0,
                "death_rate": 1.0, "completion_rate": 0.0,
                "timeout_rate": 0.0, "repeat_death_rate": 1.0,
                "hit_rate": 0.0, "dodge_success_rate": 0.0,
                "attack_count": 0.0, "dodge_count": 0.0,
                "stuck_rate": 1.0, "false_terminal_rate": 1.0,
                "safe_completion_rate": 0.0, "avg_safe_time": 9999.0,
                "best_safe_time": 9999.0, "avg_pace_score": 0.0,
                "avg_safe_active_time": 9999.0, "best_safe_active_time": 9999.0,
                "avg_active_pace_score": 0.0, "score": -999.0,
            }
        deaths = [r for r in data if int(r.get("deaths", 0)) > 0]
        contexts = [str(r.get("terminal_context", "unknown")) for r in deaths]
        repeated = 0
        seen: set[str] = set()
        for context in contexts:
            if context in seen and context != "unknown":
                repeated += 1
            seen.add(context)
        attack_count = float(sum(float(r.get("attacks", 0)) for r in data))
        dodge_count = float(sum(float(r.get("dodges", 0)) for r in data))
        stats = {
            "episodes": float(len(data)),
            "avg_kills": float(np.mean([float(r.get("kills", 0)) for r in data])),
            "avg_survival": float(np.mean([float(r.get("duration_seconds", 0.0)) for r in data])),
            "death_rate": float(np.mean([1.0 if int(r.get("deaths", 0)) else 0.0 for r in data])),
            "completion_rate": float(np.mean([1.0 if int(r.get("completions", 0)) else 0.0 for r in data])),
            "timeout_rate": float(np.mean([1.0 if str(r.get("terminal_reason")) == "level_timeout" else 0.0 for r in data])),
            "repeat_death_rate": float(repeated / max(1, len(deaths))),
            "attack_count": attack_count,
            "dodge_count": dodge_count,
            "hit_rate": float(sum(float(r.get("attack_successes", 0)) for r in data) / max(1.0, attack_count)),
            "dodge_success_rate": float(sum(float(r.get("dodge_successes", 0)) for r in data) / max(1.0, dodge_count)),
            "stuck_rate": float(np.mean([1.0 if int(r.get("hard_stuck_events", 0)) > 0 else 0.0 for r in data])),
            "false_terminal_rate": float(sum(float(r.get("false_terminal_events", 0)) for r in data) / max(1.0, len(data))),
        }
        safe_times = [float(r.get("safe_completion_time", 0.0)) for r in data if bool(r.get("safe_completion", False)) and float(r.get("safe_completion_time", 0.0)) > 0.0]
        stats["safe_completion_rate"] = float(len(safe_times) / max(1, len(data)))
        stats["avg_safe_time"] = float(np.mean(safe_times)) if safe_times else 9999.0
        stats["best_safe_time"] = float(min(safe_times)) if safe_times else 9999.0
        stats["avg_pace_score"] = float(np.mean([float(r.get("pace_score", 0.0)) for r in data]))
        active_times = [float(r.get("active_completion_time", 0.0)) for r in data if bool(r.get("safe_completion", False)) and float(r.get("active_completion_time", 0.0)) > 0.0]
        stats["avg_safe_active_time"] = float(np.mean(active_times)) if active_times else 9999.0
        stats["best_safe_active_time"] = float(min(active_times)) if active_times else 9999.0
        stats["avg_active_pace_score"] = float(np.mean([float(r.get("active_pace_score", 0.0)) for r in data]))
        stats["score"] = (
            7.0 * stats["avg_kills"]
            + 0.015 * stats["avg_survival"] * (1.0 - stats["safe_completion_rate"])
            + 55.0 * stats["safe_completion_rate"]
            + 18.0 * stats["avg_pace_score"]
            + 12.0 * stats["avg_active_pace_score"]
            + 35.0 * stats["completion_rate"]
            - 45.0 * stats["death_rate"]
            - 4.0 * stats["timeout_rate"]
            - 7.0 * stats["repeat_death_rate"]
            + 4.5 * stats["hit_rate"]
            + 3.0 * stats["dodge_success_rate"]
            - 4.0 * stats["stuck_rate"]
            - 20.0 * stats["false_terminal_rate"]
        )
        return stats

    @staticmethod
    def _row(summary: EpisodeSummary, terminal_context: str) -> dict[str, float | int | str]:
        return {
            "kills": int(summary.kills), "deaths": int(summary.deaths),
            "completions": int(summary.completions),
            "duration_seconds": float(summary.duration_seconds),
            "terminal_reason": str(summary.terminal_reason),
            "terminal_context": str(terminal_context or "unknown"),
            "attacks": int(summary.attacks),
            "attack_successes": int(summary.attack_successes),
            "dodges": int(summary.dodges),
            "dodge_successes": int(summary.dodge_successes),
            "hard_stuck_events": int(summary.hard_stuck_events),
            "false_terminal_events": int(summary.false_terminal_events),
            "safe_completion": bool(summary.safe_completion),
            "safe_completion_time": float(summary.safe_completion_time),
            "pace_score": float(summary.pace_score),
            "active_completion_time": float(summary.active_completion_time),
            "active_pace_score": float(summary.active_pace_score),
        }

    def finish_episode(
        self,
        summary: EpisodeSummary,
        terminal_context: str,
        promote_margin: float = 1.5,
        rollback_margin: float = 4.0,
        min_episodes: int = 8,
    ) -> str:
        bucket = self.challenger_metrics if self.active_role == "challenger" else self.champion_metrics
        bucket.append(self._row(summary, terminal_context))
        decision = "keep"
        champion = self._window_stats(self.champion_metrics)
        challenger = self._window_stats(self.challenger_metrics)
        enough = len(self.champion_metrics) >= int(min_episodes) and len(self.challenger_metrics) >= int(min_episodes)
        if enough:
            guard = (
                challenger["avg_kills"] >= champion["avg_kills"] - 0.05
                and (challenger["safe_completion_rate"] >= champion["safe_completion_rate"] or challenger["avg_survival"] >= champion["avg_survival"] * 0.92)
                and challenger["death_rate"] <= champion["death_rate"] + self.max_death_regression
                and challenger["safe_completion_rate"] >= champion["safe_completion_rate"] - self.completion_tolerance
                and challenger["completion_rate"] >= champion["completion_rate"] - self.completion_tolerance
                and challenger["repeat_death_rate"] <= champion["repeat_death_rate"] + 0.05
                and (
                    (challenger["attack_count"] + champion["attack_count"] <= 0.0)
                    or challenger["hit_rate"] >= max(self.min_hit_rate, champion["hit_rate"] - 0.02)
                )
                and (
                    (challenger["dodge_count"] + champion["dodge_count"] <= 0.0)
                    or challenger["dodge_success_rate"] >= max(0.0, min(self.min_dodge_success_rate, champion["dodge_success_rate"] + 0.02))
                )
                and challenger["stuck_rate"] <= min(self.max_stuck_rate, champion["stuck_rate"] + 0.05)
                and challenger["false_terminal_rate"] <= self.max_false_terminal_rate
            )
            safety_gain = champion["death_rate"] - challenger["death_rate"]
            completion_gain = challenger["safe_completion_rate"] - champion["safe_completion_rate"]
            speed_gain = (
                (champion["avg_safe_time"] - challenger["avg_safe_time"]) / max(1.0, champion["avg_safe_time"])
                if champion["avg_safe_time"] < 9000.0 and challenger["avg_safe_time"] < 9000.0 else 0.0
            )
            active_gain = (
                (champion["avg_safe_active_time"] - challenger["avg_safe_active_time"])
                / max(1.0, champion["avg_safe_active_time"])
                if champion["avg_safe_active_time"] < 9000.0 and challenger["avg_safe_active_time"] < 9000.0 else 0.0
            )
            time_better = (
                (speed_gain >= self.min_speed_gain_fraction and active_gain >= -self.max_active_regression)
                or (active_gain >= self.min_active_gain_fraction and speed_gain >= -0.02)
            )
            lexicographic_better = (
                safety_gain > 0.01
                or (abs(safety_gain) <= 0.01 and completion_gain > 0.01)
                or (abs(safety_gain) <= 0.01 and abs(completion_gain) <= 0.01 and time_better)
            )
            if guard and lexicographic_better and challenger["score"] >= champion["score"] - 0.25:
                self.champion.copy_heads_from(self.challenger)
                self.challenger.copy_heads_from(self.champion, noise=0.005)
                self.champion_metrics = deque(self.challenger_metrics, maxlen=self.window)
                self.challenger_metrics.clear()
                self.promotions += 1
                decision = "promote"
            elif challenger["score"] <= champion["score"] - float(rollback_margin):
                self.challenger.copy_heads_from(self.champion, noise=0.004)
                self.challenger_metrics.clear()
                self.rollbacks += 1
                decision = "rollback"
        self.last_comparison = {
            "decision": decision, "champion": champion, "challenger": challenger,
            "guard_passed": bool(enough and (
                challenger["avg_kills"] >= champion["avg_kills"] - 0.05
                and challenger["death_rate"] <= champion["death_rate"] + self.max_death_regression
            )),
        }
        self._save_benchmark(champion, challenger, decision, enough, bool(guard) if enough else False)
        self.save()
        return decision

    def _save_benchmark(self, champion: dict[str, float], challenger: dict[str, float], decision: str, enough: bool, guard: bool) -> None:
        self.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1, "decision": decision, "enough_samples": bool(enough),
            "guard_passed": bool(guard), "champion": champion, "challenger": challenger,
            "thresholds": {
                "min_hit_rate": self.min_hit_rate,
                "max_false_terminal_rate": self.max_false_terminal_rate,
                "max_stuck_rate": self.max_stuck_rate,
                "min_dodge_success_rate": self.min_dodge_success_rate,
                "min_speed_gain_fraction": self.min_speed_gain_fraction,
                "max_death_regression": self.max_death_regression,
                "completion_tolerance": self.completion_tolerance,
                "min_active_gain_fraction": self.min_active_gain_fraction,
                "max_active_regression": self.max_active_regression,
            },
            "saved_at": time.time(),
        }
        tmp = self.benchmark_path.with_suffix(self.benchmark_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.benchmark_path)

    def save(self) -> None:
        self.meta_path.write_text(json.dumps({
            "version": 2, "active_role": self.active_role,
            "champion_metrics": list(self.champion_metrics),
            "challenger_metrics": list(self.challenger_metrics),
            "promotions": self.promotions, "rollbacks": self.rollbacks,
            "candidate_rebuilds": self.candidate_rebuilds,
            "last_comparison": self.last_comparison,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        try:
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if int(raw.get("version", 0)) < 2:
                # Old reward-only windows are not comparable to v4.2 objective metrics. Keep the
                # trained policy heads as the initial champion, but archive and clear fake evidence.
                backup = self.meta_path.with_name(self.meta_path.stem + ".pre_v420.json")
                if not backup.exists():
                    shutil.copy2(self.meta_path, backup)
                self.active_role = "champion"
                self.champion_metrics.clear()
                self.challenger_metrics.clear()
                self.promotions = 0
                self.rollbacks = 0
                self.candidate_rebuilds = 0
                self.last_comparison = {"decision": "migrated_objective_baseline"}
                self.save()
                return
            self.active_role = str(raw.get("active_role", "champion"))
            self.champion_metrics.extend(dict(v) for v in raw.get("champion_metrics", []) if isinstance(v, dict))
            self.challenger_metrics.extend(dict(v) for v in raw.get("challenger_metrics", []) if isinstance(v, dict))
            self.promotions = int(raw.get("promotions", 0))
            self.rollbacks = int(raw.get("rollbacks", 0))
            self.candidate_rebuilds = int(raw.get("candidate_rebuilds", 0))
            self.last_comparison = dict(raw.get("last_comparison", {}))
        except Exception:
            pass


class HardExampleMiner:
    def __init__(self, folder: str | Path, max_examples: int = 1200, cooldown_s: float = 0.65) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "index.jsonl"
        self.max_examples = max(100, int(max_examples))
        self.cooldown_s = float(cooldown_s)
        self.last_saved: dict[str, float] = {}
        self.counter = 0

    def maybe_save(self, frame: np.ndarray | None, world: WorldState, reason: str, metadata: dict | None = None, force: bool = False) -> Path | None:
        if frame is None or frame.size == 0:
            return None
        now = float(world.timestamp)
        if not force and now - self.last_saved.get(reason, -1e9) < self.cooldown_s:
            return None
        self.last_saved[reason] = now
        self.counter += 1
        stamp = int(time.time() * 1000)
        filename = f"{stamp}_{self.counter:05d}_{reason}.jpg"
        path = self.folder / filename
        h, w = frame.shape[:2]
        scale = min(1.0, 960.0 / max(1.0, float(w)))
        image = frame if scale >= 0.999 else cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        row = {
            "file": filename,
            "timestamp": now,
            "reason": reason,
            "enemies": len(world.enemies),
            "ignored_red": len(world.ignored_red),
            "items": len(world.items),
            "threats": len(world.threats),
            "held_weapon": world.held_weapon_kind,
            "held_weapon_variant": world.held_weapon_variant,
            "crosshair_state": world.crosshair_state,
            "crosshair_angle": world.crosshair_orientation_degrees,
            "crosshair_confidence": world.crosshair_confidence,
            "prompt": world.hotswitch_prompt_score,
            "death": world.death_confidence,
            "complete": world.level_complete_confidence,
            "metadata": metadata or {},
        }
        with self.index_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._trim()
        return path

    def _trim(self) -> None:
        files = sorted(self.folder.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        excess = len(files) - self.max_examples
        for path in files[:max(0, excess)]:
            path.unlink(missing_ok=True)


class CausalMemory:
    """Persistent cause -> consequence statistics over compact game contexts.

    This is deliberately explicit and inspectable. It remembers which macro actions in which
    coarse contexts preceded death, timeout, progress or completion, and feeds that history back
    into future action ranking. It complements Q-learning instead of pretending to rewrite Python.
    """

    def __init__(self, path: str | Path, max_links: int = 6000) -> None:
        self.path = Path(path)
        self.max_links = max(500, int(max_links))
        self.links: dict[str, dict[str, float | int | str]] = {}
        self.total_updates = 0
        self._index = {name: i for i, name in enumerate(StructuredStateEncoder.FEATURE_NAMES)}
        self.load()

    @staticmethod
    def _bin(value: float, edges: tuple[float, ...]) -> int:
        for index, edge in enumerate(edges):
            if float(value) < edge:
                return index
        return len(edges)

    def context_key(self, state: list[float] | np.ndarray) -> str:
        vector = np.asarray(state, dtype=np.float32).reshape(-1)
        def get(name: str) -> float:
            idx = self._index[name]
            return float(vector[idx]) if idx < vector.size else 0.0
        held = "f" if get("held_fist") >= 0.5 else "g" if get("held_firearm") >= 0.5 else "m" if get("held_melee") >= 0.5 else "u"
        return (
            f"e{int(get('enemy_exists') >= 0.5)}"
            f":t{self._bin(get('max_threat'), (0.20, 0.55, 0.82))}"
            f":w{self._bin(get('wall_ahead'), (0.35, 0.68, 0.88))}"
            f":p{self._bin(get('forward_progress'), (0.10, 0.35, 0.70))}"
            f":i{int(get('item_exists') >= 0.5)}"
            f":h{held}"
            f":u{self._bin(get('level_urgency'), (0.30, 0.70, 0.92))}"
        )

    def update_episode(self, steps: list[ExperienceStep], outcome: str, reward: float, window: int, decay: float) -> int:
        executed = [step for step in steps if step.executed and step.action in ACTION_TO_INDEX]
        if not executed:
            return 0
        if str(outcome) == "death":
            # Only actions that actually received local 1–3 second death credit become a
            # death-causality link. Sparse old actions must not be marked guilty merely because
            # they happen to fit inside a fixed count window.
            credited = [
                step for step in executed
                if str((step.metadata or {}).get("causal_terminal", "")) == "death"
            ]
            tail = credited[-max(1, int(window)):] if credited else executed[-1:]
        else:
            tail = executed[-max(8, int(window)):]
        updates = 0
        now = time.time()
        for age, step in enumerate(reversed(tail)):
            weight = float(decay) ** age
            context = self.context_key(step.state)
            key = f"{context}|{step.action}"
            row = self.links.setdefault(key, {
                "context": context,
                "action": step.action,
                "weight": 0.0,
                "reward_sum": 0.0,
                "death_weight": 0.0,
                "timeout_weight": 0.0,
                "stuck_weight": 0.0,
                "complete_weight": 0.0,
                "kill_weight": 0.0,
                "updates": 0,
                "last_seen": now,
            })
            row["weight"] = float(row.get("weight", 0.0)) + weight
            local_reward = float(np.clip(step.reward, -50.0, 50.0))
            row["reward_sum"] = float(row.get("reward_sum", 0.0)) + local_reward * weight
            row["updates"] = int(row.get("updates", 0)) + 1
            row["last_seen"] = now
            if outcome == "death":
                row["death_weight"] = float(row.get("death_weight", 0.0)) + weight
            elif outcome == "level_timeout":
                row["timeout_weight"] = float(row.get("timeout_weight", 0.0)) + weight
            elif outcome == "hard_stuck":
                row["stuck_weight"] = float(row.get("stuck_weight", 0.0)) + weight
            elif outcome == "level_complete":
                row["complete_weight"] = float(row.get("complete_weight", 0.0)) + weight
            if step.reward > 0.0:
                row["kill_weight"] = float(row.get("kill_weight", 0.0)) + min(1.0, step.reward / 8.0) * weight
            updates += 1
        self.total_updates += updates
        self._trim()
        self.save()
        return updates

    def action_bias(self, state: list[float] | np.ndarray, allowed: list[str]) -> np.ndarray:
        context = self.context_key(state)
        values: list[float] = []
        for action in allowed:
            row = self.links.get(f"{context}|{action}")
            if not row:
                values.append(0.0)
                continue
            weight = max(1e-6, float(row.get("weight", 0.0)))
            mean_reward = float(row.get("reward_sum", 0.0)) / weight
            death_rate = float(row.get("death_weight", 0.0)) / weight
            timeout_rate = float(row.get("timeout_weight", 0.0)) / weight
            stuck_rate = float(row.get("stuck_weight", 0.0)) / weight
            complete_rate = float(row.get("complete_weight", 0.0)) / weight
            kill_rate = float(row.get("kill_weight", 0.0)) / weight
            confidence = min(1.0, weight / 5.0)
            score = (
                0.55 * math.tanh(mean_reward / 45.0)
                + 0.75 * complete_rate
                + 0.28 * kill_rate
                - 0.95 * death_rate
                - 0.62 * stuck_rate
                - 0.50 * timeout_rate
            ) * confidence
            values.append(float(np.clip(score, -1.0, 1.0)))
        return np.asarray(values, dtype=np.float32)

    def _trim(self) -> None:
        if len(self.links) <= self.max_links:
            return
        ranked = sorted(
            self.links.items(),
            key=lambda item: (float(item[1].get("weight", 0.0)), float(item[1].get("last_seen", 0.0))),
            reverse=True,
        )[:self.max_links]
        self.links = dict(ranked)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 2, "total_updates": self.total_updates, "links": self.links, "saved_at": time.time()}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if int(raw.get("version", 0)) < 2:
                # v4.1 marked a fixed 96-action tail as a death cause and accumulated enormous
                # false penalties for move_forward. Preserve the evidence for inspection, but do
                # not feed it into the rebuilt causal policy.
                backup = self.path.with_name(self.path.stem + ".pre_v420.json")
                if self.path.exists() and not backup.exists():
                    shutil.copy2(self.path, backup)
                self.links = {}
                self.total_updates = 0
                self.save()
                return
            links = raw.get("links", {})
            if isinstance(links, dict):
                self.links = {str(key): dict(value) for key, value in links.items() if isinstance(value, dict)}
            self.total_updates = max(0, int(raw.get("total_updates", 0)))
        except Exception:
            self.links = {}
            self.total_updates = 0


class PolicyRevisionTracker:
    """Persistent model revision; advances only after an actual learning rebuild."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.revision = 1
        self.last_reason = "initial policy"
        self.events: list[dict[str, object]] = []
        self.load()

    def advance(self, reason: str, details: dict[str, object] | None = None) -> int:
        self.revision += 1
        self.last_reason = str(reason)
        self.events.append({
            "revision": self.revision,
            "reason": self.last_reason,
            "details": details or {},
            "timestamp": time.time(),
        })
        self.events = self.events[-80:]
        self.save()
        return self.revision

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "revision": self.revision,
            "last_reason": self.last_reason,
            "events": self.events,
            "saved_at": time.time(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if int(raw.get("version", 0)) < 2:
                # Earlier HUD "iterations" counted deaths/checkpoints/episodes. They were not
                # accepted model versions, so v4.2 establishes revision 1 as the factual baseline.
                backup = self.path.with_name(self.path.stem + ".pre_v420.json")
                if self.path.exists() and not backup.exists():
                    shutil.copy2(self.path, backup)
                legacy_revision = max(1, int(raw.get("revision", 1)))
                self.revision = 1
                self.last_reason = "v4.2 accepted-policy baseline"
                self.events = [{
                    "revision": 1,
                    "reason": self.last_reason,
                    "details": {"legacy_display_counter": legacy_revision},
                    "timestamp": time.time(),
                }]
                self.save()
                return
            self.revision = max(1, int(raw.get("revision", 1)))
            self.last_reason = str(raw.get("last_reason", "loaded policy"))
            events = raw.get("events", [])
            self.events = list(events[-80:]) if isinstance(events, list) else []
        except Exception:
            self.revision = 1
            self.last_reason = "initial policy"
            self.events = []


class EpisodeLearningManager:
    """Full-episode recorder, causal credit assignment and recurrent policy trainer."""

    def __init__(self, config) -> None:
        lc = config.learning
        self.config = config
        self.replay = PrioritizedReplayBuffer(lc.replay_buffer_path, lc.replay_capacity)
        self.episodes_path = Path(lc.episode_summary_path)
        self.registry = ChampionChallenger(
            lc.policy_registry_dir, len(StructuredStateEncoder.FEATURE_NAMES), lc.temporal_hidden_dim,
            window=lc.evaluation_window_episodes,
            benchmark_path=lc.benchmark_state_path,
            min_hit_rate=lc.benchmark_min_hit_rate,
            max_false_terminal_rate=lc.benchmark_max_false_terminal_rate,
            max_stuck_rate=lc.benchmark_max_stuck_rate,
            min_dodge_success_rate=lc.benchmark_min_dodge_success_rate,
            require_non_regression=lc.benchmark_require_non_regression,
            min_speed_gain_fraction=lc.safe_speed_promotion_min_gain_fraction,
            max_death_regression=lc.safe_speed_max_death_regression,
            completion_tolerance=lc.safe_speed_completion_tolerance,
            min_active_gain_fraction=lc.active_game_time_promotion_min_gain_fraction,
            max_active_regression=lc.active_game_time_max_regression_fraction,
        )
        self.curriculum = CurriculumManager(
            lc.curriculum_state_path, lc.curriculum_initial_stage,
            window=lc.evaluation_window_episodes,
            min_episodes=lc.curriculum_min_window_episodes,
        )
        self.hard_examples = HardExampleMiner(lc.hard_example_folder, lc.hard_example_max_count)
        self.causal = CausalMemory(lc.causal_memory_path, lc.causal_memory_max_links)
        self.revisions = PolicyRevisionTracker(lc.agent_revision_path)
        self.checkpoint_path = Path(lc.partial_episode_checkpoint_path)
        self.current: list[ExperienceStep] = []
        self.started_at = time.time()
        self.episode_id = self._read_last_episode_id() + 1
        self.role = self.registry.start_episode(lc.challenger_probability)
        self.pending_reward = 0.0
        self.last_policy_probability = 1.0
        self.last_value = 0.0
        self.last_hidden = np.zeros(lc.temporal_hidden_dim, dtype=np.float32)
        self.last_state = np.zeros(len(StructuredStateEncoder.FEATURE_NAMES), dtype=np.float32)
        self.last_train_report: dict[str, float] = {}
        self.last_registry_decision = "keep"
        self._load_checkpoint()

    @property
    def policy_revision(self) -> int:
        return int(self.revisions.revision)

    @property
    def revision_reason(self) -> str:
        return str(self.revisions.last_reason)

    def causal_bias(self, allowed: list[str]) -> np.ndarray:
        return self.causal.action_bias(self.last_state, allowed)

    def consolidate_revision(self, reason: str, details: dict[str, object] | None = None) -> int:
        revision = self.revisions.advance(reason, details or {})
        self.revisions.save()
        return revision

    def checkpoint_partial_episode(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.current and abs(self.pending_reward) < 1e-9:
            self.checkpoint_path.unlink(missing_ok=True)
            self.registry.save()
            self.causal.save()
            self.revisions.save()
            return
        payload = {
            "version": 1,
            "episode_id": self.episode_id,
            "started_at": self.started_at,
            "role": self.role,
            "pending_reward": self.pending_reward,
            "last_policy_probability": self.last_policy_probability,
            "last_value": self.last_value,
            "last_hidden": self.last_hidden.astype(float).tolist(),
            "last_state": self.last_state.astype(float).tolist(),
            "steps": [asdict(step) for step in self.current],
            "saved_at": time.time(),
        }
        tmp = self.checkpoint_path.with_suffix(self.checkpoint_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.checkpoint_path)
        self.registry.save()
        self.causal.save()
        self.revisions.save()

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            return
        try:
            raw = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            rows = raw.get("steps", [])
            restored = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                row = dict(row)
                if isinstance(row.get("state"), list):
                    row["state"] = StructuredStateEncoder.upgrade_vector(row["state"])
                restored.append(ExperienceStep(**row))
            self.current = restored[-5000:]
            self.episode_id = max(self.episode_id, int(raw.get("episode_id", self.episode_id)))
            self.started_at = float(raw.get("started_at", self.started_at))
            role = str(raw.get("role", self.role))
            if role in {"champion", "challenger"}:
                self.role = role
                self.registry.active_role = role
            self.pending_reward = float(raw.get("pending_reward", 0.0))
            self.last_policy_probability = float(raw.get("last_policy_probability", 1.0))
            self.last_value = float(raw.get("last_value", 0.0))
            hidden = np.asarray(raw.get("last_hidden", []), dtype=np.float32)
            state = np.asarray(raw.get("last_state", []), dtype=np.float32)
            if hidden.size == self.last_hidden.size:
                self.last_hidden = hidden
                self.policy.hidden = hidden.copy()
            if state.size == self.last_state.size:
                self.last_state = state
        except Exception:
            self.current = []
            self.pending_reward = 0.0

    def _clear_checkpoint(self) -> None:
        self.checkpoint_path.unlink(missing_ok=True)

    def _read_last_episode_id(self) -> int:
        if not self.episodes_path.exists():
            return 0
        try:
            lines = self.episodes_path.read_text(encoding="utf-8").splitlines()
            return int(json.loads(lines[-1]).get("episode_id", 0)) if lines else 0
        except Exception:
            return 0

    @property
    def policy(self) -> TemporalGRUPolicy:
        return self.registry.active

    def observe_world(self, world: WorldState) -> tuple[np.ndarray, np.ndarray, float]:
        state = StructuredStateEncoder.encode(world)
        probs, value, hidden = self.policy.predict(state, update_hidden=True)
        self.last_state = state
        self.last_hidden = hidden.copy()
        self.last_value = float(value)
        return state, probs, value

    def choose(self, allowed: list[str], epsilon: float = 0.0) -> tuple[str, float, float]:
        allowed = self.curriculum.filter_allowed([a for a in allowed if a in ACTION_TO_INDEX])
        if not allowed:
            return "idle", 1.0, self.last_value
        probs, value = self.policy.predict_from_hidden(self.last_hidden, allowed)
        if random.random() < max(0.0, float(epsilon)):
            action = random.choice(allowed)
        else:
            values = [(float(probs[ACTION_TO_INDEX[a]]), a) for a in allowed]
            best = max(v for v, _ in values)
            action = random.choice([a for v, a in values if abs(v - best) < 1e-8])
        probability = max(1e-6, float(probs[ACTION_TO_INDEX[action]]))
        self.last_policy_probability = probability
        return action, probability, float(value)

    def add_reward(self, reward: float) -> None:
        reward = float(reward)
        self.pending_reward += reward
        if self.current:
            self.current[-1].reward += reward
            self.current[-1].priority = max(self.current[-1].priority, 1.0 + abs(reward))

    def record_step(self, world: WorldState, plan: ActionPlan, executed: bool, source: str = "bot", metadata: dict | None = None) -> ExperienceStep:
        action = macro_from_plan(plan)
        if self.current:
            elapsed = float(world.timestamp) - float(self.current[-1].timestamp)
            interval = 0.14 if action in {"idle", "wait_observe", "aim_track"} else 0.055
            if elapsed < interval and abs(self.pending_reward) < 1e-9 and action == self.current[-1].action:
                return self.current[-1]
        probs, _ = self.policy.predict_from_hidden(self.last_hidden)
        action_probability = float(probs[ACTION_TO_INDEX.get(action, 0)]) if action in ACTION_TO_INDEX else 1.0
        # Small continuous time cost prevents aim/scan loops, but defensive time under an
        # imminent projectile is almost exempt. Death remains vastly more expensive than delay.
        if self.config.learning.safe_speed_enabled and self.current:
            dt = max(0.0, min(0.75, float(world.timestamp) - float(self.current[-1].timestamp)))
            defensive = bool(world.projectile_imminent or len(world.threats) > 0)
            scale = float(self.config.learning.safe_speed_defensive_time_scale) if defensive else 1.0
            self.pending_reward += float(self.config.learning.safe_speed_time_penalty_per_second) * dt * scale
            if self.config.learning.active_game_time_enabled:
                active_dt = max(0.0, min(0.75, float(world.active_game_delta_seconds)))
                self.pending_reward += float(self.config.learning.active_game_time_penalty_per_second) * active_dt * scale
        step_metadata = dict(metadata or {})
        step_metadata.setdefault("translation_progress", float(world.forward_progress_score))
        step_metadata.setdefault("wall_ahead", float(world.wall_ahead_score))
        step_metadata.setdefault("threat_count", int(len(world.threats)))
        step_metadata.setdefault("max_threat", float(max((b.threat for b in world.threats), default=0.0)))
        step_metadata.setdefault("enemy_count", int(len(world.enemies)))
        step_metadata.setdefault("crosshair_state", str(world.crosshair_state))
        step_metadata.setdefault("held_weapon", str(world.held_weapon_kind))
        step_metadata.setdefault("safe_speed_elapsed_seconds", float(world.safe_speed_elapsed_seconds))
        step_metadata.setdefault("active_game_elapsed_seconds", float(world.active_game_elapsed_seconds))
        step_metadata.setdefault("active_game_activity_rate", float(world.active_game_activity_rate))
        step_metadata.setdefault("active_game_source", str(world.active_game_source))
        step = ExperienceStep(
            timestamp=float(world.timestamp),
            state=self.last_state.astype(float).tolist(),
            action=action,
            old_probability=max(1e-6, action_probability),
            value_estimate=float(self.last_value),
            reward=float(self.pending_reward),
            done=False,
            executed=bool(executed),
            reason=str(plan.reason)[:420],
            priority=1.0 + abs(float(self.pending_reward)),
            source=source,
            metadata=step_metadata,
        )
        self.pending_reward = 0.0
        self.current.append(step)
        return step

    def annotate_recent_outcome(
        self, actions: set[str] | list[str] | tuple[str, ...], metadata: dict[str, object],
        reward: float = 0.0, seconds_back: float = 1.6,
    ) -> bool:
        allowed = set(actions)
        if not self.current:
            return False
        newest = float(self.current[-1].timestamp)
        for step in reversed(self.current):
            if newest - float(step.timestamp) > float(seconds_back):
                break
            if step.action not in allowed or not step.executed:
                continue
            step.metadata.update(metadata)
            if abs(float(reward)) > 1e-9:
                step.reward += float(reward)
                step.priority = max(step.priority, 1.0 + abs(step.reward) * 1.8)
            return True
        return False

    def apply_causal_terminal_credit(self, reward: float, reason: str, window: int = 18, decay: float = 0.90) -> None:
        """Assign terminal credit to the last few causal seconds, not the whole attempt.

        Useful forward translation, a positive intermediate reward, or a successful dodge is nearly
        exempt from a later death. Missing an active threat is weighted more heavily.
        """
        if not self.current:
            return
        max_seconds = max(0.8, float(self.config.learning.death_credit_seconds if reason == "death" else 5.0))
        terminal_ts = float(self.current[-1].timestamp)
        tail = [
            step for step in self.current[-max(1, int(window)):]
            if terminal_ts - float(step.timestamp) <= max_seconds and step.executed
        ]
        if not tail:
            return
        risky = {"move_forward", "move_backward", "move_left", "move_right", "jump", "attack", "throw", "pickup", "dodge_left", "dodge_right", "dodge_back", "wait_observe", "aim_track"}
        weights: list[float] = []
        for age, step in enumerate(reversed(tail)):
            md = step.metadata or {}
            progress = float(md.get("translation_progress", 0.0))
            threats = int(md.get("threat_count", 0))
            beneficial = step.reward > 0.0 or progress >= 0.012
            action_weight = 1.0 if step.action in risky else 0.35
            if beneficial and step.action in {"move_forward", "move_left", "move_right", "dodge_left", "dodge_right", "dodge_back"}:
                action_weight *= float(np.clip(self.config.learning.beneficial_translation_discount, 0.02, 0.35))
            if threats > 0:
                if step.action in {"dodge_left", "dodge_right", "dodge_back", "move_left", "move_right"}:
                    action_weight *= 0.20
                elif step.action in {"wait_observe", "aim_track", "move_forward", "attack"}:
                    action_weight *= 1.55
            weights.append((float(decay) ** age) * action_weight)
        norm = max(1e-9, sum(weights))
        clip = max(5.0, float(self.config.learning.death_reward_clip_per_step))
        for step, weight in zip(reversed(tail), weights):
            credit = float(np.clip(float(reward) * weight / norm, -clip, clip))
            step.reward += credit
            step.priority = max(step.priority, 1.0 + abs(credit) * 2.0)
            step.metadata["causal_terminal"] = reason
            step.metadata["causal_credit"] = credit

    def finish_episode(self, reward: float, terminal_reason: str, kills: int, deaths: int, completions: int) -> EpisodeSummary:
        terminal_reward = float(reward)
        if str(terminal_reason) == "death":
            immediate_fraction = float(np.clip(
                self.config.learning.death_terminal_immediate_fraction, 0.10, 0.55
            ))
            self.add_reward(terminal_reward * immediate_fraction)
            self.apply_causal_terminal_credit(
                terminal_reward * (1.0 - immediate_fraction), terminal_reason,
                window=max(8, int(self.config.learning.death_causal_credit_window_steps)),
                decay=float(np.clip(self.config.learning.death_causal_credit_decay, 0.75, 0.98)),
            )
        else:
            self.add_reward(terminal_reward * 0.35)
            self.apply_causal_terminal_credit(
                terminal_reward * 0.65, terminal_reason,
                window=max(8, int(self.config.learning.causal_credit_window_steps)),
                decay=float(np.clip(self.config.learning.causal_credit_decay, 0.70, 0.995)),
            )
        if self.current:
            self.current[-1].done = True
        total_reward = float(sum(step.reward for step in self.current))
        duration = max(0.0, time.time() - self.started_at)
        dodges = sum(1 for step in self.current if step.executed and step.action.startswith("dodge_"))
        pickups = sum(1 for step in self.current if step.executed and step.action == "pickup")
        attacks = sum(1 for step in self.current if step.executed and step.action in {"attack", "throw"})
        attack_successes = sum(1 for step in self.current if str((step.metadata or {}).get("attack_outcome", "")) in {"hit", "kill", "disarm"})
        # A confirmed kill is itself authoritative attack success even when a low-FPS frame missed
        # the intermediate hit label. This keeps the benchmark from rejecting clearly superior
        # policies merely because outcome telemetry was sparse.
        attack_successes = max(attack_successes, min(attacks, max(0, int(kills))))
        dodge_successes = sum(1 for step in self.current if bool((step.metadata or {}).get("dodge_success", False)))
        hard_stuck_events = sum(1 for step in self.current if str((step.metadata or {}).get("terminal_reason", "")) == "hard_stuck")
        false_terminal_events = sum(1 for step in self.current if bool((step.metadata or {}).get("false_terminal", False)))
        terminal_context = self.causal.context_key(self.current[-1].state) if self.current else "unknown"
        causal_updates = self.causal.update_episode(
            self.current, str(terminal_reason), total_reward,
            window=max(int(self.config.learning.causal_credit_window_steps), int(self.config.learning.death_causal_credit_window_steps) if str(terminal_reason) == "death" else 0),
            decay=float(self.config.learning.death_causal_credit_decay if str(terminal_reason) == "death" else self.config.learning.causal_credit_decay),
        )
        last_meta = (self.current[-1].metadata or {}) if self.current else {}
        safe_wall_time = max(0.0, float(last_meta.get("safe_speed_elapsed_seconds", duration)))
        active_game_time = max(0.0, float(last_meta.get("active_game_elapsed_seconds", 0.0)))
        summary = EpisodeSummary(
            episode_id=self.episode_id, started_at=self.started_at, ended_at=time.time(),
            role=self.role, reward=total_reward, kills=int(kills), deaths=int(deaths),
            completions=int(completions), steps=len(self.current), terminal_reason=str(terminal_reason),
            success=bool(completions > 0 and deaths <= 0), duration_seconds=duration,
            dodges=dodges, pickups=pickups, terminal_context=terminal_context,
            attacks=attacks, attack_successes=attack_successes,
            dodge_successes=dodge_successes, hard_stuck_events=hard_stuck_events,
            false_terminal_events=false_terminal_events,
            safe_completion=bool(completions > 0 and deaths <= 0),
            safe_completion_time=safe_wall_time if completions > 0 and deaths <= 0 else 0.0,
            pace_score=(max(0.0, min(1.0, 1.0 - safe_wall_time / max(10.0, float(self.config.learning.safe_speed_target_seconds))))
                        if completions > 0 and deaths <= 0 else 0.0),
            active_completion_time=active_game_time if completions > 0 and deaths <= 0 else 0.0,
            active_pace_score=(max(0.0, min(1.0, 1.0 - active_game_time / max(5.0, float(self.config.learning.active_game_time_target_seconds))))
                               if completions > 0 and deaths <= 0 else 0.0),
        )
        self.replay.append_many(self.current)
        self.episodes_path.parent.mkdir(parents=True, exist_ok=True)
        with self.episodes_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(asdict(summary), ensure_ascii=False, separators=(",", ":")) + "\n")

        # Only the challenger is rebuilt. Champion parameters stay frozen during evaluation.
        if self.role == "challenger" and self.config.learning.ppo_enabled:
            self.last_train_report = self.registry.challenger.train_ppo(
                self.current,
                gamma=self.config.learning.ppo_gamma,
                gae_lambda=self.config.learning.ppo_gae_lambda,
                clip_ratio=self.config.learning.ppo_clip_ratio,
                policy_lr=self.config.learning.ppo_policy_lr,
                value_lr=self.config.learning.ppo_value_lr,
                epochs=self.config.learning.ppo_epochs,
            )
            if int(self.last_train_report.get("samples", 0)) > 0:
                self.registry.candidate_rebuilds += 1
        self.last_registry_decision = self.registry.finish_episode(
            summary, terminal_context,
            promote_margin=self.config.learning.champion_promote_margin,
            rollback_margin=self.config.learning.challenger_rollback_margin,
            min_episodes=self.config.learning.evaluation_min_episodes,
        )
        curriculum_changed = self.curriculum.update(summary)
        # HUD revision is an accepted policy version, not an episode counter or STOP checkpoint.
        if self.last_registry_decision == "promote":
            self.revisions.advance(
                "objective policy promotion",
                {
                    "episode_id": self.episode_id,
                    "registry_decision": self.last_registry_decision,
                    "comparison": self.registry.last_comparison,
                    "curriculum": self.curriculum.name,
                    "curriculum_changed": curriculum_changed,
                    "causal_updates": causal_updates,
                },
            )
        self._clear_checkpoint()
        self.episode_id += 1
        self.started_at = time.time()
        self.current = []
        self.pending_reward = 0.0
        self.role = self.registry.start_episode(self.config.learning.challenger_probability)
        return summary

    def train_from_demonstrations(self, demonstration_path: str | Path, epochs: int = 5) -> int:
        path = Path(demonstration_path)
        if not path.exists():
            return 0
        correction_path = Path(self.config.learning.correction_demonstration_path)
        is_correction = path.resolve() == correction_path.resolve() if path.exists() and correction_path.exists() else path.name == correction_path.name
        outcomes: dict[str, list[dict]] = {}
        outcome_path = Path(getattr(self.config.learning, "teacher_outcome_path", "runtime/teacher_outcomes.jsonl"))
        if outcome_path.exists():
            try:
                for line in outcome_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-100000:]:
                    raw = json.loads(line)
                    sid = str(raw.get("session_id") or "")
                    if sid:
                        outcomes.setdefault(sid, []).append(raw)
            except Exception:
                outcomes = {}

        samples: list[tuple[np.ndarray, str]] = []
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-120000:]
            previous_segment: tuple[str, int, int] | None = None
            segment_stride = 0
            for line in lines:
                raw = json.loads(line)
                # Correction files contain the frozen bot proposal plus the physical human override.
                # Non-intervention rows provide context but must not reinforce the original mistake.
                if raw.get("proposed_macro") not in (None, "none") and not bool(raw.get("intervention", False)):
                    continue
                state = raw.get("state") or raw.get("features")
                action = str(raw.get("macro_action") or raw.get("action") or "idle")
                if not isinstance(state, list) or len(state) != len(StructuredStateEncoder.FEATURE_NAMES) or action not in ACTION_TO_INDEX:
                    continue

                # 60 Hz holds are compressed to action edges plus every fourth interior sample.
                segment_key = (
                    str(raw.get("session_id") or ""),
                    int(raw.get("attempt_id", 1) or 1),
                    int(raw.get("segment_id", -1) or -1),
                )
                if segment_key == previous_segment:
                    segment_stride += 1
                else:
                    previous_segment = segment_key
                    segment_stride = 0
                pulse_action = action in {"attack", "throw", "jump", "pickup", "dodge_left", "dodge_right", "dodge_back"}
                if not is_correction and not pulse_action and segment_stride % 4 != 0:
                    continue

                repeat = int(round(float(getattr(self.config.learning, "correction_priority", 6.0)))) if is_correction else 1
                sid = str(raw.get("session_id") or "")
                attempt = int(raw.get("attempt_id", 1) or 1)
                mono = float(raw.get("mono", 0.0) or 0.0)
                reject = False
                if not is_correction:
                    for event in outcomes.get(sid, []):
                        if int(event.get("attempt_id", 1) or 1) != attempt:
                            continue
                        dt = float(event.get("mono", mono)) - mono
                        kind = str(event.get("kind", ""))
                        if kind == "level_complete":
                            repeat = max(repeat, int(round(float(getattr(self.config.learning, "teacher_completion_priority", 5.0)) if dt <= 8.0 else 2.0)))
                        elif kind == "kill" and 0.0 <= dt <= 2.5:
                            repeat = max(repeat, int(round(float(getattr(self.config.learning, "teacher_kill_priority", 3.5)))))
                        elif kind == "death" and 0.0 <= dt <= float(getattr(self.config.learning, "teacher_death_window_seconds", 3.0)):
                            reject = True
                            break
                        elif kind == "death" and 3.0 < dt <= 6.0:
                            repeat = 1
                if reject:
                    continue
                vector = np.asarray(state, dtype=np.float32)
                for _ in range(max(1, min(8, repeat))):
                    samples.append((vector, action))
        except Exception:
            return 0
        if not samples:
            return 0
        trained = self.registry.challenger.train_behavior(samples, epochs=epochs, lr=self.config.learning.behavior_clone_lr)
        self.registry.save()
        if trained > 0:
            self.registry.candidate_rebuilds += 1
            self.registry.save()
        return trained

    def mine_frame(self, frame: np.ndarray | None, world: WorldState, plan: ActionPlan | None = None, force_reason: str | None = None) -> Path | None:
        reason = force_reason
        metadata: dict[str, float | int | str | bool] = {}
        if plan is not None:
            metadata.update({"action": macro_from_plan(plan), "brain_state": plan.state.value, "reason": plan.reason[:180]})
        if reason is None:
            probabilities = [e.live_probability for e in world.enemies] + [e.live_probability for e in world.ignored_red]
            uncertain = any(0.38 <= p <= 0.68 for p in probabilities)
            if uncertain:
                reason = "vision_uncertain"
            elif plan is not None and "blocked" in plan.reason.lower():
                reason = "navigation_blocked"
            elif plan is not None and plan.state == BrainState.PICKING_UP and world.items:
                reason = "pickup_attempt"
        if reason is None:
            return None
        return self.hard_examples.maybe_save(frame, world, reason, metadata, force=force_reason is not None)

    def summary(self) -> str:
        return (
            f"revision={self.policy_revision}, policy={self.role}, curriculum={self.curriculum.name}, episode={self.episode_id}, "
            f"replay={len(self.replay.steps)}, causal={len(self.causal.links)}, promotions={self.registry.promotions}, "
            f"rollbacks={self.registry.rollbacks}, train={int(self.last_train_report.get('samples', 0))}"
        )
