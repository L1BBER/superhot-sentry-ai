from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import numpy as np

from .config import AppConfig
from .learning_core import ACTION_TO_INDEX, EpisodeLearningManager, MACRO_ACTIONS, macro_from_plan
from .models import ActionPlan, WorldState


ACTIONS = MACRO_ACTIONS


class ReinforcementAgent:
    """Hybrid persistent learner for safe high-level decisions.

    v3.3 keeps the interpretable tabular Q-policy, but it is no longer a write-only statistics file.
    Allowed macro actions are scored by both Q-values and a recurrent temporal policy. Every executed
    plan is stored in a full episode, terminal rewards are causally distributed backwards, and a
    challenger recurrent policy is trained with PPO-style clipped updates before it can replace the
    stable champion.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.path = Path(config.learning.rl_state_path)
        # Challenger Q is mutable; champion Q is frozen until an objective promotion.
        self.q: dict[str, dict[str, float]] = {}
        self.visits: dict[str, dict[str, int]] = {}
        self.champion_q: dict[str, dict[str, float]] = {}
        self.champion_visits: dict[str, dict[str, int]] = {}
        self.steps = 0
        self.episodes = 0
        self.epsilon = float(config.learning.rl_epsilon_start)
        self.previous_state: str | None = None
        self.previous_action: str | None = None
        self.pending_reward = 0.0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.learning_core = EpisodeLearningManager(config) if config.learning.episode_learning_enabled else None
        self._last_world: WorldState | None = None
        self._last_policy_action = "idle"
        self._last_policy_probability = 1.0
        self._last_value = 0.0
        self._policy_dirty = False
        self._load()

    @property
    def policy_revision(self) -> int:
        return self.learning_core.policy_revision if self.learning_core is not None else 1

    @property
    def revision_reason(self) -> str:
        return self.learning_core.revision_reason if self.learning_core is not None else "tabular policy"

    def checkpoint(self) -> None:
        """Persist candidate learning without pretending STOP created a new accepted version."""
        self.save()
        self._policy_dirty = False
        if self.learning_core is not None:
            self.learning_core.checkpoint_partial_episode()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            version = int(raw.get("version", 0))
            if version >= 5:
                self.champion_q = {
                    str(state): {str(a): float(v) for a, v in actions.items()}
                    for state, actions in raw.get("q_champion", {}).items()
                }
                self.q = {
                    str(state): {str(a): float(v) for a, v in actions.items()}
                    for state, actions in raw.get("q_challenger", {}).items()
                }
                self.champion_visits = {
                    str(state): {str(a): int(v) for a, v in actions.items()}
                    for state, actions in raw.get("visits_champion", {}).items()
                }
                self.visits = {
                    str(state): {str(a): int(v) for a, v in actions.items()}
                    for state, actions in raw.get("visits_challenger", {}).items()
                }
            else:
                # v4.1's table contained only scan/forward states and was heavily poisoned by
                # 96-step death credit. Archive it, preserve lifetime statistics, and start the
                # compact combat-capable Q schema from neutral values.
                backup = self.path.with_name(self.path.stem + ".pre_v420.json")
                if self.path.exists() and not backup.exists():
                    shutil.copy2(self.path, backup)
                self.champion_q = {}
                self.q = {}
                self.champion_visits = {}
                self.visits = {}
            self.steps = int(raw.get("steps", 0))
            self.episodes = int(raw.get("episodes", 0))
            self.epsilon = float(raw.get("epsilon", self.config.learning.rl_epsilon_start))
            self.total_reward = float(raw.get("total_reward", 0.0))
            self.previous_state = None
            self.previous_action = None
            self.pending_reward = 0.0
            self.last_reward = float(raw.get("last_reward", 0.0))
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 5,
            "state_schema": int(self.config.learning.compact_q_state_schema),
            "steps": self.steps,
            "episodes": self.episodes,
            "epsilon": self.epsilon,
            "total_reward": self.total_reward,
            "last_reward": self.last_reward,
            "previous_state": self.previous_state,
            "previous_action": self.previous_action,
            "pending_reward": self.pending_reward,
            "q_champion": self.champion_q,
            "q_challenger": self.q,
            "visits_champion": self.champion_visits,
            "visits_challenger": self.visits,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def _challenger_active(self) -> bool:
        return self.learning_core is None or self.learning_core.role == "challenger"

    def _active_tables(self) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, int]]]:
        if self._challenger_active():
            return self.q, self.visits
        return self.champion_q, self.champion_visits

    def _apply_registry_decision(self, decision: str) -> None:
        if decision == "promote":
            self.champion_q = {state: dict(actions) for state, actions in self.q.items()}
            self.champion_visits = {state: dict(actions) for state, actions in self.visits.items()}
            self.q = {state: dict(actions) for state, actions in self.champion_q.items()}
            self.visits = {state: dict(actions) for state, actions in self.champion_visits.items()}
        elif decision == "rollback":
            self.q = {state: dict(actions) for state, actions in self.champion_q.items()}
            self.visits = {state: dict(actions) for state, actions in self.champion_visits.items()}

    @staticmethod
    def _bin(value: float, edges: tuple[float, ...]) -> int:
        for i, edge in enumerate(edges):
            if value < edge:
                return i
        return len(edges)

    def state_key(self, world: WorldState, context: str = "") -> str:
        """Compact state shared across similar fights instead of creating a new key per frame."""
        cx, cy = world.center
        enemy = max(world.enemies, key=lambda e: (e.threat_score, e.live_probability, e.h), default=None)
        if enemy is None:
            enemy_part = "e0"
        else:
            ex = (enemy.aim_point[0] - cx) / max(1.0, world.frame_width)
            hfrac = enemy.h / max(1.0, world.frame_height)
            side = "l" if ex < -0.10 else "r" if ex > 0.10 else "c"
            distance = "near" if hfrac >= 0.30 else "mid" if hfrac >= 0.14 else "far"
            enemy_part = f"e1:{side}:{distance}"
        threat = max(world.threats, key=lambda b: b.threat, default=None)
        if threat is None:
            threat_part = "t0"
        else:
            side = "l" if threat.x < cx else "r"
            tti = getattr(threat, "time_to_impact", 99.0)
            urgency = "now" if tti <= 0.72 else "soon" if tti <= 1.35 else "far"
            threat_part = f"t1:{side}:{'hi' if threat.threat >= 0.82 else 'lo'}:{urgency}"
        held = str(world.held_weapon_kind or "unknown")
        if held == "firearm":
            weapon = str(world.weapon_state or ("gun_ready" if world.crosshair_state == "ready" else "gun_cycle"))
        elif held == "empty_firearm":
            weapon = "gun_empty"
        elif held == "melee":
            weapon = "melee"
        else:
            weapon = "fist"
        item = "item" if world.items else "noitem"
        nav = "wall" if world.wall_ahead_score >= 0.68 else "open"
        if world.local_map_death_risk >= 0.65:
            nav += ":risk"
        elif world.local_map_dead_end_score >= 0.55:
            nav += ":deadend"
        progress = "moving" if world.forward_progress_score >= 0.012 else "still"
        urgency = "late" if world.level_timeout_fraction >= 0.82 else "normal"
        broad_context = str(context or "unknown").split(":", 1)[0]
        tactical = str(world.tactical_stage or "none")
        return "|".join((enemy_part, threat_part, weapon, item, nav, progress, urgency, f"goal:{tactical}", f"ctx:{broad_context}"))

    def observe_world(self, world: WorldState) -> None:
        self._last_world = world
        if self.learning_core is not None:
            self.learning_core.observe_world(world)

    def add_reward(self, reward: float, terminal: bool = False) -> None:
        reward = float(reward)
        self.pending_reward += reward
        self.last_reward = reward
        self.total_reward += reward
        if self.learning_core is not None:
            self.learning_core.add_reward(reward)
        if terminal:
            self.episodes += 1
            self.epsilon = max(
                float(self.config.learning.rl_epsilon_min),
                self.epsilon * float(self.config.learning.rl_epsilon_decay),
            )

    @staticmethod
    def _ensure_table(
        q: dict[str, dict[str, float]], visits: dict[str, dict[str, int]],
        state: str, action: str,
    ) -> None:
        q.setdefault(state, {}).setdefault(action, 0.0)
        visits.setdefault(state, {}).setdefault(action, 0)

    def _update_previous(self, current_state: str, allowed: list[str]) -> None:
        # Champion Q is frozen. Only challenger episodes create candidate updates.
        if not self._challenger_active() or self.previous_state is None or self.previous_action is None:
            self.pending_reward = 0.0 if not self._challenger_active() else self.pending_reward
            return
        q, visits = self.q, self.visits
        self._ensure_table(q, visits, self.previous_state, self.previous_action)
        next_best = max((q.get(current_state, {}).get(a, 0.0) for a in allowed), default=0.0)
        old = q[self.previous_state][self.previous_action]
        count = visits[self.previous_state][self.previous_action]
        alpha = float(self.config.learning.rl_alpha) / math.sqrt(1.0 + count * 0.015)
        target = self.pending_reward + float(self.config.learning.rl_gamma) * next_best
        updated = old + alpha * (target - old)
        q[self.previous_state][self.previous_action] = updated
        if abs(updated - old) > 1e-8:
            self._policy_dirty = True
        self.pending_reward = 0.0

    def choose(self, world: WorldState, allowed: list[str], context: str = "") -> tuple[str, float]:
        allowed = [a for a in allowed if a in ACTIONS]
        if not allowed:
            return "idle", 0.0
        state = self.state_key(world, context=context)
        self._update_previous(state, allowed)
        self.steps += 1
        q, visits = self._active_tables()
        for action in allowed:
            self._ensure_table(q, visits, state, action)

        q_values = np.asarray([q[state].get(a, 0.0) for a in allowed], dtype=np.float32)
        if len(q_values) > 1 and float(np.std(q_values)) > 1e-6:
            q_norm = np.tanh((q_values - float(np.mean(q_values))) / (float(np.std(q_values)) + 1e-6))
        else:
            q_norm = np.zeros_like(q_values)

        policy_probs = np.full(len(allowed), 1.0 / len(allowed), dtype=np.float32)
        value = 0.0
        if self.learning_core is not None:
            filtered = self.learning_core.curriculum.filter_allowed(allowed)
            if filtered:
                allowed = filtered
                for action in allowed:
                    self._ensure_table(q, visits, state, action)
                q_values = np.asarray([q[state].get(a, 0.0) for a in allowed], dtype=np.float32)
                q_norm = (
                    np.tanh((q_values - float(np.mean(q_values))) / (float(np.std(q_values)) + 1e-6))
                    if len(q_values) > 1 and float(np.std(q_values)) > 1e-6 else np.zeros_like(q_values)
                )
            probs_all, value = self.learning_core.policy.predict_from_hidden(self.learning_core.last_hidden, allowed)
            policy_probs = np.asarray([probs_all[ACTION_TO_INDEX[a]] for a in allowed], dtype=np.float32)
            policy_probs /= max(1e-9, float(policy_probs.sum()))

        blend = float(np.clip(self.config.learning.policy_blend_with_q, 0.0, 1.0))
        policy_score = np.log(np.clip(policy_probs, 1e-6, 1.0))
        causal_score = self.learning_core.causal_bias(allowed) if self.learning_core is not None else np.zeros(len(allowed), dtype=np.float32)
        combined = (1.0 - blend) * q_norm + blend * policy_score + float(self.config.learning.causal_policy_weight) * causal_score
        epsilon = max(float(self.config.learning.rl_epsilon_min), self.epsilon)
        # Champion evaluation is deterministic; only the challenger explores.
        if self._challenger_active() and random.random() < epsilon:
            action = random.choice(allowed)
        else:
            best = float(np.max(combined))
            tied = [a for a, score in zip(allowed, combined) if abs(float(score) - best) < 1e-7]
            # Champion evaluation must be reproducible. Random tie-breaking made two identical
            # champion windows look different and could fabricate a promotion or rollback.
            action = random.choice(tied) if self._challenger_active() else tied[0]

        visits[state][action] += 1
        self.previous_state, self.previous_action = state, action
        self._last_policy_action = action
        self._last_policy_probability = float(policy_probs[allowed.index(action)])
        self._last_value = float(value)
        if self.learning_core is not None:
            self.learning_core.last_policy_probability = self._last_policy_probability
            self.learning_core.last_value = self._last_value
        if self.steps % 80 == 0 and self._challenger_active():
            self.epsilon = max(float(self.config.learning.rl_epsilon_min), self.epsilon * float(self.config.learning.rl_epsilon_decay))
        if self.steps % 120 == 0:
            self.save()
        return action, float(q[state].get(action, 0.0))

    def observe_execution(
        self,
        world: WorldState,
        plan: ActionPlan,
        executed: bool,
        frame=None,
        source: str = "bot",
        metadata: dict | None = None,
    ) -> None:
        if self.learning_core is None:
            return
        self.learning_core.record_step(world, plan, executed=executed, source=source, metadata=metadata)
        self.learning_core.mine_frame(frame, world, plan=plan)

    def mine_terminal(self, frame, world: WorldState, reason: str) -> None:
        if self.learning_core is not None:
            self.learning_core.mine_frame(frame, world, force_reason=reason)

    def annotate_recent_outcome(
        self, actions: set[str] | list[str] | tuple[str, ...], metadata: dict[str, object],
        reward: float = 0.0, seconds_back: float = 1.6,
    ) -> bool:
        if self.learning_core is None:
            return False
        changed = self.learning_core.annotate_recent_outcome(actions, metadata, reward, seconds_back)
        if changed and abs(float(reward)) > 1e-9:
            self.total_reward += float(reward)
            self.last_reward = float(reward)
        return changed

    def annotate_terminal_times(self, wall_seconds: float, active_seconds: float) -> None:
        """Attach final dual-clock values to the current rollout before it is closed."""
        if self.learning_core is None or not self.learning_core.current:
            return
        metadata = self.learning_core.current[-1].metadata
        metadata["safe_speed_elapsed_seconds"] = max(0.0, float(wall_seconds))
        metadata["active_game_elapsed_seconds"] = max(0.0, float(active_seconds))

    def terminal(
        self,
        reward: float,
        *,
        reason: str = "terminal",
        kills: int = 0,
        deaths: int = 0,
        completions: int = 0,
    ) -> None:
        reward = float(reward)
        # The structured episode learner distributes a death across the actual last 1–3 seconds.
        # Tabular Q has only one pending state/action, so feeding the full -250 here would recreate
        # the old poisoned "any action before death is terrible" policy. Keep only the configured
        # immediate terminal share in Q; the causal/replay learner receives the full reward below.
        q_terminal_reward = reward
        if str(reason) == "death":
            q_terminal_reward *= float(np.clip(
                self.config.learning.death_terminal_immediate_fraction, 0.10, 0.55
            ))
        self.pending_reward += q_terminal_reward
        self.last_reward = reward
        self.total_reward += reward
        self.episodes += 1
        self.epsilon = max(
            float(self.config.learning.rl_epsilon_min),
            self.epsilon * float(self.config.learning.rl_epsilon_decay),
        )
        if self._challenger_active() and self.previous_state is not None and self.previous_action is not None:
            self._ensure_table(self.q, self.visits, self.previous_state, self.previous_action)
            old = self.q[self.previous_state][self.previous_action]
            alpha = float(self.config.learning.rl_alpha)
            updated = old + alpha * (self.pending_reward - old)
            self.q[self.previous_state][self.previous_action] = updated
            if abs(updated - old) > 1e-8:
                self._policy_dirty = True
        self.pending_reward = 0.0
        self.previous_state = None
        self.previous_action = None
        if self.learning_core is not None:
            self.learning_core.finish_episode(
                reward=reward,
                terminal_reason=reason,
                kills=kills,
                deaths=deaths,
                completions=completions,
            )
            self._apply_registry_decision(self.learning_core.last_registry_decision)
            self._policy_dirty = False
        self.save()

    def train_temporal_from_demonstrations(self, path: str | Path | None = None, epochs: int = 5) -> int:
        if self.learning_core is None:
            return 0
        return self.learning_core.train_from_demonstrations(
            path or self.config.learning.correction_demonstration_path,
            epochs=epochs,
        )

    def reset_episode_memory(self) -> None:
        self.previous_state = None
        self.previous_action = None
        self.pending_reward = 0.0
        if self.learning_core is not None:
            self.learning_core.policy.reset_hidden()

    def summary(self) -> str:
        states = len(self.champion_q) + len(self.q)
        actions = sum(len(v) for v in self.champion_q.values()) + sum(len(v) for v in self.q.values())
        extra = f" • {self.learning_core.summary()}" if self.learning_core is not None else ""
        return f"Q states {states}, actions {actions}, ε={self.epsilon:.3f}, reward={self.total_reward:.1f}{extra}"
