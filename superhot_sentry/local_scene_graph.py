from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .learning_core import macro_from_plan
from .models import ActionPlan, WorldState


@dataclass(slots=True)
class RouteActionStats:
    action: str
    destination: int = 0
    safe_completions: int = 0
    failed_attempts: int = 0
    best_remaining_seconds: float = 99999.0
    mean_remaining_seconds: float = 0.0
    mean_total_seconds: float = 0.0
    best_remaining_active_seconds: float = 99999.0
    mean_remaining_active_seconds: float = 0.0
    mean_total_active_seconds: float = 0.0
    shortcut_score: float = 0.0
    last_success: float = 0.0

    @property
    def reliability(self) -> float:
        total = self.safe_completions + self.failed_attempts
        return self.safe_completions / max(1, total)

    @property
    def route_score(self) -> float:
        speed = 0.0 if self.best_remaining_seconds >= 99990 else 1.0 / max(1.0, self.best_remaining_seconds)
        active_speed = 0.0 if self.best_remaining_active_seconds >= 99990 else 1.0 / max(1.0, self.best_remaining_active_seconds)
        return (
            1.35 * self.reliability
            + 0.24 * min(1.0, self.safe_completions / 4.0)
            + 10.0 * speed
            + 7.0 * active_speed
            + 0.35 * self.shortcut_score
            - 0.65 * min(1.0, self.failed_attempts / 4.0)
        )


@dataclass(slots=True)
class SceneEdge:
    action: str
    destination: int
    attempts: int = 0
    successes: int = 0
    deaths: int = 0
    stuck: int = 0
    completion_uses: int = 0
    mean_progress: float = 0.0
    mean_transition_seconds: float = 0.0
    shortcut_score: float = 0.0
    last_seen: float = 0.0

    @property
    def utility(self) -> float:
        attempts = max(1, self.attempts)
        return (
            1.25 * self.successes / attempts
            + 0.65 * self.mean_progress
            + 0.30 * min(1.0, self.completion_uses / 3.0)
            + 0.22 * self.shortcut_score
            - 1.10 * self.deaths / attempts
            - 0.75 * self.stuck / attempts
        )


@dataclass(slots=True)
class SceneNode:
    node_id: int
    descriptor: list[float]
    visits: int = 0
    deaths: int = 0
    stuck: int = 0
    completions: int = 0
    enemies_seen: int = 0
    weapons_seen: int = 0
    last_seen: float = 0.0
    edges: dict[str, SceneEdge] = field(default_factory=dict)
    route_actions: dict[str, RouteActionStats] = field(default_factory=dict)

    @property
    def risk(self) -> float:
        return min(1.0, (self.deaths * 1.0 + self.stuck * 0.55) / max(2.0, self.visits * 0.65))


@dataclass(slots=True)
class EpisodeRouteStep:
    origin: int
    action: str
    destination: int
    elapsed_seconds: float
    active_elapsed_seconds: float
    progress: float


class LocalSceneGraph:
    """Topological map with safe successful-route memory for one level.

    Similar frames become nodes and navigation macros become edges.  A successful level completion
    converts the episode trace into per-node route recommendations with remaining-time estimates.
    Death/stuck events penalise only the recent route tail instead of poisoning unrelated exits.
    """

    def __init__(
        self,
        path: str | Path,
        max_nodes: int = 800,
        match_threshold: float = 0.88,
        *,
        level_id: str = "UNIDENTIFIED",
        route_min_completions: int = 1,
        route_death_lookback: int = 4,
    ) -> None:
        self.path = Path(path)
        self.level_id = str(level_id)
        self.max_nodes = max(80, int(max_nodes))
        self.match_threshold = float(match_threshold)
        self.route_min_completions = max(1, int(route_min_completions))
        self.route_death_lookback = max(1, int(route_death_lookback))
        self.nodes: dict[int, SceneNode] = {}
        self.current_node_id = 0
        self.previous_node_id = 0
        self.pending_action = "idle"
        self.pending_progress = 0.0
        self.pending_elapsed = 0.0
        self.pending_active_elapsed = 0.0
        self.next_id = 1
        self.attempts = 0
        self.completions = 0
        self.deaths = 0
        self.hard_stuck = 0
        self.best_safe_seconds = 0.0
        self.mean_safe_seconds = 0.0
        self.last_safe_seconds = 0.0
        self.best_safe_active_seconds = 0.0
        self.mean_safe_active_seconds = 0.0
        self.last_safe_active_seconds = 0.0
        self.episode_trace: list[EpisodeRouteStep] = []
        self._last_trace_signature: tuple[int, str, int] | None = None
        self._last_elapsed = 0.0
        self._last_active_elapsed = 0.0
        self._dirty = False
        self.load()

    @staticmethod
    def descriptor(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        edges = cv2.Canny((small * 255).astype(np.uint8), 35, 105).astype(np.float32) / 255.0
        vector = np.concatenate([small.reshape(-1), edges.reshape(-1) * 0.55]).astype(np.float32)
        vector -= float(vector.mean())
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-8 else vector

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0

    def _match(self, descriptor: np.ndarray) -> tuple[int, float]:
        best_id, best = 0, -1.0
        for node_id, node in self.nodes.items():
            score = self._cosine(descriptor, np.asarray(node.descriptor, dtype=np.float32))
            if score > best:
                best_id, best = node_id, score
        return best_id, best

    def _create(self, descriptor: np.ndarray) -> SceneNode:
        if len(self.nodes) >= self.max_nodes:
            victim = min(
                self.nodes.values(),
                key=lambda n: (n.visits + n.completions * 5 + sum(v.safe_completions for v in n.route_actions.values()) * 3 - n.risk * 2, n.last_seen),
            )
            self.nodes.pop(victim.node_id, None)
        node = SceneNode(self.next_id, descriptor.astype(float).tolist(), last_seen=time.time())
        self.nodes[node.node_id] = node
        self.next_id += 1
        self._dirty = True
        return node

    def _append_trace(
        self, origin: int, action: str, destination: int, elapsed: float, active_elapsed: float, progress: float
    ) -> None:
        signature = (int(origin), str(action), int(destination))
        if signature == self._last_trace_signature and self.episode_trace:
            # Keep the newest time/progress without flooding a route with identical camera frames.
            self.episode_trace[-1].elapsed_seconds = float(elapsed)
            self.episode_trace[-1].active_elapsed_seconds = float(active_elapsed)
            self.episode_trace[-1].progress = max(self.episode_trace[-1].progress, float(progress))
            return
        self.episode_trace.append(
            EpisodeRouteStep(origin, action, destination, float(elapsed), float(active_elapsed), float(progress))
        )
        if len(self.episode_trace) > 600:
            self.episode_trace = self.episode_trace[-600:]
        self._last_trace_signature = signature

    def observe(self, frame: np.ndarray, world: WorldState) -> int:
        desc = self.descriptor(frame)
        matched_id, similarity = self._match(desc)
        node = self.nodes.get(matched_id) if matched_id and similarity >= self.match_threshold else self._create(desc)
        now = time.time()
        node.visits += 1
        node.enemies_seen += int(bool(world.enemies))
        node.weapons_seen += int(bool(world.items))
        node.last_seen = now
        old = np.asarray(node.descriptor, dtype=np.float32)
        blended = old * 0.97 + desc * 0.03
        norm = float(np.linalg.norm(blended))
        node.descriptor = (blended / norm if norm > 1e-8 else blended).astype(float).tolist()

        self.previous_node_id = self.current_node_id
        self.current_node_id = node.node_id
        elapsed = max(float(world.safe_speed_elapsed_seconds), float(world.level_elapsed_seconds), self._last_elapsed)
        active_elapsed = max(float(world.active_game_elapsed_seconds), self._last_active_elapsed)
        self._last_elapsed = elapsed
        self._last_active_elapsed = active_elapsed
        ignored = {"idle", "wait_observe", "aim_track", "attack", "throw", "restart"}
        if self.previous_node_id and self.pending_action not in ignored:
            origin = self.nodes.get(self.previous_node_id)
            if origin is not None:
                key = f"{self.pending_action}->{node.node_id}"
                edge = origin.edges.get(key)
                if edge is None:
                    edge = SceneEdge(self.pending_action, node.node_id)
                    origin.edges[key] = edge
                edge.attempts += 1
                moved = node.node_id != self.previous_node_id or float(world.forward_progress_score) >= 0.012
                edge.successes += int(moved)
                edge.mean_progress += (float(world.forward_progress_score) - edge.mean_progress) / max(1, edge.attempts)
                delta = max(0.0, elapsed - float(self.pending_elapsed))
                if delta > 0:
                    edge.mean_transition_seconds += (delta - edge.mean_transition_seconds) / max(1, edge.attempts)
                edge.last_seen = now
                if moved:
                    self._append_trace(
                        self.previous_node_id,
                        self.pending_action,
                        node.node_id,
                        elapsed,
                        active_elapsed,
                        float(world.forward_progress_score),
                    )
        self._dirty = True
        self.annotate_world(world)
        return node.node_id

    def report_plan(self, plan: ActionPlan, world: WorldState, executed: bool) -> None:
        if not executed:
            return
        self.pending_action = macro_from_plan(plan)
        self.pending_progress = float(world.forward_progress_score)
        self.pending_elapsed = max(float(world.safe_speed_elapsed_seconds), float(world.level_elapsed_seconds))
        self.pending_active_elapsed = float(world.active_game_elapsed_seconds)

    def _record_completion_route(self, total_seconds: float, total_active_seconds: float) -> None:
        if not self.episode_trace:
            return
        # Collapse immediate repeated origin/action pairs while preserving the last destination.
        compact: list[EpisodeRouteStep] = []
        for step in self.episode_trace:
            if compact and compact[-1].origin == step.origin and compact[-1].action == step.action:
                compact[-1] = step
            else:
                compact.append(step)
        for step in compact:
            node = self.nodes.get(step.origin)
            if node is None:
                continue
            remaining = max(0.0, total_seconds - step.elapsed_seconds)
            active_remaining = max(0.0, total_active_seconds - step.active_elapsed_seconds)
            stats = node.route_actions.get(step.action)
            if stats is None:
                stats = RouteActionStats(action=step.action, destination=step.destination)
                node.route_actions[step.action] = stats
            previous_best = stats.best_remaining_seconds
            stats.destination = step.destination
            stats.safe_completions += 1
            stats.best_remaining_seconds = min(stats.best_remaining_seconds, remaining)
            stats.mean_remaining_seconds += (remaining - stats.mean_remaining_seconds) / max(1, stats.safe_completions)
            stats.mean_total_seconds += (total_seconds - stats.mean_total_seconds) / max(1, stats.safe_completions)
            stats.best_remaining_active_seconds = min(stats.best_remaining_active_seconds, active_remaining)
            stats.mean_remaining_active_seconds += (active_remaining - stats.mean_remaining_active_seconds) / max(1, stats.safe_completions)
            stats.mean_total_active_seconds += (total_active_seconds - stats.mean_total_active_seconds) / max(1, stats.safe_completions)
            if previous_best < 99990 and remaining + 0.5 < previous_best:
                gain = (previous_best - remaining) / max(1.0, previous_best)
                stats.shortcut_score = min(1.0, max(stats.shortcut_score, gain))
            stats.last_success = time.time()
            edge = node.edges.get(f"{step.action}->{step.destination}")
            if edge is not None:
                edge.completion_uses += 1
                edge.shortcut_score = max(edge.shortcut_score, stats.shortcut_score)

    def _record_failed_tail(self, reason: str) -> None:
        for step in self.episode_trace[-self.route_death_lookback:]:
            node = self.nodes.get(step.origin)
            if node is None:
                continue
            stats = node.route_actions.get(step.action)
            if stats is None:
                stats = RouteActionStats(action=step.action, destination=step.destination)
                node.route_actions[step.action] = stats
            stats.failed_attempts += 1
            edge = node.edges.get(f"{step.action}->{step.destination}")
            if edge is not None:
                if reason == "death":
                    edge.deaths += 1
                elif reason == "hard_stuck":
                    edge.stuck += 1

    def report_terminal(self, reason: str) -> None:
        node = self.nodes.get(self.current_node_id)
        reason = str(reason)
        if reason in {"death", "level_complete", "hard_stuck"}:
            self.attempts += 1
        if node is not None:
            if reason == "death":
                node.deaths += 1
            elif reason == "hard_stuck":
                node.stuck += 1
            elif reason == "level_complete":
                node.completions += 1
        if reason == "level_complete":
            self.completions += 1
            total = max(0.01, float(self._last_elapsed))
            total_active = max(0.01, float(self._last_active_elapsed))
            self.last_safe_seconds = total
            self.mean_safe_seconds += (total - self.mean_safe_seconds) / max(1, self.completions)
            self.best_safe_seconds = total if self.best_safe_seconds <= 0 else min(self.best_safe_seconds, total)
            self.last_safe_active_seconds = total_active
            self.mean_safe_active_seconds += (total_active - self.mean_safe_active_seconds) / max(1, self.completions)
            self.best_safe_active_seconds = (
                total_active if self.best_safe_active_seconds <= 0 else min(self.best_safe_active_seconds, total_active)
            )
            self._record_completion_route(total, total_active)
        elif reason == "death":
            self.deaths += 1
            self._record_failed_tail(reason)
        elif reason == "hard_stuck":
            self.hard_stuck += 1
            self._record_failed_tail(reason)
        elif reason == "hotswitch":
            # Body swaps teleport inside the same level. Do not teach a fake navigation edge.
            self.reset_episode()
            self.save()
            return
        self._dirty = True
        self.save()
        self.reset_episode()

    def reset_episode(self) -> None:
        self.episode_trace.clear()
        self._last_trace_signature = None
        self.pending_action = "idle"
        self.pending_progress = 0.0
        self.pending_elapsed = 0.0
        self.pending_active_elapsed = 0.0
        self._last_elapsed = 0.0
        self._last_active_elapsed = 0.0
        self.previous_node_id = 0
        self.current_node_id = 0

    def annotate_world(self, world: WorldState) -> None:
        node = self.nodes.get(self.current_node_id)
        world.level_route_level_id = self.level_id
        world.level_route_best_safe_seconds = float(self.best_safe_seconds)
        world.level_route_best_active_seconds = float(self.best_safe_active_seconds)
        world.level_route_completions = int(self.completions)
        world.level_route_attempts = int(self.attempts)
        world.level_route_episode_steps = len(self.episode_trace)
        if node is None:
            return

        edge_scores: dict[str, float] = {}
        for edge in node.edges.values():
            edge_scores[edge.action] = max(edge_scores.get(edge.action, -99.0), edge.utility)
        route_candidates = [
            stats for stats in node.route_actions.values()
            if stats.safe_completions >= self.route_min_completions
        ]
        route_best = max(route_candidates, key=lambda s: s.route_score, default=None)
        if route_best is not None:
            preferred = route_best.action
            route_conf = min(1.0, 0.34 + 0.18 * route_best.safe_completions + 0.35 * route_best.reliability)
            route_conf *= max(0.15, 1.0 - node.risk)
            confidence = max(route_conf, min(0.60, len(node.edges) / 6.0))
            world.level_route_following_best = True
            world.level_route_next_action = preferred
            world.level_route_confidence = float(route_conf)
            world.level_route_remaining_seconds = 0.0 if route_best.best_remaining_seconds >= 99990 else float(route_best.best_remaining_seconds)
            world.level_route_remaining_active_seconds = (
                0.0 if route_best.best_remaining_active_seconds >= 99990 else float(route_best.best_remaining_active_seconds)
            )
            world.level_route_shortcut_score = float(route_best.shortcut_score)
            world.level_route_action_successes = int(route_best.safe_completions)
            world.level_route_action_failures = int(route_best.failed_attempts)
        elif edge_scores:
            preferred, score = max(edge_scores.items(), key=lambda item: item[1])
            confidence = min(1.0, max(0.0, len(node.edges) / 5.0) * max(0.0, (score + 1.0) / 2.0))
            world.level_route_following_best = False
            world.level_route_next_action = preferred
            world.level_route_confidence = 0.0
            world.level_route_remaining_seconds = 0.0
            world.level_route_remaining_active_seconds = 0.0
            world.level_route_shortcut_score = 0.0
            world.level_route_action_successes = 0
            world.level_route_action_failures = 0
        else:
            preferred, confidence = "unknown", 0.0
            world.level_route_following_best = False
            world.level_route_next_action = "unknown"
            world.level_route_confidence = 0.0
            world.level_route_remaining_seconds = 0.0
            world.level_route_remaining_active_seconds = 0.0
            world.level_route_shortcut_score = 0.0
            world.level_route_action_successes = 0
            world.level_route_action_failures = 0

        world.local_map_node_id = int(node.node_id)
        world.local_map_confidence = float(confidence)
        world.local_map_preferred_action = preferred
        world.local_map_death_risk = float(node.risk)
        world.local_map_dead_end_score = float(min(1.0, node.stuck / max(1.0, node.visits * 0.5)))
        world.local_map_known_weapon = bool(node.weapons_seen > 0)

    def save(self) -> None:
        if not self._dirty and self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 3,
            "level_id": self.level_id,
            "next_id": self.next_id,
            "current_node_id": self.current_node_id,
            "attempts": self.attempts,
            "completions": self.completions,
            "deaths": self.deaths,
            "hard_stuck": self.hard_stuck,
            "best_safe_seconds": self.best_safe_seconds,
            "mean_safe_seconds": self.mean_safe_seconds,
            "last_safe_seconds": self.last_safe_seconds,
            "best_safe_active_seconds": self.best_safe_active_seconds,
            "mean_safe_active_seconds": self.mean_safe_active_seconds,
            "last_safe_active_seconds": self.last_safe_active_seconds,
            "nodes": {
                str(node_id): {
                    **{k: v for k, v in asdict(node).items() if k not in {"edges", "route_actions"}},
                    "edges": {key: asdict(edge) for key, edge in node.edges.items()},
                    "route_actions": {key: asdict(stats) for key, stats in node.route_actions.items()},
                }
                for node_id, node in self.nodes.items()
            },
            "saved_at": time.time(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.path)
        self._dirty = False

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            version = int(raw.get("version", 0))
            if version not in {1, 2, 3}:
                return
            self.level_id = str(raw.get("level_id", self.level_id))
            self.next_id = max(1, int(raw.get("next_id", 1)))
            self.current_node_id = int(raw.get("current_node_id", 0))
            self.attempts = int(raw.get("attempts", 0) or 0)
            self.completions = int(raw.get("completions", 0) or 0)
            self.deaths = int(raw.get("deaths", 0) or 0)
            self.hard_stuck = int(raw.get("hard_stuck", 0) or 0)
            self.best_safe_seconds = float(raw.get("best_safe_seconds", 0.0) or 0.0)
            self.mean_safe_seconds = float(raw.get("mean_safe_seconds", 0.0) or 0.0)
            self.last_safe_seconds = float(raw.get("last_safe_seconds", 0.0) or 0.0)
            self.best_safe_active_seconds = float(raw.get("best_safe_active_seconds", 0.0) or 0.0)
            self.mean_safe_active_seconds = float(raw.get("mean_safe_active_seconds", 0.0) or 0.0)
            self.last_safe_active_seconds = float(raw.get("last_safe_active_seconds", 0.0) or 0.0)
            for key, row in (raw.get("nodes") or {}).items():
                edges = {ek: SceneEdge(**ev) for ek, ev in (row.get("edges") or {}).items()}
                route_actions = {rk: RouteActionStats(**rv) for rk, rv in (row.get("route_actions") or {}).items()}
                clean = dict(row)
                clean.pop("edges", None)
                clean.pop("route_actions", None)
                node = SceneNode(**clean, edges=edges, route_actions=route_actions)
                self.nodes[int(key)] = node
        except Exception:
            self.nodes = {}
            self.current_node_id = 0
            self.next_id = 1
