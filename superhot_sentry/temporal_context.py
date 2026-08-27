from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .learning_core import macro_from_plan
from .models import ActionPlan, WorldState


@dataclass(slots=True)
class TemporalObservation:
    timestamp: float
    enemy_x: float
    enemy_y: float
    enemy_h: float
    max_threat: float
    progress: float
    action: str


class TemporalContextBuffer:
    """Explicit 1–3 second state history used alongside the recurrent policy."""

    def __init__(self, max_steps: int = 12, max_seconds: float = 2.4) -> None:
        self.max_steps = max(4, int(max_steps))
        self.max_seconds = max(0.8, float(max_seconds))
        self.history: deque[TemporalObservation] = deque(maxlen=self.max_steps)
        self.last_action = "idle"

    def reset(self) -> None:
        self.history.clear()
        self.last_action = "idle"

    def report_plan(self, plan: ActionPlan, executed: bool) -> None:
        if executed:
            self.last_action = macro_from_plan(plan)

    def annotate(self, world: WorldState) -> None:
        now = float(world.timestamp)
        while self.history and now - self.history[0].timestamp > self.max_seconds:
            self.history.popleft()
        enemy = max(world.enemies, key=lambda e: (e.threat_score, e.live_probability, e.h), default=None)
        if enemy is None:
            ex = ey = eh = 0.0
        else:
            ex = (enemy.aim_point[0] - world.frame_width / 2.0) / max(1.0, world.frame_width)
            ey = (enemy.aim_point[1] - world.frame_height / 2.0) / max(1.0, world.frame_height)
            eh = enemy.h / max(1.0, world.frame_height)
        threat = max((b.threat for b in world.threats), default=0.0)
        current = TemporalObservation(now, ex, ey, eh, float(threat), float(world.forward_progress_score), self.last_action)
        if self.history:
            old = self.history[0]
            dt = max(1e-3, now - old.timestamp)
            world.temporal_enemy_vx = float(np.clip((ex - old.enemy_x) / dt, -2.0, 2.0))
            world.temporal_enemy_vy = float(np.clip((ey - old.enemy_y) / dt, -2.0, 2.0))
            world.temporal_enemy_size_rate = float(np.clip((eh - old.enemy_h) / dt, -1.0, 1.0))
            world.temporal_threat_trend = float(np.clip((threat - old.max_threat) / dt, -2.0, 2.0))
        if self.history:
            world.temporal_progress_mean = float(np.mean([row.progress for row in self.history]))
            recent = [row.action for row in self.history]
            world.temporal_recent_attack = float(sum(a in {"attack", "throw"} for a in recent) / len(recent))
            world.temporal_recent_dodge = float(sum(a.startswith("dodge_") for a in recent) / len(recent))
            world.temporal_recent_translation = float(sum(a in {"move_forward", "move_backward", "move_left", "move_right"} for a in recent) / len(recent))
        world.temporal_history_fraction = min(1.0, len(self.history) / max(1.0, self.max_steps))
        self.history.append(current)
