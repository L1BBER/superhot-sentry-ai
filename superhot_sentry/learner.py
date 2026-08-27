from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ArmStats:
    pulls: int = 0
    reward_sum: float = 0.0

    @property
    def mean(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0


class AdaptiveDelayBandit:
    """Small persistent UCB learner for attack timing.

    It does not try to learn the whole game from pixels. It optimizes one of the
    most sensitive parameters at this farming spot: how much real time to wait
    between target lock and the attack.
    """

    def __init__(self, arms_ms: list[int], exploration: float, state_path: str | Path) -> None:
        if not arms_ms:
            raise ValueError("At least one attack-delay arm is required")
        self.arms_ms = [int(v) for v in arms_ms]
        self.exploration = float(exploration)
        self.state_path = Path(state_path)
        self.stats = [ArmStats() for _ in self.arms_ms]
        self.total_pulls = 0
        self.current_index: int | None = None
        self.load()

    def choose(self) -> tuple[int, int]:
        for idx, stat in enumerate(self.stats):
            if stat.pulls == 0:
                self.current_index = idx
                return idx, self.arms_ms[idx]
        log_total = math.log(max(1, self.total_pulls))
        scores = [
            stat.mean + self.exploration * math.sqrt(log_total / stat.pulls)
            for stat in self.stats
        ]
        idx = max(range(len(scores)), key=scores.__getitem__)
        self.current_index = idx
        return idx, self.arms_ms[idx]

    def update(self, reward: float, index: int | None = None) -> None:
        idx = self.current_index if index is None else index
        if idx is None:
            return
        stat = self.stats[idx]
        stat.pulls += 1
        stat.reward_sum += float(reward)
        self.total_pulls += 1
        self.save()

    def best(self) -> tuple[int, float, int]:
        idx = max(range(len(self.stats)), key=lambda i: self.stats[i].mean)
        return self.arms_ms[idx], self.stats[idx].mean, self.stats[idx].pulls

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arms_ms": self.arms_ms,
            "exploration": self.exploration,
            "total_pulls": self.total_pulls,
            "stats": [
                {"pulls": stat.pulls, "reward_sum": stat.reward_sum}
                for stat in self.stats
            ],
        }
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if payload.get("arms_ms") != self.arms_ms:
                return
            loaded = payload.get("stats", [])
            if len(loaded) != len(self.stats):
                return
            self.stats = [ArmStats(int(s["pulls"]), float(s["reward_sum"])) for s in loaded]
            self.total_pulls = int(payload.get("total_pulls", sum(s.pulls for s in self.stats)))
        except Exception:
            # Corrupt learning data must never prevent the bot from starting.
            self.stats = [ArmStats() for _ in self.arms_ms]
            self.total_pulls = 0


@dataclass(slots=True)
class ContextArmStats:
    pulls: int = 0
    reward_sum: float = 0.0

    @property
    def mean(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.0


@dataclass(slots=True, frozen=True)
class AttackProfile:
    delay_ms: int
    vertical_bias_fraction: float


class ContextualAttackLearner:
    """Persistent contextual UCB over attack delay and vertical aim correction.

    Context is intentionally compact: apparent enemy size, prompt strength and horizontal offset.
    Successful in-game kill-counter changes reward the selected profile; misses and deaths penalize it.
    """

    def __init__(self, state_path: str | Path, exploration: float = 1.10) -> None:
        self.state_path = Path(state_path)
        self.exploration = float(exploration)
        self.profiles = [
            AttackProfile(0, 0.00),
            AttackProfile(15, 0.00),
            AttackProfile(35, 0.00),
            AttackProfile(0, -0.035),
            AttackProfile(15, -0.035),
            AttackProfile(0, 0.030),
            AttackProfile(15, 0.030),
        ]
        self.contexts: dict[str, list[ContextArmStats]] = {}
        self.total_updates = 0
        self.load()

    @staticmethod
    def context_key(world, target) -> str:
        height = target.h / max(1.0, world.frame_height)
        prompt = float(world.hotswitch_prompt_score)
        offset = (target.aim_point[0] - world.center[0]) / max(1.0, world.frame_width)
        h_bin = 0 if height < 0.34 else 1 if height < 0.48 else 2 if height < 0.66 else 3
        p_bin = 0 if prompt < 0.55 else 1 if prompt < 0.72 else 2
        x_bin = 0 if offset < -0.05 else 2 if offset > 0.05 else 1
        return f"h{h_bin}:p{p_bin}:x{x_bin}:z{getattr(target, 'zone', 'arena')}"

    def _arms(self, key: str) -> list[ContextArmStats]:
        arms = self.contexts.get(key)
        if arms is None or len(arms) != len(self.profiles):
            arms = [ContextArmStats() for _ in self.profiles]
            self.contexts[key] = arms
        return arms

    def choose(self, world, target) -> tuple[str, int, AttackProfile]:
        key = self.context_key(world, target)
        arms = self._arms(key)
        for idx, stat in enumerate(arms):
            if stat.pulls == 0:
                return key, idx, self.profiles[idx]
        context_total = sum(stat.pulls for stat in arms)
        log_total = math.log(max(2, context_total))
        scores = [
            stat.mean + self.exploration * math.sqrt(log_total / stat.pulls)
            for stat in arms
        ]
        idx = max(range(len(scores)), key=scores.__getitem__)
        return key, idx, self.profiles[idx]

    def update(self, context_key: str | None, profile_index: int | None, reward: float) -> None:
        if context_key is None or profile_index is None:
            return
        arms = self._arms(context_key)
        if not 0 <= int(profile_index) < len(arms):
            return
        arm = arms[int(profile_index)]
        arm.pulls += 1
        arm.reward_sum += float(reward)
        self.total_updates += 1
        self.save()

    def best_summary(self) -> tuple[str, AttackProfile, float, int] | None:
        best = None
        for key, arms in self.contexts.items():
            for idx, stat in enumerate(arms):
                if not stat.pulls:
                    continue
                candidate = (stat.mean, stat.pulls, key, idx)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
        if best is None:
            return None
        mean, pulls, key, idx = best
        return key, self.profiles[idx], mean, pulls

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "exploration": self.exploration,
            "profiles": [
                {"delay_ms": p.delay_ms, "vertical_bias_fraction": p.vertical_bias_fraction}
                for p in self.profiles
            ],
            "total_updates": self.total_updates,
            "contexts": {
                key: [{"pulls": s.pulls, "reward_sum": s.reward_sum} for s in arms]
                for key, arms in self.contexts.items()
            },
        }
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            contexts = payload.get("contexts", {})
            loaded: dict[str, list[ContextArmStats]] = {}
            for key, arms in contexts.items():
                if len(arms) != len(self.profiles):
                    continue
                loaded[str(key)] = [
                    ContextArmStats(int(item.get("pulls", 0)), float(item.get("reward_sum", 0.0)))
                    for item in arms
                ]
            self.contexts = loaded
            self.total_updates = int(payload.get("total_updates", 0))
        except Exception:
            self.contexts = {}
            self.total_updates = 0
