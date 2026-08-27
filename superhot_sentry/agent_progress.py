from __future__ import annotations

import json
import time
from pathlib import Path


class PersistentAttemptClock:
    """Wall-clock countdown that survives STOP and process restarts.

    The clock is intentionally independent from policy revisions. It is reset only after a
    confirmed death or after reaching zero and initiating the configured restart.
    """

    def __init__(self, path: str | Path, duration_seconds: float) -> None:
        self.path = Path(path)
        self.duration_seconds = max(1.0, float(duration_seconds))
        self.deadline_epoch = 0.0
        self.last_reset_reason = "initial"
        self.reset_count = 0
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.duration_seconds = max(1.0, float(raw.get("duration_seconds", self.duration_seconds)))
            self.deadline_epoch = float(raw.get("deadline_epoch", 0.0))
            self.last_reset_reason = str(raw.get("last_reset_reason", "loaded"))
            self.reset_count = max(0, int(raw.get("reset_count", 0)))
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "duration_seconds": self.duration_seconds,
            "deadline_epoch": self.deadline_epoch,
            "remaining_seconds": self.remaining(),
            "last_reset_reason": self.last_reset_reason,
            "reset_count": self.reset_count,
            "saved_at": time.time(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def started(self) -> bool:
        return self.deadline_epoch > 0.0

    def ensure_started(self, reason: str = "first_start", now_epoch: float | None = None) -> None:
        if not self.started:
            self.reset(reason, now_epoch)

    def remaining(self, now_epoch: float | None = None) -> float:
        if not self.started:
            return self.duration_seconds
        now = time.time() if now_epoch is None else float(now_epoch)
        return max(0.0, self.deadline_epoch - now)

    def elapsed(self, now_epoch: float | None = None) -> float:
        return max(0.0, self.duration_seconds - self.remaining(now_epoch))

    def expired(self, now_epoch: float | None = None) -> bool:
        return self.started and self.remaining(now_epoch) <= 0.0

    def reset(self, reason: str, now_epoch: float | None = None) -> None:
        now = time.time() if now_epoch is None else float(now_epoch)
        self.deadline_epoch = now + self.duration_seconds
        self.last_reset_reason = str(reason)
        self.reset_count += 1
        self.save()


class SafeSpeedObjective:
    """Persistent lexicographic objective: survive, clear, then reduce clear time.

    A quicker policy is never considered better merely because it dies sooner. The objective
    stores only *safe* clears (completion with no death) as speed records and exposes a bounded
    time bonus for reinforcement learning. State survives STOP and application restarts.
    """

    def __init__(
        self,
        path: str | Path,
        target_seconds: float = 150.0,
        max_time_bonus: float = 90.0,
        max_improvement_bonus: float = 25.0,
        active_target_seconds: float = 90.0,
        max_active_bonus: float = 45.0,
        max_active_improvement_bonus: float = 12.0,
    ) -> None:
        self.path = Path(path)
        self.target_seconds = max(10.0, float(target_seconds))
        self.max_time_bonus = max(0.0, float(max_time_bonus))
        self.max_improvement_bonus = max(0.0, float(max_improvement_bonus))
        self.active_target_seconds = max(5.0, float(active_target_seconds))
        self.max_active_bonus = max(0.0, float(max_active_bonus))
        self.max_active_improvement_bonus = max(0.0, float(max_active_improvement_bonus))
        self.best_safe_seconds = 0.0
        self.best_safe_active_seconds = 0.0
        self.ema_safe_active_seconds = 0.0
        self.last_safe_active_seconds = 0.0
        self.ema_safe_seconds = 0.0
        self.last_safe_seconds = 0.0
        self.safe_completions = 0
        self.attempts = 0
        self.deaths = 0
        self.timeouts = 0
        self.last_terminal_reason = "none"
        self.last_reward_bonus = 0.0
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.target_seconds = max(10.0, float(raw.get("target_seconds", self.target_seconds)))
            self.best_safe_seconds = max(0.0, float(raw.get("best_safe_seconds", 0.0)))
            self.ema_safe_seconds = max(0.0, float(raw.get("ema_safe_seconds", 0.0)))
            self.last_safe_seconds = max(0.0, float(raw.get("last_safe_seconds", 0.0)))
            self.active_target_seconds = max(5.0, float(raw.get("active_target_seconds", self.active_target_seconds)))
            self.best_safe_active_seconds = max(0.0, float(raw.get("best_safe_active_seconds", 0.0)))
            self.ema_safe_active_seconds = max(0.0, float(raw.get("ema_safe_active_seconds", 0.0)))
            self.last_safe_active_seconds = max(0.0, float(raw.get("last_safe_active_seconds", 0.0)))
            self.safe_completions = max(0, int(raw.get("safe_completions", 0)))
            self.attempts = max(0, int(raw.get("attempts", 0)))
            self.deaths = max(0, int(raw.get("deaths", 0)))
            self.timeouts = max(0, int(raw.get("timeouts", 0)))
            self.last_terminal_reason = str(raw.get("last_terminal_reason", "loaded"))
            self.last_reward_bonus = float(raw.get("last_reward_bonus", 0.0))
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "objective": "survive_then_clear_then_minimize_wall_and_active_time",
            "target_seconds": self.target_seconds,
            "best_safe_seconds": self.best_safe_seconds,
            "ema_safe_seconds": self.ema_safe_seconds,
            "last_safe_seconds": self.last_safe_seconds,
            "active_target_seconds": self.active_target_seconds,
            "best_safe_active_seconds": self.best_safe_active_seconds,
            "ema_safe_active_seconds": self.ema_safe_active_seconds,
            "last_safe_active_seconds": self.last_safe_active_seconds,
            "safe_completions": self.safe_completions,
            "attempts": self.attempts,
            "deaths": self.deaths,
            "timeouts": self.timeouts,
            "safe_completion_rate": self.safe_completions / max(1, self.attempts),
            "last_terminal_reason": self.last_terminal_reason,
            "last_reward_bonus": self.last_reward_bonus,
            "saved_at": time.time(),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def pace(self, elapsed_seconds: float) -> float:
        return max(0.0, min(2.0, float(elapsed_seconds) / self.target_seconds))

    def completion_bonus(
        self, elapsed_seconds: float, active_seconds: float | None = None,
    ) -> tuple[float, dict[str, float | bool]]:
        """Record a safe clear and reward both wall-clock and estimated active game time."""
        elapsed = max(0.05, float(elapsed_seconds))
        active = max(0.01, float(active_seconds if active_seconds is not None else elapsed))
        previous_best = self.best_safe_seconds
        previous_active_best = self.best_safe_active_seconds

        remaining_fraction = max(0.0, min(1.0, 1.0 - elapsed / self.target_seconds))
        time_bonus = self.max_time_bonus * (remaining_fraction ** 2)
        improvement_fraction = 0.0
        if previous_best > 0.0 and elapsed < previous_best:
            improvement_fraction = min(1.0, (previous_best - elapsed) / max(1.0, previous_best))
        improvement_bonus = self.max_improvement_bonus * improvement_fraction

        active_remaining_fraction = max(0.0, min(1.0, 1.0 - active / self.active_target_seconds))
        active_time_bonus = self.max_active_bonus * (active_remaining_fraction ** 2)
        active_improvement_fraction = 0.0
        if previous_active_best > 0.0 and active < previous_active_best:
            active_improvement_fraction = min(1.0, (previous_active_best - active) / max(1.0, previous_active_best))
        active_improvement_bonus = self.max_active_improvement_bonus * active_improvement_fraction

        bonus = time_bonus + improvement_bonus + active_time_bonus + active_improvement_bonus
        self.attempts += 1
        self.safe_completions += 1
        self.last_safe_seconds = elapsed
        self.best_safe_seconds = elapsed if previous_best <= 0.0 else min(previous_best, elapsed)
        self.ema_safe_seconds = elapsed if self.ema_safe_seconds <= 0.0 else 0.82 * self.ema_safe_seconds + 0.18 * elapsed
        self.last_safe_active_seconds = active
        self.best_safe_active_seconds = active if previous_active_best <= 0.0 else min(previous_active_best, active)
        self.ema_safe_active_seconds = active if self.ema_safe_active_seconds <= 0.0 else 0.82 * self.ema_safe_active_seconds + 0.18 * active
        self.last_terminal_reason = "level_complete"
        self.last_reward_bonus = bonus
        self.save()
        return bonus, {
            "safe_completion": True,
            "elapsed_seconds": elapsed,
            "active_seconds": active,
            "pace": self.pace(elapsed),
            "active_pace": max(0.0, min(2.0, active / self.active_target_seconds)),
            "time_bonus": time_bonus,
            "improvement_bonus": improvement_bonus,
            "active_time_bonus": active_time_bonus,
            "active_improvement_bonus": active_improvement_bonus,
            "new_record": bool(previous_best <= 0.0 or elapsed < previous_best),
            "new_active_record": bool(previous_active_best <= 0.0 or active < previous_active_best),
            "best_safe_seconds": self.best_safe_seconds,
            "best_safe_active_seconds": self.best_safe_active_seconds,
        }

    def record_failure(self, reason: str, elapsed_seconds: float, active_seconds: float | None = None) -> None:
        self.attempts += 1
        if str(reason) == "death":
            self.deaths += 1
        elif str(reason) in {"level_timeout", "hard_stuck"}:
            self.timeouts += 1
        if active_seconds is not None:
            self.last_safe_active_seconds = max(0.0, float(active_seconds))
        self.last_terminal_reason = str(reason)
        self.last_reward_bonus = 0.0
        self.save()
