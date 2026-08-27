from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .config import AppConfig
from .agent_progress import PersistentAttemptClock, SafeSpeedObjective
from .active_game_time import ActiveGameTimeTracker
from .learner import AdaptiveDelayBandit, ContextualAttackLearner
from .models import ActionPlan, Blob, BotMode, BrainState, KeyPulse, SessionStats, WeaponKind, WeaponVariant, WorldState
from .rl_agent import ReinforcementAgent
from .weapon_state import WeaponStateMachine
from .attack_outcomes import AttackOutcomeVerifier
from .combat_planner import TacticalSequencePlanner
from .fist_combo import FistComboController
from .enemy_status import EnemyCondition, EnemyStatusTracker
from .enemy_weapon_state import EnemyWeaponState, EnemyWeaponStateTracker
from .bullet_interaction import BulletInteractionMode, BulletInteractionPlanner


@dataclass(slots=True)
class _PendingAttack:
    timestamp: float
    target: tuple[float, float]
    zone: str
    arm_index: int | None
    context_key: str | None = None
    context_profile_index: int | None = None
    action_kind: str = "strike"
    weapon_kind: str = WeaponKind.FIST.value
    item_count_before: int = 0
    bullet_count_before: int = 0
    gunshot_score_before: float = 0.0
    bullet_points_before: tuple[tuple[float, float], ...] = ()
    target_track_id: int = 0


class BotBrain:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.stats = SessionStats(started_at=time.time())
        self.state = BrainState.WAITING
        self.last_attack = -1e9
        self.last_dodge = -1e9
        self.last_enemy_seen = time.perf_counter()
        self.last_wall_pulse = -1e9
        self.pending_attack: _PendingAttack | None = None
        self._recent_attack_for_reward: _PendingAttack | None = None
        self.consecutive_misses = 0
        self.shots_since_pickup = 0
        self.held_weapon = WeaponKind.FIST
        self.held_weapon_variant = WeaponVariant.FIST
        self.held_weapon_confidence = 1.0
        self.held_weapon_variant_confidence = 1.0
        self.estimated_ammo = 0
        self.estimated_ammo_min = 0
        self.estimated_ammo_max = 0
        self.weapon_ammo_spent = 0
        self.estimated_melee_uses = -1
        self.dry_fire_streak = 0
        self._last_crosshair_state = "unknown"
        self._last_crosshair_angle = 0.0
        self._last_crosshair_confidence = 0.0
        self._last_pickup_at = -1e9
        # Persistent weapon-acquisition controller. Floor loot is a commitment, not a one-frame
        # suggestion: once selected, the bot keeps the same object, walks continuously and ignores
        # distant distractions until the pickup succeeds, is lost, or becomes unsafe.
        self._pickup_lock_center: tuple[float, float] | None = None
        self._pickup_lock_kind = WeaponKind.UNKNOWN
        self._pickup_lock_confidence = 0.0
        self._pickup_lock_variant = WeaponVariant.UNKNOWN
        self._pickup_lock_variant_confidence = 0.0
        self._pickup_lock_started_at = -1e9
        self._pickup_lock_last_seen_at = -1e9
        self._pickup_lock_area = 0.0
        self._pickup_last_click_at = -1e9
        self._pickup_pending_kind: WeaponKind | None = None
        self._pickup_pending_confidence = 0.0
        self._pickup_pending_variant = WeaponVariant.UNKNOWN
        self._pickup_pending_variant_confidence = 0.0
        self._pickup_missing_frames = 0
        self._pickup_forward_started_at = -1e9
        self._pickup_lock_track_id = 0
        self._pickup_best_area = 0.0
        self._pickup_last_progress_at = -1e9
        self._pickup_low_progress_frames = 0
        self._pickup_occluded_steps = 0
        self._post_pickup_scan_until = -1e9
        self._post_pickup_scan_direction = 1
        self._post_pickup_scan_steps = 0
        self._consecutive_dodges = 0
        self.last_restart = -1e9
        self._no_prompt_target: tuple[float, float] | None = None
        self._no_prompt_frames = 0
        self._blocked_targets: list[tuple[float, float, float]] = []
        self._live_confirm_target: tuple[float, float] | None = None
        self._live_confirm_frames = 0
        self._live_confirm_last_ts = -1e9
        self._prompt_rearm_required = False
        self._prompt_clear_frames = 0
        self._prompt_rearm_started_at = -1e9
        self._corner_phase = "return_home"
        self._corner_direction = 1
        self._corner_score_before_pulse: float | None = None
        self._corner_last_score: float | None = None
        self._corner_home_score: float | None = None
        self._corner_next_action_at = -1e9
        self._corner_pulses = 0
        self._jump_phase = "ready" if self.config.strategy.manual_jump_mode else "align_position"
        self._jump_pose_confirm = 0
        self._jump_clear_frames = 0
        self._jump_hold_until = -1e9
        self._jump_air_until = -1e9
        self._jump_settle_until = -1e9
        self._jump_next_at = -1e9
        self._jump_baseline_combat = 0.0
        self._jump_count = 0
        self._jump_search_index = 0
        self._jump_position_started_at = time.perf_counter()
        self.learner = AdaptiveDelayBandit(
            config.learning.attack_delay_arms_ms,
            config.learning.exploration,
            config.learning.state_path,
        )
        self.contextual_learner = ContextualAttackLearner(
            config.learning.contextual_state_path,
            max(0.35, config.learning.exploration * 0.88),
        )
        self.rl_agent = ReinforcementAgent(config)
        self.weapon_state_machine = WeaponStateMachine(config)
        self.attack_outcomes = AttackOutcomeVerifier(
            min_wait_ms=max(180, int(config.strategy.outcome_wait_ms) - 40),
            max_wait_ms=max(900, int(config.strategy.full_shot_feedback_window_ms) + 420),
        )
        self.tactical_planner = TacticalSequencePlanner()
        self.enemy_status = EnemyStatusTracker(config)
        self.enemy_weapon_state = EnemyWeaponStateTracker(config)
        self.bullet_interaction = BulletInteractionPlanner(config)
        self.fist_combo = FistComboController(
            required_hits=config.strategy.fist_combo_required_hits,
            combo_timeout_ms=config.strategy.fist_combo_timeout_ms,
            target_lost_grace_ms=config.strategy.fist_combo_target_lost_grace_ms,
            kill_confirm_grace_ms=config.strategy.fist_combo_kill_confirm_grace_ms,
            reacquire_radius_fraction=config.strategy.fist_combo_reacquire_radius_fraction,
            max_insurance_punches=config.strategy.fist_combo_max_insurance_punches,
        )
        self._pending_dodge_started_at = -1e9
        self._pending_dodge_until = -1e9
        self._pending_dodge_initial_tti = 99.0
        self._pending_dodge_action = "unknown"
        self.attempt_clock = PersistentAttemptClock(
            config.learning.attempt_clock_state_path,
            config.strategy.full_level_timeout_seconds,
        )
        self.active_game_time = ActiveGameTimeTracker(config)
        self.safe_speed = SafeSpeedObjective(
            config.learning.safe_speed_state_path,
            target_seconds=config.learning.safe_speed_target_seconds,
            max_time_bonus=config.learning.safe_speed_max_time_bonus,
            max_improvement_bonus=config.learning.safe_speed_max_improvement_bonus,
            active_target_seconds=config.learning.active_game_time_target_seconds,
            max_active_bonus=config.learning.active_game_time_max_bonus,
            max_active_improvement_bonus=config.learning.active_game_time_max_improvement_bonus,
        )
        self.stats.attempt_iteration = self.rl_agent.policy_revision
        self._last_full_decision = -1e9
        # Full-autonomous camera/navigation safety state. Pitch is tracked relative to the view
        # present when F7 starts the bot, so exploration can never accumulate into floor/ceiling.
        self._camera_pitch_offset_px = 0
        self._full_search_phase = "scan"
        self._full_search_direction = 1
        self._full_search_scan_count = 0
        self._full_search_move_count = 0
        self._full_stuck_score = 0
        self._full_last_nav_action = "idle"
        self._full_last_jump_at = -1e9
        self._visual_weapon_lockout_until = -1e9
        self._last_survival_reward = time.perf_counter()
        self._last_level_complete = -1e9
        self._completion_latched = False
        self._completion_clear_frames = 0
        self._death_latched = False
        self._death_clear_frames = 0
        # v3.2 persistent intent and closed-loop navigation state.
        self._active_enemy_track_id = 0
        self._active_enemy_lock_until = -1e9
        self._lost_enemy_penalized_track = 0
        self._pickup_lock_track_id = 0
        self._pickup_best_area = 0.0
        self._pickup_last_progress_at = -1e9
        self._pickup_low_progress_frames = 0
        self._approach_until = -1e9
        self._camera_yaw_px = 0
        self._nav_move_until = -1e9
        self._nav_low_progress_frames = 0
        self._nav_sector_visits: dict[int, int] = {}
        self._nav_blocked_sectors: dict[int, int] = {}
        self._nav_last_novelty_reward_at = -1e9
        self._nav_last_progress_reward_at = -1e9
        self._level_attempt_started_at = time.perf_counter()
        self._level_timeout_latched = False
        self._level_timeout_release_at = -1e9
        self._last_timeout_restart = -1e9
        self._expected_non_death_restart_until = -1e9
        self._movement_hint_direction = 1
        self._last_movement_hint_action = -1e9
        self._tutorial_route_until = -1e9
        self._tutorial_route_started_at = -1e9
        self._tutorial_route_turn_direction = 1
        self._last_tutorial_throw_at = -1e9
        self._visual_horizon_last_error = 0.0
        self._visual_horizon_stall_steps = 0
        self._visual_horizon_suppressed_until = -1e9
        # v3.3.4 anti-idle / anti-spin state. Translational progress, not mouse motion, resets the
        # watchdog. This prevents a stable corpse or an exploratory policy from keeping the bot
        # stationary or slowly rotating for most of the 2:30 attempt.
        self._last_meaningful_progress_at = time.perf_counter()
        self._last_translation_command_at = -1e9
        self._consecutive_scan_actions = 0
        self._scan_arc_px = 0
        self._anti_idle_escape_until = -1e9
        self._anti_idle_escape_side = 1
        self._anti_idle_turn_pending = 0
        self._anti_idle_escape_count = 0
        self._uncertain_target_track_id = 0
        self._uncertain_target_started_at = -1e9
        self._uncertain_target_point: tuple[float, float] | None = None
        # After death/forced restart the on-screen kill counter may linger for a few frames.
        # Keep the UI at zero and ignore that stale OCR until the new attempt exposes 0/1/2.
        self._kill_counter_reset_pending = False

    def reset_session(self) -> None:
        self.stats = SessionStats(started_at=time.time())
        self.state = BrainState.WAITING
        self.last_attack = -1e9
        self.last_dodge = -1e9
        self.last_enemy_seen = time.perf_counter()
        self.last_wall_pulse = -1e9
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self.consecutive_misses = 0
        self.shots_since_pickup = 0
        self.held_weapon = WeaponKind.FIST
        self.held_weapon_variant = WeaponVariant.FIST
        self.held_weapon_confidence = 1.0
        self.held_weapon_variant_confidence = 1.0
        self.estimated_ammo = 0
        self.estimated_ammo_min = 0
        self.estimated_ammo_max = 0
        self.weapon_ammo_spent = 0
        self.estimated_melee_uses = -1
        self.dry_fire_streak = 0
        self._last_crosshair_state = "unknown"
        self._last_crosshair_angle = 0.0
        self._last_crosshair_confidence = 0.0
        self._last_pickup_at = -1e9
        self._clear_pickup_lock()
        self._pickup_last_click_at = -1e9
        self._post_pickup_scan_until = -1e9
        self._post_pickup_scan_direction = 1
        self._post_pickup_scan_steps = 0
        self._consecutive_dodges = 0
        self.last_restart = -1e9
        self._no_prompt_target = None
        self._no_prompt_frames = 0
        self._blocked_targets.clear()
        self._live_confirm_target = None
        self._live_confirm_frames = 0
        self._live_confirm_last_ts = -1e9
        self._prompt_rearm_required = False
        self._prompt_clear_frames = 0
        self._prompt_rearm_started_at = -1e9
        self._corner_phase = "return_home"
        self._corner_direction = 1
        self._corner_score_before_pulse = None
        self._corner_last_score = None
        self._corner_home_score = None
        self._corner_next_action_at = -1e9
        self._corner_pulses = 0
        self._jump_phase = "ready" if self.config.strategy.manual_jump_mode else "align_position"
        self._jump_pose_confirm = 0
        self._jump_clear_frames = 0
        self._jump_hold_until = -1e9
        self._jump_air_until = -1e9
        self._jump_settle_until = -1e9
        self._jump_next_at = -1e9
        self._jump_baseline_combat = 0.0
        self._jump_count = 0
        self._jump_search_index = 0
        self._jump_position_started_at = time.perf_counter()
        self._last_full_decision = -1e9
        self._camera_pitch_offset_px = 0
        self._full_search_phase = "scan"
        self._full_search_direction = 1
        self._full_search_scan_count = 0
        self._full_search_move_count = 0
        self._full_stuck_score = 0
        self._full_last_nav_action = "idle"
        self._full_last_jump_at = -1e9
        self._visual_weapon_lockout_until = -1e9
        self._last_survival_reward = time.perf_counter()
        self._last_level_complete = -1e9
        self._completion_latched = False
        self._completion_clear_frames = 0
        self._death_latched = False
        self._death_clear_frames = 0
        # v3.2 persistent intent and closed-loop navigation state.
        self._active_enemy_track_id = 0
        self._active_enemy_lock_until = -1e9
        self._lost_enemy_penalized_track = 0
        self._pickup_lock_track_id = 0
        self._pickup_best_area = 0.0
        self._pickup_last_progress_at = -1e9
        self._pickup_low_progress_frames = 0
        self._approach_until = -1e9
        self._camera_yaw_px = 0
        self._nav_move_until = -1e9
        self._nav_low_progress_frames = 0
        self._nav_sector_visits: dict[int, int] = {}
        self._nav_blocked_sectors: dict[int, int] = {}
        self._nav_last_novelty_reward_at = -1e9
        self._nav_last_progress_reward_at = -1e9
        self._level_attempt_started_at = time.perf_counter()
        self._level_timeout_latched = False
        self._level_timeout_release_at = -1e9
        self._last_timeout_restart = -1e9
        self._movement_hint_direction = 1
        self._last_movement_hint_action = -1e9
        self._tutorial_route_until = -1e9
        self._tutorial_route_started_at = -1e9
        self._tutorial_route_turn_direction = 1
        self._last_tutorial_throw_at = -1e9
        self._visual_horizon_last_error = 0.0
        self._visual_horizon_stall_steps = 0
        self._visual_horizon_suppressed_until = -1e9
        self._last_meaningful_progress_at = time.perf_counter()
        self._last_translation_command_at = -1e9
        self._consecutive_scan_actions = 0
        self._scan_arc_px = 0
        self._anti_idle_escape_until = -1e9
        self._anti_idle_escape_side = 1
        self._anti_idle_turn_pending = 0
        self._anti_idle_escape_count = 0
        self._uncertain_target_track_id = 0
        self._uncertain_target_started_at = -1e9
        self._uncertain_target_point = None
        self._kill_counter_reset_pending = False
        self.weapon_state_machine.reset()
        self.attack_outcomes.reset()
        self.tactical_planner.reset()
        self.enemy_status.reset_episode("session_reset", time.perf_counter())
        self.enemy_weapon_state.reset_episode("session_reset", time.perf_counter())
        self.bullet_interaction.reset_episode("session_reset", time.perf_counter())
        self.fist_combo.reset("session_reset", time.perf_counter())
        self.active_game_time.reset_episode("session_reset")
        self._pending_dodge_started_at = -1e9
        self._pending_dodge_until = -1e9
        self._pending_dodge_initial_tti = 99.0
        self._pending_dodge_action = "unknown"
        self.stats.attempt_iteration = self.rl_agent.policy_revision

    def prepare_full_autonomous_session(self, preserve_expected_restart: bool = False) -> None:
        """Use the current F7 view as the neutral horizon and reset safe patrol state."""
        expected_restart_until = self._expected_non_death_restart_until if preserve_expected_restart else -1e9
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self._reset_live_confirmation()
        self._blocked_targets.clear()
        self._prompt_rearm_required = False
        self._prompt_clear_frames = 0
        self._camera_pitch_offset_px = 0
        self._full_search_phase = "scan"
        self._full_search_direction = 1
        self._full_search_scan_count = 0
        self._full_search_move_count = 0
        self._full_stuck_score = 0
        self._full_last_nav_action = "idle"
        self._full_last_decision = -1e9
        self._full_last_jump_at = -1e9
        self._clear_pickup_lock()
        self._pickup_last_click_at = -1e9
        self._post_pickup_scan_until = -1e9
        self._post_pickup_scan_direction = 1
        self._post_pickup_scan_steps = 0
        self._consecutive_dodges = 0
        self._active_enemy_track_id = 0
        self._active_enemy_lock_until = -1e9
        self._lost_enemy_penalized_track = 0
        self._approach_until = -1e9
        self._camera_yaw_px = 0
        self._nav_move_until = -1e9
        self._nav_low_progress_frames = 0
        self._nav_sector_visits.clear()
        self._nav_blocked_sectors.clear()
        self._nav_last_novelty_reward_at = -1e9
        self._nav_last_progress_reward_at = -1e9
        self.last_enemy_seen = time.perf_counter()
        # The independent restart clock survives STOP/F7 and is not tied to policy revision.
        self._level_attempt_started_at = self.last_enemy_seen
        self._level_timeout_latched = False
        self._level_timeout_release_at = -1e9
        self._last_timeout_restart = -1e9
        self._expected_non_death_restart_until = expected_restart_until
        self.weapon_state_machine.reset()
        self.attack_outcomes.reset()
        self.tactical_planner.reset()
        self.enemy_status.reset_episode("autonomous_session", time.perf_counter())
        self.enemy_weapon_state.reset_episode("autonomous_session", time.perf_counter())
        self.bullet_interaction.reset_episode("autonomous_session", time.perf_counter())
        self.fist_combo.reset("autonomous_session", time.perf_counter())
        self.active_game_time.reset_episode("autonomous_session")
        self._pending_dodge_started_at = -1e9
        self._pending_dodge_until = -1e9
        self._pending_dodge_initial_tti = 99.0
        self._pending_dodge_action = "unknown"
        self._last_movement_hint_action = -1e9
        self._tutorial_route_until = -1e9
        self._tutorial_route_started_at = -1e9
        self._tutorial_route_turn_direction = 1
        self._last_tutorial_throw_at = -1e9
        self._visual_horizon_last_error = 0.0
        self._visual_horizon_stall_steps = 0
        self._visual_horizon_suppressed_until = -1e9
        self._last_meaningful_progress_at = self.last_enemy_seen
        self._last_translation_command_at = -1e9
        self._consecutive_scan_actions = 0
        self._scan_arc_px = 0
        self._anti_idle_escape_until = -1e9
        self._anti_idle_escape_side = 1
        self._anti_idle_turn_pending = 0
        self._anti_idle_escape_count = 0
        self._uncertain_target_track_id = 0
        self._uncertain_target_started_at = -1e9
        self._uncertain_target_point = None
        self._kill_counter_reset_pending = False
        self.stats.attempt_iteration = self.rl_agent.policy_revision
        self.stats.visual_attempt_kills = 0
        self.attempt_clock.ensure_started("first_F7_start")
        self.attempt_clock.save()
        self.state = BrainState.WAITING

    def checkpoint_progress(self) -> None:
        """Persist learned parameters, causal history, partial rollout, revision and timer."""
        self.learner.save()
        self.contextual_learner.save()
        self.rl_agent.checkpoint()
        self.attempt_clock.save()
        self.active_game_time.save()
        self.stats.attempt_iteration = self.rl_agent.policy_revision


    def prepare_anti_stuck_recovery(self, stage: int, kind: str = "stuck") -> None:
        """Drop stale tactical locks before an external recovery manoeuvre.

        Learned parameters and the independent attempt timer are intentionally preserved.
        """
        now = time.perf_counter()
        self._clear_pickup_lock()
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self._active_enemy_track_id = 0
        self._active_enemy_lock_until = -1e9
        self._approach_until = -1e9
        self._nav_move_until = -1e9
        self._nav_low_progress_frames = 0
        self._reset_live_confirmation()
        self._reset_uncertain_target()
        self._visual_horizon_stall_steps = 0
        self._visual_horizon_suppressed_until = max(
            self._visual_horizon_suppressed_until,
            now + 2.5 + max(0, int(stage) - 1) * 0.8,
        )
        self._anti_idle_escape_until = -1e9
        self._consecutive_scan_actions = 0
        self._scan_arc_px = 0
        self.state = BrainState.RECOVERING

    def register_anti_stuck_event(self, stage: int, kind: str) -> float:
        """Penalize the causal actions that produced a recoverable stuck state."""
        self.stats.anti_stuck_events += 1
        multiplier = 1.0 + 0.35 * max(0, int(stage) - 1)
        penalty = float(self.config.learning.anti_stuck_penalty) * multiplier
        if self.config.learning.rl_enabled:
            self.rl_agent.add_reward(penalty)
            self.stats.total_reward = self.rl_agent.total_reward
        self.stats.last_reward = penalty
        return penalty

    def register_anti_stuck_recovery(self, stage: int, kind: str) -> float:
        """Reward visible displacement after recovery without fabricating a new policy revision."""
        self.stats.anti_stuck_recoveries += 1
        reward = float(self.config.learning.anti_stuck_recovery_reward) / max(1.0, 0.65 + 0.35 * int(stage))
        if self.config.learning.rl_enabled:
            self.rl_agent.add_reward(reward)
            self.stats.total_reward = self.rl_agent.total_reward
        self.stats.last_reward = reward
        self._last_meaningful_progress_at = time.perf_counter()
        return reward

    def register_hard_stuck(self, kind: str = "hard_stuck") -> float:
        """Close the failed rollout before an anti-stuck R restart.

        The attempt clock is not reset here: by user contract it resets only on confirmed death or
        when it reaches zero. The upcoming CRT is marked as an expected non-death restart.
        """
        now = time.perf_counter()
        self.stats.anti_stuck_events += 1
        self.stats.hard_stuck_resets += 1
        self.stats.failed_attempts += 1
        self.stats.episodes += 1
        attempt_kills = self._reset_attempt_counters()
        self._expected_non_death_restart_until = now + 8.0
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self._clear_pickup_lock()
        self._set_held_weapon(WeaponKind.FIST)
        self._reset_live_confirmation()
        self._reset_uncertain_target()
        active_elapsed = self.active_game_time.terminal("hard_stuck")
        if self.config.learning.safe_speed_enabled:
            self.safe_speed.record_failure(
                "hard_stuck", max(0.0, now - float(self._level_attempt_started_at)), active_elapsed
            )
        self.active_game_time.reset_episode("hard_stuck")
        self._level_attempt_started_at = now
        penalty = float(self.config.learning.hard_stuck_penalty)
        if self.config.learning.rl_enabled:
            self.rl_agent.annotate_terminal_times(max(0.0, now - float(self._level_attempt_started_at)), active_elapsed)
            self.rl_agent.terminal(
                penalty, reason="hard_stuck",
                kills=attempt_kills, deaths=0, completions=0,
            )
            self.stats.total_reward = self.rl_agent.total_reward
            self.stats.attempt_iteration = self.rl_agent.policy_revision
        self.stats.last_reward = penalty
        self.state = BrainState.RESTARTING
        return penalty

    def annotate_level_timer(self, world: WorldState) -> None:
        """Expose the independent persistent restart countdown to vision, RL and the UI."""
        timeout_s = max(1.0, float(self.attempt_clock.duration_seconds))
        # The HUD and policy use tenths of a second; quantising also prevents filesystem/checkpoint
        # latency from turning an exact restored deadline into noisy micro-differences.
        remaining = max(0.0, round(self.attempt_clock.remaining(), 1))
        elapsed = max(0.0, timeout_s - remaining)
        fraction = min(1.0, elapsed / timeout_s)
        start = min(0.95, max(0.0, float(self.config.strategy.full_timer_urgency_start_fraction)))
        urgency = max(0.0, min(1.0, (fraction - start) / max(0.05, 1.0 - start)))
        world.level_elapsed_seconds = elapsed
        world.level_remaining_seconds = remaining
        world.level_timeout_fraction = fraction
        world.level_urgency = urgency
        world.idle_seconds = max(0.0, float(world.timestamp) - float(self._last_meaningful_progress_at))
        world.scan_streak = int(self._consecutive_scan_actions)
        self.active_game_time.observe(world)
        safe_elapsed = max(0.0, time.perf_counter() - float(self._level_attempt_started_at))
        safe_target = max(10.0, float(self.config.learning.safe_speed_target_seconds))
        safe_pace = safe_elapsed / safe_target
        # Urgency rises only after half the target time. It never overrides projectile/death safety.
        safe_urgency = max(0.0, min(1.0, (safe_pace - 0.50) / 0.50))
        immediate_risk = max(
            float(max((b.threat for b in world.threats), default=0.0)),
            float(world.projectile_prediction_confidence if world.projectile_imminent else 0.0),
            float(world.local_map_death_risk),
        )
        world.safe_speed_elapsed_seconds = safe_elapsed
        world.safe_speed_target_seconds = safe_target
        world.safe_speed_pace = max(0.0, min(2.0, safe_pace))
        world.safe_speed_urgency = safe_urgency
        # The speed objective may become more decisive, never more reckless.
        world.safe_speed_risk_budget = max(0.0, min(0.30, (0.08 + 0.16 * safe_urgency) * (1.0 - immediate_risk)))
        world.safe_speed_best_seconds = float(self.safe_speed.best_safe_seconds)
        world.active_game_best_seconds = float(self.safe_speed.best_safe_active_seconds)

    def register_executed_plan(self, plan: ActionPlan) -> None:
        """Track accepted commands for camera drift and action-driven game-time estimation."""
        self.active_game_time.report_plan(plan, executed=True)
        if self.config.strategy.mode != BotMode.FULL_AUTONOMOUS:
            return
        if plan.mouse_dy:
            limit = max(80, int(self.config.strategy.full_max_pitch_offset_px)) * 2
            self._camera_pitch_offset_px = int(max(-limit, min(limit, self._camera_pitch_offset_px + plan.mouse_dy)))
        if plan.mouse_dx:
            self._camera_yaw_px += int(plan.mouse_dx)

        translation_keys = {
            self.config.controls.forward, self.config.controls.backward,
            self.config.controls.left, self.config.controls.right,
        }
        pulse_keys = {pulse.key for pulse in plan.key_pulses}
        commanded_translation = bool(
            translation_keys.intersection(plan.hold_keys)
            or translation_keys.intersection(plan.key_taps)
            or translation_keys.intersection(pulse_keys)
            or translation_keys.intersection(plan.combo_pulse_keys)
        )
        if commanded_translation:
            self._last_translation_command_at = time.perf_counter()
            self._consecutive_scan_actions = 0
            self._scan_arc_px = 0
        elif plan.state == BrainState.EXPLORING and plan.mouse_dx:
            self._consecutive_scan_actions += 1
            self._scan_arc_px += abs(int(plan.mouse_dx))

    def register_hotswitch_success(self, world: WorldState) -> None:
        """Invalidate body-relative tactical state after a confirmed Hotswitch.

        A body swap changes the camera origin, nearby geometry, held item and enemy identities in
        one frame.  Keeping the old pickup/attack/navigation locks would make the bot continue an
        impossible plan from the previous body.  Persistent learning and the independent restart
        clock deliberately survive.
        """
        now = float(world.timestamp)
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self._reset_live_confirmation()
        self._clear_pickup_lock()
        self._blocked_targets.clear()
        self._no_prompt_target = None
        self._no_prompt_frames = 0
        self._active_enemy_track_id = 0
        self._active_enemy_lock_until = -1e9
        self._lost_enemy_penalized_track = 0
        self._approach_until = -1e9
        self._nav_move_until = -1e9
        self._nav_low_progress_frames = 0
        self._nav_sector_visits.clear()
        self._nav_blocked_sectors.clear()
        self._full_search_phase = "scan"
        self._full_search_scan_count = 0
        self._full_search_move_count = 0
        self._camera_pitch_offset_px = 0
        self._camera_yaw_px = 0
        self._visual_weapon_lockout_until = now + 0.85
        self.fist_combo.reset("hotswitch_success", now)
        self.enemy_status.reset_episode("hotswitch_success", now)
        self.enemy_weapon_state.reset_episode("hotswitch_success", now)
        self.bullet_interaction.reset_episode("hotswitch_success", now)
        self.weapon_state_machine.reset()
        self.attack_outcomes.reset()
        self.tactical_planner.reset()
        # The target's weapon is not assumed to remain held after the transfer.  Positive visual
        # evidence from HeldWeaponWatchdog will refine this conservative fist baseline.
        self._set_held_weapon(WeaponKind.FIST, 0.62, WeaponVariant.FIST, 0.62)
        self.state = BrainState.WAITING

    def _bounded_full_pitch(self, requested_dy: int) -> int:
        if self.config.strategy.mode != BotMode.FULL_AUTONOMOUS:
            return int(requested_dy)
        limit = max(80, int(self.config.strategy.full_max_pitch_offset_px))
        low = -limit - self._camera_pitch_offset_px
        high = limit - self._camera_pitch_offset_px
        return int(max(low, min(high, requested_dy)))

    def _clear_pickup_lock(self) -> None:
        self._pickup_lock_center = None
        self._pickup_lock_kind = WeaponKind.UNKNOWN
        self._pickup_lock_confidence = 0.0
        self._pickup_lock_variant = WeaponVariant.UNKNOWN
        self._pickup_lock_variant_confidence = 0.0
        self._pickup_lock_started_at = -1e9
        self._pickup_lock_last_seen_at = -1e9
        self._pickup_lock_area = 0.0
        self._pickup_pending_kind = None
        self._pickup_pending_confidence = 0.0
        self._pickup_pending_variant = WeaponVariant.UNKNOWN
        self._pickup_pending_variant_confidence = 0.0
        self._pickup_missing_frames = 0
        self._pickup_forward_started_at = -1e9
        self._pickup_lock_track_id = 0
        self._pickup_best_area = 0.0
        self._pickup_last_progress_at = -1e9
        self._pickup_low_progress_frames = 0
        self._pickup_occluded_steps = 0

    @property
    def pickup_committed(self) -> bool:
        return self._pickup_lock_center is not None or self._pickup_pending_kind is not None

    def _confirm_pickup(self, kind: WeaponKind, confidence: float, timestamp: float, variant: WeaponVariant | None = None, variant_confidence: float = 0.0) -> None:
        """Commit a pickup only after visual confirmation or stable item disappearance.

        Older builds awarded the pickup and changed weapon state at the instant of the click, even
        when the click missed. That caused the controller to abandon the gun. v3.1.5 requires
        first-person weapon vision or a near-range disappearance after a deliberate forward run.
        """
        if kind == WeaponKind.UNKNOWN:
            kind = WeaponKind.MELEE
        self._set_held_weapon(kind, confidence, variant, variant_confidence)
        self._last_pickup_at = timestamp
        self.consecutive_misses = 0
        self.stats.pickups += 1
        if self.config.learning.rl_enabled:
            reward = float(self.config.learning.pickup_reward)
            self.rl_agent.add_reward(reward)
            self.stats.last_reward = reward
            self.stats.total_reward = self.rl_agent.total_reward
        self._post_pickup_scan_until = timestamp + max(
            0.0, float(self.config.strategy.full_post_pickup_scan_ms) / 1000.0
        )
        self._post_pickup_scan_direction = 1
        self._post_pickup_scan_steps = 0
        self._consecutive_dodges = 0
        self._clear_pickup_lock()

    def _pickup_candidate_reliable(self, item: Blob, world: WorldState) -> bool:
        cfg = self.config.strategy
        high_confidence = (
            float(item.item_kind_confidence) >= float(cfg.full_pickup_high_confidence)
            and float(item.item_variant_confidence) >= float(cfg.full_pickup_high_confidence) * 0.88
        )
        stable = (
            int(item.track_age) >= max(2, int(cfg.full_pickup_min_track_age))
            or float(item.stable_score) >= 0.48
        )
        if not stable and not high_confidence:
            return False
        margin = max(8.0, min(world.frame_width, world.frame_height) * 0.008)
        left = world.frame_width * float(self.config.rois.floor_items.x1)
        right = world.frame_width * float(self.config.rois.floor_items.x2)
        top = world.frame_height * float(self.config.rois.floor_items.y1)
        bottom = world.frame_height * float(self.config.rois.floor_items.y2)
        touches_boundary = (
            item.x <= left + margin
            or item.x + item.w >= right - margin or item.y + item.h >= bottom - margin
        )
        if touches_boundary and not high_confidence:
            return False
        long_axis = max(1.0, float(max(item.w, item.h)))
        short_axis = max(1.0, float(min(item.w, item.h)))
        elongation = long_axis / short_axis
        fill = float(item.area) / max(1.0, float(item.w * item.h))
        if elongation >= 6.5 and fill <= 0.30 and not high_confidence:
            return False
        return True

    def _select_pickup_target(self, world: WorldState) -> Blob | None:
        """Return one stable floor-weapon target and keep its persistent track identity."""
        now = world.timestamp
        timeout_s = max(2.0, float(self.config.strategy.full_pickup_lock_timeout_ms) / 1000.0)
        if self._pickup_lock_center is not None and now - self._pickup_lock_started_at > timeout_s:
            self._add_shaping_reward(float(self.config.learning.action_timeout_penalty))
            self._clear_pickup_lock()

        candidates = [item for item in world.items if self._pickup_candidate_reliable(item, world)]
        if not candidates:
            return None

        rank = {WeaponKind.FIREARM: 3, WeaponKind.MELEE: 2, WeaponKind.UNKNOWN: 1}
        target: Blob | None = None
        if self._pickup_lock_track_id:
            target = next((item for item in candidates if item.track_id == self._pickup_lock_track_id), None)

        if target is None and self._pickup_lock_center is not None:
            diag = math.hypot(world.frame_width, world.frame_height)
            radius = max(150.0, diag * float(self.config.strategy.full_pickup_lock_match_fraction))
            nearby = [item for item in candidates if math.dist(item.center, self._pickup_lock_center) <= radius]
            if nearby:
                target = min(nearby, key=lambda item: (
                    math.dist(item.center, self._pickup_lock_center),
                    -rank.get(self._weapon_from_item(item), 0),
                ))

        if target is None:
            target = max(candidates, key=lambda item: (
                rank.get(self._weapon_from_item(item), 0),
                item.item_kind_confidence,
                item.stable_score,
                -math.dist(item.center, world.center),
            ))
            self._pickup_lock_center = target.center
            self._pickup_lock_started_at = now
            self._pickup_lock_kind = self._weapon_from_item(target)
            self._pickup_lock_confidence = float(target.item_kind_confidence)
            self._pickup_lock_variant, self._pickup_lock_variant_confidence = self._variant_from_item(target)
            self._pickup_lock_track_id = int(target.track_id)
            self._pickup_best_area = float(target.area)
            self._pickup_last_progress_at = now
            self._pickup_low_progress_frames = 0
        else:
            ox, oy = self._pickup_lock_center or target.center
            nx, ny = target.center
            alpha = 0.60
            self._pickup_lock_center = (ox * (1.0 - alpha) + nx * alpha, oy * (1.0 - alpha) + ny * alpha)
            if target.track_id:
                self._pickup_lock_track_id = int(target.track_id)
            detected_kind = self._weapon_from_item(target)
            if rank.get(detected_kind, 0) >= rank.get(self._pickup_lock_kind, 0):
                self._pickup_lock_kind = detected_kind
                self._pickup_lock_confidence = max(self._pickup_lock_confidence, float(target.item_kind_confidence))
            detected_variant, detected_variant_confidence = self._variant_from_item(target)
            if detected_variant_confidence >= self._pickup_lock_variant_confidence * 0.82:
                self._pickup_lock_variant = detected_variant
            self._pickup_lock_variant_confidence = max(
                self._pickup_lock_variant_confidence, detected_variant_confidence
            )

        growth = (float(target.area) - self._pickup_best_area) / max(1.0, self._pickup_best_area)
        if growth >= float(self.config.strategy.full_pickup_min_area_growth):
            self._pickup_best_area = max(self._pickup_best_area, float(target.area))
            self._pickup_last_progress_at = now
            self._pickup_low_progress_frames = 0
            self._add_shaping_reward(float(self.config.learning.pickup_progress_reward))
        elif world.forward_progress_score < float(self.config.strategy.full_progress_good_threshold):
            self._pickup_low_progress_frames += 1
        else:
            self._pickup_low_progress_frames = max(0, self._pickup_low_progress_frames - 1)

        self._pickup_lock_last_seen_at = now
        self._pickup_lock_area = float(target.area)
        self._pickup_missing_frames = 0
        self._pickup_occluded_steps = 0
        return target

    def _sync_visual_weapon(self, world: WorldState) -> None:
        """Recognize a pistol/rifle/katana already held when the bot starts.

        An EMPTY_FIREARM state is never overwritten by the same visible gun: it remains empty until
        the right-click throw or a confirmed pickup changes the episode weapon state.
        """
        cfg = self.config.strategy
        if not cfg.full_visual_weapon_sync or world.timestamp < self._visual_weapon_lockout_until:
            return
        if self.held_weapon == WeaponKind.EMPTY_FIREARM or self.pending_attack is not None:
            return
        confidence = float(world.held_weapon_confidence)
        if confidence < float(cfg.full_visual_weapon_min_confidence):
            return
        try:
            detected = WeaponKind(world.held_weapon_kind)
        except Exception:
            return
        try:
            variant = WeaponVariant(world.held_weapon_variant)
        except Exception:
            variant = WeaponVariant.UNKNOWN_FIREARM if detected == WeaponKind.FIREARM else WeaponVariant.UNKNOWN_MELEE
        variant_confidence = float(world.held_weapon_variant_confidence)
        if detected == WeaponKind.FIST:
            # A confident empty-hand pose clears stale false firearm state. Do not override a pickup
            # during the short confirmation window, because the object may still be entering view.
            if confidence >= 0.64 and self._pickup_pending_kind is None and self._pickup_lock_center is None:
                self._set_held_weapon(WeaponKind.FIST, confidence, WeaponVariant.FIST, confidence)
                self.dry_fire_streak = 0
                self.estimated_ammo = 0
            return
        if detected not in {WeaponKind.FIREARM, WeaponKind.MELEE}:
            return
        if self.held_weapon in {WeaponKind.FIST, WeaponKind.UNKNOWN}:
            if self._pickup_pending_kind is not None or self._pickup_lock_center is not None:
                self._confirm_pickup(detected, confidence, world.timestamp, variant, variant_confidence)
            else:
                self._set_held_weapon(detected, confidence, variant, variant_confidence)
        elif self.held_weapon == detected and variant_confidence >= 0.50:
            self._refine_weapon_variant(variant, variant_confidence)

    def _unknown_can_be_fists(self, world: WorldState) -> bool:
        """Allow punching through brief hand-recognition uncertainty only with positive context."""
        if self.held_weapon == WeaponKind.FIST:
            return True
        if self.fist_combo.state.active:
            return True
        if self._pickup_pending_kind is not None or self._pickup_lock_center is not None:
            return False
        if str(world.held_watchdog_presence) == "fists":
            return True
        return bool(
            str(world.held_watchdog_raw_kind) == WeaponKind.FIST.value
            and float(world.held_watchdog_raw_confidence)
            >= float(self.config.strategy.fist_combo_unknown_raw_fist_confidence)
        )

    def _effective_combat_weapon(self, world: WorldState) -> WeaponKind:
        if self.held_weapon != WeaponKind.UNKNOWN:
            return self.held_weapon
        return WeaponKind.FIST if self._unknown_can_be_fists(world) else WeaponKind.UNKNOWN

    def prepare_manual_jump_session(self) -> None:
        """Start from the player/camera pose chosen manually by the user.

        This deliberately does not reset kill/attack statistics. It only clears transient combat
        state and arms the SPACE -> scan -> attack -> restore-view loop. No movement key is ever
        used by this mode.
        """
        self.pending_attack = None
        self._recent_attack_for_reward = None
        self._reset_live_confirmation()
        self._blocked_targets.clear()
        self._no_prompt_target = None
        self._no_prompt_frames = 0
        self._prompt_rearm_required = False
        self._prompt_clear_frames = 0
        self._prompt_rearm_started_at = -1e9
        self._jump_phase = "ready"
        self._jump_pose_confirm = 0
        self._jump_clear_frames = 0
        self._jump_hold_until = -1e9
        self._jump_air_until = -1e9
        self._jump_settle_until = -1e9
        self._jump_next_at = time.perf_counter() + 0.10
        self._jump_baseline_combat = 0.0
        self._jump_count = 0
        self._jump_search_index = 0
        self.last_enemy_seen = time.perf_counter()
        self.last_attack = -1e9
        self.state = BrainState.WAITING

    def _reset_live_confirmation(self) -> None:
        self._live_confirm_target = None
        self._live_confirm_frames = 0
        self._live_confirm_last_ts = -1e9

    def _confirm_live_target(self, enemy: Blob, world: WorldState) -> int:
        """Count consecutive live-target observations without assuming high analysis FPS.

        The old 280 ms gate permanently stayed at 1/N on machines processing only 2-3 FPS.
        This gate follows processed observations, allows a configurable wall-clock gap, and still
        requires the target to remain spatially close while the duplicated Hotswitch prompt is live.
        """
        radius = max(100.0, min(world.frame_width, world.frame_height) * 0.12)
        configured_gap = max(350, int(self.config.strategy.live_confirm_max_gap_ms)) / 1000.0
        # At low measured FPS, permit roughly three frame periods, capped to avoid reviving stale locks.
        adaptive_gap = 0.0 if world.fps <= 0 else min(2.0, 3.0 / max(1.0, world.fps))
        max_gap = max(configured_gap, adaptive_gap)
        same_target = (
            self._live_confirm_target is not None
            and math.dist(self._live_confirm_target, enemy.aim_point) <= radius
            and world.timestamp - self._live_confirm_last_ts <= max_gap
        )
        self._live_confirm_frames = self._live_confirm_frames + 1 if same_target else 1
        self._live_confirm_target = enemy.aim_point
        self._live_confirm_last_ts = world.timestamp
        return self._live_confirm_frames

    def _persistent_keys(self) -> list[str]:
        if self.config.strategy.mode != BotMode.SENTRY_KATANA or not self.config.strategy.hold_wall_keys:
            return []
        return list(dict.fromkeys(k.strip().lower() for k in self.config.controls.wall_hold_keys if k.strip()))

    def _pulse_keys(self) -> list[str]:
        return list(dict.fromkeys(k.strip().lower() for k in self.config.controls.wall_hold_keys if k.strip()))

    def _add_shaping_reward(self, reward: float) -> None:
        if not self.config.learning.rl_enabled or abs(float(reward)) < 1e-9:
            return
        self.rl_agent.add_reward(float(reward))
        self.stats.last_reward = float(reward)
        self.stats.total_reward = self.rl_agent.total_reward

    def _learned_plan(
        self,
        world: WorldState,
        candidates: dict[str, ActionPlan],
        context: str,
        fallback: str,
    ) -> ActionPlan:
        """Let the hybrid Q+temporal policy choose only among already-safe macro plans."""
        if not candidates:
            return ActionPlan(BrainState.WAITING, f"{context}: no safe candidate")
        if (
            world.local_map_confidence >= 0.45
            and world.local_map_preferred_action in candidates
            and context in {"map_exploration", "obstacle_recovery", "navigation_bootstrap_scan"}
        ):
            fallback = world.local_map_preferred_action
        if not self.config.learning.rl_enabled or len(candidates) == 1:
            return candidates.get(fallback) or next(iter(candidates.values()))
        action, q_value = self.rl_agent.choose(world, list(candidates), context=context)
        plan = candidates.get(action) or candidates.get(fallback) or next(iter(candidates.values()))
        plan.reason = f"{plan.reason} | learned {action} q={q_value:+.2f}"
        return plan

    def _choose_combat_macro(self, world: WorldState, allowed: list[str], context: str, fallback: str) -> tuple[str, float]:
        """Choose among tactically valid combat actions; invalid actions are never exposed."""
        allowed = list(dict.fromkeys(a for a in allowed if a in {
            "attack", "throw", "pickup", "wait_observe", "move_forward", "move_backward",
            "move_left", "move_right", "dodge_left", "dodge_right", "dodge_back",
        }))
        if not allowed:
            return fallback, 0.0
        if world.tactical_confidence >= 0.70 and world.tactical_preferred_action in allowed:
            fallback = world.tactical_preferred_action
        if not self.config.learning.rl_enabled or not self.config.learning.combat_policy_enabled or len(allowed) == 1:
            return (fallback if fallback in allowed else allowed[0]), 0.0
        return self.rl_agent.choose(world, allowed, context=f"combat:{context}")

    def _combat_movement_plan(self, world: WorldState, target: Blob, action: str, reason: str) -> ActionPlan:
        key_map = {
            "move_left": self.config.controls.left,
            "move_right": self.config.controls.right,
            "move_backward": self.config.controls.backward,
            "dodge_left": self.config.controls.left,
            "dodge_right": self.config.controls.right,
            "dodge_back": self.config.controls.backward,
        }
        key = key_map.get(action, self.config.controls.forward)
        is_dodge = action.startswith("dodge_")
        duration = int(self.config.strategy.full_dodge_pulse_ms if is_dodge else max(90, self.config.strategy.full_approach_strafe_ms * 3))
        if is_dodge:
            self.stats.dodges += 1
            self.last_dodge = world.timestamp
            self.state = BrainState.DODGING
            return ActionPlan(BrainState.DODGING, f"{reason} | learned {action}", key_pulses=[KeyPulse(key, duration)], target=target.aim_point)
        self.state = BrainState.MOVING
        return ActionPlan(BrainState.MOVING, f"{reason} | learned {action}", key_pulses=[KeyPulse(key, duration)], target=target.aim_point)

    def _current_nav_sector(self) -> int:
        count = max(4, int(self.config.strategy.full_nav_sector_count))
        step = max(40, int(self.config.strategy.full_nav_turn_step_px))
        return int(round(self._camera_yaw_px / step)) % count

    @property
    def current_weapon_label(self) -> str:
        names = {
            WeaponVariant.FIST: "кулаки",
            WeaponVariant.PISTOL: "пістолет",
            WeaponVariant.SHOTGUN: "дробовик",
            WeaponVariant.RIFLE: "автомат",
            WeaponVariant.BASEBALL_BAT: "бейсбольна бита",
            WeaponVariant.KATANA: "катана",
            WeaponVariant.PIPE: "труба",
            WeaponVariant.THROWABLE: "кидальний предмет",
            WeaponVariant.UNKNOWN_FIREARM: "вогнепальна",
            WeaponVariant.UNKNOWN_MELEE: "ближня зброя",
            WeaponVariant.UNKNOWN: "невідома",
        }
        name = names.get(self.held_weapon_variant, self.held_weapon_variant.value)
        phase = self.weapon_state_machine.state.phase.value
        if self.held_weapon == WeaponKind.FIREARM:
            if self.estimated_ammo_min != self.estimated_ammo_max:
                uses = f"~{max(0, self.estimated_ammo_min)}–{max(0, self.estimated_ammo_max)} куль"
            else:
                uses = f"~{max(0, self.estimated_ammo_max)} куль"
            reticle = {"ready": "готова", "reloading": "перезарядка", "unknown": "приціл ?"}.get(
                self._last_crosshair_state, self._last_crosshair_state
            )
            if phase == "rifle_burst_active":
                return f"{name} ({uses}; черга активна)"
            if self.held_weapon_variant == WeaponVariant.SHOTGUN:
                pellets = int(self.weapon_state_machine.state.pellets_per_shot)
                return f"{name} ({uses}; {pellets} дробин; {reticle})"
            return f"{name} ({uses}; {reticle})"
        if self.held_weapon == WeaponKind.EMPTY_FIREARM:
            if self.held_weapon_variant == WeaponVariant.SHOTGUN and phase == "shotgun_empty_melee":
                return f"порожній {name} (як melee: {max(0, self.estimated_melee_uses)} удар.)"
            return f"порожня {name}"
        if self.held_weapon == WeaponKind.MELEE:
            if self.held_weapon_variant == WeaponVariant.KATANA:
                return f"{name} (не ламається; lethal melee/throw)"
            if self.held_weapon_variant == WeaponVariant.BASEBALL_BAT and phase == "bat_auto_throw_ready":
                return f"{name} (наступна атака = автокидок)"
            if self.estimated_melee_uses >= 0:
                return f"{name} (~{self.estimated_melee_uses} удар.)"
        return name

    @staticmethod
    def _weapon_from_item(item: Blob) -> WeaponKind:
        try:
            return WeaponKind(item.item_kind)
        except Exception:
            return WeaponKind.UNKNOWN

    @staticmethod
    def _variant_from_item(item: Blob) -> tuple[WeaponVariant, float]:
        try:
            variant = WeaponVariant(item.item_variant)
        except Exception:
            variant = WeaponVariant.UNKNOWN
        confidence = max(0.0, min(1.0, float(item.item_variant_confidence)))
        if variant == WeaponVariant.UNKNOWN:
            try:
                kind = WeaponKind(item.item_kind)
            except Exception:
                kind = WeaponKind.UNKNOWN
            if kind == WeaponKind.FIREARM:
                variant = WeaponVariant.UNKNOWN_FIREARM
            elif kind == WeaponKind.MELEE:
                variant = WeaponVariant.UNKNOWN_MELEE
        return variant, confidence

    def _profile_totals(self, variant: WeaponVariant, kind: WeaponKind) -> tuple[int, int, int]:
        """Return profile-specific (minimum ammo, maximum ammo, melee uses)."""
        profile = self.weapon_state_machine.profiles.get(variant, kind)
        melee = profile.initial_melee_uses
        if kind == WeaponKind.EMPTY_FIREARM and variant == WeaponVariant.SHOTGUN:
            melee = max(0, int(profile.empty_melee_uses))
        return max(0, int(profile.ammo_min)), max(0, int(profile.ammo_max)), int(melee)

    def _refine_weapon_variant(self, variant: WeaponVariant, confidence: float) -> None:
        if variant in {WeaponVariant.UNKNOWN, WeaponVariant.UNKNOWN_FIREARM, WeaponVariant.UNKNOWN_MELEE}:
            return
        if confidence < self.held_weapon_variant_confidence and self.held_weapon_variant not in {
            WeaponVariant.UNKNOWN, WeaponVariant.UNKNOWN_FIREARM, WeaponVariant.UNKNOWN_MELEE
        }:
            return
        self.held_weapon_variant = variant
        self.held_weapon_variant_confidence = max(0.0, min(1.0, float(confidence)))
        amin, amax, melee = self._profile_totals(variant, self.held_weapon)
        if self.held_weapon == WeaponKind.FIREARM:
            self.estimated_ammo_min = max(0, amin - self.weapon_ammo_spent)
            self.estimated_ammo_max = max(0, amax - self.weapon_ammo_spent)
            self.estimated_ammo = self.estimated_ammo_max
        elif self.held_weapon == WeaponKind.MELEE and self.estimated_melee_uses < 0:
            self.estimated_melee_uses = melee

    def _set_held_weapon(
        self, kind: WeaponKind, confidence: float = 1.0,
        variant: WeaponVariant | None = None, variant_confidence: float = 0.0,
    ) -> None:
        self.held_weapon = kind
        self.held_weapon_confidence = max(0.0, min(1.0, float(confidence)))
        self.dry_fire_streak = 0
        self.weapon_ammo_spent = 0
        if variant is None:
            if kind == WeaponKind.FIST:
                variant = WeaponVariant.FIST
            elif kind in {WeaponKind.FIREARM, WeaponKind.EMPTY_FIREARM}:
                variant = WeaponVariant.UNKNOWN_FIREARM
            elif kind == WeaponKind.MELEE:
                variant = WeaponVariant.UNKNOWN_MELEE
            else:
                variant = WeaponVariant.UNKNOWN
        self.held_weapon_variant = variant
        self.held_weapon_variant_confidence = max(0.0, min(1.0, float(variant_confidence)))
        amin, amax, melee = self._profile_totals(variant, kind)
        if kind == WeaponKind.FIREARM:
            self.estimated_ammo_min = amin
            self.estimated_ammo_max = amax
            self.estimated_ammo = amax
            self.estimated_melee_uses = 0
            self.shots_since_pickup = 0
        elif kind == WeaponKind.EMPTY_FIREARM:
            self.estimated_ammo = 0
            self.estimated_ammo_min = 0
            self.estimated_ammo_max = 0
            self.estimated_melee_uses = 0
        else:
            self.estimated_ammo = 0
            self.estimated_ammo_min = 0
            self.estimated_ammo_max = 0
            self.estimated_melee_uses = melee
            self.shots_since_pickup = 0

        # Keep the explicit weapon lifecycle synchronized with authoritative internal changes
        # such as a confirmed pickup, throw, break or dry-fire transition. Runtime vision can still
        # refine this state on the next frame, but tactical readiness must not lag one decision.
        crosshair = "ready"
        self.weapon_state_machine._transition(
            kind, variant, self.held_weapon_confidence, crosshair, time.perf_counter()
        )

    def _consume_firearm_trigger(self) -> None:
        profile = self.weapon_state_machine.profiles.get(self.held_weapon_variant, self.held_weapon)
        burst = max(1, int(profile.burst_size)) if self.held_weapon_variant == WeaponVariant.RIFLE else 1
        if self.held_weapon_variant == WeaponVariant.RIFLE and bool(profile.partial_final_burst):
            consumed = min(burst, max(0, self.estimated_ammo_max)) if self.estimated_ammo_max > 0 else burst
        else:
            consumed = burst
        self.weapon_ammo_spent += consumed
        self.estimated_ammo_min = max(0, self.estimated_ammo_min - consumed)
        self.estimated_ammo_max = max(0, self.estimated_ammo_max - consumed)
        self.estimated_ammo = self.estimated_ammo_max

    def _disarm_detected(self, pending: _PendingAttack, world: WorldState) -> bool:
        if pending.action_kind not in {"punch", "melee", "throw"}:
            return False
        if len(world.items) <= pending.item_count_before:
            return False
        radius = min(world.frame_width, world.frame_height) * max(
            0.05, float(self.config.strategy.full_disarm_item_radius_fraction)
        )
        return any(math.dist(item.center, pending.target) <= radius for item in world.items)

    def _reset_attempt_counters(self) -> int:
        """Close one failed attempt without losing lifetime learning statistics.

        Returns the number of kills achieved in that attempt so terminal learning can still use it.
        The visible kill card is reset immediately, while cumulative confirmed_kill_events remains
        untouched for long-term accuracy/reward statistics.
        """
        attempt_kills = max(0, int(self.stats.current_streak))
        self.stats.current_streak = 0
        self.stats.visual_attempt_kills = 0
        self.stats.observed_game_kills = 0
        self._kill_counter_reset_pending = True
        self.weapon_state_machine.reset()
        self.attack_outcomes.reset()
        self.tactical_planner.reset()
        self._pending_dodge_started_at = -1e9
        self._pending_dodge_until = -1e9
        return attempt_kills

    def _sync_observed_counter(self, world: WorldState) -> None:
        """Accept only the counter read from SUPERHOT itself.

        Visual target disappearance is intentionally not a kill. OCR may briefly misread bright
        scenery, so KillCounterOCR already requires repeated matching reads; this layer additionally
        limits jumps and handles a new Endless run resetting the counter.
        """
        observed = world.observed_kills
        if observed is None or observed < 0:
            return
        if self._kill_counter_reset_pending:
            # Ignore the old attempt's number while the death/restart image is still present. A
            # fresh attempt normally reveals 0; accepting 1/2 also covers a very fast first kill.
            if observed <= 2:
                self.stats.observed_game_kills = observed
                self._kill_counter_reset_pending = False
            return
        current = self.stats.observed_game_kills
        if current is None:
            self.stats.observed_game_kills = observed
            return
        if observed == current:
            return
        if observed < current:
            # A small value after a larger one means the Endless run was restarted.
            if observed <= 2 and current >= 3:
                self.stats.observed_game_kills = observed
                self.stats.current_streak = 0
            return
        delta = observed - current
        if delta > max(1, int(self.config.vision.kill_counter_max_step)):
            return
        self.stats.observed_game_kills = observed
        self.stats.confirmed_kill_events += delta
        self.stats.current_streak += delta
        self.stats.best_streak = max(self.stats.best_streak, self.stats.current_streak)
        self.consecutive_misses = 0
        if self.config.strategy.enemy_status_tracker_enabled:
            self.enemy_status.confirm_priority_kill(world, "kill_counter")
        if self.config.strategy.fist_combo_enabled and self.fist_combo.state.active:
            self.fist_combo.reset("kill_counter", world.timestamp)
            self.fist_combo.annotate(world)
        rewarded_attack = self.pending_attack or self._recent_attack_for_reward
        if rewarded_attack is not None and self.config.learning.enabled:
            self.learner.update(self.config.learning.kill_reward, rewarded_attack.arm_index)
            if self.config.learning.contextual_enabled:
                self.contextual_learner.update(
                    rewarded_attack.context_key, rewarded_attack.context_profile_index,
                    self.config.learning.kill_reward,
                )
        if self.config.learning.rl_enabled:
            reward = float(self.config.learning.kill_reward) * delta
            self.rl_agent.add_reward(reward)
            self.stats.last_reward = reward
            self.stats.total_reward = self.rl_agent.total_reward
        self.pending_attack = None
        self._recent_attack_for_reward = None

    def _visual_kill_debris_score(self, pending: _PendingAttack, world: WorldState) -> float:
        """Conservative LIVE -> debris confirmation near the attacked track.

        Target disappearance alone remains insufficient. We require nearby ignored red fragments
        with corpse-like fragmentation/low live probability, which matches SUPERHOT's shatter event.
        """
        radius = min(world.frame_width, world.frame_height) * 0.20
        score = 0.0
        for blob in world.ignored_red:
            distance = math.dist(blob.center, pending.target)
            if distance > radius:
                continue
            corpse_like = blob.fragmentation >= 0.30 or blob.live_probability <= 0.24
            if not corpse_like:
                continue
            proximity = max(0.0, 1.0 - distance / max(1.0, radius))
            area_term = min(1.0, blob.area / max(1.0, world.frame_width * world.frame_height * 0.012))
            score = max(score, 0.62 * proximity + 0.38 * area_term)
        return max(0.0, min(1.0, score))

    def _evaluate_pending(self, world: WorldState) -> None:
        pending = self.pending_attack
        if pending is None:
            return
        elapsed_ms = (world.timestamp - pending.timestamp) * 1000.0
        outcome_wait_ms = int(self.config.strategy.outcome_wait_ms)
        if pending.action_kind == "shoot":
            outcome_wait_ms = max(outcome_wait_ms, int(self.config.strategy.full_shot_feedback_window_ms))
        if elapsed_ms < outcome_wait_ms:
            return
        if world.last_attack_outcome == "hit" and world.last_attack_outcome_confidence >= 0.55:
            # A visible stagger/fragmentation change is useful contact, not a miss merely because
            # the enemy survived. Keep the attack available for a later counter kill.
            self.consecutive_misses = 0
            self._recent_attack_for_reward = pending
            self.pending_attack = None
            return
        same_track = next((enemy for enemy in world.enemies if pending.target_track_id and enemy.track_id == pending.target_track_id), None)
        nearest = min(
            (math.dist(enemy.aim_point, pending.target) for enemy in world.enemies),
            default=float("inf"),
        )
        kill_radius = min(world.frame_width, world.frame_height) * 0.14
        visually_gone = same_track is None and nearest > kill_radius
        disarmed = self._disarm_detected(pending, world)

        if pending.action_kind == "shoot":
            fresh_projectile = any(
                bullet.source != "motion"
                and bullet.visual_confidence >= 0.42
                and all(math.dist(bullet.point, old_point) > 34.0 for old_point in pending.bullet_points_before)
                for bullet in world.bullets
            ) or len(world.bullets) > pending.bullet_count_before
            audio_shot = (
                world.audio.gunshot_score >= 0.48
                and world.audio.gunshot_score >= pending.gunshot_score_before + 0.08
            )
            shot_confirmed = bool(fresh_projectile or audio_shot or visually_gone)
            if shot_confirmed:
                self.dry_fire_streak = 0
                self.weapon_state_machine.register_feedback("shot_fired", 0.82, world.timestamp)
            else:
                self.dry_fire_streak += 1
                self.weapon_state_machine.register_feedback("dry_fire", 0.78, world.timestamp)
                required = max(1, int(self.config.strategy.full_dry_fire_confirm_attempts))
                if self.dry_fire_streak >= required:
                    self._set_held_weapon(
                        WeaponKind.EMPTY_FIREARM, 1.0,
                        self.held_weapon_variant, max(0.75, self.held_weapon_variant_confidence),
                    )
                    self.estimated_ammo = 0

        if visually_gone:
            guard_s = max(0, int(self.config.strategy.full_post_kill_region_guard_ms)) / 1000.0
            if guard_s > 0:
                self._blocked_targets.append((pending.target[0], pending.target[1], world.timestamp + guard_s))
            self.stats.visual_confirmations += 1
            debris_score = self._visual_kill_debris_score(pending, world)
            if debris_score >= 0.58:
                self.stats.visual_attempt_kills += 1
                self.stats.current_streak = max(self.stats.current_streak, self.stats.visual_attempt_kills)
                self.stats.best_streak = max(self.stats.best_streak, self.stats.current_streak)
                # Lower-authority reward than OCR: useful for tutorial builds without a numeric
                # counter, while limiting damage from a rare false debris association.
                reward = float(self.config.learning.kill_reward) * 0.45
                if self.config.learning.rl_enabled:
                    self.rl_agent.add_reward(reward)
                    self.stats.last_reward = reward
                    self.stats.total_reward = self.rl_agent.total_reward
                self.consecutive_misses = 0
            self._recent_attack_for_reward = pending
        elif disarmed:
            # A fist/melee/throw hit that leaves the red target alive but creates a nearby floor
            # weapon is useful progress: the enemy lost its weapon and became less dangerous.
            self.stats.disarms += 1
            reward = float(self.config.learning.disarm_reward)
            if self.config.learning.rl_enabled:
                self.rl_agent.add_reward(reward)
                self.stats.last_reward = reward
                self.stats.total_reward = self.rl_agent.total_reward
            self.consecutive_misses = 0
        else:
            self.stats.misses += 1
            self.stats.current_streak = 0
            self.consecutive_misses += 1
            if self.config.learning.enabled:
                self.learner.update(self.config.learning.miss_reward, pending.arm_index)
                if self.config.learning.contextual_enabled:
                    self.contextual_learner.update(
                        pending.context_key, pending.context_profile_index, self.config.learning.miss_reward
                    )
                if self.config.learning.rl_enabled:
                    self.rl_agent.add_reward(float(self.config.learning.miss_reward))
                    self.stats.last_reward = float(self.config.learning.miss_reward)
                    self.stats.total_reward = self.rl_agent.total_reward
        # The legacy verifier and the richer multi-frame verifier describe the same trigger.
        # Whichever resolves first clears the other so one missing projectile cannot be counted
        # twice as two independent dry fires.
        self.attack_outcomes.pending = None
        self.pending_attack = None

    def _prune_blocked_targets(self, now: float) -> None:
        self._blocked_targets = [item for item in self._blocked_targets if item[2] > now]

    def _is_blocked_target(self, enemy: Blob, world: WorldState) -> bool:
        self._prune_blocked_targets(world.timestamp)
        radius = min(world.frame_width, world.frame_height) * 0.12
        return any(math.dist(enemy.aim_point, (x, y)) <= radius for x, y, _until in self._blocked_targets)

    def _block_target(self, enemy: Blob, world: WorldState, duration_ms: int | None = None) -> None:
        if duration_ms is None:
            duration_ms = int(self.config.strategy.no_prompt_blacklist_ms)
        duration = max(100, int(duration_ms)) / 1000.0
        x, y = enemy.aim_point
        self._blocked_targets.append((x, y, world.timestamp + duration))
        self._no_prompt_target = None
        self._no_prompt_frames = 0

    def _reset_uncertain_target(self) -> None:
        self._uncertain_target_track_id = 0
        self._uncertain_target_started_at = -1e9
        self._uncertain_target_point = None

    def _track_uncertain_target(self, enemy: Blob, world: WorldState) -> float:
        point = enemy.aim_point
        same_track = bool(enemy.track_id and enemy.track_id == self._uncertain_target_track_id)
        same_point = self._uncertain_target_point is not None and math.dist(point, self._uncertain_target_point) <= 90.0
        if not (same_track or same_point):
            self._uncertain_target_track_id = int(enemy.track_id)
            self._uncertain_target_started_at = world.timestamp
            self._uncertain_target_point = point
            return 0.0
        self._uncertain_target_point = point
        return max(0.0, world.timestamp - self._uncertain_target_started_at)

    def _anti_idle_escape_plan(self, world: WorldState, reason: str, *, strong: bool = False) -> ActionPlan:
        """Force real translation after unjustified waiting or scan-only rotation."""
        cfg = self.config.strategy
        now = world.timestamp
        if now >= self._anti_idle_escape_until:
            left = float(world.open_left_score)
            right = float(world.open_right_score)
            if abs(left - right) <= 0.08:
                self._anti_idle_escape_side *= -1
            else:
                self._anti_idle_escape_side = -1 if left > right else 1
            duration_ms = int(cfg.full_idle_escape_move_ms if strong else cfg.full_idle_force_move_ms)
            urgency_scale = 1.0 + float(world.level_urgency) * max(0.0, float(cfg.full_timer_critical_move_scale) - 1.0)
            duration_ms = int(max(300, duration_ms * urgency_scale))
            self._anti_idle_escape_until = now + duration_ms / 1000.0
            turn = max(80, int(cfg.full_idle_escape_turn_px))
            self._anti_idle_turn_pending = turn * self._anti_idle_escape_side
            self._anti_idle_escape_count += 1
            self._nav_move_until = -1e9
            self._consecutive_scan_actions = 0
            self._scan_arc_px = 0
            penalty = float(self.config.learning.unjustified_idle_penalty)
            if "scan" in reason or "spin" in reason:
                penalty += float(self.config.learning.spin_penalty)
            self._add_shaping_reward(penalty)

        turn = int(self._anti_idle_turn_pending)
        self._anti_idle_turn_pending = 0
        side_key = self.config.controls.left if self._anti_idle_escape_side < 0 else self.config.controls.right
        keys = [side_key]
        if world.open_center_score >= 0.12 or world.wall_ahead_score < float(cfg.full_wall_score_threshold):
            keys.insert(0, self.config.controls.forward)
        self._full_last_nav_action = "escape_move"
        self.state = BrainState.MOVING
        seconds_left = max(0.0, float(world.level_remaining_seconds))
        return ActionPlan(
            BrainState.MOVING,
            f"{reason}; anti-idle escape #{self._anti_idle_escape_count} • timer {seconds_left:.1f}s",
            mouse_dx=turn,
            hold_keys=keys,
        )

    def _target_score(self, enemy: Blob, world: WorldState) -> float:
        cx, cy = world.center
        distance = math.dist(enemy.aim_point, (cx, cy)) / max(1.0, min(world.frame_width, world.frame_height))
        height_bonus = enemy.h / max(1.0, world.frame_height)
        score = (enemy.confidence * 2.0 + min(2.0, math.log1p(enemy.area) / 5.0)
                 + height_bonus * 1.8 + enemy.threat_score * 2.4 + enemy.stable_score * 0.55
                 + enemy.live_probability * 2.2 - enemy.fragmentation * 2.6 - distance)
        if enemy.zone == "left" and self.config.strategy.prioritize_left_lane:
            score += 1.15
        if enemy.zone == "front":
            score += 0.75
        if enemy.zone == "corner":
            score += 2.2
        # Do not abandon a partially completed non-lethal takedown. A stunned/disarmed red is
        # safer and cheaper to finish before it recovers or reaches another weapon.
        if enemy.enemy_combo_hits > 0:
            score += 4.5 + float(enemy.enemy_combo_hits) * 2.4
        if enemy.enemy_stunned:
            score += 2.2
        if enemy.enemy_disarmed:
            score += 1.4
        if enemy.enemy_status == EnemyCondition.RECOVERING.value:
            score += 2.8
        weapon_state_bonus = {
            EnemyWeaponState.FIRING.value: 5.2,
            EnemyWeaponState.BURST_ACTIVE.value: 5.4,
            EnemyWeaponState.AIMING.value: 3.8,
            EnemyWeaponState.RUNNING_TO_WEAPON.value: 2.5,
            EnemyWeaponState.ARMED_IDLE.value: 1.4,
            EnemyWeaponState.REARMING.value: 1.8,
            EnemyWeaponState.RELOADING.value: -0.8,
            EnemyWeaponState.UNARMED.value: -1.2,
            EnemyWeaponState.STUNNED.value: -1.8,
            EnemyWeaponState.DISARMED.value: -2.0,
        }.get(str(enemy.enemy_weapon_state), 0.0)
        score += weapon_state_bonus
        if self.held_weapon_variant == WeaponVariant.SHOTGUN and bool(self.config.strategy.weapon_profiles_enabled):
            radius = min(world.frame_width, world.frame_height) * max(
                0.04, float(self.config.strategy.weapon_shotgun_cluster_radius_fraction)
            )
            nearby = sum(
                1 for other in world.enemies
                if other.track_id != enemy.track_id and math.dist(other.aim_point, enemy.aim_point) <= radius
            )
            score += min(3.0, float(nearby) * 1.35)
        return score

    def _choose_target(self, world: WorldState) -> Blob | None:
        status_priority = self.enemy_status.priority_target(world) if self.config.strategy.enemy_status_tracker_enabled else None
        weapon_priority = self.enemy_weapon_state.priority_target(world) if self.config.strategy.enemy_weapon_tracker_enabled else None
        priority_id = int(status_priority.track_id) if status_priority is not None else 0
        candidates = [
            enemy for enemy in world.enemies
            if not self._is_blocked_target(enemy, world) or (priority_id and int(enemy.track_id) == priority_id)
        ]
        if self.config.strategy.mode == BotMode.CORNER_KATANA and self.config.strategy.corner_ignore_nonlane_enemies:
            candidates = [enemy for enemy in candidates if enemy.zone == "corner"]
        if not candidates:
            if self._active_enemy_track_id and world.timestamp > self._active_enemy_lock_until:
                if self._lost_enemy_penalized_track != self._active_enemy_track_id:
                    self._add_shaping_reward(float(self.config.learning.lost_target_penalty))
                    self._lost_enemy_penalized_track = self._active_enemy_track_id
                self._active_enemy_track_id = 0
            return None

        if status_priority is not None and any(int(e.track_id) == int(status_priority.track_id) for e in candidates):
            chosen = next(e for e in candidates if int(e.track_id) == int(status_priority.track_id))
        elif weapon_priority is not None and any(int(e.track_id) == int(weapon_priority.track_id) for e in candidates):
            chosen = next(e for e in candidates if int(e.track_id) == int(weapon_priority.track_id))
        elif world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold:
            chosen = min(candidates, key=lambda e: math.dist(e.aim_point, world.center))
        else:
            locked = next((e for e in candidates if e.track_id and e.track_id == self._active_enemy_track_id), None)
            best = max(candidates, key=lambda e: self._target_score(e, world))
            if locked is not None:
                locked_score = self._target_score(locked, world)
                best_score = self._target_score(best, world)
                # Keep intent unless a materially more dangerous target appears.
                switch_margin = max(0.0, float(self.config.strategy.full_target_switch_margin))
                chosen = best if (best.track_id != locked.track_id and best_score > locked_score + switch_margin) else locked
            else:
                chosen = best

        if chosen.track_id:
            self._active_enemy_track_id = int(chosen.track_id)
            self._active_enemy_lock_until = world.timestamp + max(0.3, self.config.strategy.full_target_lock_ms / 1000.0)
            self._lost_enemy_penalized_track = 0
        return chosen

    def _aim_plan(self, target: Blob, world: WorldState, reason_prefix: str = "aiming") -> ActionPlan:
        cx, cy = world.center
        tx, ty = target.aim_point
        error_x, error_y = tx - cx, ty - cy
        max_step = self.config.strategy.max_mouse_step_px
        dx = int(max(-max_step, min(max_step, error_x * self.config.strategy.aim_gain_x)))
        dy_raw = error_y * self.config.strategy.aim_gain_y
        dy = int(max(-max_step, min(max_step, -dy_raw if self.config.strategy.invert_y else dy_raw)))
        dy = self._bounded_full_pitch(dy)
        return ActionPlan(
            BrainState.AIMING,
            f"{reason_prefix}: {target.zone} LIVE; error=({error_x:.0f},{error_y:.0f})",
            mouse_dx=dx,
            mouse_dy=dy,
            hold_keys=self._persistent_keys(),
            target=target.aim_point,
        )

    def _attack_plan(
        self,
        target: Blob,
        world: WorldState,
        prompt_locked: bool = False,
        action_kind: str | None = None,
    ) -> ActionPlan:
        now = world.timestamp
        arm_index = None
        delay_ms = 0
        context_key = None
        context_profile_index = None
        vertical_bias_px = 0
        if self.config.learning.enabled:
            arm_index, delay_ms = self.learner.choose()
            if self.config.learning.contextual_enabled:
                context_key, context_profile_index, profile = self.contextual_learner.choose(world, target)
                delay_ms = int(profile.delay_ms)
                vertical_bias_px = int(round(profile.vertical_bias_fraction * target.h))

        weapon_before = self.held_weapon
        if action_kind is None:
            if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
                if weapon_before == WeaponKind.FIREARM:
                    action_kind = "shoot"
                elif weapon_before == WeaponKind.FIST:
                    action_kind = "punch"
                elif self.held_weapon_variant == WeaponVariant.THROWABLE:
                    action_kind = "throw"
                else:
                    action_kind = "melee"
            else:
                action_kind = "strike"

        if action_kind in {"shoot", "melee", "strike", "bat_auto_throw"} and not self.weapon_state_machine.can_attack(action_kind):
            self.stats.reload_waits += 1
            self.stats.prevented_early_shots += int(action_kind == "shoot")
            return ActionPlan(
                BrainState.RECOVERING,
                f"weapon state {world.weapon_state} is not attack-ready; preserve target and wait",
                target=target.aim_point,
            )

        if (
            action_kind == "shoot"
            and bool(self.config.strategy.weapon_require_ready_crosshair)
            and float(world.crosshair_confidence) >= float(self.config.strategy.weapon_crosshair_min_confidence)
            and world.crosshair_state != "ready"
        ):
            self.stats.reload_waits += 1
            self.stats.prevented_early_shots += 1
            return ActionPlan(
                BrainState.RECOVERING,
                f"crosshair {world.crosshair_state} at {world.crosshair_orientation_degrees:.1f}°; waiting for vertical READY",
                target=target.aim_point,
            )

        self.last_attack = now
        self.stats.attacks += 1
        left_click = action_kind != "throw"
        right_click = action_kind == "throw"
        if action_kind == "shoot":
            self.stats.firearm_shots += 1
            self.shots_since_pickup += 1
            # Do not discard a gun from a guessed magazine size. The pending result confirms a
            # dry fire from absent black-head/red-trail projectile and absent gunshot audio.
            self._consume_firearm_trigger()
        elif action_kind == "punch":
            self.stats.fist_attacks += 1
            if self.config.strategy.fist_combo_enabled:
                self.fist_combo.note_punch(target, now)
                self.fist_combo.annotate(world)
        elif action_kind in {"melee", "strike"}:
            self.stats.melee_attacks += 1
            if self.held_weapon == WeaponKind.MELEE and self.estimated_melee_uses > 0:
                self.estimated_melee_uses -= 1
        elif action_kind in {"throw", "bat_auto_throw"}:
            self.stats.throws += 1
            self._visual_weapon_lockout_until = now + 0.90
            if self.config.learning.rl_enabled:
                reward = float(self.config.learning.throw_reward)
                self.rl_agent.add_reward(reward)
                self.stats.last_reward = reward
                self.stats.total_reward = self.rl_agent.total_reward
            self._set_held_weapon(WeaponKind.FIST)

        self.pending_attack = _PendingAttack(
            now,
            target.aim_point,
            target.zone,
            arm_index,
            context_key,
            context_profile_index,
            action_kind,
            weapon_before.value,
            len(world.items),
            len(world.bullets),
            float(world.audio.gunshot_score),
            tuple((float(b.x), float(b.y)) for b in world.bullets),
            int(target.track_id),
        )
        self.weapon_state_machine.register_action(action_kind, now)
        self.attack_outcomes.begin(world, target, action_kind, world.weapon_state)
        # The Hotswitch prompt can linger over the freshly shattered body. Never interpret that
        # same prompt as a new enemy: the attack gate must first observe several prompt-free frames.
        self._prompt_rearm_required = bool(
            prompt_locked and action_kind in {"punch", "melee", "strike"}
        )
        self._prompt_clear_frames = 0
        self._prompt_rearm_started_at = now
        guard_s = max(0, int(self.config.strategy.post_attack_corpse_guard_ms)) / 1000.0
        if guard_s > 0:
            self._blocked_targets.append((target.aim_point[0], target.aim_point[1], now + guard_s))
        self._reset_live_confirmation()
        if self.config.strategy.mode == BotMode.CORNER_KATANA:
            self._corner_phase = "return_home"
            self._jump_phase = "combat_align"
            self._jump_pose_confirm = 0
            self._jump_clear_frames = 0
        self.state = BrainState.ATTACKING
        lock = "hotswitch prompt lock" if prompt_locked else "visual LIVE lock"
        label = {
            "shoot": "shoot firearm",
            "punch": "punch / disarm",
            "melee": "melee strike",
            "throw": "throw weapon",
            "bat_auto_throw": "baseball bat fifth-attack auto throw",
            "strike": "katana strike",
        }.get(action_kind, action_kind)
        return ActionPlan(
            BrainState.ATTACKING,
            f"{label}: {target.zone} LIVE ({lock}); weapon {weapon_before.value}; delay {delay_ms} ms; "
            f"learned Y bias {vertical_bias_px:+d}px",
            mouse_dy=self._bounded_full_pitch(vertical_bias_px),
            left_click=left_click,
            right_click=right_click,
            hold_keys=self._persistent_keys(),
            sleep_after_ms=delay_ms,
            target=target.aim_point,
        )

    def register_external_attack(self, world: WorldState, target_point: tuple[float, float] | None) -> None:
        """Register a safety-gated imitation click so outcomes still train the error learners."""
        if target_point is None:
            target_point = world.center
        nearest = min(world.enemies, key=lambda e: math.dist(e.aim_point, target_point), default=None)
        zone = nearest.zone if nearest is not None else "imitation"
        self.last_attack = world.timestamp
        self.stats.attacks += 1
        self.pending_attack = _PendingAttack(world.timestamp, target_point, zone, None, None, None)
        action_kind = "shoot" if self.held_weapon == WeaponKind.FIREARM else ("melee" if self.held_weapon == WeaponKind.MELEE else "punch")
        self.weapon_state_machine.register_action(action_kind, world.timestamp)
        self.attack_outcomes.begin(world, nearest, action_kind, world.weapon_state)
        self._prompt_rearm_required = True
        self._prompt_clear_frames = 0
        self._prompt_rearm_started_at = world.timestamp
        guard_s = max(0, int(self.config.strategy.post_attack_corpse_guard_ms)) / 1000.0
        if guard_s > 0:
            self._blocked_targets.append((target_point[0], target_point[1], world.timestamp + guard_s))
        self._reset_live_confirmation()
        self.state = BrainState.ATTACKING

    def register_external_jump(self, world: WorldState) -> None:
        """Synchronize the rule controller after a safety-gated imitation jump pulse."""
        now = world.timestamp
        cfg = self.config.strategy
        self._jump_hold_until = now
        self._jump_air_until = now + max(0.12, cfg.corner_jump_air_ms / 1000.0)
        self._jump_settle_until = self._jump_air_until + max(0.05, cfg.corner_jump_settle_ms / 1000.0)
        self._jump_phase = "jump_air"
        self._jump_clear_frames = 0
        self._jump_baseline_combat = world.combat_similarity
        self.state = BrainState.JUMPING

    def _prompt_only_attack_plan(self, world: WorldState) -> ActionPlan:
        cx, cy = world.center
        synthetic = Blob(int(cx - 20), int(cy - 80), 40, 160, 6400.0, 1.0, "prompt", cx, cy)
        return self._attack_plan(synthetic, world, prompt_locked=True)

    def _sync_weapon_state_machine(self, world: WorldState) -> None:
        snapshot = self.weapon_state_machine.observe(world)
        if snapshot.confidence >= 0.58:
            self.held_weapon = snapshot.kind
            self.held_weapon_variant = snapshot.variant
            self.held_weapon_confidence = max(self.held_weapon_confidence, snapshot.confidence)
            self.held_weapon_variant_confidence = max(self.held_weapon_variant_confidence, snapshot.confidence)
            self.estimated_ammo_min = int(snapshot.ammo_min)
            self.estimated_ammo_max = int(snapshot.ammo_max)
            self.estimated_ammo = int(snapshot.ammo_max)
            self.estimated_melee_uses = int(snapshot.melee_uses_remaining)

    def _handle_verified_attack_outcome(self, world: WorldState) -> None:
        outcome = self.attack_outcomes.observe(world)
        if outcome is None:
            return
        self.weapon_state_machine.register_feedback(outcome.label, outcome.confidence, world.timestamp)
        status_record = self.enemy_status.on_attack_outcome(outcome, world)
        if status_record is not None and int(outcome.target_track_id or 0) != int(status_record.track_id):
            outcome.target_track_id = int(status_record.track_id)
        if self.config.strategy.fist_combo_enabled:
            self.fist_combo.on_outcome(outcome, world.timestamp)
            self.fist_combo.annotate(world)
        reward = 0.0
        if outcome.label == "hit":
            self.stats.verified_hits += 1
            reward = float(self.config.learning.attack_hit_reward)
            self._add_shaping_reward(reward)
        elif outcome.label == "blocked":
            reward = float(self.config.learning.attack_blocked_penalty)
            self._add_shaping_reward(reward)
        self.rl_agent.annotate_recent_outcome(
            {"attack", "throw"},
            {"attack_outcome": outcome.label, "attack_outcome_confidence": outcome.confidence},
            reward=0.0, seconds_back=1.8,
        )
        if outcome.label == "dry_fire":
            self.held_weapon = WeaponKind.EMPTY_FIREARM
            self.estimated_ammo = self.estimated_ammo_min = self.estimated_ammo_max = 0
            self.estimated_melee_uses = int(self.weapon_state_machine.state.melee_uses_remaining)

    def _update_dodge_outcome(self, world: WorldState) -> None:
        if self._pending_dodge_started_at <= -1e8:
            return
        now = float(world.timestamp)
        elapsed = now - self._pending_dodge_started_at
        current_tti = float(world.projectile_time_to_impact)
        imminent = bool(world.projectile_imminent)
        if elapsed >= 0.32 and (not imminent or current_tti > self._pending_dodge_initial_tti + 0.18):
            self.stats.verified_dodge_successes += 1
            reward = float(self.config.learning.dodge_success_reward)
            self._add_shaping_reward(reward)
            self.rl_agent.annotate_recent_outcome(
                {"dodge_left", "dodge_right", "dodge_back"},
                {"dodge_success": True, "post_dodge_tti": current_tti},
                reward=0.0, seconds_back=1.2,
            )
            self._pending_dodge_started_at = -1e9
            self._pending_dodge_until = -1e9
        elif now >= self._pending_dodge_until:
            self.stats.verified_dodge_failures += 1
            reward = float(self.config.learning.dodge_failure_penalty)
            self._add_shaping_reward(reward)
            self.rl_agent.annotate_recent_outcome(
                {"dodge_left", "dodge_right", "dodge_back"},
                {"dodge_success": False, "post_dodge_tti": current_tti},
                reward=0.0, seconds_back=1.2,
            )
            self._pending_dodge_started_at = -1e9
            self._pending_dodge_until = -1e9

    def _credible_threats(self, world: WorldState) -> list:
        """Return only projectile tracks strong enough to justify advancing game time by moving.

        Enemy guns, hands and debris are black moving shapes too. Motion-only tracking therefore
        cannot pre-empt combat unless explicitly enabled. A black-head/red-trail projectile must
        also clear a visual-confidence gate.
        """
        vcfg = self.config.vision
        scfg = self.config.strategy
        credible = []
        for threat in world.bullets:
            if threat.threat < float(scfg.full_dodge_min_threat):
                continue
            visual = "red_trail" in threat.source
            if visual:
                if threat.visual_confidence < float(scfg.full_dodge_visual_min_confidence):
                    continue
            else:
                if not bool(vcfg.bullet_motion_only_threat_enabled):
                    continue
                speed = math.hypot(threat.vx, threat.vy)
                if threat.age < int(vcfg.bullet_motion_min_age) or speed < float(vcfg.bullet_motion_min_speed_px):
                    continue
            credible.append(threat)
        return sorted(credible, key=lambda b: (b.threat, b.visual_confidence), reverse=True)

    def _bullet_interaction_plan(self, world: WorldState, threat) -> ActionPlan | None:
        """Try deterministic slice/parry/cover before the ordinary dodge controller.

        The planner returns ``None`` whenever alignment, timing or cover confidence is inadequate,
        preserving dodge as the hard safety fallback.
        """
        plan = self.bullet_interaction.build_plan(world, threat)
        if plan is None:
            return None
        if plan.left_click and world.bullet_interaction_mode in {
            BulletInteractionMode.SLICE.value,
            BulletInteractionMode.PARRY.value,
        }:
            # A defensive swing still consumes ordinary melee durability/cycle time. Katana stays
            # infinite, while bat/pipe/empty-shotgun profiles advance exactly as they do on attack.
            self.weapon_state_machine.register_action("melee", world.timestamp)
            self.last_attack = float(world.timestamp)
        self._reset_live_confirmation()
        self.state = BrainState.DEFENDING
        return plan

    def _dodge_plan(self, world: WorldState, threat=None) -> ActionPlan:
        threat = threat or self._credible_threats(world)[0]
        cx, _cy = world.center
        recommended = str(getattr(threat, "recommended_dodge", "unknown") or world.projectile_dodge_direction)
        fallback = f"dodge_{recommended}" if recommended in {"left", "right", "back"} else ("dodge_right" if threat.x <= cx else "dodge_left")
        allowed = ["dodge_left", "dodge_right", "dodge_back"]
        # The trajectory recommendation is a hard tactical fallback; learning may choose another
        # safe lane only when prior obstacle experience strongly favors it.
        action, q_value = self._choose_combat_macro(world, allowed, "projectile_dodge", fallback)
        key_map = {
            "dodge_left": self.config.controls.left,
            "dodge_right": self.config.controls.right,
            "dodge_back": self.config.controls.backward,
        }
        pulse_ms = max(
            int(self.config.strategy.full_dodge_pulse_ms),
            int(self.config.strategy.combat_dodge_override_pulse_ms) if world.projectile_imminent else 0,
        )
        pulses = [KeyPulse(key_map[action], pulse_ms)]
        if self.config.strategy.enable_jump_dodge and threat.threat > 0.97:
            pulses.append(KeyPulse(self.config.controls.jump, min(90, pulse_ms + 12)))
        self.last_dodge = world.timestamp
        self.stats.dodges += 1
        self._consecutive_dodges += 1
        self._pending_dodge_started_at = float(world.timestamp)
        self._pending_dodge_until = float(world.timestamp) + 0.95
        self._pending_dodge_initial_tti = float(getattr(threat, "time_to_impact", world.projectile_time_to_impact))
        self._pending_dodge_action = action
        self.state = BrainState.DODGING
        return ActionPlan(
            BrainState.DODGING,
            f"projectile TTC {self._pending_dodge_initial_tti:.2f}s closest {getattr(threat, 'closest_approach_px', 0.0):.0f}px; "
            f"trajectory recommends {fallback}, learned {action} q={q_value:+.2f}",
            key_pulses=pulses,
        )

    def _pickup_plan(self, world: WorldState) -> ActionPlan | None:
        """Closed-loop weapon acquisition with stable identity and progress feedback."""
        cfg = self.config.strategy
        now = world.timestamp
        target = self._select_pickup_target(world)

        if target is None:
            if self._pickup_lock_center is None and self._pickup_pending_kind is None:
                return None
            self._pickup_missing_frames += 1
            if self._pickup_pending_kind is not None:
                near_enough = self._pickup_lock_area >= float(cfg.full_pickup_confirm_min_area_px)
                if near_enough and self._pickup_missing_frames >= max(2, int(cfg.full_pickup_confirm_missing_frames)):
                    kind = self._pickup_pending_kind
                    confidence = self._pickup_pending_confidence
                    self._confirm_pickup(
                        kind, confidence, now,
                        self._pickup_pending_variant, self._pickup_pending_variant_confidence,
                    )
                    return ActionPlan(BrainState.PICKING_UP, f"pickup confirmed: held/near weapon disappeared • {self.current_weapon_label}")
                self.state = BrainState.PICKING_UP
                return ActionPlan(BrainState.PICKING_UP,
                    f"pickup confirmation {self._pickup_missing_frames}/{cfg.full_pickup_confirm_missing_frames}; near={near_enough}")

            remembered = next((item for item in world.remembered_items if item.track_id == self._pickup_lock_track_id), None)
            grace_s = max(0.1, float(cfg.full_pickup_lost_grace_ms) / 1000.0)
            if remembered is not None or now - self._pickup_lock_last_seen_at <= grace_s:
                self._pickup_occluded_steps += 1
                occluded_for = max(0.0, now - self._pickup_lock_last_seen_at)
                abort_after = max(0.35, float(cfg.full_pickup_occlusion_abort_ms) / 1000.0)
                if (occluded_for >= abort_after
                        or self._pickup_occluded_steps >= max(2, int(cfg.full_pickup_occlusion_max_steps))):
                    self._add_shaping_reward(float(self.config.learning.action_timeout_penalty))
                    old_track = self._pickup_lock_track_id
                    self._clear_pickup_lock()
                    return ActionPlan(BrainState.EXPLORING,
                        f"weapon #{old_track or '?'} stayed occluded; abandoning false pickup lock")
                self.state = BrainState.PICKING_UP
                return ActionPlan(BrainState.PICKING_UP,
                    f"locked weapon temporarily occluded {self._pickup_occluded_steps}/{cfg.full_pickup_occlusion_max_steps}; reacquiring")
            self._add_shaping_reward(float(self.config.learning.action_timeout_penalty))
            self._clear_pickup_lock()
            return None

        cx, cy = world.center
        tx, ty = target.center
        error_x, error_y = tx - cx, ty - cy
        abs_x, abs_y = abs(error_x), abs(error_y)
        coarse = max(70, int(cfg.full_pickup_coarse_tolerance_px))
        fine = max(20, int(cfg.full_pickup_fine_tolerance_px))
        max_step = min(max(24, int(cfg.full_pickup_mouse_step_px)), max(24, int(cfg.max_mouse_step_px)))

        dx = int(max(-max_step, min(max_step, error_x * cfg.aim_gain_x)))
        dy_raw = error_y * cfg.aim_gain_y
        dy = int(max(-max_step, min(max_step, -dy_raw if cfg.invert_y else dy_raw)))
        dy = self._bounded_full_pitch(dy)

        if abs_x > coarse or abs_y > coarse:
            self.state = BrainState.PICKING_UP
            return ActionPlan(BrainState.PICKING_UP,
                f"weapon #{target.track_id or '?'} coarse aim ({int(error_x):+d},{int(error_y):+d})",
                mouse_dx=dx, mouse_dy=dy, target=target.center)

        # If W produced neither scene motion nor item growth, do not shiver in place. Turn/strafe
        # toward the most open side for one decision, preserve the same track, then resume W.
        stalled_for = now - self._pickup_last_progress_at
        stalled = (stalled_for >= max(0.5, cfg.full_pickup_progress_timeout_ms / 1000.0)
                   and self._pickup_low_progress_frames >= 3
                   and world.wall_ahead_score >= float(cfg.full_wall_score_threshold))
        if stalled:
            go_right = world.open_right_score >= world.open_left_score
            side = self.config.controls.right if go_right else self.config.controls.left
            turn = max(50, int(cfg.full_pickup_stuck_turn_px)) * (1 if go_right else -1)
            self._pickup_last_progress_at = now
            self._pickup_low_progress_frames = 0
            self._pickup_forward_started_at = -1e9
            self._add_shaping_reward(float(self.config.learning.wall_penalty))
            self.state = BrainState.PICKING_UP
            return ActionPlan(BrainState.PICKING_UP,
                f"weapon #{target.track_id or '?'} route blocked; sidestep/turn {'right' if go_right else 'left'}",
                mouse_dx=turn, hold_keys=[side], target=target.center)

        if self._pickup_forward_started_at < -1e8:
            self._pickup_forward_started_at = now
        forward_elapsed = max(0.0, now - self._pickup_forward_started_at)
        min_forward_s = max(0.0, float(cfg.full_pickup_min_forward_ms) / 1000.0)
        max_forward_s = max(min_forward_s + 0.2, float(cfg.full_pickup_max_forward_ms) / 1000.0)
        close_area = max(400, int(cfg.pickup_close_area_px))
        keep_walking = forward_elapsed < min_forward_s or (target.area < close_area and forward_elapsed < max_forward_s)
        hold = [self.config.controls.forward] if keep_walking else []

        servo_dx = int(max(-max_step, min(max_step, error_x * cfg.full_pickup_servo_gain)))
        servo_dy_raw = error_y * cfg.full_pickup_servo_gain
        servo_dy = int(max(-max_step, min(max_step, -servo_dy_raw if cfg.invert_y else servo_dy_raw)))
        servo_dy = self._bounded_full_pitch(servo_dy)

        aligned = abs_x <= fine and abs_y <= fine
        click_interval = max(0.20, float(cfg.full_pickup_click_interval_ms) / 1000.0)
        click_area = max(float(cfg.full_pickup_probe_min_area_px), float(cfg.full_pickup_click_min_area_px))
        probe_ready = aligned and (target.area >= click_area or forward_elapsed >= min_forward_s) \
            and now - self._pickup_last_click_at >= click_interval
        if probe_ready:
            self._pickup_last_click_at = now
            self._pickup_pending_kind = self._pickup_lock_kind
            self._pickup_pending_confidence = max(self._pickup_lock_confidence, float(target.item_kind_confidence))
            self._pickup_pending_variant = self._pickup_lock_variant
            self._pickup_pending_variant_confidence = max(
                self._pickup_lock_variant_confidence, float(target.item_variant_confidence)
            )

        self.state = BrainState.PICKING_UP
        phase = f"continuous W {forward_elapsed:.1f}s" if keep_walking else f"pickup range {forward_elapsed:.1f}s"
        return ActionPlan(BrainState.PICKING_UP,
            f"weapon #{target.track_id or '?'} {phase} • {target.item_kind} • area {int(target.area)}"
            + (" • click/verify" if probe_ready else ""),
            mouse_dx=servo_dx, mouse_dy=servo_dy, left_click=probe_ready, hold_keys=hold, target=target.center)

    def _smart_wall_schedule(self, idle_for: float, spawn_warning: bool) -> tuple[str, int, int]:
        """Return (stage, pulse_ms, start-to-start interval_ms) for A+S.

        Long single holds are dangerous because the bot cannot inspect the screen while SendInput
        is sleeping. The final stages therefore approximate a continuous hold with repeated chunks
        and very short vision gaps. A spawn warning immediately drops back to micro-pulses.
        """
        base_pulse = max(5, int(self.config.strategy.wall_pulse_ms))
        base_interval = max(35, int(self.config.strategy.wall_pulse_interval_ms))
        safety_cap = max(5, int(self.config.safety.max_key_hold_ms))

        if spawn_warning:
            pulse = min(max(5, int(self.config.strategy.spawn_pulse_ms)), safety_cap)
            interval = max(35, min(base_interval, int(self.config.strategy.smart_spawn_interval_ms)))
            return "SPAWN LOCK", pulse, interval

        if not self.config.strategy.smart_wall_pulses:
            return "FIXED", min(base_pulse, safety_cap), base_interval

        full_after = max(3.0, float(self.config.strategy.smart_full_speed_after_s))
        ratio = max(0.0, idle_for / full_after)
        max_pulse = min(max(base_pulse, int(self.config.strategy.smart_max_pulse_ms)), safety_cap)

        if ratio < 0.15:
            stage, pulse_mult, interval_mult = "SCAN", 1.0, 1.0
        elif ratio < 0.35:
            stage, pulse_mult, interval_mult = "WARMUP", 2.5, 0.75
        elif ratio < 0.65:
            stage, pulse_mult, interval_mult = "FAST", 6.0, 0.50
        elif ratio < 1.0:
            stage, pulse_mult, interval_mult = "BOOST", 12.0, 0.30
        else:
            # Repeated chunks with capture gaps approximate a multi-second hold. The game keeps
            # receiving movement input while the bot still gets a chance to notice a new enemy.
            return "FULL SPEED", max_pulse, max(35, int(round(base_interval * 0.18)))

        pulse = min(max_pulse, max(5, int(round(base_pulse * pulse_mult))))
        interval = max(35, int(round(base_interval * interval_mult)))
        return stage, pulse, interval

    def _corner_align_plan(self, world: WorldState, target_edge_x: float, reason: str) -> ActionPlan:
        edge_x = world.position_edge_x
        if edge_x is None:
            self.state = BrainState.POSITIONING
            return ActionPlan(BrainState.POSITIONING, "position anchor edge is not visible; movement paused")
        error = target_edge_x - edge_x
        # Rotating the camera right moves a static world edge left on screen, therefore the mouse
        # command has the opposite sign of the desired feature displacement.
        raw = -error * self.config.strategy.corner_camera_gain
        limit = max(20, int(self.config.strategy.corner_max_camera_step_px))
        dx = int(max(-limit, min(limit, raw)))
        dy = 0
        if world.position_seam_y is not None and world.position_home_seam_y is not None:
            seam_error = world.position_seam_y - world.position_home_seam_y
            if abs(seam_error) > max(5, int(self.config.strategy.corner_seam_tolerance_px)):
                dy_raw = seam_error * self.config.strategy.corner_pitch_gain
                dy = int(max(-limit, min(limit, dy_raw)))
        self.state = BrainState.POSITIONING
        return ActionPlan(BrainState.POSITIONING, reason, mouse_dx=dx, mouse_dy=dy)

    def _corner_position_plan(self, world: WorldState) -> ActionPlan:
        cfg = self.config.strategy
        now = world.timestamp
        if not cfg.corner_position_lock:
            if now - self.last_wall_pulse >= cfg.corner_pulse_interval_ms / 1000.0:
                self.last_wall_pulse = now
                return ActionPlan(
                    BrainState.ADVANCING,
                    f"A-only fixed pulse {cfg.corner_pulse_ms} ms (position lock disabled)",
                    key_pulses=[KeyPulse(self.config.controls.corner_advance_key, cfg.corner_pulse_ms)],
                )
            return ActionPlan(BrainState.WAITING, "waiting for next A pulse")

        if not world.position_reference_ready:
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                "legacy alignment reference is missing",
            )
        if world.position_edge_x is None or world.position_edge_confidence < self.config.vision.position_edge_min_confidence:
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                f"corner edge lost ({world.position_edge_confidence:.2f}); A is blocked for safety",
            )

        # The home edge is stored as a normalized coordinate in the position anchor object. The
        # brain gets it through a lightweight value attached by the engine before this method.
        home_edge = getattr(world, "position_home_edge_x", None)
        if home_edge is None:
            # Backward-compatible fallback: the supplied default/reference screenshot places the
            # corner edge at roughly 40% of the client width. The engine normally supplies the
            # exact calibrated value, so this branch is only a safety net for tests/custom callers.
            home_edge = world.frame_width * 0.402

        tolerance = max(6, int(cfg.corner_edge_tolerance_px))
        similarity = world.position_similarity
        good = similarity >= self.config.vision.position_good_similarity
        unsafe = similarity < self.config.vision.position_min_similarity

        if self._corner_phase == "return_home":
            error = home_edge - world.position_edge_x
            if abs(error) > tolerance:
                return self._corner_align_plan(
                    world, home_edge,
                    f"returning camera to home edge; error {error:.0f}px; position {similarity:.2f}",
                )

            if self._corner_score_before_pulse is not None:
                delta = similarity - self._corner_score_before_pulse
                eps = max(0.002, float(cfg.corner_similarity_hysteresis))
                if good:
                    # Near the calibrated middle, balanced opposite pulses prevent cumulative drift.
                    self._corner_direction *= -1
                elif delta > eps:
                    # The last A pulse moved us closer to the reference. Keep correcting the same way.
                    pass
                elif delta < -eps:
                    # It moved us away. Reverse the camera-side used for the next A pulse.
                    self._corner_direction *= -1
                else:
                    self._corner_direction *= -1
                self._corner_last_score = similarity
                self._corner_score_before_pulse = None

            self._corner_home_score = similarity
            if unsafe and self._corner_pulses >= 4 and not cfg.corner_jump_cycle:
                # Do not walk blindly if the reference is badly lost. The HUD tells the user to
                # return to the marked position and recapture the reference.
                self.state = BrainState.POSITIONING
                return ActionPlan(
                    BrainState.POSITIONING,
                    f"position outside safe visual band ({similarity:.2f}); movement paused",
                )
            self._corner_phase = "align_motion"

        if now < self._corner_next_action_at:
            remain = int(max(0.0, self._corner_next_action_at - now) * 1000.0)
            self.state = BrainState.WAITING
            return ActionPlan(BrainState.WAITING, f"position-control vision gap {remain} ms; score {similarity:.2f}")

        direction = 1 if self._corner_direction >= 0 else -1
        motion_target = home_edge + direction * int(cfg.corner_view_offset_px)
        # Keep the target inside the client so an accidental huge offset cannot make the camera spin.
        motion_target = max(world.frame_width * 0.12, min(world.frame_width * 0.88, motion_target))
        error = motion_target - world.position_edge_x
        if abs(error) > tolerance:
            self._corner_phase = "align_motion"
            return self._corner_align_plan(
                world, motion_target,
                f"A direction {'+' if direction > 0 else '-'}: aligning corner edge; error {error:.0f}px",
            )

        baseline_similarity = self._corner_home_score if self._corner_home_score is not None else similarity
        baseline_unsafe = baseline_similarity < self.config.vision.position_min_similarity
        pulse_ms = int(cfg.corner_correction_pulse_ms if baseline_unsafe else cfg.corner_pulse_ms)
        pulse_ms = max(20, min(int(self.config.safety.max_key_hold_ms), pulse_ms))
        self._corner_score_before_pulse = baseline_similarity
        self._corner_phase = "return_home"
        self._corner_next_action_at = now + max(0.035, cfg.corner_pulse_interval_ms / 1000.0)
        self._corner_pulses += 1
        self.last_wall_pulse = now
        self.state = BrainState.ADVANCING
        return ActionPlan(
            BrainState.ADVANCING,
            f"A-only balanced pulse {pulse_ms} ms; direction {'+' if direction > 0 else '-'}; position {similarity:.2f}",
            key_pulses=[KeyPulse(self.config.controls.corner_advance_key, pulse_ms)],
        )

    def _pose_search_plan(self, world: WorldState, label: str) -> ActionPlan:
        """Conservative camera search used only when the saved wall edge is outside the frame."""
        cfg = self.config.strategy
        step = max(20, int(cfg.corner_pose_search_step_px))
        pattern = (
            (step, 0), (-step * 2, 0), (step, step // 2),
            (0, -step), (step, 0), (-step * 2, 0),
            (step, -step // 2), (0, step),
        )
        limit = max(4, int(cfg.corner_pose_search_limit))
        index = min(self._jump_search_index, limit - 1)
        dx, dy = pattern[index % len(pattern)]
        self._jump_search_index += 1
        if self._jump_search_index >= limit:
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                f"{label}: reference geometry not found after {limit} search steps; movement blocked",
            )
        self.state = BrainState.POSITIONING
        return ActionPlan(
            BrainState.POSITIONING,
            f"{label}: searching saved view {self._jump_search_index}/{limit}",
            mouse_dx=dx,
            mouse_dy=dy,
        )

    def _combat_align_plan(self, world: WorldState) -> ActionPlan:
        cfg = self.config.strategy
        if not world.combat_reference_ready:
            self.state = BrainState.POSITIONING
            return ActionPlan(BrainState.POSITIONING, "home view is missing; place the crosshair and press F7")
        if world.combat_edge_x is None or world.combat_edge_confidence < self.config.vision.position_edge_min_confidence:
            return self._pose_search_plan(world, "combat view")

        home_edge = world.combat_home_edge_x
        if home_edge is None:
            home_edge = world.frame_width * 0.44
        edge_error = home_edge - world.combat_edge_x
        seam_error = 0.0
        seam_available = world.combat_seam_y is not None and world.combat_home_seam_y is not None
        if seam_available:
            seam_error = float(world.combat_seam_y - world.combat_home_seam_y)
        edge_tol = max(6, int(cfg.corner_edge_tolerance_px))
        seam_tol = max(6, int(cfg.corner_seam_tolerance_px))

        if abs(edge_error) > edge_tol or (seam_available and abs(seam_error) > seam_tol):
            raw_x = -edge_error * cfg.corner_camera_gain
            raw_y = seam_error * cfg.corner_pitch_gain if seam_available else 0.0
            limit = max(20, int(cfg.corner_max_camera_step_px))
            dx = int(max(-limit, min(limit, raw_x)))
            dy = int(max(-limit, min(limit, raw_y)))
            self._jump_pose_confirm = 0
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                f"turning to combat corner: edge {edge_error:.0f}px; pitch {seam_error:.0f}px; similarity {world.combat_similarity:.2f}",
                mouse_dx=dx,
                mouse_dy=dy,
            )

        if world.combat_similarity >= self.config.vision.combat_good_similarity:
            self._jump_pose_confirm += 1
            self._jump_search_index = 0
            needed = max(2, int(cfg.corner_pose_confirm_frames))
            if self._jump_pose_confirm >= needed:
                self._jump_phase = "ready"
                self._jump_pose_confirm = 0
                self._jump_clear_frames = 0
                self._jump_next_at = world.timestamp + max(0.04, cfg.corner_jump_interval_ms / 1000.0)
                self.state = BrainState.WAITING
                return ActionPlan(
                    BrainState.WAITING,
                    f"combat view locked ({world.combat_similarity:.2f}); checking enemies before jump",
                )
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                f"combat view verification {self._jump_pose_confirm}/{needed}; score {world.combat_similarity:.2f}",
            )

        # Geometry is close but the exact reference is not. Nudge pitch in alternating directions
        # and let the next frame's similarity decide; this handles sensitivity differences.
        sign = 1 if (self._jump_search_index % 2 == 0) else -1
        magnitude = max(12, int(cfg.corner_pose_search_step_px * 0.28))
        self._jump_search_index += 1
        self._jump_pose_confirm = 0
        self.state = BrainState.POSITIONING
        return ActionPlan(
            BrainState.POSITIONING,
            f"fine combat-view search; similarity {world.combat_similarity:.2f}",
            mouse_dy=sign * magnitude,
        )

    def _manual_jump_plan(self, world: WorldState) -> ActionPlan:
        """User places the player and crosshair; the bot only jumps, scans and fights.

        F7 captures the current combat view. After aiming at an enemy, the visual anchor returns
        the camera to that view. Player translation is never attempted: no A/S/W/D plans are
        emitted from this controller.
        """
        cfg = self.config.strategy
        now = world.timestamp

        if not world.combat_reference_ready:
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                "Початковий ракурс ще не захоплено. Вистав позицію й приціл та натисни F7.",
            )

        # An attack changes the camera. Restore only the view, never the player's position.
        if self._jump_phase == "combat_align":
            return self._combat_align_plan(world)

        # A live/potential target always has priority over the next jump. Stable targets are
        # handled earlier in step(); this gate covers the few frames while the silhouette forms.
        prompt_visible = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold
        if world.enemies or prompt_visible or self.pending_attack is not None:
            self._jump_clear_frames = 0
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"Сканування: live {len(world.enemies)}, prompt {world.hotswitch_prompt_score:.2f}; стрибок заблоковано",
            )

        if self._jump_phase not in {"ready", "jump_hold", "jump_air", "jump_settle"}:
            self._jump_phase = "ready"
            self._jump_clear_frames = 0

        if self._jump_phase == "ready":
            self._jump_clear_frames += 1
            needed_clear = max(2, int(cfg.corner_enemy_clear_frames))
            if self._jump_clear_frames < needed_clear:
                self.state = BrainState.WAITING
                return ActionPlan(
                    BrainState.WAITING,
                    f"Чисті кадри {self._jump_clear_frames}/{needed_clear}; перевірка ворогів",
                )
            if now < self._jump_next_at:
                remain = int(max(0.0, self._jump_next_at - now) * 1000.0)
                self.state = BrainState.WAITING
                return ActionPlan(BrainState.WAITING, f"Наступний стрибок через {remain} мс; сканування активне")

            self._jump_hold_until = now + max(0.025, cfg.corner_jump_hold_ms / 1000.0)
            self._jump_air_until = self._jump_hold_until + max(0.12, cfg.corner_jump_air_ms / 1000.0)
            self._jump_settle_until = self._jump_air_until + max(0.05, cfg.corner_jump_settle_ms / 1000.0)
            self._jump_phase = "jump_hold"
            self._jump_clear_frames = 0
            self.state = BrainState.JUMPING
            return ActionPlan(
                BrainState.JUMPING,
                f"Стрибок {self._jump_count + 1}: SPACE натиснуто; сканування кожного кадру",
                hold_keys=[self.config.controls.jump],
            )

        if self._jump_phase == "jump_hold":
            if now < self._jump_hold_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"Стрибок {self._jump_count + 1}: SPACE утримується; пошук ворога",
                    hold_keys=[self.config.controls.jump],
                )
            self._jump_phase = "jump_air"
            self.state = BrainState.JUMPING
            return ActionPlan(
                BrainState.JUMPING,
                f"Стрибок {self._jump_count + 1}: SPACE відпущено; сканування в польоті",
            )

        if self._jump_phase == "jump_air":
            if now < self._jump_air_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"Стрибок {self._jump_count + 1}: у повітрі; пошук живої цілі",
                )
            self._jump_phase = "jump_settle"

        if self._jump_phase == "jump_settle":
            if now < self._jump_settle_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"Стрибок {self._jump_count + 1}: приземлення; сканування триває",
                )
            self._jump_count += 1
            self._jump_phase = "ready"
            self._jump_next_at = now + max(0.04, cfg.corner_jump_interval_ms / 1000.0)
            self._jump_clear_frames = 0
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"Стрибок {self._jump_count} завершено; перевіряю ворогів перед наступним",
            )

        self._jump_phase = "ready"
        self.state = BrainState.WAITING
        return ActionPlan(BrainState.WAITING, "Цикл стрибків скинуто; сканування активне")

    def _alignment_then_jump_plan(self, world: WorldState) -> ActionPlan:
        """Two-pose controller: exact position -> combat view -> vision-monitored jump loop."""
        cfg = self.config.strategy
        now = world.timestamp
        if not cfg.corner_jump_cycle:
            return self._corner_position_plan(world)

        if not world.position_reference_ready or not world.combat_reference_ready:
            self.state = BrainState.POSITIONING
            missing = []
            if not world.position_reference_ready:
                missing.append("alignment")
            if not world.combat_reference_ready:
                missing.append("combat")
            return ActionPlan(
                BrainState.POSITIONING,
                "legacy reference missing: " + ", ".join(missing),
            )

        prompt_visible_now = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold
        if self._jump_phase == "align_position" and prompt_visible_now:
            # A close enemy may become visible while the camera is down. Stop all translation and
            # return to the combat view before making another position-correction pulse.
            self._jump_phase = "combat_align"
            self._jump_pose_confirm = 0
            self._jump_clear_frames = 0
            self.state = BrainState.POSITIONING
            return ActionPlan(
                BrainState.POSITIONING,
                f"live-enemy prompt during alignment ({world.hotswitch_prompt_score:.2f}); A blocked, turning to corner",
            )

        # Phase 1: look down at the alignment reference and use the previous A-only hill-climb
        # only until the exact saved sweet spot is recovered. A is never used during normal farming.
        if self._jump_phase == "align_position":
            if world.position_edge_x is None or world.position_edge_confidence < self.config.vision.position_edge_min_confidence:
                return self._pose_search_plan(world, "alignment view")
            home_edge = world.position_home_edge_x
            edge_ok = (
                world.position_edge_x is not None
                and home_edge is not None
                and world.position_edge_confidence >= self.config.vision.position_edge_min_confidence
                and abs(home_edge - world.position_edge_x) <= max(6, int(cfg.corner_edge_tolerance_px))
            )
            seam_ok = True
            if world.position_seam_y is not None and world.position_home_seam_y is not None:
                seam_ok = abs(world.position_seam_y - world.position_home_seam_y) <= max(6, int(cfg.corner_seam_tolerance_px))
            if edge_ok and seam_ok and world.position_similarity >= self.config.vision.position_good_similarity:
                self._jump_pose_confirm += 1
                needed = max(2, int(cfg.corner_pose_confirm_frames))
                if self._jump_pose_confirm >= needed:
                    self._jump_phase = "combat_align"
                    self._jump_pose_confirm = 0
                    self._jump_search_index = 0
                    self._corner_phase = "return_home"
                    self._corner_pulses = 0
                    self.state = BrainState.POSITIONING
                    return ActionPlan(
                        BrainState.POSITIONING,
                        f"sweet spot locked ({world.position_similarity:.2f}); turning to combat corner",
                    )
                return ActionPlan(
                    BrainState.POSITIONING,
                    f"sweet spot verification {self._jump_pose_confirm}/{needed}; score {world.position_similarity:.2f}",
                )
            self._jump_pose_confirm = 0
            if now - self._jump_position_started_at > max(10.0, float(cfg.corner_position_timeout_s)):
                self._jump_position_started_at = now
                self._jump_search_index = 0
                self.state = BrainState.POSITIONING
                return ActionPlan(
                    BrainState.POSITIONING,
                    f"automatic position recovery timed out; score {world.position_similarity:.2f}. Movement is paused for this frame; place player nearer the mark",
                )
            return self._corner_position_plan(world)

        if self._jump_phase == "combat_align":
            return self._combat_align_plan(world)

        # Any prompt or red candidate stops the jump cadence. Stable live targets are handled before
        # this method by step(); the extra gate catches the few frames while a target is forming.
        prompt_visible = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold
        if world.enemies or prompt_visible or self.pending_attack is not None:
            self._jump_clear_frames = 0
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"enemy gate active: live {len(world.enemies)}; prompt {world.hotswitch_prompt_score:.2f}; no jump",
            )

        if self._jump_phase == "ready":
            if world.combat_similarity < self.config.vision.combat_min_similarity:
                self._jump_phase = "combat_align"
                self._jump_pose_confirm = 0
                return ActionPlan(
                    BrainState.POSITIONING,
                    f"combat pose drifted ({world.combat_similarity:.2f}); realigning before next jump",
                )
            self._jump_clear_frames += 1
            needed_clear = max(2, int(cfg.corner_enemy_clear_frames))
            if self._jump_clear_frames < needed_clear:
                self.state = BrainState.WAITING
                return ActionPlan(
                    BrainState.WAITING,
                    f"clear-frame check {self._jump_clear_frames}/{needed_clear}; no live enemy",
                )
            if now < self._jump_next_at:
                remain = int(max(0.0, self._jump_next_at - now) * 1000.0)
                self.state = BrainState.WAITING
                return ActionPlan(BrainState.WAITING, f"next jump in {remain} ms; vision active")

            self._jump_baseline_combat = world.combat_similarity
            self._jump_hold_until = now + max(0.025, cfg.corner_jump_hold_ms / 1000.0)
            self._jump_air_until = self._jump_hold_until + max(0.12, cfg.corner_jump_air_ms / 1000.0)
            self._jump_settle_until = self._jump_air_until + max(0.05, cfg.corner_jump_settle_ms / 1000.0)
            self._jump_phase = "jump_hold"
            self._jump_clear_frames = 0
            self.state = BrainState.JUMPING
            return ActionPlan(
                BrainState.JUMPING,
                f"jump {self._jump_count + 1}: SPACE down; scanning every frame",
                hold_keys=[self.config.controls.jump],
            )

        if self._jump_phase == "jump_hold":
            if now < self._jump_hold_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"jump {self._jump_count + 1}: SPACE held; live scan active",
                    hold_keys=[self.config.controls.jump],
                )
            self._jump_phase = "jump_air"
            self.state = BrainState.JUMPING
            return ActionPlan(
                BrainState.JUMPING,
                f"jump {self._jump_count + 1}: SPACE released; airborne scan active",
                hold_keys=[],
            )

        if self._jump_phase == "jump_air":
            if now < self._jump_air_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"jump {self._jump_count + 1}: airborne; pose {world.combat_similarity:.2f}; scanning enemies",
                )
            self._jump_phase = "jump_settle"

        if self._jump_phase == "jump_settle":
            if now < self._jump_settle_until:
                self.state = BrainState.JUMPING
                return ActionPlan(
                    BrainState.JUMPING,
                    f"jump {self._jump_count + 1}: landing/settling; pose {world.combat_similarity:.2f}",
                )
            self._jump_count += 1
            drop = self._jump_baseline_combat - world.combat_similarity
            periodic = max(0, int(cfg.corner_realign_every_jumps))
            full_check = periodic > 0 and self._jump_count % periodic == 0
            drifted = (
                world.combat_similarity < self.config.vision.combat_min_similarity
                or drop > max(0.03, float(cfg.corner_jump_position_drop))
            )
            if drifted or full_check:
                self._jump_phase = "align_position"
                self._jump_position_started_at = now
                self._jump_pose_confirm = 0
                self._jump_search_index = 0
                self._corner_phase = "return_home"
                self._corner_pulses = 0
                why = "drift" if drifted else "periodic position check"
                self.state = BrainState.POSITIONING
                return ActionPlan(
                    BrainState.POSITIONING,
                    f"{why} after jump {self._jump_count}: combat {world.combat_similarity:.2f}, drop {drop:.2f}; checking exact sweet spot",
                )
            self._jump_phase = "ready"
            self._jump_next_at = now + max(0.04, cfg.corner_jump_interval_ms / 1000.0)
            self._jump_clear_frames = 0
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"jump {self._jump_count} complete; position stable ({world.combat_similarity:.2f}); checking enemies",
            )

        self._jump_phase = "align_position"
        self._jump_position_started_at = now
        self.state = BrainState.POSITIONING
        return ActionPlan(BrainState.POSITIONING, "jump controller reset; restoring sweet spot")

    def _full_approach_target(self, target: Blob, world: WorldState, reason: str) -> ActionPlan:
        """Approach a locked LIVE target while continuously verifying progress."""
        cfg = self.config.strategy
        cx, cy = world.center
        tx, ty = target.aim_point
        error_x, error_y = tx - cx, ty - cy
        max_step = max(30, min(int(cfg.max_mouse_step_px), 150))
        dx = int(max(-max_step, min(max_step, error_x * cfg.aim_gain_x * 0.55)))
        dy_raw = error_y * cfg.aim_gain_y * 0.45
        dy = int(max(-max_step, min(max_step, -dy_raw if cfg.invert_y else dy_raw)))
        dy = self._bounded_full_pitch(dy)

        if world.wall_ahead_score >= float(cfg.full_wall_score_threshold) and world.forward_progress_score < float(cfg.full_progress_good_threshold):
            self._nav_low_progress_frames += 1
        else:
            self._nav_low_progress_frames = max(0, self._nav_low_progress_frames - 1)
        if self._nav_low_progress_frames >= 3:
            go_right = world.open_right_score >= world.open_left_score
            side = self.config.controls.right if go_right else self.config.controls.left
            turn = max(70, int(cfg.full_nav_turn_step_px)) * (1 if go_right else -1)
            self._nav_low_progress_frames = 0
            self._add_shaping_reward(float(self.config.learning.wall_penalty))
            self.state = BrainState.MOVING
            return ActionPlan(BrainState.MOVING,
                f"{reason}; path blocked, circling {'right' if go_right else 'left'} around obstacle",
                mouse_dx=turn, hold_keys=[side], target=target.aim_point)

        # Keep W held across high-rate vision ticks. Combat pre-empts this immediately on the next
        # frame, so continuous movement is smoother without becoming blind.
        self._approach_until = max(self._approach_until, world.timestamp + max(0.18, cfg.full_nav_move_hold_ms / 1000.0))
        self.state = BrainState.MOVING
        return ActionPlan(BrainState.MOVING,
            f"{reason}; continuous approach to enemy #{target.track_id or '?'} with {self.current_weapon_label}",
            mouse_dx=dx, mouse_dy=dy, hold_keys=[self.config.controls.forward], target=target.aim_point)

    def _full_combat_plan(
        self,
        target: Blob,
        world: WorldState,
        *,
        prompt_locked: bool,
        attack_locked: bool,
    ) -> ActionPlan:
        """Safe combat action set chosen by the persistent champion/challenger learner."""
        cfg = self.config.strategy
        cx, cy = world.center
        tx, ty = target.aim_point
        error_x, error_y = tx - cx, ty - cy
        hfrac = target.h / max(1.0, world.frame_height)
        tolerance = max(24, int(cfg.aim_tolerance_px))

        effective_weapon = self._effective_combat_weapon(world)
        status_record = self.enemy_status.get(int(target.track_id)) if self.config.strategy.enemy_status_tracker_enabled else None
        status_locked = bool(status_record is not None and status_record.combo_active)
        if status_locked and effective_weapon == WeaponKind.FIST and self.config.strategy.fist_combo_enabled:
            self.fist_combo.seed_confirmed_hits(target, status_record.combo_hits, world.timestamp)
        combo_target = bool(
            self.config.strategy.fist_combo_enabled
            and self.fist_combo.state.active
            and effective_weapon == WeaponKind.FIST
            and self.fist_combo.reacquire(world, target, mutate=False) is not None
        )
        if combo_target:
            self.fist_combo.observe_target(target, world.timestamp)
            attack_locked = True
            self._reset_uncertain_target()
        elif status_locked:
            attack_locked = True
            self._reset_uncertain_target()
        elif attack_locked:
            self._reset_uncertain_target()
        else:
            uncertain_for = self._track_uncertain_target(target, world)
            coherent_but_weak = (
                target.live_probability >= max(0.42, float(cfg.full_enemy_visual_lock_probability) - 0.12)
                and target.fragmentation <= 0.48 and target.confidence >= 0.42
            )
            grace = max(0.35, int(cfg.full_uncertain_target_wait_ms) / 1000.0) * (1.55 if coherent_but_weak else 1.0)
            if uncertain_for >= grace:
                self._block_target(target, world, duration_ms=max(1000, int(cfg.full_uncertain_target_blacklist_ms)))
                self._active_enemy_track_id = 0
                self._reset_live_confirmation()
                self._reset_uncertain_target()
                return self._anti_idle_escape_plan(
                    world, f"red track #{target.track_id or '?'} stayed unconfirmed for {uncertain_for:.1f}s; treating as debris", strong=True,
                )

        if abs(error_x) > tolerance or abs(error_y) > tolerance:
            if combo_target:
                hits = int(self.fist_combo.state.confirmed_hits)
                required_hits = int(self.fist_combo.state.required_hits)
                plan = self._aim_plan(target, world, f"fist combo {hits}/{required_hits}: keep lock")
                if hfrac < float(cfg.full_fist_range_height_fraction):
                    plan.hold_keys = [self.config.controls.forward]
                    plan.reason += " while chasing knockback"
                return plan
            if status_locked:
                hits = int(status_record.combo_hits)
                required_hits = int(self.config.strategy.enemy_status_combo_required_hits)
                plan = self._aim_plan(
                    target, world,
                    f"mixed takedown {hits}/{required_hits} {status_record.condition}: keep lock",
                )
                required_range = (
                    float(cfg.full_fist_range_height_fraction)
                    if effective_weapon == WeaponKind.FIST
                    else float(cfg.full_melee_range_height_fraction)
                )
                if effective_weapon != WeaponKind.FIREARM and hfrac < required_range:
                    plan.hold_keys = [self.config.controls.forward]
                    plan.reason += " while chasing stunned enemy"
                return plan
            return self._aim_plan(target, world, f"combat aim • {self.current_weapon_label}")

        if self.pending_attack is not None:
            self.state = BrainState.RECOVERING
            return ActionPlan(BrainState.RECOVERING, f"waiting for {self.pending_attack.action_kind} outcome; weapon {self.current_weapon_label}", target=target.aim_point)

        if combo_target:
            self._reset_live_confirmation()
        elif attack_locked:
            fast_firearm_lock = (
                self.held_weapon == WeaponKind.FIREARM
                and target.live_probability >= float(cfg.full_firearm_fast_lock_probability)
                and target.confidence >= float(cfg.full_firearm_fast_lock_confidence)
                and target.fragmentation <= 0.52
            )
            required = 1 if (fast_firearm_lock or (prompt_locked and world.hotswitch_prompt_score >= cfg.prompt_fast_attack_score)) else max(2, int(cfg.live_confirm_frames))
            confirmed = self._confirm_live_target(target, world)
            if confirmed < required:
                self.state = BrainState.WAITING
                return ActionPlan(BrainState.WAITING, f"combat LIVE verification {confirmed}/{required}; weapon {self.current_weapon_label}", target=target.aim_point)
        else:
            self._reset_live_confirmation()
            if self.held_weapon == WeaponKind.FIREARM:
                self.state = BrainState.WAITING
                return ActionPlan(BrainState.WAITING, "firearm target visible; holding for coherent LIVE confirmation", target=target.aim_point)
            return self._full_approach_target(target, world, "target visible but LIVE confidence not armed")

        cooldown = cfg.attack_cooldown_ms / 1000.0
        if world.timestamp - self.last_attack < cooldown:
            self.state = BrainState.RECOVERING
            return ActionPlan(BrainState.RECOVERING, "combat cooldown", target=target.aim_point)

        def choose(allowed: list[str], context: str, fallback: str) -> str:
            action, _q = self._choose_combat_macro(world, allowed, context, fallback)
            return action

        if combo_target:
            hits = int(self.fist_combo.state.confirmed_hits)
            required_hits = int(self.fist_combo.state.required_hits)
            if hfrac < float(cfg.full_fist_range_height_fraction):
                return self._full_approach_target(
                    target, world, f"fist combo {hits}/{required_hits}: chase staggered enemy"
                )
            if self.fist_combo.should_continue(world.timestamp):
                plan = self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="punch")
                plan.reason = f"fist combo {hits}/{required_hits}: committed punch • " + plan.reason
                return plan
            self.state = BrainState.RECOVERING
            return ActionPlan(
                BrainState.RECOVERING,
                f"fist combo {hits}/{required_hits}: waiting briefly for kill/shatter confirmation",
                target=target.aim_point,
            )

        if self.held_weapon == WeaponKind.FIREARM:
            if self.held_weapon_variant == WeaponVariant.RIFLE and world.weapon_state == "rifle_burst_active":
                side = "move_right" if target.aim_point[0] <= world.center[0] else "move_left"
                self.state = BrainState.RECOVERING
                return self._combat_movement_plan(
                    world, target, side,
                    f"rifle burst committed; {world.weapon_burst_seconds_left:.2f}s remaining, track without retrigger",
                )
            # A single centered target with no projectile threat is an obvious shot, not an
            # exploration opportunity. Complex multi-target/threat scenes remain learnable.
            if not world.threats and len(world.enemies) <= 1 and world.crosshair_state != "reloading":
                return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="shoot")
            # When the rough magazine estimate reaches zero, deliberately test the trigger. This
            # safety probe must not be replaced by an exploratory strafe.
            if min(self.estimated_ammo, self.estimated_ammo_max) <= 0 and self.dry_fire_streak < max(1, int(cfg.full_dry_fire_confirm_attempts)):
                return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="shoot")
            allowed = ["attack", "move_left", "move_right"]
            if world.crosshair_state == "reloading" and world.crosshair_confidence >= 0.35:
                allowed = ["wait_observe", "move_left", "move_right"]
                fallback = "wait_observe"
            else:
                fallback = "attack"
            action = choose(allowed, "firearm_engagement", fallback)
            if action == "attack":
                plan = self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="shoot")
                plan.reason += " | learned attack"
                return plan
            if action == "wait_observe":
                self.stats.reload_waits += 1
                self.state = BrainState.WAITING
                return ActionPlan(BrainState.WAITING, "learned wait for firearm cycle", target=target.aim_point)
            return self._combat_movement_plan(world, target, action, "firearm strafe while tracking")

        if self.held_weapon == WeaponKind.EMPTY_FIREARM:
            if self.held_weapon_variant == WeaponVariant.SHOTGUN and world.weapon_state == "shotgun_empty_melee":
                if hfrac >= cfg.full_melee_range_height_fraction:
                    return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="melee")
                return self._full_approach_target(
                    target, world,
                    f"empty shotgun melee profile: close distance ({world.weapon_melee_uses} strikes left)",
                )
            if cfg.full_throw_empty_firearm and hfrac >= cfg.full_throw_min_height_fraction and not world.threats and len(world.enemies) <= 1:
                return self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
            allowed = ["move_forward", "move_left", "move_right"]
            if cfg.full_throw_empty_firearm and hfrac >= cfg.full_throw_min_height_fraction:
                allowed.insert(0, "throw")
            if world.items:
                allowed.insert(0, "pickup")
            fallback = "throw" if "throw" in allowed else "pickup" if "pickup" in allowed else "move_forward"
            action = choose(allowed, "empty_firearm", fallback)
            if action == "throw":
                return self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
            if action == "pickup":
                pickup = self._pickup_plan(world)
                if pickup is not None:
                    pickup.reason = "learned replacement pickup • " + pickup.reason
                    return pickup
                action = "move_forward"
            if action == "move_forward":
                return self._full_approach_target(target, world, "empty gun: learned approach")
            return self._combat_movement_plan(world, target, action, "empty gun reposition")

        if self.held_weapon == WeaponKind.MELEE:
            if self.held_weapon_variant == WeaponVariant.THROWABLE:
                allowed = ["move_forward", "move_left", "move_right"]
                if hfrac >= float(cfg.full_throw_min_height_fraction):
                    allowed.insert(0, "throw")
                action = choose(allowed, "throwable", "throw" if "throw" in allowed else "move_forward")
                if action == "throw":
                    return self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
                if action == "move_forward":
                    return self._full_approach_target(target, world, "throwable: learned range control")
                return self._combat_movement_plan(world, target, action, "throwable strafe")

            if self.held_weapon_variant == WeaponVariant.BASEBALL_BAT and world.weapon_state == "bat_auto_throw_ready":
                if hfrac < float(cfg.weapon_bat_throw_min_height_fraction):
                    return self._full_approach_target(target, world, "bat fifth attack is auto-throw: close to throw range")
                return self._attack_plan(target, world, prompt_locked=False, action_kind="bat_auto_throw")

            if self.held_weapon_variant == WeaponVariant.KATANA:
                if hfrac >= cfg.full_melee_range_height_fraction:
                    return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="melee")
                can_throw = (
                    cfg.full_allow_throw
                    and float(cfg.weapon_katana_throw_min_height_fraction) <= hfrac <= float(cfg.weapon_katana_throw_max_height_fraction)
                    and not world.threats
                )
                if can_throw:
                    action = choose(["throw", "move_forward", "move_left", "move_right"], "katana_profile", "throw")
                    if action == "throw":
                        plan = self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
                        plan.reason = "katana lethal throw profile • " + plan.reason
                        return plan
                return self._full_approach_target(target, world, "katana infinite melee profile: close for lethal strike")

            if self.held_weapon_variant != WeaponVariant.KATANA and self.estimated_melee_uses == 0 and cfg.full_allow_throw:
                return self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
            if hfrac >= cfg.full_melee_range_height_fraction:
                if not world.threats and len(world.enemies) <= 1:
                    return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="melee")
                action = choose(["attack", "move_left", "move_right", "move_backward"], "melee_close", "attack")
                if action == "attack":
                    return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="melee")
                return self._combat_movement_plan(world, target, action, "melee spacing")
            allowed = ["move_forward", "move_left", "move_right"]
            if cfg.full_throw_melee_when_out_of_range and cfg.full_throw_min_height_fraction <= hfrac <= cfg.full_throw_max_height_fraction:
                allowed.insert(0, "throw")
            action = choose(allowed, "melee_range", "throw" if "throw" in allowed else "move_forward")
            if action == "throw":
                return self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
            if action == "move_forward":
                return self._full_approach_target(target, world, "learned melee approach")
            return self._combat_movement_plan(world, target, action, "melee flank")

        if effective_weapon != WeaponKind.FIST:
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"held state UNKNOWN without positive fist evidence; tracking target until hand state resolves",
                target=target.aim_point,
            )

        # Fists: learner now controls punch, retreat and lateral spacing instead of learning only scans.
        if hfrac >= cfg.full_fist_range_height_fraction:
            if not world.threats and len(world.enemies) <= 1:
                return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="punch")
            action = choose(["attack", "move_left", "move_right", "move_backward"], "fist_close", "attack")
            if action == "attack":
                return self._attack_plan(target, world, prompt_locked=prompt_locked, action_kind="punch")
            return self._combat_movement_plan(world, target, action, "fist spacing")
        allowed = ["move_forward", "move_left", "move_right"]
        if world.items and cfg.full_weapon_pickup_priority:
            allowed.insert(0, "pickup")
        action = choose(allowed, "fist_approach", "pickup" if "pickup" in allowed else "move_forward")
        if action == "pickup":
            pickup = self._pickup_plan(world)
            if pickup is not None:
                pickup.reason = "learned combat pickup • " + pickup.reason
                return pickup
            action = "move_forward"
        if action == "move_forward":
            return self._full_approach_target(target, world, "bare fists: learned approach")
        return self._combat_movement_plan(world, target, action, "fist flank")

    def _full_autonomous_plan(self, world: WorldState) -> ActionPlan:
        """Persistent horizontal exploration with visual feedback and visited-sector memory."""
        cfg = self.config.strategy
        now = world.timestamp
        self.annotate_level_timer(world)

        translation_context = self._full_last_nav_action in {"move_forward", "escape_move"}
        meaningful_translation = translation_context and (
            world.forward_progress_score >= float(cfg.full_progress_good_threshold)
            or world.scene_novelty_score >= float(cfg.full_scene_memory_novelty_threshold) * 0.80
        )
        if meaningful_translation:
            self._last_meaningful_progress_at = now
            self._anti_idle_escape_count = 0
            self._consecutive_scan_actions = 0
            self._scan_arc_px = 0
        world.idle_seconds = max(0.0, now - self._last_meaningful_progress_at)
        world.scan_streak = int(self._consecutive_scan_actions)
        self.active_game_time.observe(world)
        safe_elapsed = max(0.0, time.perf_counter() - float(self._level_attempt_started_at))
        safe_target = max(10.0, float(self.config.learning.safe_speed_target_seconds))
        safe_pace = safe_elapsed / safe_target
        # Urgency rises only after half the target time. It never overrides projectile/death safety.
        safe_urgency = max(0.0, min(1.0, (safe_pace - 0.50) / 0.50))
        immediate_risk = max(
            float(max((b.threat for b in world.threats), default=0.0)),
            float(world.projectile_prediction_confidence if world.projectile_imminent else 0.0),
            float(world.local_map_death_risk),
        )
        world.safe_speed_elapsed_seconds = safe_elapsed
        world.safe_speed_target_seconds = safe_target
        world.safe_speed_pace = max(0.0, min(2.0, safe_pace))
        world.safe_speed_urgency = safe_urgency
        # The speed objective may become more decisive, never more reckless.
        world.safe_speed_risk_budget = max(0.0, min(0.30, (0.08 + 0.16 * safe_urgency) * (1.0 - immediate_risk)))
        world.safe_speed_best_seconds = float(self.safe_speed.best_safe_seconds)
        world.active_game_best_seconds = float(self.safe_speed.best_safe_active_seconds)

        dt = max(0.0, min(0.5, now - self._last_survival_reward))
        self._last_survival_reward = now
        if self.config.learning.rl_enabled and dt > 0 and self.config.learning.survival_reward_per_second:
            self._add_shaping_reward(float(self.config.learning.survival_reward_per_second) * dt)

        interval = max(20, int(cfg.full_decision_interval_ms)) / 1000.0
        if now - self._last_full_decision < interval:
            self.state = BrainState.LISTENING if world.audio.enabled else BrainState.WAITING
            return ActionPlan(self.state, f"scan • tracks E{len(world.enemies)}+{len(world.remembered_enemies)} "
                f"I{len(world.items)}+{len(world.remembered_items)} • nav {world.navigation_confidence:.2f} • "
                f"timer {world.level_remaining_seconds:.1f}s")
        self._last_full_decision = now

        if now < self._anti_idle_escape_until:
            return self._anti_idle_escape_plan(world, "continuing forced translation")

        critical = world.level_timeout_fraction >= float(cfg.full_timer_critical_fraction)
        max_scans = max(1, int(cfg.full_max_consecutive_scans) - (1 if critical else 0))
        scan_budget_exhausted = (
            self._consecutive_scan_actions >= max_scans
            or self._scan_arc_px >= max(80, int(cfg.full_scan_arc_limit_px))
        )
        no_tactical_reason_to_wait = (
            not world.threats
            and not world.items
            and not self.pickup_committed
            and self.pending_attack is None
        )
        if scan_budget_exhausted and no_tactical_reason_to_wait:
            return self._anti_idle_escape_plan(
                world,
                f"scan budget exhausted ({self._consecutive_scan_actions} steps / {self._scan_arc_px}px); stopping slow spin",
                strong=critical,
            )

        idle_limit = max(0.45, float(cfg.full_idle_watchdog_seconds))
        if no_tactical_reason_to_wait and world.idle_seconds >= idle_limit:
            strong_idle = world.idle_seconds >= max(idle_limit, float(cfg.full_idle_escape_seconds)) or critical
            return self._anti_idle_escape_plan(
                world,
                f"no justified translational progress for {world.idle_seconds:.1f}s",
                strong=strong_idle,
            )

        # Visual horizon is authoritative when correlation is strong; command accumulation is the
        # fallback. This stops long sessions from drifting into floor/ceiling views.
        pitch_tolerance = max(4, int(cfg.full_pitch_return_tolerance_px))
        visual_error = 0.0
        if (
            cfg.full_visual_horizon_enabled
            and now >= self._visual_horizon_suppressed_until
            and world.visual_horizon_confidence >= float(cfg.full_visual_horizon_min_confidence)
        ):
            visual_error = float(world.visual_pitch_error_px)
        # Small 20-40 px correlations on windows/radiators were repeatedly wrong in the latest
        # run. Only visual errors large enough to matter may override normal navigation.
        if abs(visual_error) < max(42.0, pitch_tolerance * 2.5):
            visual_error = 0.0
        if abs(visual_error) > pitch_tolerance:
            same_stuck_error = (
                visual_error * self._visual_horizon_last_error > 0
                and abs(visual_error - self._visual_horizon_last_error) <= 12.0
                and abs(visual_error) >= 0.80 * max(80, int(cfg.full_max_pitch_offset_px))
                and world.forward_progress_score < float(cfg.full_progress_good_threshold)
            )
            self._visual_horizon_stall_steps = self._visual_horizon_stall_steps + 1 if same_stuck_error else 0
            self._visual_horizon_last_error = visual_error
            if self._visual_horizon_stall_steps >= 6:
                self._visual_horizon_suppressed_until = now + 2.5
                self._visual_horizon_stall_steps = 0
                self._visual_horizon_last_error = 0.0
                self._camera_pitch_offset_px = 0
                return self._anti_idle_escape_plan(
                    world,
                    "visual horizon stalled at the same extreme; abandoning false wall/ceiling anchor",
                    strong=True,
                )
            step = max(20, int(cfg.full_pitch_return_step_px))
            visual_command = visual_error * float(cfg.full_visual_horizon_gain)
            if cfg.invert_y:
                visual_command = -visual_command
            correction = int(max(-step, min(step, visual_command)))
            self.state = BrainState.POSITIONING
            self._add_shaping_reward(float(self.config.learning.unnecessary_pitch_penalty))
            return ActionPlan(BrainState.POSITIONING,
                f"visual horizon restore {visual_error:+.0f}px conf {world.visual_horizon_confidence:.2f}",
                mouse_dy=correction)
        self._visual_horizon_stall_steps = 0
        self._visual_horizon_last_error = 0.0
        if abs(self._camera_pitch_offset_px) > pitch_tolerance:
            step = max(20, int(cfg.full_pitch_return_step_px))
            correction = int(max(-step, min(step, -self._camera_pitch_offset_px)))
            self.state = BrainState.POSITIONING
            return ActionPlan(BrainState.POSITIONING,
                f"command horizon restore; pitch {self._camera_pitch_offset_px:+d}px", mouse_dy=correction)

        if now < self._post_pickup_scan_until and self.held_weapon in {WeaponKind.FIREARM, WeaponKind.MELEE}:
            self._post_pickup_scan_steps += 1
            if self._post_pickup_scan_steps % 5 == 0:
                self._post_pickup_scan_direction *= -1
            scan = max(22, min(42, int(cfg.full_scan_step_px)))
            self.state = BrainState.LISTENING
            return ActionPlan(BrainState.LISTENING, f"armed local sweep • {self.current_weapon_label}",
                mouse_dx=scan * self._post_pickup_scan_direction)

        if cfg.full_allow_pickup and cfg.full_weapon_pickup_priority and (world.items or self.pickup_committed) \
                and self.held_weapon in {WeaponKind.FIST, WeaponKind.EMPTY_FIREARM}:
            pickup = self._pickup_plan(world)
            if pickup is not None:
                return pickup

        # Reward actual movement/new coverage, not merely issuing W. Cooldowns prevent frame-rate
        # dependent reward inflation.
        if self._full_last_nav_action == "move_forward":
            if world.forward_progress_score >= float(cfg.full_progress_good_threshold):
                self._nav_low_progress_frames = max(0, self._nav_low_progress_frames - 1)
                if now - self._nav_last_progress_reward_at >= 0.35:
                    self._add_shaping_reward(float(self.config.learning.navigation_progress_reward))
                    self._nav_last_progress_reward_at = now
            else:
                self._nav_low_progress_frames += 1
        if world.scene_novelty_score >= float(cfg.full_scene_memory_novelty_threshold) and now - self._nav_last_novelty_reward_at >= 0.8:
            self._add_shaping_reward(float(self.config.learning.scene_novelty_reward))
            self._nav_last_novelty_reward_at = now

        sector = self._current_nav_sector()
        # Continue a deliberate movement segment instead of W taps. The next visible enemy/bullet
        # still pre-empts this method before input is sent.
        if now < self._nav_move_until:
            if self._nav_low_progress_frames >= 3 or world.wall_ahead_score >= float(cfg.full_wall_score_threshold):
                self._nav_move_until = -1e9
                self._nav_blocked_sectors[sector] = self._nav_blocked_sectors.get(sector, 0) + 1
                self._add_shaping_reward(float(self.config.learning.wall_penalty))
            else:
                steer = 0
                if world.open_left_score > world.open_right_score + 0.12:
                    steer = -max(12, int(cfg.full_scan_step_px * 0.28))
                elif world.open_right_score > world.open_left_score + 0.12:
                    steer = max(12, int(cfg.full_scan_step_px * 0.28))
                self._full_last_nav_action = "move_forward"
                self.state = BrainState.MOVING
                return ActionPlan(BrainState.MOVING,
                    f"continuous exploration W • progress {world.forward_progress_score:.3f} • wall {world.wall_ahead_score:.2f} • "
                    f"timer {world.level_remaining_seconds:.1f}s",
                    mouse_dx=steer, hold_keys=[self.config.controls.forward])

        # Obstacle recovery: both horizontal turns are safe candidates. Geometry supplies the
        # fallback, while recurrent/Q learning remembers which side actually escaped similar walls.
        if self._nav_low_progress_frames >= 3 or world.wall_ahead_score >= float(cfg.full_wall_score_threshold):
            left_utility = world.open_left_score - 0.12 * self._nav_blocked_sectors.get((sector - 1) % max(4, cfg.full_nav_sector_count), 0)
            right_utility = world.open_right_score - 0.12 * self._nav_blocked_sectors.get((sector + 1) % max(4, cfg.full_nav_sector_count), 0)
            magnitude = max(70, int(cfg.full_nav_turn_step_px))
            candidates = {
                "scan_left": ActionPlan(BrainState.EXPLORING,
                    f"route blocked; turn left utility {left_utility:.2f}", mouse_dx=-magnitude),
                "scan_right": ActionPlan(BrainState.EXPLORING,
                    f"route blocked; turn right utility {right_utility:.2f}", mouse_dx=magnitude),
            }
            fallback = "scan_right" if right_utility >= left_utility else "scan_left"
            plan = self._learned_plan(world, candidates, "obstacle_recovery", fallback)
            self._nav_low_progress_frames = max(0, self._nav_low_progress_frames - 1)
            self._full_last_nav_action = macro = "scan_right" if plan.mouse_dx > 0 else "scan_left"
            self.state = BrainState.EXPLORING
            return plan

        # If scene perception is temporarily unavailable, learned choice is restricted to the same
        # safe scan/forward macro set. Pitch and random jumps remain impossible.
        if world.navigation_confidence <= 0.01 and max(world.open_left_score, world.open_center_score, world.open_right_score) <= 0.01:
            scan_steps = max(2, int(cfg.full_patrol_scan_steps))
            if self._full_search_phase == "scan":
                direction = self._full_search_direction
                candidates = {
                    "scan_left": ActionPlan(BrainState.EXPLORING, "fallback scan left",
                        mouse_dx=-max(35, int(cfg.full_scan_step_px))),
                    "scan_right": ActionPlan(BrainState.EXPLORING, "fallback scan right",
                        mouse_dx=max(35, int(cfg.full_scan_step_px))),
                }
                fallback = "scan_right" if direction > 0 else "scan_left"
                plan = self._learned_plan(world, candidates, "navigation_bootstrap_scan", fallback)
                self._full_search_scan_count += 1
                if self._full_search_scan_count >= scan_steps:
                    self._full_search_phase = "move"
                    self._full_search_scan_count = 0
                self._full_last_nav_action = "scan_right" if plan.mouse_dx > 0 else "scan_left"
                self.state = BrainState.EXPLORING
                return plan
            self._full_search_phase = "scan"
            self._full_search_direction *= -1
            self._nav_move_until = now + max(
                0.20,
                cfg.full_nav_move_hold_ms / 1000.0
                * (1.0 + world.level_urgency * max(0.0, cfg.full_timer_critical_move_scale - 1.0)),
            )
            self._full_last_nav_action = "move_forward"
            self.state = BrainState.MOVING
            return ActionPlan(BrainState.MOVING, "fallback continuous W while navigation initializes",
                hold_keys=[self.config.controls.forward])

        # Choose among open, non-blocked navigation macros. This is where self-improvement now
        # directly changes behavior instead of merely writing rewards into an unused Q table.
        count = max(4, int(cfg.full_nav_sector_count))
        left_sector, right_sector = (sector - 1) % count, (sector + 1) % count
        map_weight = float(self.config.strategy.local_scene_graph_policy_weight) * float(world.local_map_confidence)
        route_weight = (
            float(self.config.strategy.level_route_policy_weight)
            * float(world.level_route_confidence)
            if bool(self.config.strategy.level_route_memory_enabled)
            and world.level_identity_confidence >= float(self.config.strategy.level_route_min_identity_confidence)
            else 0.0
        )
        preferred_action = world.level_route_next_action if route_weight > 0.0 else world.local_map_preferred_action
        map_left = map_weight if world.local_map_preferred_action == "scan_left" else 0.0
        map_right = map_weight if world.local_map_preferred_action == "scan_right" else 0.0
        map_forward = map_weight if world.local_map_preferred_action == "move_forward" else 0.0
        route_left = route_weight if preferred_action in {"scan_left", "move_left"} else 0.0
        route_right = route_weight if preferred_action in {"scan_right", "move_right"} else 0.0
        route_forward = route_weight if preferred_action == "move_forward" else 0.0
        risk_penalty = 0.55 * float(world.local_map_death_risk) + 0.35 * float(world.local_map_dead_end_score)
        left_utility = world.open_left_score - 0.08 * self._nav_sector_visits.get(left_sector, 0) - 0.18 * self._nav_blocked_sectors.get(left_sector, 0) + map_left + route_left
        right_utility = world.open_right_score - 0.08 * self._nav_sector_visits.get(right_sector, 0) - 0.18 * self._nav_blocked_sectors.get(right_sector, 0) + map_right + route_right
        speed_forward_bonus = (
            float(self.config.learning.safe_speed_navigation_forward_bonus)
            * float(world.safe_speed_urgency)
            * float(world.safe_speed_risk_budget) / 0.30
            * float(world.open_center_score)
        ) if self.config.learning.safe_speed_enabled else 0.0
        center_utility = world.open_center_score - 0.07 * self._nav_sector_visits.get(sector, 0) + map_forward + route_forward - risk_penalty + speed_forward_bonus
        candidates: dict[str, ActionPlan] = {}
        if (
            world.open_center_score >= 0.22
            and world.wall_ahead_score < float(cfg.full_wall_score_threshold)
            and not (world.local_map_death_risk >= 0.78 and world.local_map_preferred_action != "move_forward")
        ):
            candidates["move_forward"] = ActionPlan(BrainState.MOVING,
                f"enter open sector {sector}; center {center_utility:.2f} novelty {world.scene_novelty_score:.2f} route {world.level_route_next_action}/{world.level_route_confidence:.2f}",
                hold_keys=[self.config.controls.forward])
        if left_utility >= 0.02 or not candidates:
            candidates["scan_left"] = ActionPlan(BrainState.EXPLORING,
                f"inspect left sector utility {left_utility:.2f}",
                mouse_dx=-max(35, int(cfg.full_scan_step_px)))
        if right_utility >= 0.02 or not candidates:
            candidates["scan_right"] = ActionPlan(BrainState.EXPLORING,
                f"inspect right sector utility {right_utility:.2f}",
                mouse_dx=max(35, int(cfg.full_scan_step_px)))
        if center_utility >= max(left_utility, right_utility) - 0.05 and "move_forward" in candidates:
            fallback = "move_forward"
        else:
            fallback = "scan_right" if right_utility >= left_utility else "scan_left"
        plan = self._learned_plan(world, candidates, "map_exploration", fallback)
        chosen = "move_forward" if self.config.controls.forward in plan.hold_keys else "scan_right" if plan.mouse_dx > 0 else "scan_left"
        if chosen == "move_forward":
            self._nav_move_until = now + max(
                0.20,
                cfg.full_nav_move_hold_ms / 1000.0
                * (1.0 + world.level_urgency * max(0.0, cfg.full_timer_critical_move_scale - 1.0)),
            )
            self._nav_sector_visits[sector] = self._nav_sector_visits.get(sector, 0) + 1
            self.state = BrainState.MOVING
        else:
            self.state = BrainState.EXPLORING
        self._full_last_nav_action = chosen
        return plan

    def step(self, world: WorldState) -> ActionPlan:
        self.stats.frames += 1
        self.stats.attempt_iteration = self.rl_agent.policy_revision
        self.annotate_level_timer(world)
        self._sync_weapon_state_machine(world)
        if self.config.strategy.enemy_status_tracker_enabled:
            self.enemy_status.update(world)
        self._handle_verified_attack_outcome(world)
        if self.config.strategy.enemy_weapon_tracker_enabled:
            self.enemy_weapon_state.update(world)
        if self.config.strategy.fist_combo_enabled:
            self.fist_combo.update(world)
            # A mixed throw/melee hit may have started before fists were equipped. Seed the old
            # fist controller from the universal target status so the sequence continues at 1/3
            # or 2/3 instead of starting over.
            priority = self.enemy_status.priority_target(world) if self.config.strategy.enemy_status_tracker_enabled else None
            if priority is not None and self._effective_combat_weapon(world) == WeaponKind.FIST:
                record = self.enemy_status.get(int(priority.track_id))
                if record is not None and record.combo_active:
                    self.fist_combo.seed_confirmed_hits(priority, record.combo_hits, world.timestamp)
            self.fist_combo.annotate(world)
        self.tactical_planner.update(world)
        self._update_dodge_outcome(world)
        interaction_result = self.bullet_interaction.observe_outcome(world)
        if interaction_result is not None:
            if interaction_result.startswith("success:"):
                self.stats.bullet_interaction_successes += 1
                mode = interaction_result.split(":", 1)[1]
                if mode == BulletInteractionMode.SLICE.value:
                    self.stats.bullet_slices += 1
                elif mode == BulletInteractionMode.PARRY.value:
                    self.stats.bullet_parries += 1
                else:
                    self.stats.cover_uses += 1
            elif interaction_result.startswith("failed:"):
                self.stats.bullet_interaction_failures += 1
        self._last_crosshair_state = world.crosshair_state
        self._last_crosshair_angle = float(world.crosshair_orientation_degrees)
        self._last_crosshair_confidence = float(world.crosshair_confidence)
        self._sync_observed_counter(world)
        if world.transition_state in {"glitch", "classifying"}:
            # Death and successful level changes share the same glitch. Freeze all controls until
            # post-transition vision decides which outcome actually happened. Pending attacks are
            # preserved and are not incorrectly scored as misses during the visual interruption.
            self.state = BrainState.WAITING
            return ActionPlan(
                BrainState.WAITING,
                f"transition {world.transition_state}: glitch {world.transition_glitch_confidence:.2f}, "
                f"old-scene similarity {world.transition_scene_similarity:.2f}; controls frozen",
            )
        self._evaluate_pending(world)
        if self._recent_attack_for_reward is not None and world.timestamp - self._recent_attack_for_reward.timestamp > 3.0:
            self._recent_attack_for_reward = None
        now = world.timestamp

        completion_threshold = float(self.config.vision.level_complete_template_threshold)
        death_threshold = float(self.config.vision.death_template_threshold)
        if world.level_complete_confidence < completion_threshold * 0.45:
            self._completion_clear_frames += 1
            if self._completion_clear_frames >= 3:
                self._completion_latched = False
        else:
            self._completion_clear_frames = 0
        if world.death_confidence < death_threshold * 0.45:
            self._death_clear_frames += 1
            if self._death_clear_frames >= 3:
                self._death_latched = False
        else:
            self._death_clear_frames = 0

        if world.level_complete_confidence >= completion_threshold:
            if not self._completion_latched:
                self._completion_latched = True
                self._last_level_complete = now
                self.fist_combo.reset("level_complete", now)
                self.enemy_status.reset_episode("level_complete", now)
                self.enemy_weapon_state.reset_episode("level_complete", now)
                self.bullet_interaction.reset_episode("level_complete", now)
                self.fist_combo.annotate(world)
                self.stats.level_completions += 1
                self.stats.episodes += 1
                safe_elapsed = max(0.05, now - float(self._level_attempt_started_at))
                active_elapsed = self.active_game_time.terminal("level_complete", world)
                speed_bonus, speed_info = (
                    self.safe_speed.completion_bonus(safe_elapsed, active_elapsed)
                    if self.config.learning.safe_speed_enabled else (0.0, {})
                )
                self.active_game_time.reset_episode("level_complete", level_id=world.level_identity_id)
                self._level_attempt_started_at = now
                self._level_timeout_latched = False
                self._last_meaningful_progress_at = now
                self._consecutive_scan_actions = 0
                self._scan_arc_px = 0
                self._anti_idle_escape_until = -1e9
                self._reset_uncertain_target()
                reward = float(self.config.learning.level_complete_reward) + float(speed_bonus)
                if self.config.learning.rl_enabled:
                    self.rl_agent.annotate_terminal_times(safe_elapsed, active_elapsed)
                    self.rl_agent.terminal(
                        reward, reason="level_complete",
                        kills=self.stats.confirmed_kill_events, deaths=0, completions=1,
                    )
                    self.stats.total_reward = self.rl_agent.total_reward
                    self.stats.last_reward = reward
                    self.stats.attempt_iteration = self.rl_agent.policy_revision
                self.state = BrainState.LEVEL_COMPLETE
                record_text = " NEW SAFE RECORD" if bool(speed_info.get("new_record", False)) else ""
                return ActionPlan(BrainState.LEVEL_COMPLETE,
                    f"safe level complete in {safe_elapsed:.2f}s wall / {active_elapsed:.2f}s active; "
                    f"reward +{reward:.1f}; speed bonus +{speed_bonus:.1f}{record_text}")
            self.state = BrainState.LEVEL_COMPLETE
            return ActionPlan(BrainState.LEVEL_COMPLETE, "level-complete screen remains visible; reward already recorded")

        if world.death_confidence >= death_threshold and now < self._expected_non_death_restart_until:
            # A timeout/no-enemy restart intentionally causes the same CRT effect. It was already
            # penalized under its own reason and must not be counted as an additional death.
            self.state = BrainState.RESTARTING
            return ActionPlan(BrainState.RESTARTING, "expected restart CRT; death penalty suppressed")

        if world.death_confidence >= death_threshold:
            first_detection = not self._death_latched
            if first_detection:
                self._death_latched = True
                self.fist_combo.reset("death", now)
                self.enemy_status.reset_episode("death", now)
                self.enemy_weapon_state.reset_episode("death", now)
                self.bullet_interaction.reset_episode("death", now)
                self.fist_combo.annotate(world)
                self.stats.deaths += 1
                self.stats.failed_attempts += 1
                attempt_kills = self._reset_attempt_counters()
                active_elapsed = self.active_game_time.terminal("death", world)
                if self.config.learning.safe_speed_enabled:
                    self.safe_speed.record_failure(
                        "death", max(0.0, now - float(self._level_attempt_started_at)), active_elapsed
                    )
                self.active_game_time.reset_episode("death", level_id=world.level_identity_id)
                self.attempt_clock.reset("death")
                crt_autorestart = world.transition_state == "death"
                self._level_attempt_started_at = now if crt_autorestart else now + max(0.0, self.config.strategy.restart_wait_ms / 1000.0)
                self._level_timeout_latched = False
                self._last_meaningful_progress_at = now
                self._consecutive_scan_actions = 0
                self._scan_arc_px = 0
                self._anti_idle_escape_until = -1e9
                self._reset_uncertain_target()
                self.consecutive_misses = 0
                self._set_held_weapon(WeaponKind.FIST)
                self._clear_pickup_lock()
                if self.config.learning.enabled:
                    pending = self.pending_attack or self._recent_attack_for_reward
                    self.learner.update(self.config.learning.death_reward, pending.arm_index if pending else None)
                    if pending is not None and self.config.learning.contextual_enabled:
                        self.contextual_learner.update(
                            pending.context_key, pending.context_profile_index, self.config.learning.death_reward
                        )
                if self.config.learning.rl_enabled:
                    reward = float(self.config.learning.death_reward)
                    self.rl_agent.annotate_terminal_times(
                        max(0.0, now - float(self._level_attempt_started_at)), active_elapsed
                    )
                    self.rl_agent.terminal(
                        reward, reason="death",
                        kills=attempt_kills, deaths=1, completions=0,
                    )
                    self.stats.episodes += 1
                    self.stats.last_reward = reward
                    self.stats.total_reward = self.rl_agent.total_reward
                    self.stats.attempt_iteration = self.rl_agent.policy_revision
                self.pending_attack = None
                self._recent_attack_for_reward = None
                self._reset_live_confirmation()
            self.state = BrainState.RESTARTING
            if world.transition_state == "death":
                # The CRT detector fires only after the scanline transition clears, which means
                # SUPERHOT has already reloaded the same level. Pressing R here would restart twice.
                return ActionPlan(
                    BrainState.RESTARTING,
                    f"CRT death/autorestart confirmed ({world.death_confidence:.3f}); "
                    + (f"penalty {self.config.learning.death_reward:.1f} recorded" if first_detection else "already recorded"),
                    sleep_after_ms=180,
                )
            if now - self.last_restart >= 2.0:
                self.last_restart = now
                taps = max(1, int(self.config.strategy.full_restart_taps if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS else 1))
                return ActionPlan(
                    BrainState.RESTARTING,
                    f"death detected ({world.death_confidence:.2f}); " + ("penalty recorded; " if first_detection else "") + "pressing R",
                    key_taps=[self.config.controls.restart] * taps,
                    sleep_after_ms=self.config.strategy.restart_wait_ms,
                )
            return ActionPlan(BrainState.RESTARTING, "death screen still visible; waiting before R retry")

        if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
            # A timeout restart is a terminal learning event, not a normal navigation action.
            # The first trigger applies one strong penalty; retries only hold R again if needed.
            if self._level_timeout_latched:
                if now >= self._level_timeout_release_at:
                    self._level_timeout_latched = False
                    self._level_attempt_started_at = now
                else:
                    retry = max(0.8, float(self.config.strategy.full_timeout_restart_retry_seconds))
                    if now - self._last_timeout_restart >= retry:
                        self._last_timeout_restart = now
                        return ActionPlan(
                            BrainState.RESTARTING,
                            "level timeout restart pending; holding R again",
                            key_pulses=[KeyPulse(
                                self.config.controls.restart,
                                max(300, int(self.config.strategy.full_timeout_restart_hold_ms)),
                            )],
                            sleep_after_ms=self.config.strategy.restart_wait_ms,
                        )
                    return ActionPlan(BrainState.RESTARTING, "level timeout restart settling; controls frozen")

            timeout_s = max(1.0, float(self.attempt_clock.duration_seconds))
            level_elapsed = self.attempt_clock.elapsed()
            if self.attempt_clock.expired():
                self._level_timeout_latched = True
                self._level_timeout_release_at = now + max(
                    2.4,
                    self.config.strategy.restart_wait_ms / 1000.0 + 1.4,
                )
                self._last_timeout_restart = now
                self._expected_non_death_restart_until = now + 8.0
                # Zero is its own independent reset event; policy revision is updated only after learning.
                active_elapsed = self.active_game_time.terminal("level_timeout", world)
                if self.config.learning.safe_speed_enabled:
                    self.safe_speed.record_failure(
                        "level_timeout", max(0.0, now - float(self._level_attempt_started_at)), active_elapsed
                    )
                self.active_game_time.reset_episode("level_timeout", level_id=world.level_identity_id)
                self.attempt_clock.reset("timer_zero")
                self.fist_combo.reset("level_timeout", now)
                self.enemy_status.reset_episode("level_timeout", now)
                self.enemy_weapon_state.reset_episode("level_timeout", now)
                self.bullet_interaction.reset_episode("level_timeout", now)
                self.fist_combo.annotate(world)
                self.stats.timeouts += 1
                self.stats.failed_attempts += 1
                self.stats.episodes += 1
                attempt_kills = self._reset_attempt_counters()
                self.pending_attack = None
                self._recent_attack_for_reward = None
                self._clear_pickup_lock()
                self._set_held_weapon(WeaponKind.FIST)
                self._last_meaningful_progress_at = now
                self._consecutive_scan_actions = 0
                self._scan_arc_px = 0
                self._anti_idle_escape_until = -1e9
                self._reset_uncertain_target()
                self._reset_live_confirmation()
                penalty = float(self.config.learning.level_timeout_penalty)
                if self.config.learning.rl_enabled:
                    self.rl_agent.annotate_terminal_times(
                        max(0.0, now - float(self._level_attempt_started_at)), active_elapsed
                    )
                    self.rl_agent.terminal(
                        penalty, reason="level_timeout",
                        kills=attempt_kills, deaths=0, completions=0,
                    )
                    self.stats.total_reward = self.rl_agent.total_reward
                    self.stats.attempt_iteration = self.rl_agent.policy_revision
                self.stats.last_reward = penalty
                self.state = BrainState.RESTARTING
                return ActionPlan(
                    BrainState.RESTARTING,
                    f"level not completed in {level_elapsed:.1f}s; timeout penalty {penalty:.1f}; holding R",
                    key_pulses=[KeyPulse(
                        self.config.controls.restart,
                        max(300, int(self.config.strategy.full_timeout_restart_hold_ms)),
                    )],
                    sleep_after_ms=self.config.strategy.restart_wait_ms,
                )

            # TIME MOVES is a route-level command, not a single 520 ms tap. Latch a short
            # traversal intent so false floor items and weak horizon correlations cannot take over
            # on the next frame. A real enemy or dangerous projectile cancels it immediately.
            hint_threshold = float(self.config.vision.movement_hint_threshold)
            if world.movement_hint_confidence >= hint_threshold:
                self._last_movement_hint_action = now
                self._tutorial_route_started_at = now if now >= self._tutorial_route_until else self._tutorial_route_started_at
                self._tutorial_route_until = max(
                    self._tutorial_route_until,
                    now + max(1.5, float(self.config.strategy.full_movement_hint_route_seconds)),
                )
                self._clear_pickup_lock()
                self._visual_horizon_suppressed_until = max(self._visual_horizon_suppressed_until, self._tutorial_route_until)

            tutorial_route_active = now < self._tutorial_route_until
            route_threat = any(
                threat.threat >= float(self.config.strategy.full_dodge_emergency_threat)
                for threat in world.threats
            )
            if tutorial_route_active and (world.enemies or route_threat):
                self._tutorial_route_until = -1e9
                tutorial_route_active = False
            if tutorial_route_active:
                self._full_last_nav_action = "move_forward"
                self.state = BrainState.ADVANCING
                pulse_ms = max(320, int(self.config.strategy.full_movement_hint_route_pulse_ms))
                blocked = (
                    world.wall_ahead_score >= min(0.82, float(self.config.strategy.full_wall_score_threshold) + 0.07)
                    or world.open_center_score + 0.08 < max(world.open_left_score, world.open_right_score)
                )
                if blocked:
                    go_right = world.open_right_score >= world.open_left_score
                    self._tutorial_route_turn_direction = 1 if go_right else -1
                    side_key = self.config.controls.right if go_right else self.config.controls.left
                    return ActionPlan(
                        BrainState.ADVANCING,
                        f"tutorial traversal latched; route around {'right' if go_right else 'left'} opening",
                        mouse_dx=self._tutorial_route_turn_direction * max(80, int(self.config.strategy.full_movement_hint_turn_px)),
                        key_pulses=[
                            KeyPulse(self.config.controls.forward, pulse_ms),
                            KeyPulse(side_key, min(pulse_ms, 520)),
                        ],
                    )
                return ActionPlan(
                    BrainState.ADVANCING,
                    f"tutorial traversal latched until {self._tutorial_route_until - now:.1f}s; hold W",
                    key_pulses=[KeyPulse(self.config.controls.forward, pulse_ms)],
                )

            self._sync_visual_weapon(world)

        target = self._choose_target(world)
        if self.config.strategy.fist_combo_enabled and self.fist_combo.state.active and self._effective_combat_weapon(world) == WeaponKind.FIST:
            target = self.fist_combo.reacquire(world, target)
            self.fist_combo.annotate(world)

        # The user's English Steam tutorial explicitly displays THROW YOUR GUN after the shot.
        # This is authoritative game state and must outrank pickup learning, reload heuristics and
        # the guessed magazine counter. In the supplied run the old bot ignored it for 30+ seconds.
        tutorial_throw_cue = max(
            float(world.tutorial_throw_confidence),
            float(world.tutorial_missed_confidence),
        )
        if (
            self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
            and tutorial_throw_cue >= 0.75
            and now - self._last_tutorial_throw_at >= 0.90
            and (
                self.held_weapon in {WeaponKind.FIREARM, WeaponKind.EMPTY_FIREARM}
                or world.held_weapon_kind == WeaponKind.FIREARM.value
            )
        ):
            self._last_tutorial_throw_at = now
            self.pending_attack = None
            self._recent_attack_for_reward = None
            if target is not None:
                self._set_held_weapon(WeaponKind.EMPTY_FIREARM, 1.0, self.held_weapon_variant, self.held_weapon_variant_confidence)
                plan = self._attack_plan(target, world, prompt_locked=False, action_kind="throw")
                cue_name = "THROW YOUR GUN" if world.tutorial_throw_confidence >= world.tutorial_missed_confidence else "YOU MISSED -> THROW"
                plan.reason = f"tutorial {cue_name} {tutorial_throw_cue:.2f}; " + plan.reason
                return plan
            # The overlay can briefly cover the target detector. Throw straight ahead rather than
            # losing the tutorial timing window; the next frame will visually confirm the result.
            self.stats.attacks += 1
            self.stats.throws += 1
            self._visual_weapon_lockout_until = now + 0.90
            self._set_held_weapon(WeaponKind.FIST)
            self.state = BrainState.ATTACKING
            return ActionPlan(
                BrainState.ATTACKING,
                f"tutorial {'THROW YOUR GUN' if world.tutorial_throw_confidence >= world.tutorial_missed_confidence else 'YOU MISSED -> THROW'} {tutorial_throw_cue:.2f}; target hidden by overlay",
                right_click=True,
            )

        credible_threats = self._credible_threats(world) if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS else list(world.threats)
        if (
            self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
            and world.projectile_imminent
            and world.projectile_prediction_confidence >= float(self.config.strategy.combat_dodge_override_min_confidence)
            and credible_threats
            and now - self.last_dodge >= min(0.12, self.config.strategy.dodge_cooldown_ms / 1000.0)
        ):
            imminent_threat = min(credible_threats, key=lambda b: getattr(b, "time_to_impact", 99.0))
            interaction = self._bullet_interaction_plan(world, imminent_threat)
            if interaction is not None:
                return interaction
            self._reset_live_confirmation()
            return self._dodge_plan(world, imminent_threat)
        if (
            credible_threats
            and not (self.config.strategy.mode == BotMode.CORNER_KATANA and self.config.strategy.corner_disable_dodge)
            and now - self.last_dodge >= self.config.strategy.dodge_cooldown_ms / 1000.0
        ):
            top_threat = credible_threats[0]
            firearm_engagement = (
                self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
                and bool(self.config.strategy.full_dodge_firearm_combat_override)
                and self.held_weapon == WeaponKind.FIREARM
                and target is not None
                and target.live_probability >= float(self.config.strategy.full_enemy_visual_lock_probability)
            )
            emergency = top_threat.threat >= float(self.config.strategy.full_dodge_emergency_threat)
            dodge_budget_exhausted = (
                target is not None
                and self._consecutive_dodges >= max(1, int(self.config.strategy.full_dodge_max_consecutive))
            )
            if emergency or (not firearm_engagement and not dodge_budget_exhausted):
                interaction = self._bullet_interaction_plan(world, top_threat)
                if interaction is not None:
                    return interaction
                self._reset_live_confirmation()
                return self._dodge_plan(world, top_threat)

        prompt_visible = world.hotswitch_prompt_score >= self.config.vision.hotswitch_prompt_threshold

        # Weapon acquisition is atomic in full autonomous mode. A distant Red Dude entering the
        # camera no longer cancels a nearly completed pickup. Bullets already pre-empted this block,
        # and a genuinely close enemy may still interrupt for survival.
        if (
            self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
            and self.config.strategy.full_allow_pickup
            and self.config.strategy.full_weapon_pickup_priority
            and self.held_weapon in {WeaponKind.FIST, WeaponKind.EMPTY_FIREARM}
            and not self.fist_combo.state.active
            and (world.items or self.pickup_committed)
            and not (
                self.held_weapon == WeaponKind.EMPTY_FIREARM
                and target is not None
                and target.h / max(1.0, world.frame_height) >= float(self.config.strategy.full_throw_min_height_fraction)
            )
        ):
            immediate_enemy = False
            if target is not None:
                hfrac = target.h / max(1.0, world.frame_height)
                immediate_enemy = (
                    hfrac >= float(self.config.strategy.full_pickup_interrupt_enemy_height_fraction)
                    or (
                        target.live_probability >= 0.94
                        and math.dist(target.aim_point, world.center)
                        <= math.hypot(world.frame_width, world.frame_height) * 0.11
                    )
                )
            if not immediate_enemy:
                pickup = self._pickup_plan(world)
                if pickup is not None:
                    self._consecutive_dodges = 0
                    pickup.reason = "committed weapon acquisition • " + pickup.reason
                    return pickup

        if self._prompt_rearm_required:
            waited = max(0.0, now - self._prompt_rearm_started_at)
            timeout_s = max(0.8, int(self.config.strategy.prompt_rearm_timeout_ms) / 1000.0)
            strong_live_survivor = (
                self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
                and target is not None
                and target.live_probability >= 0.88
                and target.track_age >= 4
                and target.fragmentation <= 0.28
                and waited >= max(0.75, self.config.strategy.post_attack_corpse_guard_ms / 1000.0)
            )
            if prompt_visible:
                self._prompt_clear_frames = 0
            else:
                self._prompt_clear_frames += 1
            clear_by_frames = self._prompt_clear_frames >= max(2, int(self.config.strategy.prompt_rearm_clear_frames))
            clear_by_timeout = waited >= timeout_s
            fist_combo_survivor = bool(
                self.config.strategy.fist_combo_enabled
                and self.fist_combo.state.active
                and target is not None
                and self.fist_combo.reacquire(world, target, mutate=False) is not None
            )
            if clear_by_frames or clear_by_timeout or strong_live_survivor or fist_combo_survivor:
                self._prompt_rearm_required = False
                self._prompt_clear_frames = 0
                self._prompt_rearm_started_at = -1e9
            if self._prompt_rearm_required and target is not None:
                self._reset_live_confirmation()
                self.state = BrainState.WAITING
                return ActionPlan(
                    BrainState.WAITING,
                    f"post-hit corpse guard: waiting for prompt clear or confirmed surviving LIVE target "
                    f"({self._prompt_clear_frames}/{self.config.strategy.prompt_rearm_clear_frames}, {waited:.1f}s)",
                    target=target.aim_point,
                )

        if target is not None:
            self.last_enemy_seen = now
            cx, cy = world.center
            tx, ty = target.aim_point
            error_x, error_y = tx - cx, ty - cy
            normal_tolerance = self.config.strategy.aim_tolerance_px
            prompt_locked = (
                self.config.strategy.attack_on_hotswitch_prompt
                and prompt_visible
                and abs(error_x) <= self.config.strategy.prompt_attack_tolerance_px
                and abs(error_y) <= self.config.strategy.prompt_attack_tolerance_px
            )
            # Full autonomous play cannot depend only on the close-range Hotswitch prompt: a
            # firearm target may need to be engaged before that prompt appears. A temporally stable,
            # high-probability LIVE track can therefore unlock aiming/attack in this mode. The
            # anatomical/fragmentation corpse gates in VisionEngine still run first.
            temporal_coherent_live = (
                target.track_age >= max(2, int(self.config.vision.temporal_live_min_age))
                and target.live_probability >= max(0.44, float(self.config.strategy.full_enemy_visual_lock_probability) - 0.10)
                and target.fragmentation <= 0.46
                and target.confidence >= 0.46
            )
            visual_locked = (
                self.config.strategy.mode == BotMode.FULL_AUTONOMOUS
                and target.confidence >= 0.44
                and target.fragmentation <= 0.56
                and (
                    target.live_probability >= float(self.config.strategy.full_enemy_visual_lock_probability)
                    or temporal_coherent_live
                )
            )
            attack_locked = prompt_locked or visual_locked
            if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
                self._consecutive_dodges = 0
                return self._full_combat_plan(
                    target,
                    world,
                    prompt_locked=prompt_locked,
                    attack_locked=attack_locked,
                )

            in_range = target.h / max(1.0, world.frame_height) >= self.config.strategy.katana_attack_min_height_fraction

            if not attack_locked and (abs(error_x) > normal_tolerance or abs(error_y) > normal_tolerance):
                self._no_prompt_target = None
                self._no_prompt_frames = 0
                self.state = BrainState.AIMING
                return self._aim_plan(target, world, "seeking Hotswitch confirmation")

            if self.config.strategy.require_hotswitch_prompt_for_attack and not attack_locked:
                if self._no_prompt_target is not None and math.dist(self._no_prompt_target, target.aim_point) < 90:
                    self._no_prompt_frames += 1
                else:
                    self._no_prompt_target = target.aim_point
                    self._no_prompt_frames = 1
                if self._no_prompt_frames >= max(2, int(self.config.strategy.no_prompt_reject_after_frames)):
                    self._block_target(target, world)
                    target = None
                else:
                    self.state = BrainState.WAITING
                    return ActionPlan(
                        BrainState.WAITING,
                        f"red silhouette centered, but no duplicated Hotswitch text ({self._no_prompt_frames}/"
                        f"{self.config.strategy.no_prompt_reject_after_frames}); not attacking",
                        target=target.aim_point,
                    )

            if target is not None:
                self._no_prompt_target = None
                self._no_prompt_frames = 0
                if not in_range and self.config.strategy.mode in (BotMode.SENTRY_KATANA, BotMode.CORNER_KATANA) and not attack_locked:
                    self._reset_live_confirmation()
                    self.state = BrainState.WAITING
                    return ActionPlan(
                        BrainState.WAITING,
                        f"candidate outside katana range ({target.h / world.frame_height:.2f})",
                        target=target.aim_point,
                    )

                target_height_fraction = target.h / max(1.0, world.frame_height)
                strong_prompt_lock = (
                    prompt_locked
                    and world.hotswitch_prompt_score >= self.config.strategy.prompt_fast_attack_score
                    and target_height_fraction >= self.config.strategy.prompt_fast_attack_min_height_fraction
                    and target.confidence >= self.config.strategy.prompt_fast_attack_min_confidence
                )
                required_frames = 1 if strong_prompt_lock else max(2, int(self.config.strategy.live_confirm_frames))
                if attack_locked:
                    confirmed_frames = self._confirm_live_target(target, world)
                    if confirmed_frames < required_frames:
                        self.state = BrainState.WAITING
                        return ActionPlan(
                            BrainState.WAITING,
                            f"live target verification {confirmed_frames}/{required_frames}; "
                            f"prompt={world.hotswitch_prompt_score:.2f}, visual={target.live_probability:.2f}, "
                            f"age={target.track_age}, fps={world.fps:.1f}; no swing yet",
                            target=target.aim_point,
                        )
                else:
                    self._reset_live_confirmation()

                cooldown = self.config.strategy.attack_cooldown_ms / 1000.0
                if self.pending_attack is None and now - self.last_attack >= cooldown:
                    return self._attack_plan(target, world, prompt_locked=prompt_locked)
                self.state = BrainState.RECOVERING
                return ActionPlan(
                    BrainState.RECOVERING,
                    "katana recovery; waiting for the in-game kill number",
                    target=target.aim_point,
                )

        # Text without a stable upright red silhouette is never enough to swing. Bright debris,
        # floor seams and a one-frame prompt remnant can otherwise make the katana hit corpses.
        if target is None:
            self._reset_live_confirmation()
            if prompt_visible and self.config.strategy.mode not in {BotMode.CORNER_KATANA, BotMode.FULL_AUTONOMOUS}:
                self.state = BrainState.WAITING
                return ActionPlan(
                    BrainState.WAITING,
                    "Hotswitch-like text detected, but no stable upright LIVE silhouette; not attacking",
                )

        if self.config.strategy.mode == BotMode.ADAPTIVE:
            policy = self.config.strategy.adaptive_weapon_policy.lower()
            likely_empty = (
                policy == "firearm" and self.shots_since_pickup >= self.config.strategy.firearm_magazine_guess
            ) or (policy == "auto" and self.consecutive_misses >= self.config.strategy.pickup_after_misses + 2)
            if likely_empty:
                self.shots_since_pickup = 0
                self.consecutive_misses = self.config.strategy.pickup_after_misses
                return ActionPlan(BrainState.PICKING_UP, "throwing likely empty weapon", right_click=True)

            if self.consecutive_misses >= self.config.strategy.pickup_after_misses:
                pickup = self._pickup_plan(world)
                if pickup:
                    return pickup

        idle_for = max(0.0, now - self.last_enemy_seen)
        if idle_for >= self.config.strategy.no_enemy_restart_seconds and self.config.strategy.no_enemy_restart_seconds > 0:
            self.last_enemy_seen = now
            self._expected_non_death_restart_until = now + 8.0
            self.state = BrainState.RESTARTING
            return ActionPlan(
                BrainState.RESTARTING,
                f"no LIVE enemy for {idle_for:.1f}s; restart",
                key_taps=[self.config.controls.restart],
                sleep_after_ms=self.config.strategy.restart_wait_ms,
            )

        self.state = BrainState.WAITING
        if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
            if not credible_threats:
                self._consecutive_dodges = max(0, self._consecutive_dodges - 1)
            return self._full_autonomous_plan(world)
        if self.config.strategy.mode == BotMode.CORNER_KATANA:
            if self.config.strategy.manual_jump_mode:
                return self._manual_jump_plan(world)
            return self._alignment_then_jump_plan(world)
        if self.config.strategy.mode == BotMode.SENTRY_KATANA:
            spawn = max(world.front_spawn_score, world.left_spawn_score)
            spawn_warning = spawn >= self.config.vision.spawn_red_fraction
            if spawn_warning:
                # Treat the pre-spawn red glow as activity: stop escalation and advance time only
                # in tiny steps so a newly materialized enemy is not allowed to walk through us.
                self.last_enemy_seen = now
                idle_for = 0.0
            stage, pulse_ms, interval_ms = self._smart_wall_schedule(idle_for, spawn_warning)
            interval = interval_ms / 1000.0
            if now - self.last_wall_pulse >= interval:
                self.last_wall_pulse = now
                self.state = BrainState.ADVANCING
                return ActionPlan(
                    BrainState.ADVANCING,
                    f"smart A+S {stage}: {pulse_ms} ms, check every {interval_ms} ms; idle {idle_for:.1f}s; debris {len(world.ignored_red)}",
                    combo_pulse_keys=self._pulse_keys(),
                    combo_pulse_ms=pulse_ms,
                )
            remaining_ms = max(0, int(round((interval - (now - self.last_wall_pulse)) * 1000.0)))
            return ActionPlan(
                BrainState.WAITING,
                f"smart A+S {stage}: vision pause {remaining_ms} ms; idle {idle_for:.1f}s",
            )

        return ActionPlan(
            BrainState.ADVANCING,
            "adaptive mode: advancing time",
            key_pulses=[KeyPulse(self.config.controls.pulse_key, self.config.strategy.wall_pulse_ms)],
        )
