from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


@dataclass(slots=True)
class RectN:
    """Rectangle in normalized 0..1 coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def normalized(self) -> "RectN":
        x1, x2 = sorted((max(0.0, min(1.0, self.x1)), max(0.0, min(1.0, self.x2))))
        y1, y2 = sorted((max(0.0, min(1.0, self.y1)), max(0.0, min(1.0, self.y2))))
        return RectN(x1, y1, x2, y2)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        r = self.normalized()
        return (
            int(round(r.x1 * width)),
            int(round(r.y1 * height)),
            int(round(r.x2 * width)),
            int(round(r.y2 * height)),
        )

    @classmethod
    def from_iterable(cls, values: Iterable[float]) -> "RectN":
        x1, y1, x2, y2 = list(values)
        return cls(float(x1), float(y1), float(x2), float(y2))

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def contains(self, point: tuple[float, float], width: int, height: int) -> bool:
        x1, y1, x2, y2 = self.to_pixels(width, height)
        x, y = point
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass(slots=True)
class Blob:
    x: int
    y: int
    w: int
    h: int
    area: float
    confidence: float = 1.0
    zone: str = "arena"
    aim_x: float | None = None
    aim_y: float | None = None
    feature_vector: tuple[float, ...] = field(default_factory=tuple)
    live_probability: float = 0.0
    track_age: int = 0
    motion_score: float = 0.0
    fragmentation: float = 0.0
    item_kind: str = "unknown"
    item_kind_confidence: float = 0.0
    track_id: int = 0
    missed_frames: int = 0
    stable_score: float = 0.0
    threat_score: float = 0.0
    # v3.4 reference-pack refinements. Broad item_kind remains the safety contract; these fields
    # carry optional tactical identity without breaking older constructors or trackers.
    item_variant: str = "unknown"
    item_variant_confidence: float = 0.0
    enemy_weapon_variant: str = "unknown"
    enemy_weapon_confidence: float = 0.0
    # v4.8 universal enemy-status tracker. These values are attached to the stable red track and
    # survive short knockback occlusion/re-identification.
    enemy_status: str = "unknown"
    enemy_status_confidence: float = 0.0
    enemy_stunned: bool = False
    enemy_disarmed: bool = False
    enemy_recovery_probability: float = 0.0
    enemy_mixed_hits: int = 0
    enemy_combo_hits: int = 0
    enemy_combo_required_hits: int = 3
    enemy_combo_seconds_left: float = 0.0
    enemy_last_damage_source: str = "none"
    # v4.9 enemy-held weapon perception and temporal state. Raw visual hints are produced by
    # VisionEngine; stable state is attached by EnemyWeaponStateTracker.
    enemy_weapon_visual_state: str = "unknown"
    enemy_weapon_state_confidence: float = 0.0
    enemy_aiming_score: float = 0.0
    enemy_firing_score: float = 0.0
    enemy_weapon_dark_fraction: float = 0.0
    enemy_weapon_state: str = "unknown"
    enemy_weapon_ready_in_seconds: float = 0.0
    enemy_weapon_aiming: bool = False
    enemy_weapon_firing: bool = False
    enemy_weapon_reloading: bool = False
    enemy_weapon_running_to_item: bool = False
    enemy_weapon_target_item_id: int = 0
    enemy_weapon_shots_observed: int = 0

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    @property
    def aim_point(self) -> tuple[float, float]:
        if self.aim_x is None or self.aim_y is None:
            return self.center
        return self.aim_x, self.aim_y

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


@dataclass(slots=True)
class BulletTrack:
    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    age: int
    threat: float
    source: str = "motion"
    visual_confidence: float = 0.0
    trail_length: float = 0.0
    # v4.5 asynchronous projectile prediction. Values are conservative and may remain unknown.
    time_to_impact: float = 99.0
    closest_approach_px: float = 99999.0
    recommended_dodge: str = "unknown"  # left | right | back | jump | unknown
    trajectory_confidence: float = 0.0
    # v5.1 predicted interaction point near the player's plane. This is used by the
    # Bullet Interaction Planner for katana slice and melee parry alignment.
    intercept_x: float = 0.0
    intercept_y: float = 0.0

    @property
    def point(self) -> tuple[float, float]:
        return self.x, self.y




@dataclass(slots=True)
class AudioState:
    enabled: bool = False
    device_name: str = "—"
    rms: float = 0.0
    peak: float = 0.0
    onset: float = 0.0
    low_energy: float = 0.0
    mid_energy: float = 0.0
    high_energy: float = 0.0
    spectral_centroid: float = 0.0
    event: str = "none"
    event_confidence: float = 0.0
    gunshot_score: float = 0.0
    impact_score: float = 0.0
    death_score: float = 0.0
    completion_score: float = 0.0
    status: str = "audio disabled"

@dataclass(slots=True)
class WorldState:
    timestamp: float
    frame_width: int
    frame_height: int
    enemies: list[Blob] = field(default_factory=list)
    ignored_red: list[Blob] = field(default_factory=list)
    bullets: list[BulletTrack] = field(default_factory=list)
    items: list[Blob] = field(default_factory=list)
    front_spawn_score: float = 0.0
    left_spawn_score: float = 0.0
    death_confidence: float = 0.0
    red_fraction: float = 0.0
    motion_fraction: float = 0.0
    fps: float = 0.0
    hotswitch_prompt_score: float = 0.0
    observed_kills: int | None = None
    kill_counter_confidence: float = 0.0
    position_reference_ready: bool = False
    position_edge_x: float | None = None
    position_home_edge_x: float | None = None
    position_seam_y: float | None = None
    position_home_seam_y: float | None = None
    position_edge_confidence: float = 0.0
    position_similarity: float = 0.0
    combat_reference_ready: bool = False
    combat_edge_x: float | None = None
    combat_home_edge_x: float | None = None
    combat_seam_y: float | None = None
    combat_home_seam_y: float | None = None
    combat_edge_confidence: float = 0.0
    combat_similarity: float = 0.0
    audio: AudioState = field(default_factory=AudioState)
    death_text_confidence: float = 0.0
    death_restart_banner_confidence: float = 0.0
    level_complete_confidence: float = 0.0
    scene_change_score: float = 0.0
    # SUPERHOT uses the same horizontal CRT/glitch transition for death and level clear.
    # Vision first detects the transition, then compares the stable scene that follows with
    # a memory bank from the current level. Values: none | glitch | classifying | death | complete.
    transition_state: str = "none"
    transition_glitch_confidence: float = 0.0
    transition_scene_similarity: float = 0.0
    # Independent high-frequency death watchdog telemetry.
    death_watchdog_state: str = "idle"
    death_watchdog_confidence: float = 0.0
    death_watchdog_fps: float = 0.0
    death_watchdog_event_id: str = ""
    # Independent anti-stuck telemetry. The watchdog uses its own capture loop and can recover
    # from physical walls, pickup/aim loops and repeated scan cycles.
    anti_stuck_state: str = "normal"
    anti_stuck_kind: str = "none"
    anti_stuck_stage: int = 0
    anti_stuck_confidence: float = 0.0
    anti_stuck_seconds: float = 0.0
    anti_stuck_progress_score: float = 0.0
    anti_stuck_fps: float = 0.0
    anti_stuck_event_id: str = ""
    # Large Russian tutorial overlay: "ВРЕМЯ ДВИЖЕТСЯ ТОЛЬКО ВМЕСТЕ С ТОБОЙ".
    # It is not a death screen; it means the player has remained almost motionless.
    movement_hint_confidence: float = 0.0
    # English tutorial overlays observed in the user's Steam build. "THROW YOUR GUN" is an
    # authoritative action command; "YOU MISSED" is an immediate failed-attempt outcome.
    tutorial_throw_confidence: float = 0.0
    tutorial_missed_confidence: float = 0.0
    # First-person weapon held by the player, inferred from the black silhouette in the
    # lower-right part of the frame. "unknown" means vision is not confident enough.
    held_weapon_kind: str = "unknown"
    held_weapon_confidence: float = 0.0
    # More specific first-person weapon identity. Geometry is conservative: when vision cannot
    # distinguish pistol/shotgun/rifle or bat/katana, the value remains an unknown subtype and
    # dry-fire / break feedback stays authoritative.
    held_weapon_variant: str = "unknown"
    held_weapon_variant_confidence: float = 0.0
    # v4.6 independent temporal held-weapon watchdog telemetry. The stable kind above is the
    # watchdog output when the asynchronous pipeline is enabled; raw fields preserve diagnostics.
    held_watchdog_state: str = "initializing"
    held_watchdog_presence: str = "unknown"
    held_watchdog_confidence: float = 0.0
    held_watchdog_stable_for_seconds: float = 0.0
    held_watchdog_raw_kind: str = "unknown"
    held_watchdog_raw_variant: str = "unknown"
    held_watchdog_raw_confidence: float = 0.0
    held_watchdog_last_action: str = "none"
    # v4.6.1 deterministic three-punch controller telemetry. A combo remains attached to one
    # red track through stagger/knockback and may reacquire a nearby replacement track.
    fist_combo_state: str = "idle"
    fist_combo_target_id: int = 0
    fist_combo_hits: int = 0
    fist_combo_attempts: int = 0
    fist_combo_required_hits: int = 3
    fist_combo_seconds_left: float = 0.0
    # v4.8 universal Enemy Status Tracker aggregate telemetry. Per-enemy values live on Blob.
    enemy_status_target_id: int = 0
    enemy_status_state: str = "unknown"
    enemy_status_confidence: float = 0.0
    enemy_status_combo_hits: int = 0
    enemy_status_combo_required_hits: int = 3
    enemy_status_combo_seconds_left: float = 0.0
    enemy_status_disarmed: bool = False
    enemy_status_recovery_probability: float = 0.0
    enemy_status_last_damage_source: str = "none"
    enemy_status_learned_stun_seconds: float = 0.0
    enemy_status_active_stuns: int = 0
    enemy_status_event_id: str = ""
    # v4.9 aggregate Enemy Weapon State Tracker telemetry. Per-enemy values live on Blob.
    enemy_weapon_target_id: int = 0
    enemy_weapon_state: str = "unknown"
    enemy_weapon_variant: str = "unknown"
    enemy_weapon_state_confidence: float = 0.0
    enemy_weapon_ready_in_seconds: float = 0.0
    enemy_weapon_aiming_score: float = 0.0
    enemy_weapon_firing_score: float = 0.0
    enemy_weapon_target_item_id: int = 0
    enemy_weapon_shots_observed: int = 0
    enemy_weapon_armed_count: int = 0
    enemy_weapon_aiming_count: int = 0
    enemy_weapon_event_id: str = ""
    # SUPERHOT rotates the four-part crosshair while the current weapon is cycling. A near-axis
    # plus means READY; a visibly rotated crosshair means RELOADING / COOLDOWN.
    crosshair_state: str = "unknown"  # unknown | ready | reloading
    crosshair_orientation_degrees: float = 0.0
    crosshair_confidence: float = 0.0
    # Persistent world model / navigation perception. Remembered objects are never attacked
    # directly; they only preserve intent across brief occlusion and guide reacquisition.
    remembered_enemies: list[Blob] = field(default_factory=list)
    remembered_items: list[Blob] = field(default_factory=list)
    visual_pitch_error_px: float = 0.0
    visual_horizon_confidence: float = 0.0
    forward_progress_score: float = 0.0
    wall_ahead_score: float = 0.0
    open_left_score: float = 0.0
    open_center_score: float = 0.0
    open_right_score: float = 0.0
    scene_novelty_score: float = 0.0
    navigation_confidence: float = 0.0
    # Level-attempt watchdog context. The timer is written by BotBrain before the policy sees
    # the world, so both deterministic navigation and self-learning know how much of the 2:30
    # budget remains instead of discovering the deadline only at the terminal restart.
    level_elapsed_seconds: float = 0.0
    level_remaining_seconds: float = 0.0
    level_timeout_fraction: float = 0.0
    level_urgency: float = 0.0
    idle_seconds: float = 0.0
    scan_streak: int = 0
    # v4.5 safety-first speed objective telemetry.
    safe_speed_elapsed_seconds: float = 0.0
    safe_speed_target_seconds: float = 150.0
    safe_speed_pace: float = 0.0
    safe_speed_urgency: float = 0.0
    safe_speed_risk_budget: float = 0.0
    safe_speed_best_seconds: float = 0.0
    # v5.3 separate estimate of SUPERHOT's action-driven internal time. Wall-clock time remains
    # available above; these fields expose how much game-world time the bot likely advanced.
    active_game_elapsed_seconds: float = 0.0
    active_game_delta_seconds: float = 0.0
    active_game_target_seconds: float = 90.0
    active_game_pace: float = 0.0
    active_game_activity_rate: float = 0.0
    active_game_command_rate: float = 0.0
    active_game_visual_rate: float = 0.0
    active_game_best_seconds: float = 0.0
    active_game_source: str = "idle"
    # v4.5 latency-critical asynchronous combat pipeline telemetry.
    combat_pipeline_capture_fps: float = 0.0
    combat_pipeline_weapon_fps: float = 0.0
    combat_pipeline_enemy_fps: float = 0.0
    combat_pipeline_projectile_fps: float = 0.0
    combat_pipeline_age_ms: float = 0.0
    projectile_imminent: bool = False
    projectile_time_to_impact: float = 99.0
    projectile_dodge_direction: str = "unknown"
    projectile_prediction_confidence: float = 0.0
    # Explicit weapon state machine.
    weapon_state: str = "fists"
    weapon_ammo_min: int = 0
    weapon_ammo_max: int = 0
    weapon_melee_uses: int = 0
    weapon_attack_ready: bool = True
    # v5.0 variant-specific weapon profile telemetry.
    weapon_profile: str = "fists"
    weapon_special_action: str = "none"
    weapon_pellets_per_shot: int = 1
    weapon_spread_degrees: float = 0.0
    weapon_burst_size: int = 1
    weapon_burst_remaining: int = 0
    weapon_burst_seconds_left: float = 0.0
    weapon_can_slice_bullets: bool = False
    weapon_melee_lethal: bool = False
    weapon_throw_lethal: bool = False
    weapon_can_hit_multiple: bool = False
    # v5.1 scene-cover and projectile-interaction telemetry.
    cover_left_score: float = 0.0
    cover_center_score: float = 0.0
    cover_right_score: float = 0.0
    bullet_interaction_mode: str = "none"
    bullet_interaction_confidence: float = 0.0
    bullet_interaction_target_id: int = 0
    bullet_interaction_tti_seconds: float = 99.0
    bullet_interaction_intercept_x: float = 0.0
    bullet_interaction_intercept_y: float = 0.0
    bullet_interaction_cover_score: float = 0.0
    bullet_interaction_last_result: str = "none"
    # Consequence of the most recently verified attack.
    last_attack_outcome: str = "none"
    last_attack_outcome_confidence: float = 0.0
    # Lightweight topological map.
    local_map_node_id: int = 0
    local_map_confidence: float = 0.0
    local_map_preferred_action: str = "unknown"
    local_map_death_risk: float = 0.0
    local_map_dead_end_score: float = 0.0
    local_map_known_weapon: bool = False
    # v5.2 stable level identity and per-level successful-route memory.
    level_identity_id: str = "unknown"
    level_identity_confidence: float = 0.0
    level_identity_source: str = "unknown"
    level_identity_candidate: str = "unknown"
    level_identity_candidate_confidence: float = 0.0
    level_identity_scene_similarity: float = 0.0
    level_identity_stable_for_seconds: float = 0.0
    level_identity_transition_pending: bool = False
    level_identity_expected_next: str = "unknown"
    level_route_level_id: str = "UNIDENTIFIED"
    level_route_confidence: float = 0.0
    level_route_next_action: str = "unknown"
    level_route_following_best: bool = False
    level_route_best_safe_seconds: float = 0.0
    level_route_best_active_seconds: float = 0.0
    level_route_remaining_seconds: float = 0.0
    level_route_remaining_active_seconds: float = 0.0
    level_route_shortcut_score: float = 0.0
    level_route_completions: int = 0
    level_route_attempts: int = 0
    level_route_episode_steps: int = 0
    level_route_action_successes: int = 0
    level_route_action_failures: int = 0
    # Explicit temporal context over the last 1–3 seconds.
    temporal_enemy_vx: float = 0.0
    temporal_enemy_vy: float = 0.0
    temporal_enemy_size_rate: float = 0.0
    temporal_threat_trend: float = 0.0
    temporal_progress_mean: float = 0.0
    temporal_recent_attack: float = 0.0
    temporal_recent_dodge: float = 0.0
    temporal_recent_translation: float = 0.0
    temporal_history_fraction: float = 0.0
    # Short tactical sequence currently pursued by the combat planner.
    tactical_goal: str = "explore"
    tactical_stage: str = "search"
    tactical_preferred_action: str = "wait_observe"
    tactical_confidence: float = 0.0
    tactical_target_track_id: int = 0
    # v4.7 original-campaign state machine and Hotswitch controller telemetry.
    campaign_phase: str = "unknown"
    campaign_confidence: float = 0.0
    campaign_level_id: str = "unknown"
    campaign_text: str = ""
    campaign_text_confidence: float = 0.0
    campaign_terminal_score: float = 0.0
    campaign_core_score: float = 0.0
    campaign_core_center_x: float = 0.0
    campaign_core_center_y: float = 0.0
    campaign_upload_progress: int = -1
    campaign_hotswitch_unlocked: bool = False
    campaign_relaunch_pending: bool = False
    campaign_core_cycles: int = 0
    hotswitch_state: str = "locked"
    hotswitch_confidence: float = 0.0
    hotswitch_cooldown_estimate_seconds: float = 0.0
    hotswitch_cooldown_remaining_seconds: float = 0.0
    hotswitch_target_track_id: int = 0
    hotswitch_target_kind: str = "none"
    hotswitch_activations: int = 0
    hotswitch_successes: int = 0
    hotswitch_failures: int = 0
    hotswitch_event_id: str = ""

    @property
    def center(self) -> tuple[float, float]:
        return self.frame_width / 2.0, self.frame_height / 2.0

    @property
    def threats(self) -> list[BulletTrack]:
        return sorted((b for b in self.bullets if b.threat > 0.0), key=lambda b: b.threat, reverse=True)


class WeaponVariant(str, Enum):
    FIST = "fist"
    PISTOL = "pistol"
    SHOTGUN = "shotgun"
    RIFLE = "rifle"
    BASEBALL_BAT = "baseball_bat"
    KATANA = "katana"
    PIPE = "pipe"
    THROWABLE = "throwable"
    UNKNOWN_FIREARM = "unknown_firearm"
    UNKNOWN_MELEE = "unknown_melee"
    UNKNOWN = "unknown"


class WeaponKind(str, Enum):
    FIST = "fist"
    MELEE = "melee"
    FIREARM = "firearm"
    EMPTY_FIREARM = "empty_firearm"
    UNKNOWN = "unknown"


class BotMode(str, Enum):
    FULL_AUTONOMOUS = "full_autonomous"
    CORNER_KATANA = "corner_katana"
    SENTRY_KATANA = "sentry_katana"
    ADAPTIVE = "adaptive"


class BrainState(str, Enum):
    STOPPED = "stopped"
    WAITING = "waiting"
    ADVANCING = "advancing_time"
    AIMING = "aiming"
    ATTACKING = "attacking"
    RECOVERING = "recovering"
    DODGING = "dodging"
    DEFENDING = "defending"
    PICKING_UP = "picking_up"
    RESTARTING = "restarting"
    POSITIONING = "positioning"
    JUMPING = "jumping"
    EXPLORING = "exploring"
    MOVING = "moving"
    LISTENING = "listening"
    LEVEL_COMPLETE = "level_complete"
    HOTSWITCHING = "hotswitching"
    CAMPAIGN = "campaign"
    PAUSED = "paused"


@dataclass(slots=True)
class KeyPulse:
    key: str
    milliseconds: int


@dataclass(slots=True)
class ActionPlan:
    state: BrainState
    reason: str
    mouse_dx: int = 0
    mouse_dy: int = 0
    left_click: bool = False
    right_click: bool = False
    key_taps: list[str] = field(default_factory=list)
    key_pulses: list[KeyPulse] = field(default_factory=list)
    hold_keys: list[str] = field(default_factory=list)
    combo_pulse_keys: list[str] = field(default_factory=list)
    combo_pulse_ms: int = 0
    sleep_after_ms: int = 0
    target: tuple[float, float] | None = None

    @property
    def is_noop(self) -> bool:
        return not any(
            (
                self.mouse_dx,
                self.mouse_dy,
                self.left_click,
                self.right_click,
                self.key_taps,
                self.key_pulses,
                self.hold_keys,
                self.combo_pulse_keys,
            )
        )


@dataclass(slots=True)
class SessionStats:
    started_at: float = 0.0
    # Visual disappearance is diagnostic only. It must never change the displayed kill counter.
    visual_confirmations: int = 0
    # Conservative LIVE -> red-debris confirmations for builds where the in-game counter OCR is absent.
    visual_attempt_kills: int = 0
    observed_game_kills: int | None = None
    confirmed_kill_events: int = 0
    attacks: int = 0
    misses: int = 0
    deaths: int = 0
    dodges: int = 0
    pickups: int = 0
    disarms: int = 0
    throws: int = 0
    fist_attacks: int = 0
    melee_attacks: int = 0
    firearm_shots: int = 0
    reload_waits: int = 0
    prevented_early_shots: int = 0
    verified_hits: int = 0
    verified_dodge_successes: int = 0
    verified_dodge_failures: int = 0
    bullet_slices: int = 0
    bullet_parries: int = 0
    cover_uses: int = 0
    bullet_interaction_successes: int = 0
    bullet_interaction_failures: int = 0
    frames: int = 0
    current_streak: int = 0
    best_streak: int = 0
    level_completions: int = 0
    timeouts: int = 0
    failed_attempts: int = 0
    anti_stuck_events: int = 0
    anti_stuck_recoveries: int = 0
    hard_stuck_resets: int = 0
    # Persistent AI policy revision shown in the HUD. It advances only after a real learning
    # rebuild (Q/causal/temporal update), never merely because the level restarted.
    attempt_iteration: int = 1
    episodes: int = 0
    total_reward: float = 0.0
    last_reward: float = 0.0

    @property
    def displayed_kills(self) -> int | None:
        # Prefer SUPERHOT's own counter. If it is unreadable in the campaign tutorial,
        # fall back to conservative LIVE -> debris confirmations for the current attempt.
        if self.observed_game_kills is None:
            return int(self.visual_attempt_kills)
        return max(int(self.observed_game_kills), int(self.visual_attempt_kills))

    @property
    def hit_rate(self) -> float:
        return self.confirmed_kill_events / self.attacks if self.attacks else 0.0
