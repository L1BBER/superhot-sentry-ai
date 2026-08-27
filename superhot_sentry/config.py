from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .models import BotMode, RectN

T = TypeVar("T")


def _known_kwargs(cls: type[T], raw: dict[str, Any] | None) -> dict[str, Any]:
    """Ignore keys from newer/older profiles instead of failing to start."""
    raw = raw or {}
    names = {f.name for f in fields(cls)}
    return {key: value for key, value in raw.items() if key in names}


@dataclass(slots=True)
class WindowConfig:
    title_contains: str = "SUPERHOT"
    require_foreground: bool = True
    capture_client_area: bool = True


@dataclass(slots=True)
class CaptureConfig:
    backend: str = "auto"  # auto | dxcam | mss
    target_fps: int = 90
    process_scale: float = 0.55
    debug_fps: int = 15


@dataclass(slots=True)
class RoiConfig:
    # Wide arena works at 16:9 and at the user's cropped/windowed layouts.
    arena: RectN = field(default_factory=lambda: RectN(0.03, 0.10, 0.90, 0.98))
    front_spawn: RectN = field(default_factory=lambda: RectN(0.43, 0.24, 0.64, 0.68))
    left_lane: RectN = field(default_factory=lambda: RectN(0.02, 0.16, 0.43, 0.94))
    # New larger sweet spot: only enemies emerging around this corner are actionable.
    corner_lane: RectN = field(default_factory=lambda: RectN(0.24, 0.12, 0.72, 0.98))
    # Static white geometry used to keep the player near the calibrated katana position.
    position_anchor: RectN = field(default_factory=lambda: RectN(0.16, 0.08, 0.60, 0.96))
    floor_items: RectN = field(default_factory=lambda: RectN(0.20, 0.43, 0.78, 0.96))
    danger_center: RectN = field(default_factory=lambda: RectN(0.37, 0.30, 0.63, 0.79))
    death: RectN = field(default_factory=lambda: RectN(0.18, 0.15, 0.82, 0.84))
    # Broad default: the counter flashes briefly and its exact placement can vary by aspect ratio.
    kill_counter: RectN = field(default_factory=lambda: RectN(0.20, 0.02, 0.80, 0.52))
    hotswitch_top: RectN = field(default_factory=lambda: RectN(0.04, 0.02, 0.96, 0.23))
    hotswitch_bottom: RectN = field(default_factory=lambda: RectN(0.04, 0.77, 0.96, 0.96))


@dataclass(slots=True)
class VisionConfig:
    red_h1_low: int = 0
    red_h1_high: int = 13
    red_h2_low: int = 165
    red_h2_high: int = 179
    red_s_min: int = 72
    red_v_min: int = 58
    spawn_s_min: int = 35
    spawn_v_min: int = 55
    min_enemy_area_px: int = 150
    max_enemy_area_fraction: float = 0.38
    min_enemy_fill_ratio: float = 0.065
    min_enemy_height_fraction: float = 0.32
    min_enemy_area_fraction: float = 0.012
    # Full-map mode must see distant Red Dudes, not only enemies already inside melee range.
    full_min_enemy_height_fraction: float = 0.11
    full_min_enemy_area_fraction: float = 0.0012
    # Ultra-distant Red Dudes can occupy only a few processed pixels. They are detected by a
    # separate high-saturation micro-target pass and must persist across several frames before
    # becoming actionable. This pass is enabled only in full autonomous mode.
    full_micro_enemy_enabled: bool = True
    full_micro_enemy_min_area_px: int = 4
    full_micro_enemy_max_area_fraction: float = 0.0018
    full_micro_enemy_min_height_fraction: float = 0.007
    full_micro_enemy_max_height_fraction: float = 0.115
    full_micro_enemy_min_aspect_ratio: float = 0.55
    full_micro_enemy_max_aspect_ratio: float = 4.8
    full_micro_enemy_min_fill_ratio: float = 0.14
    full_micro_enemy_max_total_red_fraction: float = 0.0020
    full_micro_enemy_confirm_frames: int = 3
    full_micro_enemy_match_distance_fraction: float = 0.045
    full_micro_enemy_min_confidence: float = 0.48
    enemy_aim_upper_fraction: float = 0.60
    spawn_red_fraction: float = 0.004
    dark_value_max: int = 78
    bullet_diff_threshold: int = 16
    bullet_min_area_px: int = 2
    bullet_max_area_px: int = 220
    bullet_track_distance_px: int = 85
    bullet_threat_radius_fraction: float = 0.105
    bullet_prediction_frames: float = 11.0
    # SUPERHOT projectiles have a small black head and a thin red trail. This single-frame
    # detector remains useful while time is frozen and ordinary frame-difference tracking sees no motion.
    bullet_trail_enabled: bool = True
    bullet_trail_min_length_fraction: float = 0.035
    bullet_trail_max_width_px: int = 18
    bullet_trail_max_gap_px: int = 12
    bullet_head_min_area_px: int = 5
    bullet_head_max_area_px: int = 190
    bullet_head_max_size_px: int = 24
    bullet_head_endpoint_radius_px: int = 28
    bullet_trail_red_s_min: int = 125
    bullet_trail_red_v_min: int = 65
    bullet_visual_speed_px: float = 18.0
    bullet_visual_ray_threat_fraction: float = 0.10
    # Motion-only dark tracking is too easily confused by enemy weapons, debris and camera motion.
    # SUPERHOT bullets have a black head plus a red trail, so only visually confirmed trails are
    # allowed to trigger dodging by default. Temporal tracks remain available for fusion/debug.
    bullet_motion_only_threat_enabled: bool = False
    bullet_motion_red_exclusion_px: int = 36
    bullet_motion_min_age: int = 4
    bullet_motion_min_speed_px: float = 3.0
    bullet_visual_min_threat_confidence: float = 0.58
    bullet_trail_max_component_area_px: int = 1100
    item_min_area_px: int = 35
    item_max_area_px: int = 9500
    # First-person held-weapon inference. SUPERHOT weapons are black; the detector looks only
    # at the lower-right hand area and ignores small shadows/UI marks.
    held_weapon_dark_value_max: int = 78
    held_weapon_min_area_fraction: float = 0.0045
    held_weapon_min_height_fraction: float = 0.18
    held_weapon_melee_aspect_ratio: float = 2.75
    held_weapon_firearm_min_fill: float = 0.20
    # Conservative subtype classification. Pistol is compact; long guns occupy more horizontal
    # screen width. A slim long gun is treated as a shotgun, while a bulkier one is a rifle.
    held_weapon_long_gun_width_fraction: float = 0.18
    held_weapon_long_gun_aspect_ratio: float = 1.75
    held_weapon_shotgun_fill_max: float = 0.34
    held_weapon_katana_aspect_ratio: float = 5.4
    held_weapon_katana_fill_max: float = 0.34
    # v4.6 independent temporal held-weapon watchdog. Fists are a positive visual class; failed
    # recognition becomes UNKNOWN and confirmed weapons survive brief pickup/attack occlusion.
    held_watchdog_enabled: bool = True
    held_watchdog_window_frames: int = 7
    held_watchdog_weapon_confirm_frames: int = 2
    held_watchdog_fist_confirm_frames: int = 3
    held_watchdog_unknown_confirm_frames: int = 3
    held_watchdog_weapon_min_confidence: float = 0.56
    held_watchdog_fist_min_confidence: float = 0.64
    held_watchdog_min_vote_margin: float = 0.18
    held_watchdog_variant_vote_margin: float = 0.12
    held_watchdog_unknown_grace_ms: int = 720
    held_watchdog_firearm_grace_ms: int = 900
    held_watchdog_attack_occlusion_ms: int = 520
    held_watchdog_throw_fist_lock_ms: int = 480
    held_watchdog_pickup_expect_ms: int = 1250
    held_watchdog_crosshair_min_confidence: float = 0.28
    held_watchdog_log_path: str = "logs/held_weapon_watchdog.jsonl"
    # User-labelled visual reference pack (74 screenshots). Geometry remains authoritative; the
    # reference classifier is a conservative prior that separates black throwables from guns and
    # refines pistol/shotgun/rifle or bat/katana/pipe identity.
    reference_pack_enabled: bool = True
    reference_pack_path: str = "reference/weapons_v1/manifest.json"
    reference_object_min_confidence: float = 0.58
    reference_object_min_margin: float = 0.045
    reference_throwable_override_confidence: float = 0.66
    reference_scene_enabled: bool = True
    reference_scene_min_confidence: float = 0.58
    reference_scene_min_margin: float = 0.04
    reference_debris_override_confidence: float = 0.66
    reference_spawn_override_confidence: float = 0.70
    reference_live_boost_confidence: float = 0.70
    reference_crosshair_enabled: bool = True
    reference_crosshair_min_confidence: float = 0.70
    # v4.9 third-person enemy weapon references labelled by the user. The output is only a
    # temporal prior; bullet association and EnemyStatusTracker remain authoritative.
    enemy_weapon_reference_enabled: bool = True
    enemy_weapon_reference_min_confidence: float = 0.48
    enemy_weapon_reference_min_margin: float = 0.012
    enemy_weapon_roi_pad_fraction: float = 0.32
    # Crosshair-cycle detector. The central 9% crop is normalized to 96x96; a four-fold gradient
    # orientation estimates whether the reticle is axis-aligned (ready) or rotated (reloading).
    crosshair_reload_enabled: bool = True
    crosshair_crop_fraction: float = 0.09
    crosshair_canonical_size_px: int = 96
    crosshair_ring_inner_px: int = 8
    crosshair_ring_outer_px: int = 35
    crosshair_gradient_percentile: float = 72.0
    crosshair_min_gradient: float = 18.0
    crosshair_min_concentration: float = 0.23
    crosshair_ready_angle_degrees: float = 8.0
    crosshair_reload_angle_degrees: float = 11.0
    crosshair_ready_confirm_frames: int = 2
    crosshair_reload_hold_ms: int = 340
    death_template_path: str = "runtime/death_template.png"
    death_template_threshold: float = 0.86
    # Built-in visual detector for the Russian death banner:
    # "Нажмите R, чтобы сразу начать заново". It does not require Tesseract/Russian OCR.
    death_restart_banner_path: str = "reference/death_restart_russian.png"
    death_restart_banner_threshold: float = 0.48
    death_restart_banner_strong_threshold: float = 0.68
    death_restart_banner_confirm_frames: int = 2
    death_restart_banner_max_gap_ms: int = 650
    death_restart_banner_scan_every_frames: int = 2
    enable_hotswitch_prompt: bool = True
    hotswitch_prompt_threshold: float = 0.46
    enable_kill_counter_ocr: bool = True
    kill_counter_ocr_interval_ms: int = 120
    kill_counter_max_value: int = 9999
    kill_counter_min_confidence: float = 0.52
    kill_counter_consensus_reads: int = 2
    kill_counter_max_step: int = 4
    enemy_min_aspect_ratio: float = 0.82
    enemy_min_active_row_fraction: float = 0.56
    enemy_min_upper_density: float = 0.012
    enemy_min_vertical_axis_ratio: float = 0.88
    # Reject exploded bodies whose tallest contour is only a thin arm/leg stack.
    enemy_min_upper_support: float = 0.15
    enemy_min_head_torso_ratio: float = 0.25
    position_reference_path: str = "reference/corner_alignment_default.png"
    combat_reference_path: str = "reference/corner_combat_default.png"
    position_edge_min_confidence: float = 0.30
    position_good_similarity: float = 0.82
    position_min_similarity: float = 0.56
    combat_good_similarity: float = 0.76
    combat_min_similarity: float = 0.46
    tesseract_path: str = ""
    visual_model_path: str = "runtime/red_live_classifier.npz"
    temporal_match_distance_fraction: float = 0.12
    temporal_live_min_age: int = 2
    outcome_ocr_interval_ms: int = 520
    level_complete_template_path: str = "runtime/level_complete_template.png"
    level_complete_template_threshold: float = 0.84
    # The bright horizontal CRT/glitch screen is shared by death and successful level changes.
    # The detector freezes controls during the glitch and identifies the outcome from the
    # post-transition scene plus the PRESS-R death banner when it is available.
    transition_glitch_enabled: bool = True
    # Video-derived thresholds. Ordinary bright gameplay is commonly 0.40-0.59; the real
    # death CRT effect rises to 0.75-0.94. Initiation therefore needs a strong observation or
    # two consecutive high observations, while continuation has its own absolute threshold.
    transition_glitch_threshold: float = 0.74
    transition_glitch_strong_threshold: float = 0.84
    transition_glitch_continue_threshold: float = 0.66
    transition_scene_memory_max_glitch: float = 0.66
    transition_glitch_confirm_frames: int = 2
    transition_glitch_max_gap_ms: int = 520
    transition_clear_frames: int = 2
    transition_same_level_similarity: float = 0.70
    transition_new_level_similarity: float = 0.46
    transition_min_classify_frames: int = 3
    transition_min_classify_ms: int = 520
    transition_classify_timeout_ms: int = 2700
    transition_scene_memory_interval_ms: int = 550
    transition_scene_memory_size: int = 24
    transition_result_hold_ms: int = 1450
    # v3.8 deterministic death rule: a confirmed CRT transition without explicit
    # completion text is death. The game has already restarted when the CRT clears.
    transition_completion_veto_ms: int = 4200
    transition_death_min_glitch_ms: int = 180
    transition_death_confidence: float = 0.995
    # Independent high-frequency CRT death detector. It captures frames outside the slow AI loop,
    # publishes one terminal event after the CRT clears, and cannot become stuck in GLITCH.
    death_watchdog_enabled: bool = True
    death_watchdog_target_fps: float = 30.0
    death_watchdog_capture_backend: str = "mss"
    death_watchdog_threshold: float = 0.72
    death_watchdog_strong_threshold: float = 0.86
    death_watchdog_continue_threshold: float = 0.58
    death_watchdog_clear_threshold: float = 0.52
    death_watchdog_confirm_hits: int = 2
    death_watchdog_confirm_window: int = 5
    death_watchdog_clear_frames: int = 3
    death_watchdog_rearm_frames: int = 8
    death_watchdog_min_active_ms: int = 140
    death_watchdog_post_clear_delay_ms: int = 650
    death_watchdog_cooldown_ms: int = 900
    death_watchdog_log_path: str = "logs/death_watchdog.jsonl"
    death_watchdog_frame_dir: str = "logs/death_watchdog_frames"
    death_watchdog_save_frames: bool = True
    # A scene change alone is not a win. Ordinary live gameplay (enemy/tutorial/held weapon)
    # vetoes the synthetic completion fallback unless OCR/template explicitly confirms success.
    transition_live_gameplay_veto: float = 0.52
    # The huge Russian "time moves only when you move" overlay is detected geometrically.
    movement_hint_enabled: bool = True
    movement_hint_threshold: float = 0.72
    movement_hint_confirm_frames: int = 2
    movement_hint_max_gap_ms: int = 700
    movement_hint_scan_every_frames: int = 2
    # Large tutorial glyphs and their dark outlines used to be offered as floor weapons.
    item_movement_hint_suppression_fraction: float = 0.68
    floor_item_border_margin_px: int = 10
    floor_item_boundary_reference_confidence: float = 0.82


@dataclass(slots=True)
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 48000
    chunk_ms: int = 40
    model_path: str = "runtime/audio_event_memory.json"
    death_fusion_weight: float = 0.28
    completion_fusion_weight: float = 0.22


@dataclass(slots=True)
class ControlConfig:
    forward: str = "w"
    backward: str = "s"
    left: str = "a"
    right: str = "d"
    jump: str = "space"
    restart: str = "r"
    hotswitch: str = "e"
    pulse_key: str = "d"
    corner_advance_key: str = "a"
    wall_hold_keys: list[str] = field(default_factory=lambda: ["a", "s"])
    pickup_click: str = "left"
    attack_click: str = "left"
    throw_click: str = "right"
    correction_hotkey: str = "<f5>"
    teacher_hotkey: str = "<f6>"
    start_hotkey: str = "<f7>"
    pause_hotkey: str = "<f8>"
    emergency_hotkey: str = "<f9>"
    input_backend: str = "auto"  # auto | scancode | virtual_key | legacy


@dataclass(slots=True)
class StrategyConfig:
    mode: BotMode = BotMode.FULL_AUTONOMOUS
    aim_gain_x: float = 0.55
    aim_gain_y: float = 0.50
    aim_tolerance_px: int = 38
    max_mouse_step_px: int = 240
    invert_y: bool = False
    wall_pulse_ms: int = 24
    wall_pulse_interval_ms: int = 220
    spawn_pulse_ms: int = 18
    hold_wall_keys: bool = False
    smart_wall_pulses: bool = True
    smart_max_pulse_ms: int = 520
    smart_full_speed_after_s: float = 8.0
    smart_spawn_interval_ms: int = 85
    # A-only corner position lock. The camera alternates around the calibrated wall edge so
    # the same A key advances time in opposite world directions, while visual feedback
    # keeps the player inside the safe katana-distance band.
    corner_position_lock: bool = True
    corner_pulse_ms: int = 180
    corner_correction_pulse_ms: int = 72
    corner_pulse_interval_ms: int = 125
    corner_view_offset_px: int = 265
    corner_edge_tolerance_px: int = 18
    corner_camera_gain: float = 0.62
    corner_pitch_gain: float = 0.42
    corner_seam_tolerance_px: int = 22
    corner_max_camera_step_px: int = 180
    corner_similarity_hysteresis: float = 0.012
    corner_ignore_nonlane_enemies: bool = True
    corner_disable_dodge: bool = True
    # v1.9 default: the user manually places the player and crosshair. F7 captures that view;
    # the bot only jumps, scans, attacks and restores the captured camera view.
    manual_jump_mode: bool = True
    corner_jump_cycle: bool = True
    corner_jump_hold_ms: int = 72
    corner_jump_air_ms: int = 430
    corner_jump_settle_ms: int = 190
    corner_jump_interval_ms: int = 120
    corner_enemy_clear_frames: int = 4
    corner_pose_confirm_frames: int = 3
    corner_jump_position_drop: float = 0.12
    corner_realign_every_jumps: int = 8
    corner_position_timeout_s: float = 45.0
    corner_pose_search_step_px: int = 82
    corner_pose_search_limit: int = 14
    katana_attack_min_height_fraction: float = 0.27
    attack_recovery_ms: int = 210
    outcome_wait_ms: int = 290
    attack_cooldown_ms: int = 190
    attack_on_hotswitch_prompt: bool = True
    require_hotswitch_prompt_for_attack: bool = True
    prompt_attack_tolerance_px: int = 145
    no_prompt_reject_after_frames: int = 14
    no_prompt_blacklist_ms: int = 1200
    # Confirmation is deliberately tolerant of low analysis FPS. A strong duplicated prompt plus
    # a large coherent silhouette can swing immediately; weaker locks need two observations.
    live_confirm_frames: int = 2
    live_confirm_max_gap_ms: int = 1400
    prompt_fast_attack_score: float = 0.68
    prompt_fast_attack_min_height_fraction: float = 0.42
    prompt_fast_attack_min_confidence: float = 0.88
    post_attack_corpse_guard_ms: int = 950
    # After a swing, do not re-arm on the same lingering Hotswitch prompt/corpse.
    prompt_rearm_clear_frames: int = 3
    prompt_rearm_timeout_ms: int = 4200
    dodge_pulse_ms: int = 48
    dodge_cooldown_ms: int = 320
    restart_wait_ms: int = 950
    no_enemy_restart_seconds: float = 0.0
    # Hard episode watchdog requested by the user. At 2.5 minutes the bot holds R, records a
    # terminal timeout and starts a fresh attempt instead of learning from endless wandering.
    full_level_timeout_seconds: float = 150.0
    full_timeout_restart_hold_ms: int = 2000
    full_timeout_restart_retry_seconds: float = 2.2
    # Make the 2:30 budget part of the agent state. Urgency starts after the first half of the
    # attempt and becomes critical near the last fifth, where exploration must favor translation.
    full_timer_urgency_start_fraction: float = 0.50
    full_timer_critical_fraction: float = 0.82
    full_timer_critical_move_scale: float = 1.65
    # Anti-idle / anti-spin watchdog. A scan is only a short observation; it may never become an
    # endless slow rotation. When the scene makes no translational progress, force a decisive
    # forward+strafe escape instead of standing over debris.
    full_idle_watchdog_seconds: float = 1.55
    full_idle_escape_seconds: float = 2.75
    full_idle_force_move_ms: int = 850
    full_idle_escape_move_ms: int = 1250
    full_idle_escape_turn_px: int = 190
    full_max_consecutive_scans: int = 2
    full_scan_arc_limit_px: int = 190
    # A red shape that never reaches a coherent LIVE lock is usually a shattered corpse. Give it a
    # brief verification window, then quarantine the track and resume movement.
    full_uncertain_target_wait_ms: int = 950
    full_uncertain_target_blacklist_ms: int = 7000
    # When SUPERHOT displays its inactivity tutorial, make one safe lateral movement pulse.
    full_movement_hint_hold_ms: int = 520
    full_movement_hint_cooldown_ms: int = 750
    # Once TIME MOVES is seen, keep a short high-priority traversal intent instead of letting
    # pickup/horizon controllers pre-empt the next frame. Combat immediately cancels the route.
    full_movement_hint_route_seconds: float = 6.5
    full_movement_hint_route_pulse_ms: int = 850
    full_movement_hint_turn_px: int = 180
    # When a target visibly disappears after an attack, quarantine that region longer so red
    # fragments are not immediately reinterpreted as a new living enemy.
    full_post_kill_region_guard_ms: int = 1800
    prioritize_left_lane: bool = True
    pickup_after_misses: int = 4
    firearm_magazine_guess: int = 5
    adaptive_weapon_policy: str = "auto"
    pickup_walk_ms: int = 42
    pickup_close_area_px: int = 5200
    # v3.1.4 smooth weapon acquisition. A selected black weapon remains locked while W is held
    # continuously; distant enemies cannot cancel it, but a close enemy or bullet still can.
    full_pickup_lock_timeout_ms: int = 15000
    full_pickup_lost_grace_ms: int = 700
    full_pickup_min_track_age: int = 3
    full_pickup_high_confidence: float = 0.78
    full_pickup_occlusion_abort_ms: int = 1400
    full_pickup_occlusion_max_steps: int = 7
    full_pickup_lock_match_fraction: float = 0.18
    full_pickup_coarse_tolerance_px: int = 170
    full_pickup_fine_tolerance_px: int = 72
    full_pickup_mouse_step_px: int = 72
    full_pickup_servo_gain: float = 0.22
    full_pickup_click_interval_ms: int = 420
    full_pickup_probe_min_area_px: int = 180
    full_pickup_confirm_missing_frames: int = 2
    full_pickup_interrupt_enemy_height_fraction: float = 0.24
    # A weapon can look large while still being physically out of reach. Once aligned, walk
    # forward for a minimum period and do not accept a disappearance as a pickup from far away.
    full_pickup_min_forward_ms: int = 850
    full_pickup_max_forward_ms: int = 2800
    full_pickup_click_min_area_px: int = 3000
    full_pickup_confirm_min_area_px: int = 2800
    full_post_pickup_scan_ms: int = 2200
    enable_jump_dodge: bool = False
    max_runtime_hours: float = 12.0
    full_control_enabled: bool = True
    full_decision_interval_ms: int = 70
    full_move_pulse_ms: int = 52
    full_dodge_pulse_ms: int = 72
    full_dodge_min_threat: float = 0.72
    full_dodge_visual_min_confidence: float = 0.58
    full_dodge_emergency_threat: float = 0.94
    full_dodge_max_consecutive: int = 2
    full_dodge_firearm_combat_override: bool = True
    full_scan_step_px: int = 72
    full_scan_vertical_px: int = 64
    full_allow_wasd: bool = True
    full_allow_jump: bool = True
    full_allow_pickup: bool = True
    full_allow_throw: bool = True
    full_restart_on_death: bool = True
    full_restart_taps: int = 2
    full_restart_gap_ms: int = 180
    full_target_memory_ms: int = 520
    # v3.1 combat objective: eliminate every LIVE red enemy while minimizing deaths.
    full_fist_range_height_fraction: float = 0.31
    # v4.6.1: a normal red enemy requires a committed three-punch sequence. Once contact is
    # confirmed, the same target is chased through knockback until kill evidence appears.
    fist_combo_enabled: bool = True
    fist_combo_required_hits: int = 3
    fist_combo_timeout_ms: int = 4600
    fist_combo_target_lost_grace_ms: int = 1050
    fist_combo_kill_confirm_grace_ms: int = 520
    fist_combo_reacquire_radius_fraction: float = 0.24
    fist_combo_max_insurance_punches: int = 2
    fist_combo_unknown_raw_fist_confidence: float = 0.58
    # v4.8 universal per-enemy state: stun, mixed punch/throw/melee hits, disarm and recovery.
    enemy_status_tracker_enabled: bool = True
    enemy_status_state_path: str = "runtime/enemy_status_tracker.json"
    enemy_status_log_path: str = "logs/enemy_status_tracker.jsonl"
    enemy_status_combo_required_hits: int = 3
    enemy_status_combo_window_ms: int = 4800
    enemy_status_initial_stun_ms: int = 1050
    enemy_status_recovery_grace_ms: int = 420
    enemy_status_lost_memory_ms: int = 1450
    enemy_status_reacquire_radius_fraction: float = 0.24
    enemy_status_motion_recovery_threshold: float = 0.30
    enemy_status_disarm_confidence_threshold: float = 0.55
    # v4.9 temporal Enemy Weapon State Tracker: stable weapon identity, aiming/firing/reload,
    # disarm override and pursuit/re-arm at floor weapons.
    enemy_weapon_tracker_enabled: bool = True
    enemy_weapon_state_path: str = "runtime/enemy_weapon_state_tracker.json"
    enemy_weapon_log_path: str = "logs/enemy_weapon_state_tracker.jsonl"
    enemy_weapon_confirm_frames: int = 2
    enemy_weapon_unarmed_confirm_frames: int = 3
    enemy_weapon_vote_window_frames: int = 7
    enemy_weapon_min_confidence: float = 0.48
    enemy_weapon_aiming_threshold: float = 0.58
    enemy_weapon_firing_threshold: float = 0.60
    enemy_weapon_lost_grace_ms: int = 900
    enemy_weapon_shot_source_radius_fraction: float = 0.22
    enemy_weapon_pursuit_progress_threshold: float = 0.004
    enemy_weapon_pursuit_item_radius_fraction: float = 0.35
    enemy_weapon_rearm_radius_fraction: float = 0.10
    enemy_weapon_pistol_cycle_ms: int = 760
    enemy_weapon_shotgun_cycle_ms: int = 1120
    enemy_weapon_rifle_cycle_ms: int = 820
    enemy_weapon_unknown_firearm_cycle_ms: int = 880
    enemy_weapon_rifle_burst_ms: int = 520
    full_melee_range_height_fraction: float = 0.24
    full_throw_min_height_fraction: float = 0.10
    full_throw_max_height_fraction: float = 0.58
    full_approach_pulse_ms: int = 74
    full_approach_strafe_ms: int = 38
    full_weapon_pickup_priority: bool = True
    full_throw_empty_firearm: bool = True
    full_throw_melee_when_out_of_range: bool = True
    full_firearm_ammo_guess: int = 6
    # Original SUPERHOT weapon knowledge. Published references disagree by one round for pistol
    # and shotgun, so the bot keeps a range and still trusts visual/audio dry-fire feedback.
    weapon_pistol_min_shots: int = 4
    weapon_pistol_max_shots: int = 5
    weapon_shotgun_min_shots: int = 2
    weapon_shotgun_max_shots: int = 3
    weapon_rifle_max_bullets: int = 17
    weapon_rifle_burst_size: int = 4
    weapon_baseball_bat_strikes: int = 4
    weapon_generic_melee_strikes: int = 3
    # v5.0 dedicated weapon profiles. Legacy counters above are retained for old profiles, while
    # these fields encode variant-specific behavior and remain runtime-calibratable.
    weapon_profiles_enabled: bool = True
    weapon_katana_infinite_durability: bool = True
    weapon_katana_melee_lethal: bool = True
    weapon_katana_throw_lethal: bool = True
    weapon_katana_slice_bullets: bool = True
    weapon_katana_throw_min_height_fraction: float = 0.10
    weapon_katana_throw_max_height_fraction: float = 0.42
    weapon_shotgun_shells: int = 3
    weapon_shotgun_pellets: int = 8
    weapon_shotgun_spread_degrees: float = 12.0
    weapon_shotgun_empty_melee_enabled: bool = True
    weapon_shotgun_empty_melee_strikes: int = 3
    weapon_shotgun_cluster_radius_fraction: float = 0.18
    weapon_shotgun_preferred_min_height_fraction: float = 0.12
    weapon_shotgun_preferred_max_height_fraction: float = 0.56
    weapon_rifle_magazine_bullets: int = 17
    weapon_rifle_burst_duration_ms: int = 520
    weapon_rifle_partial_final_burst: bool = True
    weapon_rifle_preferred_min_height_fraction: float = 0.06
    weapon_rifle_preferred_max_height_fraction: float = 0.48
    weapon_baseball_bat_auto_throw_fifth: bool = True
    weapon_bat_throw_min_height_fraction: float = 0.10
    weapon_bat_throw_max_height_fraction: float = 0.48
    weapon_require_ready_crosshair: bool = True
    weapon_crosshair_min_confidence: float = 0.23
    # A firearm is not declared empty merely because the rough counter reaches zero. The bot
    # tries the trigger and confirms a dry fire from missing projectile/audio feedback, then throws
    # the empty gun with the configured right mouse button or replaces it.
    full_dry_fire_confirm_attempts: int = 3
    full_shot_feedback_window_ms: int = 520
    full_disarm_item_radius_fraction: float = 0.20
    # v3.1.2 safe roaming: horizontal patrol, baseline pitch recovery and jump only as a
    # last-resort obstacle escape. Random vertical scans/jumps are intentionally forbidden.
    full_patrol_scan_steps: int = 3
    full_patrol_forward_steps: int = 2
    full_stuck_motion_threshold: float = 0.0016
    full_stuck_turn_after: int = 2
    full_stuck_jump_after: int = 8
    full_jump_cooldown_ms: int = 2600
    full_pitch_return_tolerance_px: int = 10
    full_pitch_return_step_px: int = 110
    full_max_pitch_offset_px: int = 300
    full_visual_weapon_sync: bool = True
    full_visual_weapon_min_confidence: float = 0.58
    full_enemy_visual_lock_probability: float = 0.52
    full_firearm_fast_lock_probability: float = 0.56
    full_firearm_fast_lock_confidence: float = 0.50
    # v3.2 persistent world model, visual odometry and closed-loop navigation.
    full_enemy_track_match_fraction: float = 0.13
    full_item_track_match_fraction: float = 0.18
    full_enemy_memory_ms: int = 900
    full_item_memory_ms: int = 2800
    full_target_lock_ms: int = 1500
    full_target_switch_margin: float = 0.65
    full_scene_memory_size: int = 32
    full_scene_memory_interval_ms: int = 450
    full_scene_memory_novelty_threshold: float = 0.12
    full_progress_good_threshold: float = 0.012
    full_wall_score_threshold: float = 0.66
    full_visual_horizon_enabled: bool = True
    full_visual_horizon_min_confidence: float = 0.78
    full_visual_horizon_gain: float = 0.62
    full_nav_move_hold_ms: int = 440
    full_nav_turn_step_px: int = 150
    full_nav_sector_count: int = 12
    full_pickup_progress_timeout_ms: int = 1700
    full_pickup_min_area_growth: float = 0.035
    full_pickup_stuck_turn_px: int = 110
    full_close_enemy_override_height_fraction: float = 0.25

    # v4.1 independent anti-stuck watchdog. It observes visual displacement outside the slow
    # AI loop, detects physical and logical loops, and escalates deterministic recovery stages.
    anti_stuck_enabled: bool = True
    anti_stuck_target_fps: float = 15.0
    anti_stuck_capture_backend: str = "mss"
    anti_stuck_visual_progress_threshold: float = 0.0065
    anti_stuck_physical_confirm_seconds: float = 1.35
    anti_stuck_logical_confirm_seconds: float = 2.20
    anti_stuck_idle_confirm_seconds: float = 3.80
    anti_stuck_same_action_repeats: int = 9
    anti_stuck_cycle_repeats: int = 3
    anti_stuck_recovery_timeout_seconds: float = 2.35
    anti_stuck_recovery_success_threshold: float = 0.017
    anti_stuck_recovery_success_frames: int = 3
    anti_stuck_max_recovery_stage: int = 3
    anti_stuck_stage1_turn_px: int = 190
    anti_stuck_stage1_move_ms: int = 650
    anti_stuck_stage2_turn_px: int = 420
    anti_stuck_stage2_move_ms: int = 1050
    anti_stuck_stage3_turn_px: int = 680
    anti_stuck_stage3_move_ms: int = 1200
    anti_stuck_hard_reset_hold_ms: int = 2000
    anti_stuck_log_path: str = "logs/anti_stuck_watchdog.jsonl"
    anti_stuck_frame_dir: str = "logs/anti_stuck_frames"
    anti_stuck_save_frames: bool = True
    anti_stuck_memory_path: str = "runtime/stuck_memory.json"
    anti_stuck_memory_max_scenes: int = 1200
    # v4.2: recovery success requires parallax/translation, not a camera-only pan.
    anti_stuck_translation_min_features: int = 18
    anti_stuck_translation_residual_px: float = 0.85
    anti_stuck_rotation_rejection_px: float = 3.5

    # v4.5 latency-critical asynchronous combat perception. These workers have an independent
    # capture backend, so OCR, online training and input sleeps cannot delay reload/dodge signals.
    combat_pipeline_enabled: bool = True
    combat_pipeline_capture_backend: str = "mss"
    combat_pipeline_capture_fps: float = 45.0
    combat_pipeline_weapon_fps: float = 24.0
    combat_pipeline_enemy_fps: float = 20.0
    combat_pipeline_projectile_fps: float = 30.0
    combat_pipeline_max_age_ms: int = 260
    combat_projectile_speed_px_s: float = 780.0
    combat_projectile_player_radius_fraction: float = 0.115
    combat_dodge_override_tti_seconds: float = 0.72
    combat_dodge_override_min_confidence: float = 0.46
    combat_dodge_override_pulse_ms: int = 105
    # v5.1 Bullet Interaction Planner. Deterministic slice/parry/cover decisions run before
    # ordinary dodge only when the predicted projectile path and weapon state are trustworthy.
    bullet_interaction_enabled: bool = True
    bullet_interaction_slice_enabled: bool = True
    bullet_interaction_parry_enabled: bool = True
    bullet_interaction_cover_enabled: bool = True
    bullet_interaction_state_path: str = "runtime/bullet_interaction_planner.json"
    bullet_interaction_log_path: str = "logs/bullet_interaction_planner.jsonl"
    bullet_interaction_min_trajectory_confidence: float = 0.50
    bullet_interaction_min_tti_seconds: float = 0.20
    bullet_interaction_cover_min_tti_seconds: float = 0.30
    bullet_interaction_max_closest_fraction: float = 0.135
    bullet_interaction_lead_fraction: float = 0.42
    bullet_interaction_max_lead_seconds: float = 0.22
    bullet_interaction_attack_tolerance_px: int = 58
    bullet_interaction_max_aim_error_px: int = 520
    bullet_interaction_max_mouse_step_px: int = 260
    bullet_interaction_aim_gain: float = 0.72
    bullet_interaction_aim_speed_px_s: float = 1300.0
    bullet_interaction_attack_reserve_seconds: float = 0.11
    bullet_interaction_attack_recovery_ms: int = 80
    bullet_interaction_cover_min_score: float = 0.56
    bullet_interaction_cover_pulse_ms: int = 155
    bullet_interaction_cooldown_ms: int = 180
    bullet_interaction_outcome_min_seconds: float = 0.12
    bullet_interaction_outcome_timeout_seconds: float = 0.82
    bullet_interaction_success_tti_gain_seconds: float = 0.16
    bullet_interaction_success_threat_ratio: float = 0.62
    # Topological scene graph and route memory.
    local_scene_graph_enabled: bool = True
    local_scene_graph_path: str = "runtime/local_scene_graph.json"
    local_scene_graph_max_nodes: int = 800
    local_scene_graph_match_threshold: float = 0.88
    local_scene_graph_policy_weight: float = 0.45
    # v5.2 one route graph per identified level. Unknown scenes are isolated in UNIDENTIFIED.json
    # and are never allowed to overwrite a confirmed level route.
    level_route_memory_enabled: bool = True
    level_route_directory: str = "runtime/level_routes"
    level_route_min_identity_confidence: float = 0.66
    level_route_max_loaded_levels: int = 6
    level_route_min_completions: int = 1
    level_route_death_lookback: int = 4
    level_route_policy_weight: float = 0.72


@dataclass(slots=True)
class LearningConfig:
    enabled: bool = True
    state_path: str = "runtime/learning_state.json"
    contextual_enabled: bool = True
    contextual_state_path: str = "runtime/contextual_attack_state.json"
    imitation_enabled: bool = True
    demonstration_path: str = "runtime/demonstrations.jsonl"
    imitation_model_path: str = "runtime/imitation_model.npz"
    imitation_meta_path: str = "runtime/imitation_meta.json"
    max_demonstration_samples: int = 60000
    imitation_k: int = 11
    imitation_min_confidence: float = 0.52
    imitation_blend: float = 0.62
    imitation_attack_threshold: float = 0.57
    imitation_jump_threshold: float = 0.56
    record_idle_hz: float = 3.0
    # v4.3 independent F6 input timeline and outcome-aware training.
    teacher_record_hz: float = 60.0
    teacher_max_world_age_ms: int = 650
    teacher_input_event_path: str = "runtime/teacher_input_events.jsonl"
    teacher_outcome_path: str = "runtime/teacher_outcomes.jsonl"
    teacher_session_path: str = "runtime/teacher_sessions.jsonl"
    imitation_throw_threshold: float = 0.62
    imitation_movement_threshold: float = 0.64
    imitation_movement_min_confidence: float = 0.60
    imitation_key_pulse_ms: int = 85
    teacher_kill_priority: float = 3.5
    teacher_completion_priority: float = 5.0
    teacher_death_window_seconds: float = 3.0
    correction_priority: float = 6.0
    auto_train_on_teacher_stop: bool = True
    attack_delay_arms_ms: list[int] = field(default_factory=lambda: [0, 20, 40, 65, 90])
    exploration: float = 1.25
    kill_reward: float = 12.0
    level_complete_reward: float = 60.0
    miss_reward: float = -1.5
    death_reward: float = -250.0
    level_timeout_penalty: float = -140.0
    anti_stuck_penalty: float = -6.0
    anti_stuck_recovery_reward: float = 4.0
    hard_stuck_penalty: float = -90.0
    survival_reward_per_second: float = 0.0
    pickup_reward: float = 0.45
    disarm_reward: float = 2.0
    throw_reward: float = 0.15
    navigation_progress_reward: float = 0.08
    scene_novelty_reward: float = 0.12
    pickup_progress_reward: float = 0.08
    wall_penalty: float = -0.30
    lost_target_penalty: float = -0.20
    action_timeout_penalty: float = -0.40
    unnecessary_pitch_penalty: float = -0.03
    unjustified_idle_penalty: float = -0.22
    spin_penalty: float = -0.18
    rl_enabled: bool = True
    rl_state_path: str = "runtime/full_combat_agent_q_v2.json"
    rl_alpha: float = 0.18
    rl_gamma: float = 0.94
    rl_epsilon_start: float = 0.22
    rl_epsilon_min: float = 0.03
    rl_epsilon_decay: float = 0.9985
    video_folder: str = "training_videos"
    video_model_path: str = "runtime/red_live_classifier.npz"
    video_sample_fps: float = 8.0
    video_max_frames_per_file: int = 9000
    # v3.3 self-improvement core: full episodes, prioritized replay, recurrent macro policy,
    # correction demonstrations and champion/challenger rollback.
    episode_learning_enabled: bool = True
    replay_buffer_path: str = "runtime/experience_replay.jsonl"
    replay_capacity: int = 50000
    episode_summary_path: str = "runtime/episode_summaries.jsonl"
    policy_registry_dir: str = "runtime/policy_registry"
    temporal_hidden_dim: int = 32
    ppo_enabled: bool = True
    ppo_gamma: float = 0.97
    ppo_gae_lambda: float = 0.92
    ppo_clip_ratio: float = 0.18
    ppo_policy_lr: float = 0.006
    ppo_value_lr: float = 0.012
    ppo_epochs: int = 4
    behavior_clone_lr: float = 0.025
    correction_demonstration_path: str = "runtime/corrections.jsonl"
    correction_auto_train: bool = True
    # F5 exclusive human takeover. Physical input pauses SendInput immediately; control returns
    # only after a quiet period and a short visible hand-off delay.
    correction_takeover_idle_seconds: float = 0.90
    correction_return_delay_seconds: float = 0.28
    correction_mouse_takeover_threshold_px: float = 2.0
    correction_native_hook_enabled: bool = True
    correction_fallback_injected_grace_ms: int = 75
    challenger_probability: float = 0.28
    champion_min_episodes: int = 8
    champion_promote_margin: float = 1.5
    challenger_rollback_margin: float = 4.0
    curriculum_state_path: str = "runtime/curriculum_state.json"
    curriculum_initial_stage: int = 0
    hard_example_folder: str = "runtime/hard_examples"
    hard_example_max_count: int = 1200
    causal_credit_window_steps: int = 48
    causal_credit_decay: float = 0.92
    # Death is the dominant failure. Spread most of its penalty through the recent
    # causal action history instead of blaming only the final frame.
    death_causal_credit_window_steps: int = 18
    death_causal_credit_decay: float = 0.90
    death_terminal_immediate_fraction: float = 0.25
    policy_blend_with_q: float = 0.62
    # v3.9 persistent self-improvement: explicit causal memory, real policy revisions,
    # partial-rollout checkpoints and a timer independent from revision count.
    causal_memory_path: str = "runtime/causal_memory.json"
    causal_memory_max_links: int = 6000
    causal_policy_weight: float = 0.42
    agent_revision_path: str = "runtime/agent_revision.json"
    partial_episode_checkpoint_path: str = "runtime/partial_episode_checkpoint.json"
    attempt_clock_state_path: str = "runtime/attempt_clock.json"
    # v4.2 objective policy gating and local terminal credit.
    evaluation_window_episodes: int = 20
    evaluation_min_episodes: int = 8
    curriculum_min_window_episodes: int = 12
    death_credit_seconds: float = 3.0
    death_reward_clip_per_step: float = 42.0
    beneficial_translation_discount: float = 0.05
    compact_q_state_schema: int = 5
    combat_policy_enabled: bool = True
    # v4.5 explicit benchmark and event-clip mining.
    benchmark_state_path: str = "runtime/benchmark_gate.json"
    benchmark_min_hit_rate: float = 0.18
    benchmark_max_false_terminal_rate: float = 0.01
    benchmark_max_stuck_rate: float = 0.35
    benchmark_min_dodge_success_rate: float = 0.08
    benchmark_require_non_regression: bool = True
    event_clip_folder: str = "runtime/hard_event_clips"
    event_clip_pre_frames: int = 12
    event_clip_post_frames: int = 8
    event_clip_max_events: int = 500
    temporal_context_steps: int = 12
    temporal_context_seconds: float = 2.4
    attack_hit_reward: float = 1.5
    attack_blocked_penalty: float = -0.75
    dodge_success_reward: float = 2.5
    dodge_failure_penalty: float = -1.5
    # v4.5 safety-first speed objective. The optimisation order is lexicographic:
    # 1) no deaths, 2) complete the level, 3) minimise safe completion time.
    safe_speed_enabled: bool = True
    safe_speed_state_path: str = "runtime/safe_speed_objective.json"
    safe_speed_target_seconds: float = 150.0
    safe_speed_max_time_bonus: float = 90.0
    safe_speed_max_improvement_bonus: float = 25.0
    safe_speed_time_penalty_per_second: float = -0.045
    safe_speed_defensive_time_scale: float = 0.12
    safe_speed_navigation_forward_bonus: float = 0.22
    safe_speed_promotion_min_gain_fraction: float = 0.03
    safe_speed_max_death_regression: float = 0.0
    safe_speed_completion_tolerance: float = 0.0
    # v5.3 independent estimate of action-driven SUPERHOT time. The estimator fuses executed
    # controls with visible world motion; promotion still rejects any death/completion regression.
    active_game_time_enabled: bool = True
    active_game_time_state_path: str = "runtime/active_game_time.json"
    active_game_time_log_path: str = "logs/active_game_time.jsonl"
    active_game_time_target_seconds: float = 90.0
    active_game_time_idle_rate: float = 0.025
    active_game_time_translation_rate: float = 1.0
    active_game_time_mouse_full_speed_px_s: float = 1800.0
    active_game_time_attack_rate: float = 0.82
    active_game_time_attack_pulse_seconds: float = 0.12
    active_game_time_visual_motion_gain: float = 4.2
    active_game_time_visual_progress_gain: float = 7.0
    active_game_time_max_sample_seconds: float = 0.25
    active_game_time_save_interval_seconds: float = 2.0
    active_game_time_max_bonus: float = 45.0
    active_game_time_max_improvement_bonus: float = 12.0
    active_game_time_penalty_per_second: float = -0.035
    active_game_time_promotion_min_gain_fraction: float = 0.03
    active_game_time_max_regression_fraction: float = 0.05


@dataclass(slots=True)
class CampaignConfig:
    # Original SUPERHOT 2016 Steam campaign orchestration. Text OCR is deliberately slow and
    # asynchronous; combat perception remains authoritative during gameplay.
    enabled: bool = True
    state_path: str = "runtime/campaign_state.json"
    log_path: str = "logs/campaign_state.jsonl"
    ocr_enabled: bool = True
    ocr_languages: list[str] = field(default_factory=lambda: ["eng", "rus", "ukr"])
    ocr_tessdata_dir: str = "reference/tessdata"
    ocr_interval_ms: int = 520
    ocr_stale_ms: int = 1800
    ocr_timeout_seconds: float = 1.4
    terminal_screen_threshold: float = 0.66
    phase_confirm_frames: int = 2
    explicit_phase_confidence: float = 0.84
    ui_action_interval_ms: int = 260
    chat_fill_key: str = "x"
    chat_fill_keypresses: int = 5
    auto_forced_quit: bool = True
    forced_quit_hold_ms: int = 90
    auto_relaunch: bool = True
    steam_app_id: int = 322500
    relaunch_retry_seconds: float = 8.0
    relaunch_wait_seconds: float = 28.0
    jail_backward_pulse_ms: int = 920
    # Hotswitch is E on the default PC layout and can be remapped in ControlConfig. Readiness is
    # confirmed from the in-game target prompt rather than a hardcoded cooldown.
    hotswitch_enabled: bool = True
    hotswitch_state_path: str = "runtime/hotswitch_state.json"
    hotswitch_log_path: str = "logs/hotswitch_controller.jsonl"
    hotswitch_initial_cooldown_seconds: float = 5.0
    hotswitch_min_observed_cooldown_seconds: float = 1.0
    hotswitch_activation_timeout_seconds: float = 2.2
    hotswitch_failure_retry_seconds: float = 1.2
    hotswitch_success_scene_change: float = 0.14
    hotswitch_aim_tolerance_px: int = 46
    hotswitch_emergency_tti_seconds: float = 0.46
    hotswitch_post_activation_freeze_ms: int = 260
    core_score_threshold: float = 0.64
    core_activation_score: float = 0.70
    # v5.2 level identity: explicit OCR is authoritative, learned scene fingerprints identify
    # later retries after the level title has disappeared.
    level_identification_enabled: bool = True
    level_identity_state_path: str = "runtime/level_identification.json"
    level_identity_log_path: str = "logs/level_identification.jsonl"
    level_identity_confirm_frames: int = 3
    level_identity_switch_confirm_frames: int = 5
    level_identity_scene_similarity: float = 0.91
    level_identity_scene_margin: float = 0.018
    level_identity_learn_confidence: float = 0.82
    level_identity_learn_interval_seconds: float = 0.75
    level_identity_fingerprint_merge_similarity: float = 0.975
    level_identity_max_fingerprints_per_level: int = 32
    level_identity_start_scene_seconds: float = 9.0


@dataclass(slots=True)
class OverlayConfig:
    enabled: bool = True
    anchor: str = "top_right"  # top_left | top_right | bottom_left | bottom_right
    margin_x: int = 18
    margin_y: int = 18
    opacity: float = 0.92
    show_reason: bool = True
    exclude_from_capture: bool = True


@dataclass(slots=True)
class SafetyConfig:
    release_inputs_on_focus_loss: bool = True
    max_key_hold_ms: int = 2000
    stop_on_capture_failure_count: int = 20
    allow_input_test: bool = True


@dataclass(slots=True)
class AppConfig:
    schema_version: int = 47
    window: WindowConfig = field(default_factory=WindowConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    rois: RoiConfig = field(default_factory=RoiConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    controls: ControlConfig = field(default_factory=ControlConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    campaign: CampaignConfig = field(default_factory=CampaignConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        path = Path(path)
        if not path.exists():
            config = cls()
            config.save(path)
            return config
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config = cls.from_dict(raw)
        if int(raw.get("schema_version", 1)) < config.schema_version:
            config.save(path)
        return config

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        defaults = RoiConfig()
        rois_raw = raw.get("rois", {}) or {}
        roi_names = [f.name for f in fields(RoiConfig)]
        rois = RoiConfig(**{
            name: RectN.from_iterable(rois_raw.get(name, getattr(defaults, name).as_list()))
            for name in roi_names
        })
        source_schema = int(raw.get("schema_version", 1))
        legacy_schema = source_schema < 2
        if legacy_schema:
            # v1.1's narrow ROI missed the left-side standing enemy in cropped/windowed layouts.
            old_arena = [0.29, 0.12, 0.82, 0.94]
            old_left = [0.35, 0.2, 0.51, 0.76]
            if all(abs(a - b) < 0.015 for a, b in zip(rois.arena.as_list(), old_arena)):
                rois.arena = defaults.arena
            if all(abs(a - b) < 0.02 for a, b in zip(rois.left_lane.as_list(), old_left)):
                rois.left_lane = defaults.left_lane
        strategy_raw = _known_kwargs(StrategyConfig, raw.get("strategy"))
        if legacy_schema:
            # v1.1 synchronized A+S before every mouse action. On Cyrillic keyboard layouts the
            # key conversion could fail and abort the whole plan. v1.2 uses short simultaneous pulses.
            strategy_raw["hold_wall_keys"] = False
        if source_schema < 3:
            # v1.2 pulsed A+S about twenty times per second, which was unnecessarily aggressive.
            # Migrate untouched/very small legacy values to the calmer v1.3 cadence.
            old_interval = int(strategy_raw.get("wall_pulse_interval_ms", 0) or 0)
            if old_interval <= 80:
                strategy_raw["wall_pulse_interval_ms"] = StrategyConfig().wall_pulse_interval_ms
        if source_schema < 4:
            # v1.4 escalates time advancement only after the arena remains empty. This gives
            # the game several seconds of near-continuous A+S input without sacrificing vision
            # checks when a spawn warning or a living target appears.
            strategy_raw.setdefault("smart_wall_pulses", True)
            strategy_raw.setdefault("smart_max_pulse_ms", StrategyConfig().smart_max_pulse_ms)
            strategy_raw.setdefault("smart_full_speed_after_s", StrategyConfig().smart_full_speed_after_s)
            strategy_raw.setdefault("smart_spawn_interval_ms", StrategyConfig().smart_spawn_interval_ms)
        if source_schema < 5:
            # v1.5 never attacks from a red contour alone. The duplicated Hotswitch instruction
            # is the authoritative live-enemy signal, which eliminates corpse/debris swings.
            strategy_raw.setdefault("require_hotswitch_prompt_for_attack", True)
            strategy_raw.setdefault("no_prompt_reject_after_frames", StrategyConfig().no_prompt_reject_after_frames)
            strategy_raw.setdefault("no_prompt_blacklist_ms", StrategyConfig().no_prompt_blacklist_ms)
        if source_schema < 6:
            # v1.6 requires a stable live silhouette for several consecutive frames and
            # temporarily guards the impact point after a swing so red remains cannot retrigger.
            strategy_raw.setdefault("live_confirm_frames", StrategyConfig().live_confirm_frames)
            strategy_raw.setdefault("post_attack_corpse_guard_ms", StrategyConfig().post_attack_corpse_guard_ms)
        if source_schema < 7:
            # v1.7 adds the larger corner sweet-spot profile. Fresh/default installations use
            # it, while existing users keep their selected mode unless it was untouched.
            old_mode = strategy_raw.get("mode", raw.get("strategy", {}).get("mode"))
            if old_mode in (None, "sentry_katana"):
                strategy_raw["mode"] = BotMode.CORNER_KATANA.value
            for name in (
                "corner_position_lock", "corner_pulse_ms", "corner_correction_pulse_ms",
                "corner_pulse_interval_ms", "corner_view_offset_px", "corner_edge_tolerance_px",
                "corner_camera_gain", "corner_pitch_gain", "corner_seam_tolerance_px",
                "corner_max_camera_step_px", "corner_similarity_hysteresis",
                "corner_ignore_nonlane_enemies", "corner_disable_dodge",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 8:
            # v1.8 stops using A as the normal time source. It first restores the exact sweet spot,
            # turns to the saved combat view, then holds SPACE across multiple vision ticks so live
            # enemies can interrupt the jump immediately.
            for name in (
                "corner_jump_cycle", "corner_jump_hold_ms", "corner_jump_air_ms",
                "corner_jump_settle_ms", "corner_jump_interval_ms", "corner_enemy_clear_frames",
                "corner_pose_confirm_frames", "corner_jump_position_drop",
                "corner_realign_every_jumps", "corner_position_timeout_s",
                "corner_pose_search_step_px", "corner_pose_search_limit",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 9:
            # v1.9 removes automatic player positioning. The current view is captured on F7 and
            # movement keys are never used in the default jump-scan mode.
            strategy_raw["manual_jump_mode"] = True
            strategy_raw["corner_position_lock"] = False
            strategy_raw["corner_realign_every_jumps"] = 0
            strategy_raw["mode"] = BotMode.CORNER_KATANA.value

        if source_schema < 40:
            # v4.6.1 fixes UNKNOWN-hand stalls and adds a deterministic three-punch combo bound
            # to one enemy track. Existing profiles receive safe defaults without resetting learning.
            for name in (
                "fist_combo_enabled", "fist_combo_required_hits", "fist_combo_timeout_ms",
                "fist_combo_target_lost_grace_ms", "fist_combo_kill_confirm_grace_ms",
                "fist_combo_reacquire_radius_fraction", "fist_combo_max_insurance_punches",
                "fist_combo_unknown_raw_fist_confidence",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 42:
            # v4.8 adds a universal enemy-status tracker. It combines verified punch, thrown-object
            # and melee hits, persists stun calibration and tracks disarm/recovery per red track.
            for name in (
                "enemy_status_tracker_enabled", "enemy_status_state_path", "enemy_status_log_path",
                "enemy_status_combo_required_hits", "enemy_status_combo_window_ms",
                "enemy_status_initial_stun_ms", "enemy_status_recovery_grace_ms",
                "enemy_status_lost_memory_ms", "enemy_status_reacquire_radius_fraction",
                "enemy_status_motion_recovery_threshold",
                "enemy_status_disarm_confidence_threshold",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 43:
            for name in (
                "enemy_weapon_tracker_enabled", "enemy_weapon_state_path", "enemy_weapon_log_path",
                "enemy_weapon_confirm_frames", "enemy_weapon_unarmed_confirm_frames",
                "enemy_weapon_vote_window_frames", "enemy_weapon_min_confidence",
                "enemy_weapon_aiming_threshold", "enemy_weapon_firing_threshold",
                "enemy_weapon_lost_grace_ms", "enemy_weapon_shot_source_radius_fraction",
                "enemy_weapon_pursuit_progress_threshold", "enemy_weapon_pursuit_item_radius_fraction",
                "enemy_weapon_rearm_radius_fraction", "enemy_weapon_pistol_cycle_ms",
                "enemy_weapon_shotgun_cycle_ms", "enemy_weapon_rifle_cycle_ms",
                "enemy_weapon_unknown_firearm_cycle_ms", "enemy_weapon_rifle_burst_ms",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 44:
            # v5.0 separates katana, shotgun, rifle and baseball-bat mechanics. Existing profiles
            # inherit conservative defaults without discarding learned vision or combat state.
            for name in (
                "weapon_profiles_enabled",
                "weapon_katana_infinite_durability", "weapon_katana_melee_lethal",
                "weapon_katana_throw_lethal", "weapon_katana_slice_bullets",
                "weapon_katana_throw_min_height_fraction", "weapon_katana_throw_max_height_fraction",
                "weapon_shotgun_shells", "weapon_shotgun_pellets", "weapon_shotgun_spread_degrees",
                "weapon_shotgun_empty_melee_enabled", "weapon_shotgun_empty_melee_strikes",
                "weapon_shotgun_cluster_radius_fraction", "weapon_shotgun_preferred_min_height_fraction",
                "weapon_shotgun_preferred_max_height_fraction",
                "weapon_rifle_magazine_bullets", "weapon_rifle_burst_duration_ms",
                "weapon_rifle_partial_final_burst", "weapon_rifle_preferred_min_height_fraction",
                "weapon_rifle_preferred_max_height_fraction",
                "weapon_baseball_bat_auto_throw_fifth", "weapon_bat_throw_min_height_fraction",
                "weapon_bat_throw_max_height_fraction",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))
        if source_schema < 14:
            # v3.1 switches from generic exploration to the explicit combat objective supplied by
            # the user. The full-control policy learns to finish the level, values disarming blows,
            # and treats death as the dominant negative outcome.
            for name in (
                "full_fist_range_height_fraction", "full_melee_range_height_fraction",
                "full_throw_min_height_fraction", "full_throw_max_height_fraction",
                "full_approach_pulse_ms", "full_approach_strafe_ms",
                "full_weapon_pickup_priority", "full_throw_empty_firearm",
                "full_throw_melee_when_out_of_range", "full_firearm_ammo_guess",
                "full_disarm_item_radius_fraction",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))
        if source_schema < 15:
            for name in ("full_dry_fire_confirm_attempts", "full_shot_feedback_window_ms"):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))
        if source_schema < 16:
            # v3.1.2 removes unsafe random pitch/jump exploration and adds deterministic map
            # patrol, pitch recovery and visual synchronization of the weapon held on screen.
            for name in (
                "full_patrol_scan_steps", "full_patrol_forward_steps",
                "full_stuck_motion_threshold", "full_stuck_turn_after",
                "full_stuck_jump_after", "full_jump_cooldown_ms",
                "full_pitch_return_tolerance_px", "full_pitch_return_step_px",
                "full_max_pitch_offset_px", "full_visual_weapon_sync",
                "full_visual_weapon_min_confidence", "full_enemy_visual_lock_probability",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 18:
            # v3.1.4 turns weapon pickup into a persistent controller instead of alternating
            # mouse-only frames with tiny W taps. It locks one item, holds W continuously, clicks
            # while aligned and ignores distant enemies until the pickup is confirmed.
            for name in (
                "full_pickup_lock_timeout_ms", "full_pickup_lost_grace_ms",
                "full_pickup_lock_match_fraction", "full_pickup_coarse_tolerance_px",
                "full_pickup_fine_tolerance_px", "full_pickup_mouse_step_px",
                "full_pickup_servo_gain", "full_pickup_click_interval_ms",
                "full_pickup_probe_min_area_px", "full_pickup_confirm_missing_frames",
                "full_pickup_interrupt_enemy_height_fraction",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))

        if source_schema < 19:
            # v3.1.5 is based on the supplied four-attempt video. The old pickup distance estimate
            # stopped at a visually large but unreachable pistol, while motion-only dark tracking
            # interpreted enemy limbs/weapons as bullets and starved firearm combat with dodges.
            for name in (
                "full_pickup_min_forward_ms", "full_pickup_max_forward_ms",
                "full_pickup_click_min_area_px", "full_pickup_confirm_min_area_px",
                "full_post_pickup_scan_ms", "full_dodge_min_threat",
                "full_dodge_visual_min_confidence", "full_dodge_emergency_threat",
                "full_dodge_max_consecutive", "full_dodge_firearm_combat_override",
                "full_firearm_fast_lock_probability", "full_firearm_fast_lock_confidence",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))
            # Replace only known historical defaults; preserve deliberate user tuning.
            if int(strategy_raw.get("pickup_close_area_px", 1450)) == 1450:
                strategy_raw["pickup_close_area_px"] = StrategyConfig().pickup_close_area_px
            if int(strategy_raw.get("full_scan_step_px", 120)) == 120:
                strategy_raw["full_scan_step_px"] = StrategyConfig().full_scan_step_px
            if int(strategy_raw.get("full_patrol_scan_steps", 5)) == 5:
                strategy_raw["full_patrol_scan_steps"] = StrategyConfig().full_patrol_scan_steps
            if int(strategy_raw.get("full_patrol_forward_steps", 4)) == 4:
                strategy_raw["full_patrol_forward_steps"] = StrategyConfig().full_patrol_forward_steps
            if int(strategy_raw.get("full_dry_fire_confirm_attempts", 1)) == 1:
                strategy_raw["full_dry_fire_confirm_attempts"] = StrategyConfig().full_dry_fire_confirm_attempts
            if int(strategy_raw.get("full_shot_feedback_window_ms", 360)) == 360:
                strategy_raw["full_shot_feedback_window_ms"] = StrategyConfig().full_shot_feedback_window_ms

        vision_raw = _known_kwargs(VisionConfig, raw.get("vision"))
        if source_schema < 43:
            for name in (
                "enemy_weapon_reference_enabled", "enemy_weapon_reference_min_confidence",
                "enemy_weapon_reference_min_margin", "enemy_weapon_roi_pad_fraction",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))
        if source_schema < 39:
            defaults_vision_v39 = VisionConfig()
            for name in (
                "held_watchdog_enabled", "held_watchdog_window_frames",
                "held_watchdog_weapon_confirm_frames", "held_watchdog_fist_confirm_frames",
                "held_watchdog_unknown_confirm_frames", "held_watchdog_weapon_min_confidence",
                "held_watchdog_fist_min_confidence", "held_watchdog_min_vote_margin",
                "held_watchdog_variant_vote_margin", "held_watchdog_unknown_grace_ms",
                "held_watchdog_firearm_grace_ms", "held_watchdog_attack_occlusion_ms",
                "held_watchdog_throw_fist_lock_ms", "held_watchdog_pickup_expect_ms",
                "held_watchdog_crosshair_min_confidence", "held_watchdog_log_path",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v39, name))
        if source_schema < 29:
            defaults_vision_v29 = VisionConfig()
            for name in (
                "transition_live_gameplay_veto",
                "item_movement_hint_suppression_fraction",
                "floor_item_border_margin_px",
                "floor_item_boundary_reference_confidence",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v29, name))
            defaults_strategy_v29 = StrategyConfig()
            for name in (
                "full_movement_hint_route_seconds", "full_movement_hint_route_pulse_ms",
                "full_movement_hint_turn_px", "full_pickup_min_track_age",
                "full_pickup_high_confidence", "full_pickup_occlusion_abort_ms",
                "full_pickup_occlusion_max_steps",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy_v29, name))
            # Upgrade the exact former horizon default; preserve explicit user calibration.
            try:
                old_horizon = float(strategy_raw.get("full_visual_horizon_min_confidence", 0.62))
            except (TypeError, ValueError):
                old_horizon = 0.62
            if abs(old_horizon - 0.62) <= 1e-6:
                strategy_raw["full_visual_horizon_min_confidence"] = defaults_strategy_v29.full_visual_horizon_min_confidence

        if source_schema < 28:
            defaults_vision_v28 = VisionConfig()
            for name in (
                "reference_pack_enabled", "reference_pack_path",
                "reference_object_min_confidence", "reference_object_min_margin",
                "reference_throwable_override_confidence",
                "reference_scene_enabled", "reference_scene_min_confidence",
                "reference_scene_min_margin", "reference_debris_override_confidence",
                "reference_spawn_override_confidence", "reference_live_boost_confidence",
                "reference_crosshair_enabled", "reference_crosshair_min_confidence",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v28, name))
        if source_schema < 19:
            for name in (
                "bullet_motion_only_threat_enabled", "bullet_motion_red_exclusion_px",
                "bullet_motion_min_age", "bullet_motion_min_speed_px",
                "bullet_visual_min_threat_confidence", "bullet_trail_max_component_area_px",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))
        if source_schema < 16:
            for name in (
                "held_weapon_dark_value_max", "held_weapon_min_area_fraction",
                "held_weapon_min_height_fraction", "held_weapon_melee_aspect_ratio",
                "held_weapon_firearm_min_fill", "full_min_enemy_height_fraction",
                "full_min_enemy_area_fraction",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))
        if source_schema < 15:
            for name in (
                "bullet_trail_enabled", "bullet_trail_min_length_fraction",
                "bullet_trail_max_width_px", "bullet_trail_max_gap_px",
                "bullet_head_min_area_px", "bullet_head_max_area_px",
                "bullet_head_max_size_px", "bullet_head_endpoint_radius_px",
                "bullet_trail_red_s_min", "bullet_trail_red_v_min",
                "bullet_visual_speed_px", "bullet_visual_ray_threat_fraction",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))
        if source_schema < 5:
            if abs(float(vision_raw.get("min_enemy_height_fraction", 0.29)) - 0.29) < 1e-6:
                vision_raw["min_enemy_height_fraction"] = VisionConfig().min_enemy_height_fraction
            if abs(float(vision_raw.get("min_enemy_area_fraction", 0.009)) - 0.009) < 1e-6:
                vision_raw["min_enemy_area_fraction"] = VisionConfig().min_enemy_area_fraction
            vision_raw.setdefault("kill_counter_min_confidence", VisionConfig().kill_counter_min_confidence)
            vision_raw.setdefault("kill_counter_consensus_reads", VisionConfig().kill_counter_consensus_reads)
            vision_raw.setdefault("kill_counter_max_step", VisionConfig().kill_counter_max_step)
        if source_schema < 6:
            vision_raw.setdefault("enemy_min_vertical_axis_ratio", VisionConfig().enemy_min_vertical_axis_ratio)
        if source_schema < 7:
            for name in (
                "position_reference_path", "position_edge_min_confidence",
                "position_good_similarity", "position_min_similarity",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))

        if source_schema < 8:
            old_position_path = str(vision_raw.get("position_reference_path", ""))
            if old_position_path.endswith("corner_home_default.png"):
                vision_raw["position_reference_path"] = VisionConfig().position_reference_path
            for name in ("combat_reference_path", "combat_good_similarity", "combat_min_similarity"):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))

        if source_schema < 11:
            vision_raw.setdefault("enemy_min_upper_support", VisionConfig().enemy_min_upper_support)
            vision_raw.setdefault("enemy_min_head_torso_ratio", VisionConfig().enemy_min_head_torso_ratio)
            strategy_raw.setdefault("prompt_rearm_clear_frames", StrategyConfig().prompt_rearm_clear_frames)
            strategy_raw.setdefault("prompt_rearm_timeout_ms", StrategyConfig().prompt_rearm_timeout_ms)

        if source_schema < 12:
            strategy_raw.setdefault("mode", BotMode.FULL_AUTONOMOUS.value)
            for name in (
                "full_control_enabled", "full_decision_interval_ms", "full_move_pulse_ms",
                "full_dodge_pulse_ms", "full_scan_step_px", "full_scan_vertical_px",
                "full_allow_wasd", "full_allow_jump", "full_allow_pickup", "full_allow_throw",
                "full_restart_on_death", "full_restart_taps", "full_restart_gap_ms",
                "full_target_memory_ms",
            ):
                strategy_raw.setdefault(name, getattr(StrategyConfig(), name))
            for name in (
                "visual_model_path", "temporal_match_distance_fraction", "temporal_live_min_age",
                "outcome_ocr_interval_ms", "level_complete_template_path",
                "level_complete_template_threshold",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))

        if source_schema < 13:
            for name in (
                "death_restart_banner_path", "death_restart_banner_threshold",
                "death_restart_banner_strong_threshold", "death_restart_banner_confirm_frames",
                "death_restart_banner_max_gap_ms", "death_restart_banner_scan_every_frames",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))

        if source_schema < 17:
            # v3.1.3 understands SUPERHOT's shared CRT/glitch transition. It waits until the
            # image stabilizes, then distinguishes death from a cleared level instead of blindly
            # pressing R or granting a completion reward.
            for name in (
                "transition_glitch_enabled", "transition_glitch_threshold",
                "transition_glitch_strong_threshold", "transition_glitch_confirm_frames",
                "transition_glitch_max_gap_ms", "transition_clear_frames",
                "transition_same_level_similarity", "transition_new_level_similarity",
                "transition_min_classify_frames", "transition_min_classify_ms",
                "transition_classify_timeout_ms", "transition_scene_memory_interval_ms",
                "transition_scene_memory_size", "transition_result_hold_ms",
            ):
                vision_raw.setdefault(name, getattr(VisionConfig(), name))

        if source_schema < 20:
            defaults_strategy = StrategyConfig()
            for name in (
                "full_enemy_track_match_fraction", "full_item_track_match_fraction",
                "full_enemy_memory_ms", "full_item_memory_ms", "full_target_lock_ms",
                "full_target_switch_margin", "full_scene_memory_size",
                "full_scene_memory_interval_ms", "full_scene_memory_novelty_threshold",
                "full_progress_good_threshold", "full_wall_score_threshold",
                "full_visual_horizon_enabled", "full_visual_horizon_min_confidence",
                "full_visual_horizon_gain", "full_nav_move_hold_ms",
                "full_nav_turn_step_px", "full_nav_sector_count",
                "full_pickup_progress_timeout_ms", "full_pickup_min_area_growth",
                "full_pickup_stuck_turn_px", "full_close_enemy_override_height_fraction",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy, name))

        if source_schema < 26:
            defaults_vision_v26 = VisionConfig()
            for name in (
                "held_weapon_long_gun_width_fraction", "held_weapon_long_gun_aspect_ratio",
                "held_weapon_shotgun_fill_max", "held_weapon_katana_aspect_ratio",
                "held_weapon_katana_fill_max", "crosshair_reload_enabled",
                "crosshair_crop_fraction", "crosshair_canonical_size_px",
                "crosshair_ring_inner_px", "crosshair_ring_outer_px",
                "crosshair_gradient_percentile", "crosshair_min_gradient",
                "crosshair_min_concentration", "crosshair_ready_angle_degrees",
                "crosshair_reload_angle_degrees", "crosshair_ready_confirm_frames",
                "crosshair_reload_hold_ms",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v26, name))
            defaults_strategy_v26 = StrategyConfig()
            for name in (
                "weapon_pistol_min_shots", "weapon_pistol_max_shots",
                "weapon_shotgun_min_shots", "weapon_shotgun_max_shots",
                "weapon_rifle_max_bullets", "weapon_rifle_burst_size",
                "weapon_baseball_bat_strikes", "weapon_generic_melee_strikes",
                "weapon_require_ready_crosshair", "weapon_crosshair_min_confidence",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy_v26, name))

        if source_schema < 25:
            defaults_strategy_v25 = StrategyConfig()
            for name in (
                "full_timer_urgency_start_fraction", "full_timer_critical_fraction",
                "full_timer_critical_move_scale", "full_idle_watchdog_seconds",
                "full_idle_escape_seconds", "full_idle_force_move_ms",
                "full_idle_escape_move_ms", "full_idle_escape_turn_px",
                "full_max_consecutive_scans", "full_scan_arc_limit_px",
                "full_uncertain_target_wait_ms", "full_uncertain_target_blacklist_ms",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy_v25, name))

        if source_schema < 24:
            defaults_strategy_v24 = StrategyConfig()
            # v3.3.3: a forced level-timeout restart must hold R for a full two seconds.
            # Upgrade shorter values so existing 3.3.2 configs cannot silently keep the old 620 ms pulse.
            try:
                old_timeout_hold = int(strategy_raw.get("full_timeout_restart_hold_ms", 0) or 0)
            except (TypeError, ValueError):
                old_timeout_hold = 0
            if old_timeout_hold < defaults_strategy_v24.full_timeout_restart_hold_ms:
                strategy_raw["full_timeout_restart_hold_ms"] = defaults_strategy_v24.full_timeout_restart_hold_ms

        if source_schema < 23:
            defaults_vision_v23 = VisionConfig()
            # Upgrade only the exact former default. A user-calibrated custom threshold remains
            # untouched, while the stock 3.3.1 detector receives the video-derived safer value.
            try:
                old_glitch_threshold = float(vision_raw.get("transition_glitch_threshold", 0.68))
            except (TypeError, ValueError):
                old_glitch_threshold = 0.68
            if abs(old_glitch_threshold - 0.68) <= 1e-6:
                vision_raw["transition_glitch_threshold"] = defaults_vision_v23.transition_glitch_threshold
            for name in (
                "transition_glitch_continue_threshold", "transition_scene_memory_max_glitch",
                "movement_hint_enabled", "movement_hint_threshold",
                "movement_hint_confirm_frames", "movement_hint_max_gap_ms",
                "movement_hint_scan_every_frames", "full_micro_enemy_enabled",
                "full_micro_enemy_min_area_px", "full_micro_enemy_max_area_fraction",
                "full_micro_enemy_min_height_fraction", "full_micro_enemy_max_height_fraction",
                "full_micro_enemy_min_aspect_ratio", "full_micro_enemy_max_aspect_ratio",
                "full_micro_enemy_min_fill_ratio", "full_micro_enemy_max_total_red_fraction",
                "full_micro_enemy_confirm_frames",
                "full_micro_enemy_match_distance_fraction", "full_micro_enemy_min_confidence",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v23, name))
            defaults_strategy_v23 = StrategyConfig()
            for name in (
                "full_level_timeout_seconds", "full_timeout_restart_hold_ms",
                "full_timeout_restart_retry_seconds", "full_movement_hint_hold_ms",
                "full_movement_hint_cooldown_ms", "full_post_kill_region_guard_ms",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy_v23, name))

        controls_raw_source = raw.get("controls") or {}
        controls_raw = _known_kwargs(ControlConfig, controls_raw_source)
        # Migrate the former F8 start/pause toggle. F7 now starts/resumes, F8 only pauses.
        if "pause_hotkey" not in controls_raw and controls_raw_source.get("start_pause_hotkey"):
            controls_raw["pause_hotkey"] = controls_raw_source["start_pause_hotkey"]
        controls_raw.setdefault("correction_hotkey", ControlConfig().correction_hotkey)
        controls_raw.setdefault("teacher_hotkey", ControlConfig().teacher_hotkey)
        controls_raw.setdefault("start_hotkey", ControlConfig().start_hotkey)
        controls_raw.setdefault("corner_advance_key", ControlConfig().corner_advance_key)

        if "mode" in strategy_raw:
            strategy_raw["mode"] = BotMode(strategy_raw["mode"])
        learning_raw = _known_kwargs(LearningConfig, raw.get("learning"))
        if source_schema < 25:
            defaults_learning_v25 = LearningConfig()
            for name in ("unjustified_idle_penalty", "spin_penalty"):
                learning_raw.setdefault(name, getattr(defaults_learning_v25, name))
        if source_schema < 23:
            learning_raw.setdefault("level_timeout_penalty", LearningConfig().level_timeout_penalty)
        if source_schema < 22:
            defaults_learning_v22 = LearningConfig()
            for name in (
                "correction_takeover_idle_seconds", "correction_return_delay_seconds",
                "correction_mouse_takeover_threshold_px", "correction_native_hook_enabled",
                "correction_fallback_injected_grace_ms",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v22, name))
        if source_schema < 21:
            defaults_learning_v21 = LearningConfig()
            for name in (
                "episode_learning_enabled", "replay_buffer_path", "replay_capacity",
                "episode_summary_path", "policy_registry_dir", "temporal_hidden_dim",
                "ppo_enabled", "ppo_gamma", "ppo_gae_lambda", "ppo_clip_ratio",
                "ppo_policy_lr", "ppo_value_lr", "ppo_epochs", "behavior_clone_lr",
                "correction_demonstration_path", "correction_auto_train",
                "challenger_probability", "champion_min_episodes",
                "champion_promote_margin", "challenger_rollback_margin",
                "curriculum_state_path", "curriculum_initial_stage",
                "hard_example_folder", "hard_example_max_count",
                "causal_credit_window_steps", "causal_credit_decay", "policy_blend_with_q",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v21, name))
        if source_schema < 20:
            defaults_learning_v20 = LearningConfig()
            for name in (
                "navigation_progress_reward", "scene_novelty_reward",
                "pickup_progress_reward", "wall_penalty", "lost_target_penalty",
                "action_timeout_penalty", "unnecessary_pitch_penalty",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v20, name))
        if source_schema < 14:
            defaults_learning = LearningConfig()
            learning_raw.update({
                "kill_reward": defaults_learning.kill_reward,
                "level_complete_reward": defaults_learning.level_complete_reward,
                "miss_reward": defaults_learning.miss_reward,
                "death_reward": defaults_learning.death_reward,
                "survival_reward_per_second": defaults_learning.survival_reward_per_second,
                "pickup_reward": defaults_learning.pickup_reward,
                "disarm_reward": defaults_learning.disarm_reward,
                "throw_reward": defaults_learning.throw_reward,
                "rl_state_path": defaults_learning.rl_state_path,
            })

        if source_schema < 31:
            defaults_vision_v31 = VisionConfig()
            for name in (
                "transition_completion_veto_ms",
                "transition_death_min_glitch_ms",
                "transition_death_confidence",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v31, name))
            defaults_learning_v31 = LearningConfig()
            # Upgrade the historical death reward only when it is still the shipped -80 value.
            try:
                old_death_reward = float(learning_raw.get("death_reward", -80.0))
            except (TypeError, ValueError):
                old_death_reward = -80.0
            if abs(old_death_reward + 80.0) <= 1e-6:
                learning_raw["death_reward"] = defaults_learning_v31.death_reward
            for name in (
                "death_causal_credit_window_steps",
                "death_causal_credit_decay",
                "death_terminal_immediate_fraction",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v31, name))

        if source_schema < 33:
            defaults_vision_v33 = VisionConfig()
            for name in (
                "death_watchdog_enabled", "death_watchdog_target_fps",
                "death_watchdog_capture_backend",
                "death_watchdog_threshold", "death_watchdog_strong_threshold",
                "death_watchdog_continue_threshold", "death_watchdog_clear_threshold",
                "death_watchdog_confirm_hits", "death_watchdog_confirm_window",
                "death_watchdog_clear_frames", "death_watchdog_rearm_frames",
                "death_watchdog_min_active_ms", "death_watchdog_post_clear_delay_ms",
                "death_watchdog_cooldown_ms", "death_watchdog_log_path",
                "death_watchdog_frame_dir", "death_watchdog_save_frames",
            ):
                vision_raw.setdefault(name, getattr(defaults_vision_v33, name))


        if source_schema < 34:
            defaults_strategy_v34 = StrategyConfig()
            for name in (
                "anti_stuck_enabled", "anti_stuck_target_fps", "anti_stuck_capture_backend",
                "anti_stuck_visual_progress_threshold", "anti_stuck_physical_confirm_seconds",
                "anti_stuck_logical_confirm_seconds", "anti_stuck_idle_confirm_seconds",
                "anti_stuck_same_action_repeats", "anti_stuck_cycle_repeats",
                "anti_stuck_recovery_timeout_seconds", "anti_stuck_recovery_success_threshold",
                "anti_stuck_recovery_success_frames", "anti_stuck_max_recovery_stage",
                "anti_stuck_stage1_turn_px", "anti_stuck_stage1_move_ms",
                "anti_stuck_stage2_turn_px", "anti_stuck_stage2_move_ms",
                "anti_stuck_stage3_turn_px", "anti_stuck_stage3_move_ms",
                "anti_stuck_hard_reset_hold_ms", "anti_stuck_log_path",
                "anti_stuck_frame_dir", "anti_stuck_save_frames",
                "anti_stuck_memory_path", "anti_stuck_memory_max_scenes",
            ):
                strategy_raw.setdefault(name, getattr(defaults_strategy_v34, name))
            defaults_learning_v34 = LearningConfig()
            for name in ("anti_stuck_penalty", "anti_stuck_recovery_reward", "hard_stuck_penalty"):
                learning_raw.setdefault(name, getattr(defaults_learning_v34, name))

        if source_schema < 38:
            defaults_learning_v38 = LearningConfig()
            for name in (
                "safe_speed_enabled", "safe_speed_state_path", "safe_speed_target_seconds",
                "safe_speed_max_time_bonus", "safe_speed_max_improvement_bonus",
                "safe_speed_time_penalty_per_second", "safe_speed_defensive_time_scale",
                "safe_speed_navigation_forward_bonus", "safe_speed_promotion_min_gain_fraction",
                "safe_speed_max_death_regression", "safe_speed_completion_tolerance",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v38, name))

        if source_schema < 47:
            defaults_learning_v47 = LearningConfig()
            for name in (
                "active_game_time_enabled", "active_game_time_state_path",
                "active_game_time_log_path", "active_game_time_target_seconds",
                "active_game_time_idle_rate", "active_game_time_translation_rate",
                "active_game_time_mouse_full_speed_px_s", "active_game_time_attack_rate",
                "active_game_time_attack_pulse_seconds", "active_game_time_visual_motion_gain",
                "active_game_time_visual_progress_gain", "active_game_time_max_sample_seconds",
                "active_game_time_save_interval_seconds", "active_game_time_max_bonus",
                "active_game_time_max_improvement_bonus", "active_game_time_penalty_per_second",
                "active_game_time_promotion_min_gain_fraction",
                "active_game_time_max_regression_fraction",
            ):
                learning_raw.setdefault(name, getattr(defaults_learning_v47, name))

        overlay_raw = _known_kwargs(OverlayConfig, raw.get("overlay"))
        if source_schema < 30 and str(overlay_raw.get("anchor", "top_left")) == "top_left":
            # v3.7 moves the always-on gameplay HUD to the user-requested upper-right corner.
            overlay_raw["anchor"] = "top_right"

        safety_raw = _known_kwargs(SafetyConfig, raw.get("safety"))
        if source_schema < 24:
            try:
                old_max_hold = int(safety_raw.get("max_key_hold_ms", 0) or 0)
            except (TypeError, ValueError):
                old_max_hold = 0
            safety_raw["max_key_hold_ms"] = max(
                old_max_hold,
                int(StrategyConfig().full_timeout_restart_hold_ms),
                int(SafetyConfig().max_key_hold_ms),
            )
        if source_schema < 4:
            old_max_hold = int(safety_raw.get("max_key_hold_ms", 0) or 0)
            if old_max_hold <= 500:
                safety_raw["max_key_hold_ms"] = SafetyConfig().max_key_hold_ms
        return cls(
            schema_version=47,
            window=WindowConfig(**_known_kwargs(WindowConfig, raw.get("window"))),
            capture=CaptureConfig(**_known_kwargs(CaptureConfig, raw.get("capture"))),
            rois=rois,
            vision=VisionConfig(**vision_raw),
            audio=AudioConfig(**_known_kwargs(AudioConfig, raw.get("audio"))),
            controls=ControlConfig(**controls_raw),
            strategy=StrategyConfig(**strategy_raw),
            learning=LearningConfig(**learning_raw),
            campaign=CampaignConfig(**_known_kwargs(CampaignConfig, raw.get("campaign"))),
            overlay=OverlayConfig(**overlay_raw),
            safety=SafetyConfig(**safety_raw),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["strategy"]["mode"] = self.strategy.mode.value
        for field_info in fields(RoiConfig):
            rect = getattr(self.rois, field_info.name)
            data["rois"][field_info.name] = rect.as_list()
        return data

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
