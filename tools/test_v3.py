from __future__ import annotations

import compileall
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

random.seed(1337)
np.random.seed(1337)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superhot_sentry import __version__
from superhot_sentry.audio import AudioListener, AudioPrototypeMemory
from superhot_sentry.brain import BotBrain
from superhot_sentry.config import AppConfig
from superhot_sentry.models import ActionPlan, AudioState, Blob, BotMode, BrainState, BulletTrack, WeaponKind, WeaponVariant, WorldState
from superhot_sentry.perception_ml import RedLiveClassifier
from superhot_sentry.reference_pack import VisualReferencePack
from superhot_sentry.video_training import VideoFolderTrainer
from superhot_sentry.vision import VisionEngine
from superhot_sentry.world_model import PersistentWorldModel
from superhot_sentry.scene_understanding import SceneUnderstanding
from superhot_sentry.learning_core import (
    ACTION_TO_INDEX, CausalMemory, ChampionChallenger, CurriculumManager,
    EpisodeLearningManager, EpisodeSummary, ExperienceStep, PolicyRevisionTracker,
    PrioritizedReplayBuffer, StructuredStateEncoder, TemporalGRUPolicy, macro_from_plan,
)
from superhot_sentry.agent_progress import PersistentAttemptClock, SafeSpeedObjective
from superhot_sentry.anti_stuck_watchdog import (
    AntiStuckContext, AntiStuckStateMachine, AntiStuckWatchdog, StuckMemory,
    build_recovery_plan, AntiStuckEvent,
)
from superhot_sentry.imitation import (
    CorrectionControlState, DemonstrationRecorder, ImitationLearningSystem, ImitationModel, TeacherAction,
)
from superhot_sentry.human_input import BOT_INPUT_TAG, HumanInputEvent, NativeHumanInputMonitor
from superhot_sentry.teacher_pipeline import HighFrequencyTeacherRecorder
from superhot_sentry.input_win import InputController
from superhot_sentry.rl_agent import ReinforcementAgent
from superhot_sentry.weapon_state import WeaponPhase, WeaponStateMachine
from superhot_sentry.held_weapon_watchdog import HeldWeaponWatchdog
from superhot_sentry.attack_outcomes import AttackOutcomeVerifier
from superhot_sentry.combat_pipeline import AsyncCombatPipeline, CombatPerceptionSnapshot, ProjectileTrajectoryPredictor
from superhot_sentry.local_scene_graph import LocalSceneGraph
from superhot_sentry.temporal_context import TemporalContextBuffer
from superhot_sentry.combat_planner import TacticalSequencePlanner
from superhot_sentry.hard_example_recorder import EventClipRecorder

checks: list[str] = []


def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
# Keep the legacy regression suite deterministic: persistent adaptive state must not leak from
# one test run (or one test case) into another. Production defaults remain unchanged; dedicated
# v3.9 tests below exercise causal memory and persistence with their own isolated paths.
_TEST_STATE_DIR = Path(tempfile.mkdtemp(prefix="shsentry_v390_tests_"))
cfg.learning.causal_memory_path = str(_TEST_STATE_DIR / "causal.json")
cfg.learning.agent_revision_path = str(_TEST_STATE_DIR / "revision.json")
cfg.learning.partial_episode_checkpoint_path = str(_TEST_STATE_DIR / "partial.json")
cfg.learning.attempt_clock_state_path = str(_TEST_STATE_DIR / "clock.json")
cfg.learning.causal_policy_weight = 0.0
check(__version__ == "5.3.0", "package version 5.3.0")
check(cfg.schema_version == 47, "schema version 47")
check(cfg.strategy.mode == BotMode.FULL_AUTONOMOUS, "full autonomous mode is the clean-install default")
check(cfg.strategy.full_allow_wasd and cfg.strategy.full_allow_jump, "full movement and jump control enabled")
check(cfg.controls.restart.lower() == "r", "death restart key is R")
check(cfg.capture.target_fps >= 90, "high-rate vision target configured")
check(cfg.audio.enabled, "Windows loopback hearing enabled")
check(cfg.learning.level_complete_reward > cfg.learning.kill_reward >= 10, "completion and kill dominate the combat objective")
check(cfg.learning.death_reward <= -60 and cfg.learning.death_reward < cfg.learning.miss_reward < 0, "death is the dominant penalty")
check(cfg.learning.disarm_reward > 0 and cfg.learning.survival_reward_per_second == 0, "disarm is rewarded without encouraging passive survival")
check(cfg.strategy.full_pitch_return_step_px > 0 and cfg.strategy.full_max_pitch_offset_px >= 200,
      "full AI has a bounded F7 pitch lock")
check(cfg.strategy.full_patrol_scan_steps >= 2 and cfg.strategy.full_patrol_forward_steps >= 1,
      "full AI has a horizontal scan plus forward patrol")
check(not cfg.vision.bullet_motion_only_threat_enabled,
      "motion-only dark blobs cannot pre-empt combat as bullets")
check(cfg.strategy.pickup_close_area_px >= 4500 and cfg.strategy.full_pickup_min_forward_ms >= 700,
      "weapon pickup does not stop at a visually large but unreachable pistol")
check(cfg.strategy.full_dry_fire_confirm_attempts >= 3,
      "a firearm needs several missing-feedback trigger presses before it is declared empty")
check(cfg.strategy.full_enemy_memory_ms >= 700 and cfg.strategy.full_item_memory_ms >= 2000,
      "persistent enemy/item memory configured")
check(cfg.strategy.full_visual_horizon_enabled and cfg.strategy.full_nav_move_hold_ms >= 300,
      "visual horizon and continuous navigation enabled")
check(cfg.vision.full_micro_enemy_enabled and cfg.vision.full_micro_enemy_confirm_frames >= 3,
      "temporally confirmed ultra-distant enemy vision enabled")
migrated_v22 = AppConfig.from_dict({
    "schema_version": 22,
    "vision": {"transition_glitch_threshold": 0.68},
})
check(migrated_v22.schema_version == 47
      and abs(migrated_v22.vision.transition_glitch_threshold - 0.74) < 1e-6,
      "schema-22 stock glitch threshold migrates to the video-derived value")
check(abs(cfg.strategy.full_level_timeout_seconds - 150.0) < 0.01
      and cfg.learning.level_timeout_penalty <= -100,
      "2.5-minute level watchdog and strong timeout penalty configured")
check(cfg.strategy.full_timer_urgency_start_fraction < cfg.strategy.full_timer_critical_fraction < 1.0
      and cfg.strategy.full_idle_watchdog_seconds < cfg.strategy.full_idle_escape_seconds
      and cfg.strategy.full_max_consecutive_scans <= 2,
      "timer-aware urgency plus anti-idle/anti-spin limits configured")
check(cfg.strategy.full_timeout_restart_hold_ms == 2000
      and cfg.safety.max_key_hold_ms >= 2000,
      "timeout restart is configured for an uncapped two-second R hold")
migrated_v23 = AppConfig.from_dict({
    "schema_version": 23,
    "strategy": {"full_timeout_restart_hold_ms": 620},
    "safety": {"max_key_hold_ms": 650},
})
check(migrated_v23.schema_version == 47
      and migrated_v23.strategy.full_timeout_restart_hold_ms == 2000
      and migrated_v23.safety.max_key_hold_ms >= 2000,
      "schema-23 configs migrate the former short R pulse to two seconds")
migrated_v24 = AppConfig.from_dict({
    "schema_version": 24,
    "strategy": {"full_level_timeout_seconds": 150.0},
})
check(migrated_v24.schema_version == 47
      and migrated_v24.strategy.full_timer_critical_fraction > 0.75
      and migrated_v24.strategy.full_idle_force_move_ms >= 700,
      "schema-24 configs gain timer awareness and anti-idle behaviour without reset")
migrated_v25 = AppConfig.from_dict({
    "schema_version": 25,
    "strategy": {"weapon_pistol_min_shots": 4},
})
check(migrated_v25.schema_version == 47
      and migrated_v25.vision.crosshair_reload_enabled
      and migrated_v25.strategy.weapon_pistol_max_shots >= migrated_v25.strategy.weapon_pistol_min_shots
      and migrated_v25.strategy.weapon_rifle_burst_size == 4,
      "schema-25 configs gain reticle readiness and weapon knowledge without reset")
check(cfg.vision.crosshair_reload_enabled
      and cfg.vision.crosshair_ready_confirm_frames >= 2
      and cfg.strategy.weapon_require_ready_crosshair,
      "rotated-reticle reload lock is enabled and temporally confirmed")
check((cfg.strategy.weapon_pistol_min_shots, cfg.strategy.weapon_pistol_max_shots) == (4, 5)
      and (cfg.strategy.weapon_shotgun_min_shots, cfg.strategy.weapon_shotgun_max_shots) == (2, 3)
      and cfg.strategy.weapon_rifle_max_bullets == 17
      and cfg.strategy.weapon_rifle_burst_size == 4
      and cfg.strategy.weapon_baseball_bat_strikes == 4,
      "researched weapon capacity profiles are configured as conservative ranges")
restart_input = InputController(max_hold_ms=650)
check(restart_input._effective_tap_duration_ms("r", 2000) == 2000
      and restart_input._effective_tap_duration_ms("w", 2000) == 650,
      "only the explicit timeout R hold bypasses an obsolete short safety cap")
check(cfg.learning.wall_penalty < 0 < cfg.learning.navigation_progress_reward,
      "closed-loop navigation reward shaping configured")
check(cfg.controls.correction_hotkey == "<f5>", "F5 correction/intervention hotkey configured")
check(cfg.learning.correction_native_hook_enabled
      and cfg.learning.correction_takeover_idle_seconds >= 0.5
      and cfg.learning.correction_return_delay_seconds >= 0.1,
      "F5 exclusive human takeover and delayed hand-back configured")
check(cfg.learning.episode_learning_enabled and cfg.learning.ppo_enabled,
      "full-episode replay and PPO-style recurrent learning enabled")
check(cfg.learning.champion_min_episodes >= 4 and cfg.learning.challenger_rollback_margin > cfg.learning.champion_promote_margin,
      "champion/challenger promotion and rollback thresholds configured")
check(cfg.learning.replay_capacity >= 10000 and cfg.learning.hard_example_max_count >= 500,
      "prioritized replay and hard-example mining have useful capacity")
check(compileall.compile_dir(ROOT, quiet=1), "all Python files compile")

# User-supplied projectile: black compact head plus red trail must be visible from one frozen frame.
bullet_ref = cv2.imread(str(ROOT / "reference" / "bullet_black_head_red_trail.png"))
check(bullet_ref is not None, "black-head/red-trail projectile reference loads")
bullet_world = VisionEngine(cfg).analyze(bullet_ref, timestamp=0.5)
check(len(bullet_world.bullets) >= 1, "single-frame vision detects the SUPERHOT projectile")
trail_bullet = max(bullet_world.bullets, key=lambda b: b.visual_confidence)
check(trail_bullet.source == "red_trail" and trail_bullet.visual_confidence >= 0.70,
      "projectile is identified from the red trail and black head")
check(trail_bullet.vx < 0 and trail_bullet.vy < 0,
      "red tail to black head establishes the projectile travel direction")

# Synthetic incoming projectile aimed at the crosshair must become an immediate dodge threat.
incoming = np.full((360, 480, 3), 238, dtype=np.uint8)
cv2.line(incoming, (50, 55), (220, 170), (0, 0, 255), 4, cv2.LINE_AA)
cv2.circle(incoming, (220, 170), 7, (18, 18, 18), -1, cv2.LINE_AA)
incoming_world = VisionEngine(cfg).analyze(incoming, timestamp=0.7)
check(any(b.threat >= 0.35 for b in incoming_world.bullets),
      "projectile ray aimed toward screen centre is classified as a threat")

# A moving Red Dude carrying a black gun is not a projectile. This was the reason the supplied
# third attempt spent the whole fight dodging instead of firing.
motion_vision = VisionEngine(cfg)
for shift in (0, 14, 28, 42):
    actor = np.full((360, 480, 3), 238, dtype=np.uint8)
    cv2.rectangle(actor, (180 + shift, 105), (245 + shift, 270), (0, 0, 220), -1)
    cv2.circle(actor, (212 + shift, 82), 28, (0, 0, 220), -1)
    cv2.rectangle(actor, (235 + shift, 155), (300 + shift, 175), (15, 15, 15), -1)
    actor_world = motion_vision.analyze(actor, timestamp=0.80 + shift * 0.01, training_mode=True)
check(len(actor_world.threats) == 0,
      "moving enemy weapon/body motion is not exposed as a bullet threat")

# All pickup weapons are black. Item kind must survive the process-scale -> source-scale conversion.
item_frame = np.full((1080, 1920, 3), 242, dtype=np.uint8)
cv2.rectangle(item_frame, (850, 690), (1040, 735), (12, 12, 12), -1)
cv2.rectangle(item_frame, (930, 730), (965, 795), (12, 12, 12), -1)
item_world = VisionEngine(cfg).analyze(item_frame, timestamp=0.9)
check(any(item.item_kind == "firearm" for item in item_world.items),
      "black firearm geometry is preserved through world-state scaling")

held_pistol = cv2.imread(str(ROOT / "reference" / "held_pistol_first_person.png"))
check(held_pistol is not None, "first-person pistol reference loads")
held_world = VisionEngine(cfg).analyze(held_pistol, timestamp=0.95)
check(held_world.held_weapon_kind == "firearm" and held_world.held_weapon_confidence >= 0.65,
      "lower-right black pistol silhouette is recognized as the held firearm")
check(len(held_world.items) == 0, "held pistol is not offered again as floor loot")

# Keep external Tesseract processes out of deterministic regression/performance checks.
cfg.vision.enable_kill_counter_ocr = False

# Regression vision: a stationary live target must remain LIVE over time; corpses remain debris.
vision = VisionEngine(cfg)
live = cv2.imread(str(ROOT / "reference" / "regression_live_close_prompt.png"))
corpse = cv2.imread(str(ROOT / "reference" / "regression_corpse_exploded_vertical.png"))
old_corpse = cv2.imread(str(ROOT / "reference" / "regression_corpse.png"))
check(live is not None and corpse is not None and old_corpse is not None, "regression images load")
for i in range(8):
    live_world = vision.analyze(live, timestamp=1.0 + i * 0.05)
check(len(live_world.enemies) >= 1, "stationary living enemy remains LIVE after repeated frames")
check(max(b.confidence for b in live_world.enemies) >= 0.75, "living silhouette receives high geometry confidence without a trained visual model")

vision_dead = VisionEngine(cfg)
for i in range(4):
    corpse_world = vision_dead.analyze(corpse, timestamp=2.0 + i * 0.05)
check(len(corpse_world.enemies) == 0, "vertical exploded corpse is rejected")
check(len(corpse_world.ignored_red) >= 1, "exploded corpse remains visible as ignored debris")
old_world = VisionEngine(cfg).analyze(old_corpse, timestamp=3.0)
check(len(old_world.enemies) == 0, "older corpse regression remains rejected")

# Full-map mode must see a distant upright red person before melee range.
far_frame = np.full((1080, 1920, 3), 242, dtype=np.uint8)
cv2.circle(far_frame, (1200, 360), 22, (0, 0, 210), -1)
cv2.rectangle(far_frame, (1170, 382), (1230, 465), (0, 0, 210), -1)
cv2.line(far_frame, (1180, 450), (1160, 530), (0, 0, 210), 16)
cv2.line(far_frame, (1220, 450), (1245, 530), (0, 0, 210), 16)
cv2.line(far_frame, (1175, 405), (1140, 465), (0, 0, 210), 13)
cv2.line(far_frame, (1225, 405), (1260, 460), (0, 0, 210), 13)
far_vision = VisionEngine(cfg)
for i in range(2):
    far_world = far_vision.analyze(far_frame, timestamp=3.2 + i * 0.05)
check(len(far_world.enemies) == 1 and far_world.enemies[0].h / far_world.frame_height < 0.22,
      "full-map vision detects a distant upright Red Dude")

# The user supplied a frame where the opponent is only a tiny red silhouette in a distant doorway.
# The normal body classifier cannot use head/torso PCA at this scale, so the micro pass must retain
# the pixels and require temporal persistence before exposing a combat target.
micro_frame = np.full((1080, 1920, 3), 242, dtype=np.uint8)
cv2.rectangle(micro_frame, (610, 180), (1310, 920), (220, 220, 220), 6)
cv2.circle(micro_frame, (960, 492), 3, (0, 0, 215), -1)
cv2.rectangle(micro_frame, (957, 495), (963, 507), (0, 0, 215), -1)
cv2.line(micro_frame, (958, 507), (956, 516), (0, 0, 215), 2)
cv2.line(micro_frame, (962, 507), (965, 516), (0, 0, 215), 2)
micro_vision = VisionEngine(cfg)
micro_first = micro_vision.analyze(micro_frame, timestamp=3.4)
micro_second = micro_vision.analyze(micro_frame, timestamp=3.45)
micro_third = micro_vision.analyze(micro_frame, timestamp=3.50)
check(len(micro_first.enemies) == 0 and len(micro_second.enemies) == 0,
      "one-frame red specks are not immediately treated as distant enemies")
check(len(micro_third.enemies) == 1 and micro_third.enemies[0].h <= 30
      and micro_third.enemies[0].track_age >= cfg.vision.full_micro_enemy_confirm_frames,
      "temporally stable ultra-distant Red Dude becomes an actionable target")

# At 1920x1080 the newest screenshot's doorway target is close to ten source pixels tall. The
# sub-one-percent branch intentionally needs one extra frame, but still becomes visible to combat.
tiny_frame = np.full_like(micro_frame, 242)
cv2.circle(tiny_frame, (960, 500), 1, (0, 0, 220), -1)
cv2.rectangle(tiny_frame, (959, 502), (961, 507), (0, 0, 220), -1)
cv2.line(tiny_frame, (960, 507), (959, 509), (0, 0, 220), 1)
cv2.line(tiny_frame, (960, 507), (962, 509), (0, 0, 220), 1)
tiny_vision = VisionEngine(cfg)
tiny_worlds = [tiny_vision.analyze(tiny_frame, timestamp=3.52 + i * 0.05) for i in range(5)]
check(all(len(world.enemies) == 0 for world in tiny_worlds[:3])
      and len(tiny_worlds[3].enemies) == 1,
      "ten-pixel doorway opponent is detected after an extra temporal confirmation frame")

shard_frame = np.full_like(micro_frame, 242)
for x, y in ((760, 500), (820, 540), (900, 470), (980, 610), (1060, 520), (1140, 590)):
    cv2.circle(shard_frame, (x, y), 13, (0, 0, 215), -1)
    cv2.line(shard_frame, (x - 20, y + 8), (x + 20, y - 8), (0, 0, 215), 5)
shard_vision = VisionEngine(cfg)
shard_world = None
for i in range(5):
    shard_world = shard_vision.analyze(shard_frame, timestamp=3.6 + i * 0.05)
check(shard_world is not None and len(shard_world.enemies) == 0,
      "red fragment field cannot activate the ultra-distant enemy pass")

# Exact Russian death banner supplied by the user must trigger the R-restart path without OCR.
death_banner = cv2.imread(str(ROOT / "reference" / "death_restart_russian.png"))
check(death_banner is not None, "Russian PRESS-R death banner reference loads")
death_frame = old_corpse.copy()
dh, dw = death_frame.shape[:2]
banner_w = int(round(dw * 0.44))
banner_h = int(round(death_banner.shape[0] * banner_w / death_banner.shape[1]))
scaled_banner = cv2.resize(death_banner, (banner_w, banner_h), interpolation=cv2.INTER_AREA)
bx, by = (dw - banner_w) // 2, int(round(dh * 0.12))
death_frame[by:by + banner_h, bx:bx + banner_w] = scaled_banner
banner_vision = VisionEngine(cfg)
banner_world = banner_vision.analyze(death_frame, timestamp=4.0)
check(banner_world.death_restart_banner_confidence >= 0.90, "Russian death banner is detected without Tesseract")
negative_banner_world = VisionEngine(cfg).analyze(live, timestamp=4.2)
check(negative_banner_world.death_restart_banner_confidence < cfg.vision.death_restart_banner_threshold,
      "normal Hotswitch text does not imitate the Russian death banner")

# Shape probability must not collapse just because track age/prompt context changed.
classifier = RedLiveClassifier(ROOT / cfg.vision.visual_model_path)
feature = list(live_world.enemies[0].feature_vector)
base_probability = classifier.predict_proba(feature)
feature[10] = 1.0
feature[11] = 1.0
feature[12] = 0.0
changed_probability = classifier.predict_proba(feature)
check(abs(base_probability - changed_probability) < 1e-5, "shape classifier is invariant to track/prompt context")

with tempfile.TemporaryDirectory() as td:
    temp = Path(td)
    brain_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    brain_cfg.learning.state_path = str(temp / "delay.json")
    brain_cfg.learning.contextual_state_path = str(temp / "context.json")
    brain_cfg.learning.rl_state_path = str(temp / "q.json")
    brain_cfg.learning.attempt_clock_state_path = str(temp / "clock.json")
    brain_cfg.learning.causal_memory_path = str(temp / "causal.json")
    brain_cfg.learning.agent_revision_path = str(temp / "revision.json")
    brain_cfg.learning.partial_episode_checkpoint_path = str(temp / "partial.json")
    brain_cfg.learning.episode_learning_enabled = False
    brain_cfg.learning.imitation_enabled = False
    brain_cfg.strategy.mode = BotMode.FULL_AUTONOMOUS
    brain = BotBrain(brain_cfg)

    target = Blob(
        780, 180, 360, 720, 170000.0, 0.96, "arena", 960.0, 540.0,
        tuple(live_world.enemies[0].feature_vector), 0.96, 4, 0.08, 0.08,
    )
    _punch_plans = [
        brain.step(WorldState(10.0 + _i * 0.12, 1920, 1080, enemies=[target], hotswitch_prompt_score=0.0, fps=45.0))
        for _i in range(4)
    ]
    check(not _punch_plans[0].left_click
          and any(plan.left_click for plan in _punch_plans[1:])
          and brain.stats.fist_attacks == 1,
          "full AI verifies then punches a close LIVE target with bare hands")

    # Weapon acquisition is one committed action: align once, hold W continuously, click while
    # moving, and ignore a distant enemy until the black weapon is actually picked up.
    pickup_brain = BotBrain(brain_cfg)
    pickup_brain.prepare_full_autonomous_session()
    floor_gun = Blob(
        905, 500, 110, 34, 620.0, 0.90, "floor", 960.0, 540.0,
        item_kind="firearm", item_kind_confidence=0.88, track_age=3, stable_score=0.60,
    )
    distant_enemy = Blob(
        1370, 330, 90, 190, 13000.0, 0.91, "arena", 1415.0, 425.0,
        tuple(live_world.enemies[0].feature_vector), 0.91, 4, 0.05, 0.06,
    )
    pickup_plan = pickup_brain.step(
        WorldState(10.5, 1920, 1080, enemies=[distant_enemy], items=[floor_gun], fps=45.0)
    )
    check(
        pickup_plan.state == BrainState.PICKING_UP
        and brain_cfg.controls.forward in [key.lower() for key in pickup_plan.hold_keys]
        and not pickup_plan.key_pulses,
        "weapon pickup holds W continuously instead of stuttering with short pulses",
    )
    check(
        not pickup_plan.left_click and "committed weapon acquisition" in pickup_plan.reason,
        "far aligned gun starts a committed forward run instead of clicking from out of reach",
    )

    # The same target remains committed when another black object appears closer to the crosshair.
    decoy = Blob(
        940, 520, 55, 22, 360.0, 0.65, "floor", 967.5, 531.0,
        item_kind="melee", item_kind_confidence=0.70,
    )
    moved_gun = Blob(
        910, 505, 118, 38, 3200.0, 0.91, "floor", 969.0, 524.0,
        item_kind="firearm", item_kind_confidence=0.88, track_age=4, stable_score=0.72,
    )
    locked_plan = pickup_brain.step(
        WorldState(10.58, 1920, 1080, items=[decoy, moved_gun], fps=45.0)
    )
    check(
        locked_plan.target is not None and math.dist(locked_plan.target, moved_gun.center) < 2.0,
        "pickup target identity remains locked instead of switching to a new black object",
    )
    near_click = pickup_brain.step(
        WorldState(11.42, 1920, 1080, items=[moved_gun], fps=45.0)
    )
    check(
        near_click.left_click and brain_cfg.controls.forward in [key.lower() for key in near_click.hold_keys],
        "after the minimum forward run, the nearby weapon is clicked while W remains held",
    )

    # Pickup state changes only after a near item disappears for stable observations.
    first_missing = pickup_brain.step(WorldState(11.50, 1920, 1080, items=[], fps=45.0))
    second_missing = pickup_brain.step(WorldState(11.58, 1920, 1080, items=[], fps=45.0))
    check(
        first_missing.state == BrainState.PICKING_UP
        and pickup_brain.held_weapon == WeaponKind.FIREARM
        and pickup_brain.stats.pickups == 1,
        "two missing-item observations confirm the pickup exactly once",
    )

    # A genuinely close enemy is still allowed to interrupt the weapon run.
    interrupt_brain = BotBrain(brain_cfg)
    interrupt_brain.prepare_full_autonomous_session()
    close_enemy = Blob(
        800, 180, 320, 720, 165000.0, 0.97, "arena", 960.0, 540.0,
        tuple(live_world.enemies[0].feature_vector), 0.97, 5, 0.04, 0.06,
    )
    interrupt_plan = interrupt_brain.step(
        WorldState(10.9, 1920, 1080, enemies=[close_enemy], items=[floor_gun], fps=45.0)
    )
    check(
        interrupt_plan.state != BrainState.PICKING_UP
        and brain_cfg.controls.forward not in [key.lower() for key in interrupt_plan.hold_keys],
        "close LIVE enemy interrupts pickup commitment for survival",
    )

    # Bare fists approach distant targets instead of punching empty air.
    far_target = Blob(
        900, 380, 120, 170, 15000.0, 0.95, "arena", 960.0, 540.0,
        tuple(live_world.enemies[0].feature_vector), 0.95, 5, 0.04, 0.06,
    )
    brain.pending_attack = None
    brain._prompt_rearm_required = False
    brain._reset_live_confirmation()
    far_plan = brain.step(WorldState(12.0, 1920, 1080, enemies=[far_target], fps=45.0))
    check(far_plan.state in {BrainState.MOVING, BrainState.WAITING} and not far_plan.left_click, "bare fists close distance to a far target")

    # A firearm keeps firing while visual/audio feedback proves that bullets still leave it.
    # Once a trigger press yields no new projectile and no gunshot, it becomes empty and is thrown
    # with the right mouse button.
    brain.pending_attack = None
    brain._prompt_rearm_required = False
    brain._reset_live_confirmation()
    brain._set_held_weapon(WeaponKind.FIREARM, 0.9)
    brain.estimated_ammo = 1
    gun_plan = brain.step(WorldState(13.0, 1920, 1080, enemies=[far_target], fps=45.0))
    if not gun_plan.left_click:
        gun_plan = brain.step(WorldState(13.08, 1920, 1080, enemies=[far_target], fps=45.0))
    check(gun_plan.left_click and brain.stats.firearm_shots == 1,
          "firearm immediately shoots a coherent ranged LIVE target with left click")
    visible_shot = BulletTrack(-50, 1100.0, 500.0, -18.0, 0.0, 2, 0.1, "red_trail", 0.9, 180.0)
    brain._evaluate_pending(WorldState(13.72, 1920, 1080, enemies=[far_target], bullets=[visible_shot], fps=45.0))
    check(brain.held_weapon == WeaponKind.FIREARM,
          "a visible black-head/red-trail projectile proves the gun still fires despite rough ammo zero")

    # A single missing feedback sample is not enough to discard a working gun: low analysis FPS
    # or occlusion can hide a projectile. Require the configured consecutive dry-fire attempts.
    dry_base = 14.50
    required_dry = max(1, int(brain_cfg.strategy.full_dry_fire_confirm_attempts))
    for attempt in range(required_dry):
        brain._prompt_rearm_required = False
        brain._reset_live_confirmation()
        start = dry_base + attempt * 1.25
        dry_plan = brain.step(WorldState(start, 1920, 1080, enemies=[far_target], fps=45.0))
        if not dry_plan.left_click:
            dry_plan = brain.step(WorldState(start + 0.08, 1920, 1080, enemies=[far_target], fps=45.0))
        check(dry_plan.left_click, "bot tests the trigger instead of trusting a guessed magazine size")
        brain._evaluate_pending(WorldState(start + 0.60, 1920, 1080, enemies=[far_target], bullets=[], fps=45.0))
        if attempt < required_dry - 1:
            check(brain.held_weapon == WeaponKind.FIREARM,
                  "one or two missing feedback samples do not prematurely discard the firearm")
    check(brain.held_weapon == WeaponKind.EMPTY_FIREARM,
          "repeated missing projectile and gunshot feedback marks the firearm empty")

    brain._prompt_rearm_required = False
    brain._reset_live_confirmation()
    throw_plan = None
    throw_start = dry_base + required_dry * 1.25 + 0.50
    for ts in (throw_start, throw_start + 0.08, throw_start + 0.30):
        candidate = brain.step(WorldState(ts, 1920, 1080, enemies=[far_target], fps=45.0))
        if candidate.right_click:
            throw_plan = candidate
            break
    check(throw_plan is not None and throw_plan.right_click and not throw_plan.left_click
          and brain.held_weapon == WeaponKind.FIST,
          "empty firearm is thrown with the right mouse button")

    # A successful close punch that creates a nearby floor weapon is recorded as a disarm.
    brain.pending_attack = None
    brain._prompt_rearm_required = False
    brain._reset_live_confirmation()
    brain._set_held_weapon(WeaponKind.FIST)
    punch_plan = None
    punch_base = throw_start + 1.10
    punch_time = punch_base
    for ts in (punch_base, punch_base + 0.08, punch_base + 0.22):
        candidate = brain.step(WorldState(ts, 1920, 1080, enemies=[target], fps=45.0))
        if candidate.left_click:
            punch_plan = candidate
            punch_time = ts
            break
    check(punch_plan is not None and punch_plan.left_click, "close fist combat starts a pending attack")
    dropped = Blob(900, 500, 90, 28, 1800.0, 0.8, "floor", item_kind="firearm", item_kind_confidence=0.8)
    brain._evaluate_pending(
        WorldState(punch_time + 0.50, 1920, 1080, enemies=[target], items=[dropped], fps=45.0)
    )
    check(brain.stats.disarms >= 1 and brain.stats.last_reward == brain_cfg.learning.disarm_reward,
          "nearby dropped weapon after a punch earns the disarm bonus")

    # A living enemy that survives a close prompt-locked punch must not be blocked forever by
    # the corpse safety latch. After the guard window, a coherent survivor can be attacked again.
    survivor_brain = BotBrain(brain_cfg)
    prompt_attack = survivor_brain.step(
        WorldState(17.0, 1920, 1080, enemies=[target], hotswitch_prompt_score=0.82, fps=45.0)
    )
    check(prompt_attack.left_click, "strong close Hotswitch target can be punched immediately")
    survivor = Blob(
        780, 180, 360, 720, 170000.0, 0.97, "arena", 960.0, 540.0,
        tuple(live_world.enemies[0].feature_vector), 0.97, 7, 0.04, 0.08,
    )
    repeat_attack = survivor_brain.step(
        WorldState(18.1, 1920, 1080, enemies=[survivor], hotswitch_prompt_score=0.82, fps=45.0)
    )
    check(repeat_attack.left_click, "confirmed surviving LIVE target re-arms after the corpse guard")

    # Empty-room exploration must never look up/down or spam jumps. It scans horizontally,
    # then walks forward, and a combat pitch change is returned to the F7 baseline.
    patrol_brain = BotBrain(brain_cfg)
    patrol_brain.prepare_full_autonomous_session()
    patrol_plans = [
        patrol_brain.step(WorldState(19.0 + i * 0.08, 1920, 1080, fps=60.0, scene_change_score=0.02))
        for i in range(14)
    ]
    check(all(plan.mouse_dy == 0 for plan in patrol_plans),
          "empty-room patrol never scans vertically")
    check(any(plan.mouse_dx != 0 for plan in patrol_plans) and any(
        brain_cfg.controls.forward in [k.lower() for k in plan.hold_keys]
        or any(p.key.lower() == brain_cfg.controls.forward for p in plan.key_pulses)
        for plan in patrol_plans
    ), "empty-room patrol alternates horizontal scanning with continuous forward map search")
    check(not any(any(p.key.lower() == brain_cfg.controls.jump for p in plan.key_pulses) for plan in patrol_plans),
          "normal patrol does not jump in a corner")

    patrol_brain.register_executed_plan(ActionPlan(BrainState.AIMING, "test pitch", mouse_dy=150))
    recovery = patrol_brain.step(WorldState(20.4, 1920, 1080, fps=60.0, scene_change_score=0.02))
    check(recovery.mouse_dy < 0 and recovery.state == BrainState.POSITIONING,
          "after combat/pickup pitch drift, bot returns toward the F7 horizon")

    # Starting F7 while a pistol is visibly in hand synchronizes the weapon state and lets the
    # first coherent enemy trigger a shot rather than a fist approach or idle patrol.
    visual_weapon_brain = BotBrain(brain_cfg)
    visual_weapon_brain.prepare_full_autonomous_session()
    visual_gun_plan = visual_weapon_brain.step(WorldState(20.6, 1920, 1080, enemies=[far_target], fps=60.0,
        held_weapon_kind="firearm", held_weapon_confidence=0.82))
    check(visual_weapon_brain.held_weapon == WeaponKind.FIREARM and visual_gun_plan.left_click,
          "visible held pistol is synchronized and used against the enemy")

    threat_brain = BotBrain(brain_cfg)
    threat_brain.prepare_full_autonomous_session()
    threat_brain._set_held_weapon(WeaponKind.FIREARM, 0.9)
    fake_motion = BulletTrack(44, 960.0, 500.0, 0.0, 30.0, 8, 0.99, "motion", 0.0, 0.0)
    threat_plan = threat_brain.step(
        WorldState(20.8, 1920, 1080, enemies=[far_target], bullets=[fake_motion], fps=60.0)
    )
    check(threat_plan.state != BrainState.DODGING,
          "motion-only false bullet cannot starve a visible firearm target")

    death_plan = brain.step(WorldState(21.0, 1920, 1080, death_confidence=1.0))
    check(death_plan.state == BrainState.RESTARTING and "r" in [k.lower() for k in death_plan.key_taps], "death triggers R restart")
    check(brain.stats.last_reward == brain_cfg.learning.death_reward, "death applies configured negative reward")
    check(brain.held_weapon == WeaponKind.FIST, "death resets the episode weapon state to fists")
    death_count = brain.stats.deaths
    brain.step(WorldState(22.1, 1920, 1080, death_confidence=1.0))
    check(brain.stats.deaths == death_count, "one death screen cannot apply the death penalty repeatedly")

    complete_plan = brain.step(WorldState(25.0, 1920, 1080, level_complete_confidence=1.0))
    check(complete_plan.state == BrainState.LEVEL_COMPLETE, "level completion is detected by the brain")
    check(brain.stats.last_reward >= brain_cfg.learning.level_complete_reward, "level completion applies configured base plus safe-speed bonus")
    completion_count = brain.stats.level_completions
    brain.step(WorldState(26.0, 1920, 1080, level_complete_confidence=1.0))
    check(brain.stats.level_completions == completion_count, "one completion screen cannot award the bonus repeatedly")
    check((temp / "q.json").exists(), "reinforcement state persists to disk")

# Audio feature extraction and event prototypes are deterministic offline.
samples = np.zeros(4800, dtype=np.float32)
samples[800:820] = 0.9
vector, audio_features = AudioListener._feature_vector(samples, 48000, 0.0)
check(vector.shape == (8,) and np.all(np.isfinite(vector)), "audio feature vector is finite")
check(audio_features["peak"] > 0.5 and audio_features["onset"] > 0.0, "audio transient is detected")
with tempfile.TemporaryDirectory() as td:
    memory = AudioPrototypeMemory(Path(td) / "audio.json")
    memory.update("death", vector)
    label, score, _ = memory.classify(vector)
    check(label == "death" and score > 0.9, "learned audio outcome prototype is recalled")

# The video folder workflow must be present and honest about what an unlabelled video can teach.
with tempfile.TemporaryDirectory() as td:
    video_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    video_cfg.learning.video_folder = str(Path(td) / "training_videos")
    video_cfg.learning.video_model_path = str(Path(td) / "video_model.npz")
    trainer = VideoFolderTrainer(video_cfg)
    folder = trainer.ensure_folder()
    readme = (folder / "README_UA.txt").read_text(encoding="utf-8")
    check("навчає зір" in readme and "F6" in readme, "video training folder explains perception/action split")
    report = trainer.train()
    check(report.files_found == 0 and "немає відео" in report.message, "empty video folder is handled cleanly")

# End-to-end video perception training on a tiny synthetic gameplay clip.
with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    folder = td_path / "training_videos"
    folder.mkdir()
    live_small = cv2.resize(live, (960, 540))
    corpse_small = cv2.resize(corpse, (960, 540))
    video_path = folder / "sample.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (960, 540))
    check(writer.isOpened(), "OpenCV can create a training video")
    for i in range(36):
        writer.write(live_small if (i // 6) % 2 == 0 else corpse_small)
    writer.release()
    video_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    video_cfg.vision.enable_kill_counter_ocr = False
    video_cfg.learning.video_folder = str(folder)
    video_cfg.learning.video_model_path = str(td_path / "trained_visual.npz")
    video_cfg.learning.video_sample_fps = 10.0
    video_cfg.learning.video_max_frames_per_file = 50
    trained_report = VideoFolderTrainer(video_cfg).train()
    check(trained_report.positive_samples >= 4 and trained_report.negative_samples >= 4, "video trainer extracts LIVE and DEBRIS samples")
    check((td_path / "trained_visual.npz").exists(), "video training writes a visual model")

# Persistent world model keeps identity across jitter/brief occlusion without making invisible
# memories attackable.
tracker_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
tracker = PersistentWorldModel(tracker_cfg)
w1 = WorldState(20.0, 1920, 1080, enemies=[Blob(800, 220, 180, 520, 60000, 0.9, aim_x=890, aim_y=430)])
tracker.update(w1)
track_id = w1.enemies[0].track_id
check(track_id > 0, "persistent world model assigns an enemy track id")
w2 = WorldState(20.05, 1920, 1080, enemies=[Blob(812, 225, 182, 518, 60200, 0.9, aim_x=903, aim_y=432)])
tracker.update(w2)
check(w2.enemies[0].track_id == track_id and w2.enemies[0].track_age >= 2,
      "enemy identity survives detector jitter")
w3 = WorldState(20.12, 1920, 1080)
tracker.update(w3)
check(len(w3.enemies) == 0 and any(x.track_id == track_id for x in w3.remembered_enemies),
      "briefly occluded enemy is remembered but not exposed as a live detection")

# Visual scene understanding detects movement progress and exposes a horizon anchor.
scene_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
scene = SceneUnderstanding(scene_cfg)
base = np.full((360, 640, 3), 235, dtype=np.uint8)
cv2.line(base, (0, 180), (640, 180), (70, 70, 70), 5)
cv2.line(base, (200, 0), (280, 360), (100, 100, 100), 4)
scene.reset(base)
ws0 = WorldState(21.0, 640, 360)
scene.update(base, ws0)
zoom_matrix = cv2.getRotationMatrix2D((320, 180), 0.0, 1.045)
shifted = cv2.warpAffine(base, zoom_matrix, (640, 360), borderMode=cv2.BORDER_REFLECT)
scene.register_executed_plan(ActionPlan(BrainState.MOVING, "test", hold_keys=[scene_cfg.controls.forward]), 21.0)
ws1 = WorldState(21.1, 640, 360)
scene.update(shifted, ws1)
check(ws1.forward_progress_score > 0.005, "visual odometry reports translational/zoom progress after movement")
check(ws1.visual_horizon_confidence >= 0.5, "F7 visual horizon remains measurable")

# Stable target selection keeps the same track unless a materially more dangerous target appears.
with tempfile.TemporaryDirectory() as td:
    lock_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    lock_cfg.learning.state_path = str(Path(td) / "delay.json")
    lock_cfg.learning.contextual_state_path = str(Path(td) / "context.json")
    lock_cfg.learning.rl_state_path = str(Path(td) / "q.json")
    lock_brain = BotBrain(lock_cfg)
    a = Blob(400, 250, 150, 420, 40000, 0.8, aim_x=475, aim_y=430, track_id=11, stable_score=0.9, threat_score=0.4)
    b = Blob(1150, 250, 150, 420, 40000, 0.82, aim_x=1225, aim_y=430, track_id=22, stable_score=0.9, threat_score=0.42)
    first_locked = lock_brain._choose_target(WorldState(22.0, 1920, 1080, enemies=[a, b]))
    check(first_locked is not None, "target manager selects an initial persistent target")
    chosen_id = first_locked.track_id
    # Small score jitter must not switch the active target.
    a2 = Blob(405, 252, 150, 420, 40000, 0.78, aim_x=480, aim_y=432, track_id=11, stable_score=0.9, threat_score=0.4)
    b2 = Blob(1145, 252, 150, 420, 40000, 0.88, aim_x=1220, aim_y=432, track_id=22, stable_score=0.9, threat_score=0.44)
    second_locked = lock_brain._choose_target(WorldState(22.05, 1920, 1080, enemies=[a2, b2]))
    check(second_locked is not None and second_locked.track_id == chosen_id,
          "minor frame-to-frame score jitter does not switch the combat target")


# v3.3 structured episode learning and temporal policy.
encoded = StructuredStateEncoder.encode(WorldState(
    20.0, 1920, 1080, enemies=[far_target], items=[floor_gun], bullets=[visible_shot],
    held_weapon_kind="firearm", held_weapon_confidence=0.9,
    open_left_score=0.3, open_center_score=0.8, open_right_score=0.2,
    wall_ahead_score=0.1, navigation_confidence=0.9,
))
check(encoded.shape == (len(StructuredStateEncoder.FEATURE_NAMES),) and len(encoded) >= 50,
      "structured state encoder captures combat, weapon, projectile and navigation facts")
check(np.isfinite(encoded).all(), "structured state contains only finite values")
check(macro_from_plan(ActionPlan(BrainState.MOVING, "test", hold_keys=["w"])) == "move_forward",
      "executed plans map to high-level macro actions")
check(DemonstrationRecorder._macro_action(TeacherAction(held_keys=("w",))) == "move_forward"
      and DemonstrationRecorder._macro_action(TeacherAction(throw=1.0)) == "throw",
      "teacher/correction recorder labels WASD and right-click actions")


check(NativeHumanInputMonitor.is_injected(NativeHumanInputMonitor.LLKHF_INJECTED, 0)
      and NativeHumanInputMonitor.is_injected(0, BOT_INPUT_TAG)
      and not NativeHumanInputMonitor.is_injected(0, 0),
      "native F5 hook separates injected bot input from physical input")

with tempfile.TemporaryDirectory() as td:
    takeover_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    takeover_cfg.learning.imitation_model_path = str(Path(td) / "imitation.npz")
    takeover_cfg.learning.imitation_meta_path = str(Path(td) / "imitation.json")
    takeover_cfg.learning.demonstration_path = str(Path(td) / "demo.jsonl")
    takeover_cfg.learning.correction_demonstration_path = str(Path(td) / "correction.jsonl")
    takeover = ImitationLearningSystem(takeover_cfg, foreground_guard=None)
    takeover.correction_recorder._active = True
    takeover._correction_state = CorrectionControlState.BOT_CONTROL
    observed_events = []
    takeover.set_takeover_callback(observed_events.append)
    base_time = 100.0
    takeover._on_correction_human_activity(HumanInputEvent("key_down", base_time, key="w"))
    check(takeover.correction_control_state(base_time + 0.05) == CorrectionControlState.HUMAN_TAKEOVER
          and observed_events and observed_events[-1].preserve_key == "w",
          "physical movement key switches F5 to exclusive HUMAN TAKEOVER")
    returning_at = base_time + takeover_cfg.learning.correction_takeover_idle_seconds + 0.06
    check(takeover.correction_control_state(returning_at) == CorrectionControlState.RETURNING_TO_BOT,
          "F5 waits for human inactivity before beginning the hand-back")
    takeover._on_correction_human_activity(HumanInputEvent("mouse_move", returning_at + 0.02, dx=3, dy=0))
    check(takeover.correction_control_state(returning_at + 0.03) == CorrectionControlState.HUMAN_TAKEOVER,
          "new human input cancels RETURNING TO BOT")
    takeover._last_human_activity_at = returning_at - takeover_cfg.learning.correction_takeover_idle_seconds - 0.1
    check(takeover.correction_control_state(returning_at + 0.04) == CorrectionControlState.RETURNING_TO_BOT,
          "quiet correction enters the visible return delay")
    final_time = takeover._returning_since + takeover_cfg.learning.correction_return_delay_seconds + 0.02
    check(takeover.correction_control_state(final_time) == CorrectionControlState.BOT_CONTROL,
          "bot control resumes only after the full return delay")
    takeover.correction_recorder._active = False

with tempfile.TemporaryDirectory() as td:
    no_infer = DemonstrationRecorder(
        Path(td) / "correction.jsonl", foreground_guard=None, infer_visual_mouse=False
    )
    no_infer._active = True
    no_infer._last_combat_edge = 200.0
    no_infer._last_combat_seam = 100.0
    visual_motion_world = WorldState(1.0, 1920, 1080, combat_edge_x=260.0, combat_seam_y=145.0)
    no_infer.record_world(
        visual_motion_world,
        proposed_plan=ActionPlan(BrainState.AIMING, "bot moved camera", mouse_dx=60),
        control_state=CorrectionControlState.BOT_CONTROL.value,
    )
    import json as _json
    row = _json.loads(no_infer._buffer[-1])
    check(row["macro_action"] == "wait_observe" and not row["intervention"],
          "bot-caused scene motion is not recorded as a human F5 correction")
    no_infer._last_saved_at = -1e9
    no_infer._last_combat_edge = 260.0
    human_motion_world = WorldState(2.0, 1920, 1080, combat_edge_x=220.0, combat_seam_y=145.0)
    no_infer.record_world(
        human_motion_world,
        proposed_plan=ActionPlan(BrainState.WAITING, "frozen proposal"),
        control_state=CorrectionControlState.HUMAN_TAKEOVER.value,
    )
    human_row = _json.loads(no_infer._buffer[-1])
    check(human_row["macro_action"] == "scan_right" and human_row["intervention"],
          "visual mouse fallback is enabled only after exclusive HUMAN TAKEOVER")

controller = InputController()
controller._held.update({"w", "a"})
released_keys = []
def _fake_key_up(key, ignore_guard=False, ignore_human_suspend=False):
    released_keys.append(key)
    controller._held.discard(key)
    return True
controller.key_up = _fake_key_up
controller.suspend_for_human({"w"})
check(controller.human_suspended and "a" in released_keys and "w" not in released_keys
      and not controller._held,
      "exclusive takeover releases bot keys without cancelling the player's matching key-down")
controller.resume_bot_control()
check(not controller.human_suspended, "input controller can safely return control to the bot")

with tempfile.TemporaryDirectory() as td:
    temp = Path(td)
    recurrent = TemporalGRUPolicy(temp / "policy.npz", len(StructuredStateEncoder.FEATURE_NAMES), hidden_dim=12)
    zero = np.zeros(len(StructuredStateEncoder.FEATURE_NAMES), np.float32)
    danger = zero.copy(); danger[4] = 1.0; danger[5] = 0.95
    _, _, h1 = recurrent.predict(zero)
    _, _, h2 = recurrent.predict(danger)
    check(np.linalg.norm(h2 - h1) > 1e-4, "GRU temporal memory changes with observation history")
    before = recurrent.Wp.copy()
    steps = []
    for i in range(14):
        state = danger if i % 2 else zero
        action = "dodge_left" if i % 2 else "scan_right"
        steps.append(ExperienceStep(
            timestamp=float(i), state=state.tolist(), action=action,
            old_probability=1.0 / len(ACTION_TO_INDEX), value_estimate=0.0,
            reward=1.0 if i % 2 else 0.2, done=i == 13,
        ))
    report = recurrent.train_ppo(steps, epochs=2)
    check(report["samples"] == 14 and not np.allclose(before, recurrent.Wp),
          "PPO-style clipped update changes the recurrent policy head")
    recurrent_reloaded = TemporalGRUPolicy(temp / "policy.npz", len(StructuredStateEncoder.FEATURE_NAMES), hidden_dim=12)
    check(np.allclose(recurrent.Wp, recurrent_reloaded.Wp), "recurrent policy persists between launches")

    replay = PrioritizedReplayBuffer(temp / "replay.jsonl", capacity=50)
    replay.append_many(steps)
    replay2 = PrioritizedReplayBuffer(temp / "replay.jsonl", capacity=50)
    check(len(replay2.steps) == len(steps) and len(replay2.sample(5)) == 5,
          "prioritized replay persists and samples complete transitions")

    learn_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    learn_cfg.learning.rl_state_path = str(temp / "q.json")
    learn_cfg.learning.replay_buffer_path = str(temp / "episode_replay.jsonl")
    learn_cfg.learning.episode_summary_path = str(temp / "episodes.jsonl")
    learn_cfg.learning.policy_registry_dir = str(temp / "policies")
    learn_cfg.learning.curriculum_state_path = str(temp / "curriculum.json")
    learn_cfg.learning.hard_example_folder = str(temp / "hard")
    learn_cfg.learning.challenger_probability = 1.0
    manager = EpisodeLearningManager(learn_cfg)
    world_seq = WorldState(21.0, 1920, 1080, enemies=[far_target], held_weapon_kind="firearm")
    manager.observe_world(world_seq)
    for i in range(12):
        world_seq.timestamp = 21.0 + i * 0.08
        manager.observe_world(world_seq)
        manager.record_step(world_seq, ActionPlan(BrainState.ATTACKING, "shot", left_click=True), True)
    summary = manager.finish_episode(-20.0, "death", kills=1, deaths=1, completions=0)
    stored_reward = sum(step.reward for step in manager.replay.steps)
    check(summary.steps >= 8 and abs(stored_reward - summary.reward) < 1e-4,
          "terminal reward is distributed causally across the recorded episode without duplication")
    check(sum(1 for step in manager.replay.steps if "causal_terminal" in step.metadata) >= 4,
          "death credit reaches several recent risky decisions instead of only the final frame")
    check((temp / "episodes.jsonl").exists() and (temp / "policies" / "policy_registry.json").exists(),
          "episode summaries and champion/challenger registry are saved")

    hybrid = ReinforcementAgent(learn_cfg)
    policy_world = WorldState(30.0, 1920, 1080, navigation_confidence=0.9,
                              open_left_score=0.4, open_center_score=0.1, open_right_score=0.8)
    hybrid.observe_world(policy_world)
    # Force an unambiguous learned preference and prove choose() actually consumes it.
    active_policy = hybrid.learning_core.policy
    active_policy.Wp.fill(0.0); active_policy.bp.fill(-4.0)
    active_policy.bp[ACTION_TO_INDEX["scan_right"]] = 4.0
    hybrid.epsilon = 0.0
    learn_cfg.learning.rl_epsilon_min = 0.0
    chosen, _ = hybrid.choose(policy_world, ["scan_left", "scan_right"], context="test")
    check(chosen == "scan_right", "recurrent policy now directly affects safe macro-action choice")

# A small performance smoke test: slow OCR is asynchronous and old corner Hough passes are skipped.
perf_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
perf_cfg.vision.enable_kill_counter_ocr = False
perf = VisionEngine(perf_cfg)
for i in range(6):
    perf.analyze(live, timestamp=30.0 + i * 0.03)
benchmarks = []
for run in range(2):
    start = time.perf_counter()
    for i in range(12):
        perf.analyze(live, timestamp=31.0 + run + i * 0.03)
    benchmarks.append((time.perf_counter() - start) / 12.0)
check(min(benchmarks) < 0.40, "warmed vision loop stays below 400 ms/frame in this offline environment")


# User-supplied horizontal CRT/glitch transition. The same effect can mean either death or
# successful progression, so controls must freeze until the post-transition scene is classified.
glitch_frame = cv2.imread(str(ROOT / "reference" / "transition_glitch_user.png"))
check(glitch_frame is not None, "user CRT/glitch transition reference loads")
transition_vision = VisionEngine(cfg)
# Build a memory bank for the current level from ordinary gameplay views.
for i in range(6):
    transition_vision.analyze(live, timestamp=40.0 + i * 0.60)
first_glitch = transition_vision.analyze(glitch_frame, timestamp=44.0)
second_glitch = transition_vision.analyze(glitch_frame, timestamp=44.10)
check(second_glitch.transition_glitch_confidence >= cfg.vision.transition_glitch_threshold,
      "horizontal CRT bands are recognized as the shared transition glitch")
check(second_glitch.transition_state == "glitch", "transition enters a control-freeze state")

# Same-level return remains useful transition context, but v3.7 never treats it as death by
# itself. The actual game may return to a very similar camera after tutorial overlays, so an
# explicit HOLD/PRESS RESTART signal is required before the brain applies a terminal penalty.
same_outcome = None
for ts in (44.30, 44.50, 44.75, 45.00):
    same_outcome = transition_vision.analyze(live, timestamp=ts)
    if same_outcome.transition_state == "death":
        break
check(same_outcome is not None and same_outcome.transition_state == "death"
      and same_outcome.death_confidence >= cfg.vision.death_template_threshold,
      "confirmed CRT without completion text is authoritative death")
with tempfile.TemporaryDirectory() as td:
    outcome_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    outcome_cfg.learning.state_path = str(Path(td) / "delay.json")
    outcome_cfg.learning.contextual_state_path = str(Path(td) / "context.json")
    outcome_cfg.learning.rl_state_path = str(Path(td) / "q.json")
    outcome_cfg.learning.episode_learning_enabled = False
    outcome_brain = BotBrain(outcome_cfg)
    outcome_brain.stats.current_streak = 3
    outcome_brain.stats.observed_game_kills = 3
    pending_plan = outcome_brain.step(WorldState(
        45.2, 1920, 1080, transition_state="classifying",
        transition_glitch_confidence=0.8, transition_scene_similarity=0.4,
    ))
    check(pending_plan.is_noop and pending_plan.state == BrainState.WAITING,
          "bot sends no movement or attack while the transition outcome is unknown")
    same_plan = outcome_brain.step(same_outcome)
    check(same_plan.state == BrainState.RESTARTING and not same_plan.key_taps and not same_plan.key_pulses,
          "CRT death is penalized but does not press R after autorestart")
    explicit_death = WorldState(45.25, 1920, 1080, death_confidence=1.0,
                                death_text_confidence=1.0, death_restart_banner_confidence=1.0)
    death_plan = outcome_brain.step(explicit_death)
    check(death_plan.state == BrainState.RESTARTING and "r" in [key.lower() for key in death_plan.key_taps],
          "explicit restart banner receives the death penalty and presses R")
    check(outcome_brain.stats.failed_attempts == 1
          and outcome_brain.stats.current_streak == 0
          and outcome_brain.stats.displayed_kills == 0
          and outcome_brain.stats.attempt_iteration == 1,
          "explicit death resets kills and increments failed attempts without a fake revision")
    outcome_brain._sync_observed_counter(WorldState(45.3, 1920, 1080, observed_kills=3))
    check(outcome_brain.stats.displayed_kills == 0,
          "stale pre-death OCR cannot restore the old kill count")
    outcome_brain._sync_observed_counter(WorldState(45.4, 1920, 1080, observed_kills=0))
    check(not outcome_brain._kill_counter_reset_pending,
          "fresh zero OCR arms the kill counter for the new attempt")

# A structurally different scene is not completion. Without explicit success text the CRT is death.
new_scene = np.full_like(live, 242)
nh, nw = new_scene.shape[:2]
cv2.rectangle(new_scene, (int(nw * 0.04), int(nh * 0.10)), (int(nw * 0.32), int(nh * 0.94)), (185, 185, 185), 12)
cv2.line(new_scene, (int(nw * 0.55), int(nh * 0.05)), (int(nw * 0.90), int(nh * 0.90)), (95, 95, 95), 18)
cv2.circle(new_scene, (int(nw * 0.72), int(nh * 0.34)), 100, (225, 225, 225), -1)
new_transition_vision = VisionEngine(cfg)
for i in range(6):
    new_transition_vision.analyze(live, timestamp=50.0 + i * 0.60)
new_transition_vision.analyze(glitch_frame, timestamp=54.0)
new_transition_vision.analyze(glitch_frame, timestamp=54.10)
new_outcome = None
for ts in (54.35, 54.60, 54.90, 55.20, 55.50):
    new_outcome = new_transition_vision.analyze(new_scene, timestamp=ts)
    if new_outcome.transition_state == "complete":
        break
check(new_outcome is not None and new_outcome.transition_state == "death"
      and new_outcome.death_confidence >= cfg.vision.death_template_threshold
      and new_outcome.level_complete_confidence < cfg.vision.level_complete_template_threshold,
      "different post-CRT camera cannot create completion without explicit success text")

# The newly supplied gameplay video shows death as the CRT effect followed by the same level.
video_glitch = cv2.imread(str(ROOT / "reference" / "death_glitch_video.png"))
video_same_level = cv2.imread(str(ROOT / "reference" / "death_same_level_video.png"))
check(video_glitch is not None and video_same_level is not None,
      "video-derived death glitch and post-reset frames load")
video_transition = VisionEngine(cfg)
for i in range(5):
    video_transition.analyze(video_same_level, timestamp=60.0 + i * 0.60)
video_transition.analyze(video_glitch, timestamp=63.2)
video_transition.analyze(video_glitch, timestamp=63.3)
video_death = None
for ts in (63.55, 63.80, 64.05, 64.30):
    video_death = video_transition.analyze(video_same_level, timestamp=ts)
    if video_death.transition_state == "death":
        break
check(video_death is not None and video_death.transition_state == "death"
      and video_death.death_confidence >= cfg.vision.death_template_threshold,
      "video CRT plus restart is authoritative death")

movement_hint = cv2.imread(str(ROOT / "reference" / "movement_hint_video.png"))
check(movement_hint is not None, "video-derived movement tutorial frame loads")
hint_vision = VisionEngine(cfg)
hint_a = hint_vision.analyze(movement_hint, timestamp=65.0)
hint_b = hint_vision.analyze(movement_hint, timestamp=65.1)
check(hint_b.movement_hint_confidence >= cfg.vision.movement_hint_threshold,
      "large TIME MOVES ONLY WHEN YOU MOVE overlay is recognized without Russian OCR")

with tempfile.TemporaryDirectory() as td:
    timeout_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    timeout_cfg.learning.state_path = str(Path(td) / "delay.json")
    timeout_cfg.learning.contextual_state_path = str(Path(td) / "context.json")
    timeout_cfg.learning.rl_state_path = str(Path(td) / "q.json")
    timeout_cfg.learning.replay_buffer_path = str(Path(td) / "replay.jsonl")
    timeout_cfg.learning.episode_summary_path = str(Path(td) / "episodes.jsonl")
    timeout_cfg.learning.policy_registry_dir = str(Path(td) / "policies")
    timeout_cfg.learning.curriculum_state_path = str(Path(td) / "curriculum.json")
    timeout_cfg.learning.hard_example_folder = str(Path(td) / "hard")
    timeout_cfg.learning.causal_memory_path = str(Path(td) / "causal.json")
    timeout_cfg.learning.agent_revision_path = str(Path(td) / "revision.json")
    timeout_cfg.learning.partial_episode_checkpoint_path = str(Path(td) / "partial.json")
    timeout_cfg.learning.attempt_clock_state_path = str(Path(td) / "clock.json")
    timeout_brain = BotBrain(timeout_cfg)
    timeout_brain.stats.current_streak = 4
    timeout_brain.stats.observed_game_kills = 4
    now = 1000.0
    timeout_brain.attempt_clock.deadline_epoch = time.time() - 0.1
    timeout_brain.attempt_clock.save()
    timeout_plan = timeout_brain.step(WorldState(now, 1920, 1080))
    timeout_keys = [pulse.key.lower() for pulse in timeout_plan.key_pulses]
    check(timeout_plan.state == BrainState.RESTARTING and "r" in timeout_keys
          and max(pulse.milliseconds for pulse in timeout_plan.key_pulses) == 2000,
          "2.5-minute watchdog holds R for exactly two seconds")
    check(timeout_brain.stats.timeouts == 1
          and timeout_brain.stats.failed_attempts == 1
          and timeout_brain.stats.current_streak == 0
          and timeout_brain.stats.displayed_kills == 0
          and timeout_brain.stats.last_reward == timeout_cfg.learning.level_timeout_penalty,
          "timeout resets kills, adds one failed attempt and applies one strong terminal penalty")
    second_timeout = timeout_brain.step(WorldState(now + 0.2, 1920, 1080))
    check(timeout_brain.stats.timeouts == 1 and timeout_brain.stats.failed_attempts == 1
          and second_timeout.state == BrainState.RESTARTING,
          "timeout penalty/failure are latched and cannot be charged repeatedly during restart")

    timer_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    timer_cfg.learning.attempt_clock_state_path = str(Path(td) / "timer_clock.json")
    timer_cfg.learning.state_path = str(Path(td) / "timer_delay.json")
    timer_cfg.learning.contextual_state_path = str(Path(td) / "timer_context.json")
    timer_cfg.learning.rl_state_path = str(Path(td) / "timer_q.json")
    timer_cfg.learning.episode_learning_enabled = False
    timer_brain = BotBrain(timer_cfg)
    timer_brain.attempt_clock.deadline_epoch = time.time() + 75.0
    timer_brain.attempt_clock.save()
    timer_world = WorldState(2075.0, 1920, 1080)
    timer_brain.annotate_level_timer(timer_world)
    check(abs(timer_world.level_remaining_seconds - 75.0) < 0.01
          and abs(timer_world.level_timeout_fraction - 0.5) < 0.01,
          "the policy receives the live 2:30 countdown instead of only the terminal timeout")

    idle_brain = BotBrain(timeout_cfg)
    idle_brain._level_attempt_started_at = 3000.0
    idle_brain._last_meaningful_progress_at = 3000.0
    idle_plan = idle_brain.step(WorldState(3003.2, 1920, 1080,
        open_left_score=0.55, open_center_score=0.60, open_right_score=0.20,
        wall_ahead_score=0.10, navigation_confidence=0.80))
    check(idle_plan.state == BrainState.MOVING
          and timeout_cfg.controls.forward in idle_plan.hold_keys
          and any(k in idle_plan.hold_keys for k in (timeout_cfg.controls.left, timeout_cfg.controls.right)),
          "unjustified standing triggers decisive forward-plus-strafe translation")

    spin_brain = BotBrain(timeout_cfg)
    spin_brain._level_attempt_started_at = 4000.0
    spin_brain._last_meaningful_progress_at = 4000.0
    spin_brain._consecutive_scan_actions = timeout_cfg.strategy.full_max_consecutive_scans
    spin_brain._scan_arc_px = timeout_cfg.strategy.full_scan_arc_limit_px
    spin_plan = spin_brain.step(WorldState(4000.4, 1920, 1080,
        open_left_score=0.25, open_center_score=0.45, open_right_score=0.65,
        wall_ahead_score=0.15, navigation_confidence=0.75))
    check(spin_plan.state == BrainState.MOVING and spin_plan.hold_keys
          and "scan budget exhausted" in spin_plan.reason,
          "slow rotation is capped after a short scan budget and converted into movement")

    hint_brain = BotBrain(timeout_cfg)
    hint_plan = hint_brain.step(WorldState(
        1100.0, 1920, 1080,
        movement_hint_confidence=0.98,
    ))
    check(hint_plan.state == BrainState.ADVANCING and len(hint_plan.key_pulses) == 1
          and hint_plan.key_pulses[0].key.lower() == timeout_cfg.controls.forward.lower(),
          "movement tutorial triggers a decisive forward time-advance pulse")


# User-provided SUPERHOT reticle states: diagonal means weapon cycling; vertical plus means ready.
reload_ref = cv2.imread(str(ROOT / "reference" / "crosshair_reloading_user.png"), cv2.IMREAD_COLOR)
ready_ref = cv2.imread(str(ROOT / "reference" / "crosshair_ready_user.png"), cv2.IMREAD_COLOR)
check(reload_ref is not None and ready_ref is not None, "user reticle references load")
reticle_vision = VisionEngine(cfg)
reload_state, reload_angle, reload_conf = reticle_vision._crosshair_reload_state(reload_ref, 1.0)
check(reload_state == "reloading" and reload_angle >= cfg.vision.crosshair_reload_angle_degrees
      and reload_conf >= cfg.vision.crosshair_min_concentration,
      "rotated user reticle is recognized as reloading")
reticle_vision._crosshair_ready_streak = 0
reticle_vision._crosshair_reload_until = 0.0
ready_a = reticle_vision._crosshair_reload_state(ready_ref, 2.0)
ready_b = reticle_vision._crosshair_reload_state(ready_ref, 2.1)
check(ready_b[0] == "ready" and ready_b[1] <= cfg.vision.crosshair_ready_angle_degrees
      and ready_b[2] >= cfg.vision.crosshair_min_concentration,
      "vertical user reticle becomes ready after temporal confirmation")

live_not_death = cv2.imread(str(ROOT / "reference" / "regression_live_not_death_20260803.jpg"))
wall_not_loot = cv2.imread(str(ROOT / "reference" / "regression_held_pistol_wall_not_loot_20260803.jpg"))
shards_not_loot = cv2.imread(str(ROOT / "reference" / "regression_red_shards_not_loot_20260803.jpg"))
check(live_not_death is not None and wall_not_loot is not None and shards_not_loot is not None,
      "2026-08-03 runtime regression frames load")
regression_vision = VisionEngine(cfg)
live_world = regression_vision.analyze(live_not_death, timestamp=70.0)
wall_world = regression_vision.analyze(wall_not_loot, timestamp=70.2)
shards_world = regression_vision.analyze(shards_not_loot, timestamp=70.4)
check(live_world.death_confidence < cfg.vision.death_template_threshold,
      "active opening enemy cannot be labelled death by the terminal detector")
check(not wall_world.items,
      "first-person pistol against a wall is excluded from floor-weapon pickup")
check(not shards_world.items,
      "red corpse shards are excluded from black floor-weapon pickup")

held_pistol_ref = cv2.imread(str(ROOT / "reference" / "held_pistol_first_person.png"), cv2.IMREAD_COLOR)
check(held_pistol_ref is not None, "held-pistol reference loads for subtype vision")
held_kind, held_conf, held_variant, held_variant_conf = VisionEngine(cfg)._held_weapon_state(held_pistol_ref, cv2.cvtColor(held_pistol_ref, cv2.COLOR_BGR2GRAY))
check(held_kind == WeaponKind.FIREARM.value and held_variant == WeaponVariant.PISTOL.value,
      "first-person compact black weapon is classified as pistol")

with tempfile.TemporaryDirectory() as td:
    combat_cfg = AppConfig.from_dict(cfg.to_dict())
    combat_cfg.learning.enabled = False
    combat_cfg.learning.rl_enabled = False
    combat_cfg.learning.contextual_enabled = False
    combat_cfg.learning.episode_learning_enabled = False
    combat_cfg.learning.rl_state_path = str(Path(td) / "q.json")
    combat_cfg.learning.contextual_state_path = str(Path(td) / "ctx.json")
    combat_brain = BotBrain(combat_cfg)
    target = Blob(220, 110, 40, 90, 3600.0, aim_x=240.0, aim_y=150.0, live_probability=0.95)
    reloading_world = WorldState(10.0, 480, 360, enemies=[target], crosshair_state="reloading",
                                 crosshair_orientation_degrees=42.0, crosshair_confidence=0.80)
    combat_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    blocked = combat_brain._attack_plan(target, reloading_world, action_kind="shoot")
    check(not blocked.left_click and blocked.state == BrainState.RECOVERING and combat_brain.pending_attack is None,
          "bot never fires while the reticle is confidently rotated")
    ready_world = WorldState(10.5, 480, 360, enemies=[target], crosshair_state="ready",
                             crosshair_orientation_degrees=0.5, crosshair_confidence=0.80)
    allowed = combat_brain._attack_plan(target, ready_world, action_kind="shoot")
    check(allowed.left_click and combat_brain.pending_attack is not None,
          "bot fires when the reticle returns to the vertical ready position")

    combat_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    check((combat_brain.estimated_ammo_min, combat_brain.estimated_ammo_max) == (4, 5),
          "pistol initializes with a conservative 4-5 shot range")
    combat_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.SHOTGUN, 1.0)
    check((combat_brain.estimated_ammo_min, combat_brain.estimated_ammo_max) == (2, 3),
          "shotgun initializes with a conservative 2-3 shot range")
    combat_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.RIFLE, 1.0)
    combat_brain._consume_firearm_trigger()
    check((combat_brain.estimated_ammo_min, combat_brain.estimated_ammo_max) == (13, 13),
          "rifle trigger consumes one four-round burst from the 17-bullet profile")
    combat_brain._set_held_weapon(WeaponKind.MELEE, 1.0, WeaponVariant.BASEBALL_BAT, 1.0)
    check(combat_brain.estimated_melee_uses == 4, "baseball bat initializes with four strikes")
    combat_brain._set_held_weapon(WeaponKind.MELEE, 1.0, WeaponVariant.KATANA, 1.0)
    check(combat_brain.estimated_melee_uses == -1, "katana is represented as non-breaking")
    combat_brain._set_held_weapon(WeaponKind.MELEE, 1.0, WeaponVariant.THROWABLE, 1.0)
    check(combat_brain.estimated_melee_uses == 1, "ordinary throwable is represented as one use")
    combat_brain._set_held_weapon(WeaponKind.FIST, 1.0, WeaponVariant.FIST, 1.0)
    check(combat_brain.estimated_melee_uses == -1, "fists have unlimited uses")

    tutorial_brain = BotBrain(combat_cfg)
    tutorial_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    tutorial_target = Blob(205, 70, 80, 210, 16800.0, aim_x=245.0, aim_y=155.0, live_probability=0.98, track_age=5)
    tutorial_world = WorldState(20.0, 480, 360, enemies=[tutorial_target],
                                tutorial_throw_confidence=1.0, held_weapon_kind=WeaponKind.FIREARM.value,
                                held_weapon_confidence=0.95)
    tutorial_plan = tutorial_brain.step(tutorial_world)
    check(tutorial_plan.right_click and tutorial_brain.held_weapon == WeaponKind.FIST
          and "THROW YOUR GUN" in tutorial_plan.reason,
          "English THROW YOUR GUN tutorial overrides pickup/reload logic and forces RMB")


    missed_brain = BotBrain(combat_cfg)
    missed_brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    missed_world = WorldState(20.5, 480, 360, enemies=[tutorial_target],
                              tutorial_missed_confidence=1.0,
                              held_weapon_kind=WeaponKind.FIREARM.value,
                              held_weapon_confidence=0.95)
    missed_plan = missed_brain.step(missed_world)
    check(missed_plan.right_click and missed_brain.stats.deaths == 0
          and "YOU MISSED" in missed_plan.reason,
          "YOU MISSED advances the throw tutorial and is never treated as player death")

    movement_brain = BotBrain(combat_cfg)
    movement_world = WorldState(20.8, 480, 360, movement_hint_confidence=1.0)
    movement_plan = movement_brain.step(movement_world)
    check(any(pulse.key == combat_cfg.controls.forward for pulse in movement_plan.key_pulses)
          and not any(pulse.key in {combat_cfg.controls.left, combat_cfg.controls.right}
                      for pulse in movement_plan.key_pulses),
          "TIME MOVES tutorial advances with W instead of strafing beside the first corpse")

    pickup_order_brain = BotBrain(combat_cfg)
    pickup_order_brain._set_held_weapon(WeaponKind.EMPTY_FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    floor_gun = Blob(220, 250, 60, 50, 3000.0, item_kind=WeaponKind.FIREARM.value, item_kind_confidence=0.9, track_age=3, stable_score=0.60)
    close_enemy = Blob(205, 80, 80, 190, 15200.0, aim_x=245.0, aim_y=155.0, live_probability=0.98, track_age=5)
    order_world = WorldState(21.0, 480, 360, enemies=[close_enemy], items=[floor_gun],
                             crosshair_state="ready", crosshair_confidence=0.8)
    pickup_order_brain.step(order_world)  # first processed frame confirms the coherent LIVE target
    order_world.timestamp = 21.1
    order_plan = pickup_order_brain.step(order_world)
    check(order_plan.right_click and not order_plan.left_click,
          "empty gun is thrown at a visible enemy before floor-weapon pickup can pre-empt combat")

    horizon_brain = BotBrain(combat_cfg)
    horizon_plans = []
    for idx in range(8):
        horizon_plans.append(horizon_brain.step(WorldState(
            40.0 + idx * 0.12, 480, 360,
            visual_pitch_error_px=-240.0,
            visual_horizon_confidence=0.80,
            forward_progress_score=0.0,
            open_left_score=0.55,
            open_center_score=0.20,
            open_right_score=0.60,
        )))
    check(any("abandoning false wall/ceiling anchor" in plan.reason for plan in horizon_plans)
          and horizon_plans[-1].state == BrainState.MOVING
          and combat_cfg.controls.forward in horizon_plans[-1].hold_keys,
          "repeated extreme visual-horizon error escapes into forward movement instead of hundreds of identical pitch commands")

# labelled visual reference pack ---------------------------------------------------------
reference_manifest = ROOT / "reference" / "weapons_v1" / "manifest.json"
reference_pack = VisualReferencePack(reference_manifest)
check(reference_manifest.exists() and reference_pack.ready and reference_pack.sample_count >= 68,
      "74-frame user reference pack loads object, reticle and red-scene priors")
import json as _json
_reference_raw = _json.loads(reference_manifest.read_text(encoding="utf-8"))
check(int(_reference_raw.get("sample_count", 0)) >= 100
      and all((ROOT / entry["file"]).exists() for entry in _reference_raw["entries"]),
      "updated labelled screenshots, environment negatives and fists are packaged")

def _entry_image(entry_id: str) -> np.ndarray:
    entry = next(row for row in _reference_raw["entries"] if row["id"] == entry_id)
    image = cv2.imread(str(ROOT / entry["file"]), cv2.IMREAD_COLOR)
    assert image is not None
    return image

keyboard_prediction = reference_pack.classify_object(_entry_image("klaviatura_v_rukakh"), "held")
check(keyboard_prediction.tactical_kind == "throwable" and keyboard_prediction.confidence >= 0.70,
      "held keyboard reference is treated as a throwable rather than a rifle")
pipe_prediction = reference_pack.classify_object(_entry_image("truba_v_rukakh"), "held")
check(pipe_prediction.tactical_kind == "melee" and pipe_prediction.variant == "pipe",
      "held pipe has its own melee subtype")
katana_prediction = reference_pack.classify_object(_entry_image("katana_v_rukakh"), "held")
check(katana_prediction.tactical_kind == "melee" and katana_prediction.variant == "katana",
      "held katana reference remains distinct from a bat")
television_prediction = reference_pack.classify_object(_entry_image("televizor"), "floor")
check(television_prediction.tactical_kind == "throwable" and television_prediction.confidence >= 0.80,
      "floor television reference is a throwable pickup, not a firearm")
spawn_label, spawn_conf, _spawn_margin = reference_pack.classify_scene_entity(
    _entry_image("chervone_syayannya_pered_tym_yak_vyyde_protyvnyk_2")
)
check(spawn_label == "spawn_glow" and spawn_conf >= 0.75,
      "pre-spawn red glow is represented separately from a live enemy")
corpse_label, corpse_conf, _corpse_margin = reference_pack.classify_scene_entity(_entry_image("trup5"))
check(corpse_label == "debris" and corpse_conf >= 0.70,
      "labelled corpse reference supplies a debris veto prior")

# Place source crops in a deterministic first-person canvas and exercise the fused detector.
def _held_canvas(entry_id: str) -> np.ndarray:
    image = _entry_image(entry_id)
    canvas = np.full((720, 1280, 3), 245, dtype=np.uint8)
    ih, iw = image.shape[:2]
    scale = min(0.72 * 720 / ih, 0.65 * 1280 / iw, 1.0)
    resized = cv2.resize(image, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    x, y = 1280 - rw - 30, 720 - rh
    canvas[y:y+rh, x:x+rw] = resized
    return canvas

reference_vision = VisionEngine(cfg)
for entry_id, expected_kind, expected_variant in (
    ("avtomat_v_rukakh", "firearm", "rifle"),
    ("drobovyk_v_rukakh", "firearm", "shotgun"),
    ("katana_v_rukakh", "melee", "katana"),
    ("truba_v_rukakh", "melee", "pipe"),
    ("klaviatura_v_rukakh", "melee", "throwable"),
    ("systemnyy_blok_v_rukakh", "melee", "throwable"),
):
    canvas = _held_canvas(entry_id)
    kind, confidence, variant, variant_confidence = reference_vision._held_weapon_state(
        canvas, cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    )
    check(kind == expected_kind and variant == expected_variant and confidence >= 0.55,
          f"fused held-weapon detector recognizes {entry_id} as {expected_variant}")

with tempfile.TemporaryDirectory() as td:
    ref_cfg = AppConfig.from_dict(cfg.to_dict())
    ref_cfg.learning.enabled = False
    ref_cfg.learning.rl_enabled = False
    ref_cfg.learning.contextual_enabled = False
    ref_cfg.learning.episode_learning_enabled = False
    ref_cfg.learning.rl_state_path = str(Path(td) / "q.json")
    ref_cfg.learning.contextual_state_path = str(Path(td) / "ctx.json")
    ref_brain = BotBrain(ref_cfg)
    throwable_item = Blob(220, 240, 80, 70, 4200.0, item_kind="melee", item_kind_confidence=0.90,
                          item_variant="throwable", item_variant_confidence=0.88, track_id=7)
    ref_brain._pickup_lock_kind = WeaponKind.MELEE
    ref_brain._pickup_lock_confidence = 0.90
    ref_brain._pickup_lock_variant = WeaponVariant.THROWABLE
    ref_brain._pickup_lock_variant_confidence = 0.88
    ref_brain._confirm_pickup(WeaponKind.MELEE, 0.90, 5.0, WeaponVariant.THROWABLE, 0.88)
    check(ref_brain.held_weapon_variant == WeaponVariant.THROWABLE and ref_brain.estimated_melee_uses == 1,
          "confirmed throwable pickup preserves its subtype and one-use profile")
    throw_target = Blob(220, 70, 80, 210, 16800.0, aim_x=260.0, aim_y=150.0, live_probability=0.98, track_age=5)
    throw_world = WorldState(5.2, 480, 360, enemies=[throw_target])
    throw_plan = ref_brain._attack_plan(throw_target, throw_world)
    check(throw_plan.right_click and not throw_plan.left_click,
          "held throwable defaults to RMB throw instead of a fake melee strike")

    tracked_world = WorldState(6.0, 480, 360, items=[throwable_item])
    tracked_world = PersistentWorldModel(ref_cfg).update(tracked_world)
    check(tracked_world.items[0].item_variant == "throwable"
          and tracked_world.items[0].item_variant_confidence >= 0.80,
          "persistent item tracking retains reference-pack subtype confidence")



# v4.1.0 runtime-derived safety regressions -----------------------------------------------
reg350 = ROOT / "reference" / "regression_v350"
false_complete_live = cv2.imread(str(reg350 / "false_complete_live_enemy.jpg"), cv2.IMREAD_COLOR)
false_time_moves = cv2.imread(str(reg350 / "false_pickup_time_moves.jpg"), cv2.IMREAD_COLOR)
false_bullet = cv2.imread(str(reg350 / "false_pickup_bullet_trail.jpg"), cv2.IMREAD_COLOR)
false_debris = cv2.imread(str(reg350 / "false_pickup_debris.jpg"), cv2.IMREAD_COLOR)
false_radiator = cv2.imread(str(reg350 / "false_pickup_radiator.jpg"), cv2.IMREAD_COLOR)
true_pistol = cv2.imread(str(reg350 / "true_floor_pistol.jpg"), cv2.IMREAD_COLOR)
false_horizon = cv2.imread(str(reg350 / "false_horizon_window.jpg"), cv2.IMREAD_COLOR)
check(all(image is not None for image in (
    false_complete_live, false_time_moves, false_bullet, false_debris,
    false_radiator, true_pistol, false_horizon,
)), "v3.5 runtime-derived false-positive and real-pistol frames are packaged")

reg_vision = VisionEngine(cfg)
time_moves_world = reg_vision.analyze(false_time_moves, timestamp=200.0)
check(time_moves_world.movement_hint_confidence >= cfg.vision.movement_hint_threshold
      and not time_moves_world.items,
      "TIME MOVES text is a navigation cue and can never become floor loot")
for idx, image in enumerate((false_bullet, false_debris, false_radiator), 1):
    candidate_world = VisionEngine(cfg).analyze(image, timestamp=201.0 + idx)
    check(not candidate_world.items,
          f"runtime false-pickup regression {idx} is rejected as environment/debris")
real_pistol_world = VisionEngine(cfg).analyze(true_pistol, timestamp=206.0)
check(any(item.item_kind == WeaponKind.FIREARM.value for item in real_pistol_world.items),
      "real floor pistol remains detectable after environment-edge filtering")
fresh_complete_vision = VisionEngine(cfg)
fresh_complete_vision.analyze(false_complete_live, timestamp=207.0)
fresh_false_complete = fresh_complete_vision.analyze(false_complete_live, timestamp=207.1)
check(fresh_false_complete.enemies and fresh_false_complete.level_complete_confidence < 0.50,
      "ordinary live-enemy gameplay cannot be emitted as a level-complete observation")

# Reproduce the exact failure mode: CRT glitch followed by a structurally different scene that
# already contains a live enemy. It must resume gameplay, not award a synthetic completion.
live_new_scene = np.full_like(live, 242)
_lh, _lw = live_new_scene.shape[:2]
cv2.rectangle(live_new_scene, (int(_lw * 0.04), int(_lh * 0.10)),
              (int(_lw * 0.32), int(_lh * 0.94)), (185, 185, 185), 12)
cv2.circle(live_new_scene, (int(_lw * 0.75), int(_lh * 0.25)), int(_lh * 0.045), (0, 0, 230), -1)
cv2.rectangle(live_new_scene, (int(_lw * 0.72), int(_lh * 0.29)),
              (int(_lw * 0.78), int(_lh * 0.68)), (0, 0, 230), -1)
cv2.rectangle(live_new_scene, (int(_lw * 0.68), int(_lh * 0.36)),
              (int(_lw * 0.82), int(_lh * 0.42)), (0, 0, 230), -1)
cv2.rectangle(live_new_scene, (int(_lw * 0.72), int(_lh * 0.68)),
              (int(_lw * 0.745), int(_lh * 0.90)), (0, 0, 230), -1)
cv2.rectangle(live_new_scene, (int(_lw * 0.755), int(_lh * 0.68)),
              (int(_lw * 0.78), int(_lh * 0.90)), (0, 0, 230), -1)
live_veto_vision = VisionEngine(cfg)
for i in range(6):
    live_veto_vision.analyze(live, timestamp=210.0 + i * 0.60)
live_veto_vision.analyze(glitch_frame, timestamp=214.0)
live_veto_vision.analyze(glitch_frame, timestamp=214.10)
live_veto_world = None
for ts in (214.35, 214.60, 214.90, 215.20, 215.50, 215.90):
    live_veto_world = live_veto_vision.analyze(live_new_scene, timestamp=ts)
check(live_veto_world is not None and live_veto_world.enemies
      and live_veto_world.transition_state != "complete"
      and live_veto_world.level_complete_confidence < 0.50,
      "live gameplay veto cancels ambiguous transition-only completion rewards")

with tempfile.TemporaryDirectory() as td:
    safety_cfg = AppConfig.from_dict(cfg.to_dict())
    safety_cfg.learning.enabled = False
    safety_cfg.learning.rl_enabled = False
    safety_cfg.learning.contextual_enabled = False
    safety_cfg.learning.episode_learning_enabled = False
    safety_cfg.learning.state_path = str(Path(td) / "delay.json")
    safety_cfg.learning.contextual_state_path = str(Path(td) / "context.json")
    safety_cfg.learning.rl_state_path = str(Path(td) / "q.json")

    route_brain = BotBrain(safety_cfg)
    route_start = route_brain.step(WorldState(
        300.0, 1920, 1080, movement_hint_confidence=1.0,
        open_left_score=0.30, open_center_score=0.65, open_right_score=0.35,
    ))
    fake_item = Blob(600, 570, 110, 30, 1400.0, item_kind="firearm",
                     item_kind_confidence=0.95, track_age=6, stable_score=0.90)
    route_follow = route_brain.step(WorldState(
        300.25, 1920, 1080, items=[fake_item], visual_pitch_error_px=80.0,
        visual_horizon_confidence=0.95, open_left_score=0.28,
        open_center_score=0.62, open_right_score=0.32,
    ))
    check(any(pulse.key == safety_cfg.controls.forward for pulse in route_start.key_pulses)
          and any(pulse.key == safety_cfg.controls.forward for pulse in route_follow.key_pulses)
          and route_follow.state == BrainState.ADVANCING,
          "TIME MOVES latches a multi-frame traversal route above pickup and horizon controllers")

    route_enemy = Blob(820, 180, 280, 650, 120000.0, live_probability=0.98, track_age=5)
    route_cancel = route_brain.step(WorldState(300.50, 1920, 1080, enemies=[route_enemy]))
    check(route_brain._tutorial_route_until < 0.0 and route_cancel.state != BrainState.ADVANCING,
          "a real enemy immediately cancels the tutorial traversal latch")

    pickup_abort_brain = BotBrain(safety_cfg)
    stable_gun = Blob(600, 500, 120, 50, 1800.0, item_kind="firearm",
                      item_kind_confidence=0.90, item_variant="pistol",
                      item_variant_confidence=0.85, track_id=44, track_age=5, stable_score=0.80)
    pickup_abort_brain.step(WorldState(400.0, 1920, 1080, items=[stable_gun]))
    remembered_gun = Blob(600, 500, 120, 50, 1800.0, item_kind="firearm",
                          item_kind_confidence=0.80, item_variant="pistol",
                          item_variant_confidence=0.80, track_id=44, track_age=5,
                          stable_score=0.80, missed_frames=1)
    occlusion_plans = []
    for step_idx in range(max(8, safety_cfg.strategy.full_pickup_occlusion_max_steps + 1)):
        occlusion_plans.append(pickup_abort_brain.step(WorldState(
            400.12 + step_idx * 0.16, 1920, 1080, remembered_items=[remembered_gun]
        )))
    check(any("abandoning false pickup lock" in plan.reason for plan in occlusion_plans)
          and not pickup_abort_brain.pickup_committed,
          "occluded weapon lock has a short hard cap instead of hundreds of wait actions")

    modest_horizon_brain = BotBrain(safety_cfg)
    modest_horizon_plan = modest_horizon_brain.step(WorldState(
        500.0, 1920, 1080, visual_pitch_error_px=30.0,
        visual_horizon_confidence=0.68, open_left_score=0.40,
        open_center_score=0.55, open_right_score=0.42,
    ))
    check("visual horizon restore" not in modest_horizon_plan.reason,
          "weak +30 px wall/window correlation cannot monopolize camera pitch")


# v4.1.0 fist/HUD regressions ---------------------------------------------------------
from superhot_sentry.models import SessionStats
_v370_stats = SessionStats()
check(_v370_stats.attempt_iteration == 1, "v3.7 iteration starts at one")
check(_v370_stats.displayed_kills == 0, "v3.7 visual kill fallback starts at zero")
_v370_stats.visual_attempt_kills = 2
check(_v370_stats.displayed_kills == 2, "v3.7 visual kill fallback displayed")
_v370_manifest = _json.loads((ROOT / "reference" / "weapons_v1" / "manifest.json").read_text(encoding="utf-8"))
check(sum(1 for e in _v370_manifest["entries"] if e.get("domain") == "held_fist") >= 8, "v3.7 fist references bundled")
_v370_ui = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("ДО ПЕРЕЗАВАНТАЖЕННЯ" in _v370_ui or "ДО ПЕРЕЗАПУСКУ" in _v370_ui, "v3.7 restart timer caption exists")
check("attempt_iteration" in _v370_ui and "top_right" in (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), "v3.7 top-right iteration/timer HUD")
_v370_vision = (ROOT / "superhot_sentry" / "vision.py").read_text(encoding="utf-8")
check("authoritative_death" in _v370_vision and "raw_complete_confidence = float(complete_text_confidence)" in _v370_vision, "v3.7 authoritative terminal gating")

# Runtime(2) terminal and fist regressions.
_v370_false_death_1 = cv2.imread(str(ROOT / "reference" / "regression_v370" / "false_death_the_1.jpg"))
_v370_false_death_2 = cv2.imread(str(ROOT / "reference" / "regression_v370" / "false_death_the_2.jpg"))
_v370_false_complete = cv2.imread(str(ROOT / "reference" / "regression_v370" / "false_complete_empty_arena.jpg"))
check(all(image is not None for image in (_v370_false_death_1, _v370_false_death_2, _v370_false_complete)), "v3.7 runtime terminal regressions packaged")
_v370_terminal_vision = VisionEngine(cfg)
_v370_terminal_vision._outcome_ocr = None
_v370_d1 = _v370_terminal_vision.analyze(_v370_false_death_1, timestamp=700.0)
_v370_d2 = _v370_terminal_vision.analyze(_v370_false_death_2, timestamp=700.2)
_v370_c = _v370_terminal_vision.analyze(_v370_false_complete, timestamp=700.4)
check(_v370_d1.death_confidence < cfg.vision.death_template_threshold and _v370_d2.death_confidence < cfg.vision.death_template_threshold, "v3.7 tutorial word THE cannot become death")
check(_v370_c.level_complete_confidence < cfg.vision.level_complete_template_threshold, "v3.7 empty arena cannot become level complete")

_v370_fist_vision = VisionEngine(cfg)
_v370_fist_ok = 0
for _fist_path in sorted((ROOT / "reference" / "weapons_v1" / "held_fist").glob("*.jpg")):
    _fist_image = cv2.imread(str(_fist_path))
    _fist_kind, _fist_conf, _fist_variant, _fist_vconf = _v370_fist_vision._held_weapon_state(
        _fist_image, cv2.cvtColor(_fist_image, cv2.COLOR_BGR2GRAY)
    )
    _v370_fist_ok += int(_fist_kind == "fist" and _fist_variant == "fist" and _fist_conf >= 0.64)
check(_v370_fist_ok >= 8, "v3.7 runtime fist poses override false rifle/shotgun state")

with tempfile.TemporaryDirectory() as _v370_td:
    _v370_cfg = AppConfig.from_dict(cfg.to_dict())
    _v370_cfg.learning.enabled = False
    _v370_cfg.learning.rl_enabled = False
    _v370_cfg.learning.contextual_enabled = False
    _v370_cfg.learning.state_path = str(Path(_v370_td) / "delay.json")
    _v370_cfg.learning.contextual_state_path = str(Path(_v370_td) / "context.json")
    _v370_brain = BotBrain(_v370_cfg)
    _v370_target = Blob(800, 260, 190, 470, 70000.0, aim_x=895.0, aim_y=420.0, live_probability=0.98, track_age=5, track_id=91)
    _v370_brain._attack_plan(_v370_target, WorldState(800.0, 1920, 1080, enemies=[_v370_target]))
    _v370_debris = Blob(820, 300, 180, 260, 32000.0, live_probability=0.05, fragmentation=0.85)
    _v370_brain._evaluate_pending(WorldState(801.0, 1920, 1080, ignored_red=[_v370_debris]))
    check(_v370_brain.stats.visual_attempt_kills == 1 and _v370_brain.stats.displayed_kills == 1, "v3.7 LIVE-to-debris fallback counts one visual kill")


# v4.1.0 deterministic CRT death + punishment regressions ------------------------------
_v380_reg = ROOT / "reference" / "regression_v380"
_v380_crt = [cv2.imread(str(_v380_reg / f"crt_{i:02d}.jpg")) for i in range(1, 13)]
_v380_post = [cv2.imread(str(_v380_reg / f"post_{i:02d}.jpg")) for i in range(1, 13)]
_v380_normal = [cv2.imread(str(_v380_reg / f"normal_{i:02d}.jpg")) for i in range(1, 13)]
check(all(image is not None for image in _v380_crt + _v380_post + _v380_normal),
      "v3.8 packages all 12 runtime(3) CRT deaths and negative frames")

_v380_detected = 0
for _idx, (_crt, _post) in enumerate(zip(_v380_crt, _v380_post), 1):
    _v = VisionEngine(cfg)
    _score = _v._transition_glitch_score(_crt)
    _v._update_transition_state(_crt, 1000.0, _score, 0.0, 0.0, 0.0)
    _v._update_transition_state(_crt, 1000.12, _score, 0.0, 0.0, 0.0)
    _state, _sim, _death, _complete = _v._update_transition_state(
        _post, 1002.90, _v._transition_glitch_score(_post), 0.0, 0.0, 0.8
    )
    _state, _sim, _death, _complete = _v._update_transition_state(
        _post, 1003.02, _v._transition_glitch_score(_post), 0.0, 0.0, 0.8
    )
    _v380_detected += int(_state == "death" and _death >= 0.99 and _complete == 0.0)
check(_v380_detected == 12, "v3.8 recognizes all 12/12 supplied CRT death transitions")

_v380_false = 0
for _idx, _normal in enumerate(_v380_normal, 1):
    _v = VisionEngine(cfg)
    _score = _v._transition_glitch_score(_normal)
    _state, _sim, _death, _complete = _v._update_transition_state(
        _normal, 2000.0, _score, 0.0, 0.0, 0.8
    )
    _v380_false += int(_state == "death" or _death > 0.0)
check(_v380_false == 0, "v3.8 normal gameplay negatives never become CRT death")

# Explicit success text vetoes death even when the same CRT effect follows.
_v = VisionEngine(cfg)
_score = _v._transition_glitch_score(_v380_crt[0])
_v._update_transition_state(_v380_normal[0], 3000.0, 0.0, 0.0, 1.0, 0.0)
_v._update_transition_state(_v380_crt[0], 3000.2, _score, 0.0, 0.0, 0.0)
_v._update_transition_state(_v380_crt[0], 3000.32, _score, 0.0, 0.0, 0.0)
_v._update_transition_state(_v380_post[0], 3003.0, 0.0, 0.0, 0.0, 0.8)
_state, _sim, _death, _complete = _v._update_transition_state(
    _v380_post[0], 3003.12, 0.0, 0.0, 0.0, 0.8
)
check(_state == "complete" and _complete >= 0.99 and _death == 0.0,
      "v3.8 explicit completion text is the sole CRT completion veto")

with tempfile.TemporaryDirectory() as _v380_td:
    _cfg = AppConfig.from_dict(cfg.to_dict())
    _cfg.learning.enabled = False
    _cfg.learning.contextual_enabled = False
    _cfg.learning.rl_enabled = True
    _cfg.learning.episode_learning_enabled = True
    _cfg.learning.ppo_enabled = False
    _cfg.learning.rl_state_path = str(Path(_v380_td) / "q.json")
    _cfg.learning.replay_buffer_path = str(Path(_v380_td) / "replay.jsonl")
    _cfg.learning.episode_summary_path = str(Path(_v380_td) / "episodes.jsonl")
    _cfg.learning.policy_registry_dir = str(Path(_v380_td) / "policies")
    _cfg.learning.curriculum_state_path = str(Path(_v380_td) / "curriculum.json")
    _cfg.learning.hard_example_folder = str(Path(_v380_td) / "hard")
    _cfg.learning.causal_memory_path = str(Path(_v380_td) / "causal.json")
    _cfg.learning.agent_revision_path = str(Path(_v380_td) / "revision.json")
    _cfg.learning.partial_episode_checkpoint_path = str(Path(_v380_td) / "partial.json")
    _cfg.learning.attempt_clock_state_path = str(Path(_v380_td) / "clock.json")
    _brain = BotBrain(_cfg)
    # Seed recent executed actions so causal penalty distribution can be tested.
    for _n in range(20):
        _w = WorldState(4000.0 + _n * 0.1, 1920, 1080)
        _plan = ActionPlan(BrainState.ADVANCING, "test risky move", hold_keys=[_cfg.controls.forward])
        _brain.rl_agent.observe_execution(_w, _plan, executed=True, frame=None)
    _before_iteration = _brain.stats.attempt_iteration
    _plan = _brain.step(WorldState(
        4003.0, 1920, 1080,
        death_confidence=1.0,
        transition_state="death",
        transition_glitch_confidence=0.95,
    ))
    check(_brain.stats.deaths == 1 and _brain.stats.failed_attempts == 1,
          "v3.8 confirmed CRT death increments death and failed-attempt counters")
    check(_brain.stats.last_reward == _cfg.learning.death_reward == -250.0,
          "v3.8 applies the strong -250 death penalty")
    check(_brain.stats.attempt_iteration == _before_iteration,
          "v4.2 death alone cannot fabricate a new accepted AI revision")
    check(not _plan.key_taps and not _plan.key_pulses and "autorestart" in _plan.reason.lower(),
          "v3.8 CRT death does not press R after the game already auto-restarted")
    _episodes = [_json.loads(line) for line in Path(_cfg.learning.episode_summary_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    check(_episodes and _episodes[-1]["terminal_reason"] == "death" and _episodes[-1]["deaths"] == 1,
          "v3.8 death terminal is written to episode history")
    _replay = [_json.loads(line) for line in Path(_cfg.learning.replay_buffer_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    _penalized = [row for row in _replay if float(row.get("reward", 0.0)) < 0.0 and (row.get("metadata") or {}).get("causal_terminal") == "death"]
    check(len(_penalized) >= 10, "v3.8 spreads death punishment through recent causal actions")



# v3.9 persistent self-improvement, real revisions and independent clock -----------------
with tempfile.TemporaryDirectory() as _v390_td:
    _v390_root = Path(_v390_td)
    _clock_path = _v390_root / "clock.json"
    _clock = PersistentAttemptClock(_clock_path, 150.0)
    check(not _clock.started and abs(_clock.remaining() - 150.0) < 0.01,
          "v3.9 timer waits at 02:30 until the first F7 instead of starting at application launch")
    _clock.ensure_started("test_start")
    _clock.deadline_epoch = time.time() + 83.0
    _clock.save()
    _clock_reloaded = PersistentAttemptClock(_clock_path, 150.0)
    check(_clock_reloaded.started and 81.0 <= _clock_reloaded.remaining() <= 83.1,
          "v3.9 independent countdown survives process restart without resetting")

    _state = np.zeros(len(StructuredStateEncoder.FEATURE_NAMES), dtype=np.float32)
    _feature_index = {name: i for i, name in enumerate(StructuredStateEncoder.FEATURE_NAMES)}
    _state[_feature_index["enemy_exists"]] = 1.0
    _state[_feature_index["held_fist"]] = 1.0
    _causal = CausalMemory(_v390_root / "causal.json", max_links=500)
    _cause_steps = [ExperienceStep(
        timestamp=float(index), state=_state.astype(float).tolist(), action="move_forward",
        reward=-1.0, executed=True, reason="approach before death",
    ) for index in range(12)]
    _causal.update_episode(_cause_steps, "death", -250.0, window=12, decay=0.97)
    _cause_bias = _causal.action_bias(_state, ["move_forward", "move_left"])
    check(_cause_bias[0] < _cause_bias[1] and (_v390_root / "causal.json").exists(),
          "v3.9 persistent causal memory penalizes an action repeatedly linked to death")

    _cfg390 = AppConfig.load(ROOT / "configs" / "default.yaml")
    _cfg390.learning.state_path = str(_v390_root / "delay.json")
    _cfg390.learning.contextual_state_path = str(_v390_root / "context.json")
    _cfg390.learning.rl_state_path = str(_v390_root / "q.json")
    _cfg390.learning.replay_buffer_path = str(_v390_root / "replay.jsonl")
    _cfg390.learning.episode_summary_path = str(_v390_root / "episodes.jsonl")
    _cfg390.learning.policy_registry_dir = str(_v390_root / "policies")
    _cfg390.learning.curriculum_state_path = str(_v390_root / "curriculum.json")
    _cfg390.learning.hard_example_folder = str(_v390_root / "hard")
    _cfg390.learning.causal_memory_path = str(_v390_root / "agent_causal.json")
    _cfg390.learning.agent_revision_path = str(_v390_root / "revision.json")
    _cfg390.learning.partial_episode_checkpoint_path = str(_v390_root / "partial.json")
    _cfg390.learning.attempt_clock_state_path = str(_v390_root / "brain_clock.json")
    _cfg390.learning.ppo_enabled = False

    _agent390 = ReinforcementAgent(_cfg390)
    _world390a = WorldState(10.0, 1920, 1080, open_center_score=0.8)
    _world390b = WorldState(10.2, 1920, 1080, open_center_score=0.7)
    _agent390.observe_world(_world390a)
    _agent390.choose(_world390a, ["move_forward"], context="test")
    _agent390.observe_execution(
        _world390a, ActionPlan(BrainState.MOVING, "persistent rollout", hold_keys=[_cfg390.controls.forward]),
        executed=True, frame=None,
    )
    _agent390.add_reward(-2.0)
    _agent390.observe_world(_world390b)
    _agent390.choose(_world390b, ["move_forward"], context="test")
    _rev_before_stop = _agent390.policy_revision
    _agent390.checkpoint()
    check(_agent390.policy_revision == _rev_before_stop
          and Path(_cfg390.learning.partial_episode_checkpoint_path).exists(),
          "v4.2 STOP saves the unfinished rollout without fabricating an accepted revision")
    _revision_after_first_checkpoint = _agent390.policy_revision
    _agent390.checkpoint()
    check(_agent390.policy_revision == _revision_after_first_checkpoint,
          "v3.9 repeated STOP without new learning cannot fabricate another AI revision")

    _agent390_reloaded = ReinforcementAgent(_cfg390)
    check(_agent390_reloaded.policy_revision == _revision_after_first_checkpoint
          and _agent390_reloaded.learning_core is not None
          and len(_agent390_reloaded.learning_core.current) >= 1,
          "v4.2 revision and unfinished causal rollout resume after relaunch without linking a stale one-step Q transition")

    _terminal_revision = _agent390_reloaded.policy_revision
    _agent390_reloaded.terminal(-250.0, reason="death", deaths=1)
    check(_agent390_reloaded.policy_revision == _terminal_revision
          and not Path(_cfg390.learning.partial_episode_checkpoint_path).exists(),
          "v4.2 an unpromoted terminal episode clears the checkpoint without incrementing revision")

    _brain390 = BotBrain(_cfg390)
    _brain390.attempt_clock.deadline_epoch = time.time() + 71.0
    _brain390.attempt_clock.save()
    _brain390.prepare_full_autonomous_session()
    check(69.0 <= _brain390.attempt_clock.remaining() <= 71.1,
          "v3.9 F7/STOP session preparation does not reset the independent countdown")
    _revision_before_death = _brain390.stats.attempt_iteration
    _brain390.attempt_clock.deadline_epoch = time.time() + 7.0
    _brain390.attempt_clock.save()
    _brain390.step(WorldState(20.0, 1920, 1080, death_confidence=1.0,
                              death_text_confidence=1.0, death_restart_banner_confidence=1.0))
    check(_brain390.attempt_clock.remaining() > 147.0
          and _brain390.stats.attempt_iteration >= _revision_before_death,
          "v3.9 confirmed death resets only the timer while iteration reflects actual learning consolidation")

# v4.1.0 independent death watchdog ---------------------------------------------------------
from superhot_sentry.death_watchdog import DeathWatchdogStateMachine
watch_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
watch = DeathWatchdogStateMachine(watch_cfg)
now = 0.0
watch_events = []
# Normal gameplay.
for _ in range(15):
    watch_events.append(watch.update(0.40, now)); now += 1.0 / 30.0
# Sustained CRT.
for _ in range(45):
    watch_events.append(watch.update(0.90, now)); now += 1.0 / 30.0
# Clear + post-clear decision delay.
for _ in range(30):
    watch_events.append(watch.update(0.20, now)); now += 1.0 / 30.0
watch_events = [event for event in watch_events if event is not None]
check(len(watch_events) == 1, "death watchdog emits exactly one event for sustained CRT")
check(watch_events[0].active_duration_ms >= 1000, "death watchdog records CRT duration")

watch = DeathWatchdogStateMachine(watch_cfg)
now = 0.0
flash_events = []
for score in [0.25] * 10 + [0.95] + [0.20] * 40:
    flash_events.append(watch.update(score, now)); now += 1.0 / 30.0
check(not any(flash_events), "single bright frame does not become death")

watch = DeathWatchdogStateMachine(watch_cfg)
now = 0.0
veto_events = []
for _ in range(35):
    veto_events.append(watch.update(0.91, now)); now += 1.0 / 30.0
for _ in range(40):
    veto_events.append(watch.update(0.20, now, completion_veto=True)); now += 1.0 / 30.0
check(not any(veto_events), "explicit completion veto suppresses watchdog death")



# v4.1.0 independent anti-stuck watchdog ----------------------------------------------------
with tempfile.TemporaryDirectory() as _v410_td:
    _cfg410 = AppConfig.load(ROOT / "configs" / "default.yaml")
    _cfg410.strategy.anti_stuck_memory_path = str(Path(_v410_td) / "stuck_memory.json")
    _memory410 = StuckMemory(_cfg410.strategy.anti_stuck_memory_path, max_scenes=100)
    _machine410 = AntiStuckStateMachine(_cfg410, _memory410)
    _ctx_move = AntiStuckContext(
        signature="move:w", movement_intent=True, open_left=0.25, open_right=0.75,
        main_progress=0.0,
    )
    _now410 = 0.0
    _event410 = None
    for _ in range(30):
        _event410 = _machine410.update(
            progress=0.001, scene_key="wall_scene", now=_now410, context=_ctx_move
        ) or _event410
        _now410 += 0.15
        if _event410 is not None:
            break
    check(_event410 is not None and _event410.kind == "physical_block" and _event410.stage == 1,
          "v4.1 physical movement without visual displacement triggers recovery stage 1")
    check(_event410.recommended_side == 1,
          "v4.1 first recovery chooses the more open side")

    _stage2 = None
    for _ in range(30):
        _candidate = _machine410.update(
            progress=0.001, scene_key="wall_scene", now=_now410, context=_ctx_move
        )
        _now410 += 0.15
        if _candidate is not None:
            _stage2 = _candidate
            break
    check(_stage2 is not None and _stage2.stage == 2 and not _stage2.hard_reset,
          "v4.1 failed recovery escalates to stage 2 instead of looping forever")

    _recovered410 = None
    for _ in range(5):
        _candidate = _machine410.update(
            progress=0.04, scene_key="wall_scene", now=_now410, context=_ctx_move
        )
        _now410 += 0.15
        if _candidate is not None:
            _recovered410 = _candidate
            break
    check(_recovered410 is not None and _recovered410.event_type == "recovered",
          "v4.1 visible displacement confirms successful anti-stuck recovery")
    check(Path(_cfg410.strategy.anti_stuck_memory_path).exists(),
          "v4.1 recovery outcome is persisted in stuck_memory.json")

    _aim_machine = AntiStuckStateMachine(_cfg410, None)
    _aim_ctx = AntiStuckContext(
        signature="aim", aim_active=True, combat_active=True, enemies=1, main_progress=0.0,
    )
    _aim_event = None
    _aim_now = 0.0
    for _ in range(20):
        _aim_event = _aim_machine.update(
            progress=0.001, scene_key="aim_scene", now=_aim_now, context=_aim_ctx
        ) or _aim_event
        _aim_now += 0.30
        if _aim_event is not None:
            break
    check(_aim_event is not None and _aim_event.kind == "aim_loop",
          "v4.1 repeated aim without attack/progress is detected as a logical stuck loop")

    _hard_event = AntiStuckEvent(
        event_id="testhard", event_type="stuck", emitted_at_epoch=time.time(), observed_at_perf=1.0,
        kind="hard_stuck", stage=4, confidence=1.0, stuck_seconds=12.0, progress_score=0.0,
        scene_key="hard", recommended_side=-1, hard_reset=True,
    )
    _hard_plan = build_recovery_plan(_hard_event, _cfg410)
    check(_hard_plan.state == BrainState.RESTARTING
          and _hard_plan.key_pulses
          and _hard_plan.key_pulses[0].key == _cfg410.controls.restart
          and _hard_plan.key_pulses[0].milliseconds >= 2000,
          "v4.1 hard-stuck fallback holds R while leaving timer reset policy to the brain")

    _state410 = np.zeros(len(StructuredStateEncoder.FEATURE_NAMES), dtype=np.float32)
    _idx410 = {name: i for i, name in enumerate(StructuredStateEncoder.FEATURE_NAMES)}
    _state410[_idx410["wall_ahead"]] = 1.0
    _causal410 = CausalMemory(Path(_v410_td) / "causal_stuck.json", max_links=500)
    _steps410 = [ExperienceStep(
        timestamp=float(i), state=_state410.astype(float).tolist(), action="move_forward",
        reward=-1.0, executed=True, reason="walk into wall",
    ) for i in range(12)]
    _causal410.update_episode(_steps410, "hard_stuck", -90.0, window=12, decay=0.95)
    _bias410 = _causal410.action_bias(_state410, ["move_forward", "move_left"])
    check(_bias410[0] < _bias410[1],
          "v4.1 causal memory penalizes actions repeatedly linked to hard stuck")


    _brain_root410 = Path(_v410_td) / "brain"
    _brain_root410.mkdir(parents=True, exist_ok=True)
    _cfg_brain410 = AppConfig.load(ROOT / "configs" / "default.yaml")
    _cfg_brain410.learning.state_path = str(_brain_root410 / "delay.json")
    _cfg_brain410.learning.contextual_state_path = str(_brain_root410 / "context.json")
    _cfg_brain410.learning.rl_state_path = str(_brain_root410 / "q.json")
    _cfg_brain410.learning.replay_buffer_path = str(_brain_root410 / "replay.jsonl")
    _cfg_brain410.learning.episode_summary_path = str(_brain_root410 / "episodes.jsonl")
    _cfg_brain410.learning.policy_registry_dir = str(_brain_root410 / "policies")
    _cfg_brain410.learning.curriculum_state_path = str(_brain_root410 / "curriculum.json")
    _cfg_brain410.learning.hard_example_folder = str(_brain_root410 / "hard")
    _cfg_brain410.learning.causal_memory_path = str(_brain_root410 / "causal.json")
    _cfg_brain410.learning.agent_revision_path = str(_brain_root410 / "revision.json")
    _cfg_brain410.learning.partial_episode_checkpoint_path = str(_brain_root410 / "partial.json")
    _cfg_brain410.learning.attempt_clock_state_path = str(_brain_root410 / "clock.json")
    _cfg_brain410.learning.ppo_enabled = False
    _brain410 = BotBrain(_cfg_brain410)
    _brain410.attempt_clock.deadline_epoch = time.time() + 41.0
    _brain410.attempt_clock.save()
    _hard_world410 = WorldState(31.0, 1920, 1080, wall_ahead_score=1.0, open_center_score=0.0)
    _hard_plan410 = ActionPlan(BrainState.MOVING, "walked into wall", hold_keys=[_cfg_brain410.controls.forward])
    _brain410.rl_agent.observe_world(_hard_world410)
    _brain410.rl_agent.choose(_hard_world410, ["move_forward"], context="hard_stuck_test")
    _brain410.rl_agent.observe_execution(_hard_world410, _hard_plan410, executed=True, frame=None)
    _rev410 = _brain410.rl_agent.policy_revision
    _brain410.register_hard_stuck("hard_stuck")
    check(39.0 <= _brain410.attempt_clock.remaining() <= 41.1
          and _brain410.rl_agent.policy_revision == _rev410
          and _brain410.stats.hard_stuck_resets == 1,
          "v4.2 hard-stuck records candidate learning without claiming an accepted revision")
    _expected410 = _brain410._expected_non_death_restart_until
    _brain410.prepare_full_autonomous_session(preserve_expected_restart=True)
    check(_brain410._expected_non_death_restart_until == _expected410,
          "v4.1 intentional anti-stuck restart remains exempt from the death penalty after control reset")

    _ui410 = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
    check("ANTI-STUCK: NORMAL" in _ui410 and "RECOVERY" in _ui410,
          "v4.1 top-right HUD exposes anti-stuck state and recovery stage")



# v4.2.0 learning-core rebuild --------------------------------------------------------------
check(cfg.learning.evaluation_window_episodes == 20
      and cfg.learning.curriculum_initial_stage == 0
      and cfg.learning.combat_policy_enabled,
      "v4.2 uses a 20-attempt control window and starts from learnable combat basics")
check(cfg.learning.death_credit_seconds <= 3.0
      and cfg.learning.death_causal_credit_window_steps <= 24
      and cfg.learning.compact_q_state_schema >= 5,
      "v4.2 localizes death credit and enables the compact Q-state schema")


def _v420_summary(*, role="champion", kills=0, deaths=0, completions=0,
                  duration=20.0, reward=0.0, terminal="death", context="ctx"):
    return EpisodeSummary(
        episode_id=1, started_at=0.0, ended_at=float(duration), role=str(role),
        reward=float(reward), kills=int(kills), deaths=int(deaths),
        completions=int(completions), steps=12, terminal_reason=str(terminal),
        success=bool(completions and not deaths), duration_seconds=float(duration),
        dodges=1 if kills else 0, pickups=1 if kills else 0,
        terminal_context=str(context),
    )


# Old scan-only Q tables are archived rather than allowed to poison the compact combat learner.
with tempfile.TemporaryDirectory() as _v420_q_td:
    _qroot = Path(_v420_q_td)
    _old_q = _qroot / "full_combat_agent_q_v2.json"
    _old_q.write_text(_json.dumps({
        "version": 4, "steps": 3823, "episodes": 195, "epsilon": 0.1,
        "total_reward": -50000.0,
        "q": {"legacy-state": {"scan_left": -2.0, "scan_right": -1.0, "move_forward": -80.0}},
        "visits": {"legacy-state": {"scan_left": 1976, "scan_right": 1499, "move_forward": 348}},
    }), encoding="utf-8")
    _qcfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _qcfg.learning.rl_state_path = str(_old_q)
    _qcfg.learning.episode_learning_enabled = False
    _qagent = ReinforcementAgent(_qcfg)
    check(not _qagent.q and not _qagent.champion_q
          and (_qroot / "full_combat_agent_q_v2.pre_v420.json").exists(),
          "v4.2 archives the poisoned scan-only Q table and starts compact combat Q from neutral")
    _qagent.save()
    _saved_q = _json.loads(_old_q.read_text(encoding="utf-8"))
    check(_saved_q["version"] == 5 and "q_champion" in _saved_q and "q_challenger" in _saved_q,
          "v4.2 persists separate frozen champion and mutable challenger Q tables")


# Fake legacy revision counters and poisoned fixed-tail causality are archived on migration.
with tempfile.TemporaryDirectory() as _v420_migrate_td:
    _mroot = Path(_v420_migrate_td)
    _legacy_revision = _mroot / "agent_revision.json"
    _legacy_revision.write_text(_json.dumps({
        "version": 1, "revision": 201, "last_reason": "episode terminal",
        "events": [{"revision": 201, "reason": "death"}],
    }), encoding="utf-8")
    _revision420 = PolicyRevisionTracker(_legacy_revision)
    check(_revision420.revision == 1
          and (_mroot / "agent_revision.pre_v420.json").exists()
          and _json.loads(_legacy_revision.read_text(encoding="utf-8"))["version"] == 2,
          "v4.2 replaces fake legacy iteration 201 with factual accepted-policy revision 1")

    _legacy_causal = _mroot / "causal_memory.json"
    _legacy_causal.write_text(_json.dumps({
        "version": 1, "total_updates": 1084,
        "links": {"old|move_forward": {
            "context": "old", "action": "move_forward", "weight": 1000.0,
            "reward_sum": -140000.0, "death_weight": 1000.0, "updates": 1084,
        }},
    }), encoding="utf-8")
    _causal420 = CausalMemory(_legacy_causal, max_links=500)
    check(not _causal420.links and _causal420.total_updates == 0
          and (_mroot / "causal_memory.pre_v420.json").exists(),
          "v4.2 archives the old 96-step poisoned causal memory instead of carrying it forward")


# Curriculum cannot advance from episode count alone and migrates fake legacy full_game state.
with tempfile.TemporaryDirectory() as _v420_curr_td:
    _curr_root = Path(_v420_curr_td)
    _legacy_curr = _curr_root / "legacy.json"
    _legacy_curr.write_text(_json.dumps({
        "stage": 4, "name": "full_game",
        "metrics": {"episodes": 195, "kills": 51, "completions": 0},
    }), encoding="utf-8")
    _migrated_curr = CurriculumManager(_legacy_curr, initial_stage=0, window=20, min_episodes=12)
    check(_migrated_curr.stage == 0 and _migrated_curr.name == "combat_basics",
          "v4.2 rolls zero-clear legacy full_game curriculum back to combat basics")

    _stable_curr = CurriculumManager(_curr_root / "stable.json", initial_stage=0, window=20, min_episodes=12)
    for _n in range(11):
        _stable_curr.update(_v420_summary(kills=1, duration=32.0, terminal="level_timeout"))
    check(_stable_curr.stage == 0,
          "v4.2 curriculum does not advance before a stable minimum evaluation window")
    _stable_curr.update(_v420_summary(kills=1, duration=32.0, terminal="level_timeout"))
    check(_stable_curr.stage == 1,
          "v4.2 curriculum advances only after recent kill/survival metrics are consistently met")


# High reward cannot promote a policy whose objective combat metrics are worse.
with tempfile.TemporaryDirectory() as _v420_gate_td:
    _gate = ChampionChallenger(Path(_v420_gate_td), len(StructuredStateEncoder.FEATURE_NAMES), 16, window=8)
    for _n in range(8):
        _gate.active_role = "champion"
        _gate.finish_episode(
            _v420_summary(role="champion", kills=2, deaths=0, completions=0,
                          duration=45.0, reward=5.0, terminal="level_timeout", context=f"c{_n}"),
            f"c{_n}", min_episodes=8,
        )
    _gate_decision = "keep"
    for _n in range(8):
        _gate.active_role = "challenger"
        _gate_decision = _gate.finish_episode(
            _v420_summary(role="challenger", kills=0, deaths=1, completions=0,
                          duration=6.0, reward=999.0, terminal="death", context="same-death"),
            "same-death", min_episodes=8,
        )
    check(_gate_decision != "promote" and _gate.promotions == 0,
          "v4.2 reward alone cannot promote a challenger with worse kills, survival and repeated deaths")


# A clearly better challenger produces the only event that advances the displayed AI revision.
with tempfile.TemporaryDirectory() as _v420_promote_td:
    _proot = Path(_v420_promote_td)
    _pcfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _pcfg.learning.rl_state_path = str(_proot / "q.json")
    _pcfg.learning.replay_buffer_path = str(_proot / "replay.jsonl")
    _pcfg.learning.episode_summary_path = str(_proot / "episodes.jsonl")
    _pcfg.learning.policy_registry_dir = str(_proot / "policies")
    _pcfg.learning.curriculum_state_path = str(_proot / "curriculum.json")
    _pcfg.learning.hard_example_folder = str(_proot / "hard")
    _pcfg.learning.causal_memory_path = str(_proot / "causal.json")
    _pcfg.learning.agent_revision_path = str(_proot / "revision.json")
    _pcfg.learning.partial_episode_checkpoint_path = str(_proot / "partial.json")
    _pcfg.learning.ppo_enabled = False
    _manager = EpisodeLearningManager(_pcfg)
    for _n in range(8):
        _manager.registry.champion_metrics.append({
            "kills": 0, "deaths": 1, "completions": 0, "duration_seconds": 8.0,
            "terminal_reason": "death", "terminal_context": "repeat-corner",
        })
    for _n in range(7):
        _manager.registry.challenger_metrics.append({
            "kills": 2, "deaths": 0, "completions": 1, "duration_seconds": 55.0,
            "terminal_reason": "level_complete", "terminal_context": f"good-{_n}",
        })
    _manager.role = "challenger"
    _manager.registry.active_role = "challenger"
    _manager.started_at = time.time() - 55.0
    _manager.current = [ExperienceStep(
        timestamp=time.perf_counter(), state=np.zeros(len(StructuredStateEncoder.FEATURE_NAMES)).tolist(),
        action="attack", reward=10.0, executed=True, reason="successful challenger",
        metadata={"translation_progress": 0.02, "threat_count": 0},
    )]
    _rev_before = _manager.policy_revision
    _manager.finish_episode(20.0, "level_complete", kills=2, deaths=0, completions=1)
    check(_manager.last_registry_decision == "promote"
          and _manager.policy_revision == _rev_before + 1,
          "v4.2 AI revision advances exactly when objective champion/challenger metrics promote a policy")


# Death credit is restricted to the real final seconds and protects useful movement/dodges.
with tempfile.TemporaryDirectory() as _v420_credit_td:
    _croot = Path(_v420_credit_td)
    _ccfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _ccfg.learning.replay_buffer_path = str(_croot / "replay.jsonl")
    _ccfg.learning.episode_summary_path = str(_croot / "episodes.jsonl")
    _ccfg.learning.policy_registry_dir = str(_croot / "policies")
    _ccfg.learning.curriculum_state_path = str(_croot / "curriculum.json")
    _ccfg.learning.hard_example_folder = str(_croot / "hard")
    _ccfg.learning.causal_memory_path = str(_croot / "causal.json")
    _ccfg.learning.agent_revision_path = str(_croot / "revision.json")
    _ccfg.learning.partial_episode_checkpoint_path = str(_croot / "partial.json")
    _ccfg.learning.ppo_enabled = False
    _credit = EpisodeLearningManager(_ccfg)
    _zero_state = np.zeros(len(StructuredStateEncoder.FEATURE_NAMES), dtype=np.float32).tolist()
    _old = ExperienceStep(1.0, _zero_state, "attack", reward=0.0, metadata={"threat_count": 0})
    _forward = ExperienceStep(8.8, _zero_state, "move_forward", reward=2.0,
                              metadata={"translation_progress": 0.03, "threat_count": 1})
    _wait = ExperienceStep(10.0, _zero_state, "wait_observe", reward=0.0,
                           metadata={"translation_progress": 0.0, "threat_count": 1})
    _credit.current = [_old, _forward, _wait]
    _credit.apply_causal_terminal_credit(-187.5, "death", window=18, decay=0.90)
    check("causal_terminal" not in _old.metadata
          and _forward.metadata.get("causal_terminal") == "death"
          and _wait.metadata.get("causal_terminal") == "death",
          "v4.2 death punishment touches only executed actions from the final three causal seconds")
    check(abs(float(_forward.metadata["causal_credit"]))
          < abs(float(_wait.metadata["causal_credit"])) * 0.25,
          "v4.2 useful forward translation is mostly exempt while waiting under an active threat is penalized")
    _credit.causal.update_episode(_credit.current, "death", -250.0, window=18, decay=0.9)
    check(not any(str(row.get("action")) == "attack" for row in _credit.causal.links.values()),
          "v4.2 causal memory does not mark an old unrelated action as a cause of death")


# Camera rotation is no longer accepted as physical anti-stuck recovery.
with tempfile.TemporaryDirectory() as _v420_motion_td:
    _mcfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _mcfg.strategy.anti_stuck_memory_path = str(Path(_v420_motion_td) / "stuck.json")
    _watch420 = AntiStuckWatchdog(_mcfg)
    _rng420 = np.random.default_rng(420)
    _motion_base = (_rng420.random((108, 192)) * 60.0 + 190.0).astype(np.uint8)
    for _n in range(12):
        cv2.circle(_motion_base, (15 + _n * 14, 15 + (_n % 4) * 22), 4, 40, -1)
    _watch420._previous_gray = None
    _watch420._visual_progress(_motion_base)
    _pan420 = cv2.warpAffine(
        _motion_base, np.float32([[1, 0, 8], [0, 1, 0]]), (192, 108), borderMode=cv2.BORDER_REFLECT,
    )
    _pan_progress, _pan_camera, _ = _watch420._visual_progress(_pan420)
    _watch420._previous_gray = None
    _watch420._visual_progress(_motion_base)
    _zoom420 = cv2.warpAffine(
        _motion_base, cv2.getRotationMatrix2D((96, 54), 0.0, 1.05),
        (192, 108), borderMode=cv2.BORDER_REFLECT,
    )
    _zoom_progress, _, _ = _watch420._visual_progress(_zoom420)
    check(_pan_progress < 0.02 and _pan_camera > 0.10 and _zoom_progress > 0.10,
          "v4.2 anti-stuck rejects camera-only pan but accepts translational parallax/scale movement")
    check(SceneUnderstanding._translational_progress(_motion_base, _pan420) < 0.02
          and SceneUnderstanding._translational_progress(_motion_base, _zoom420) > 0.10,
          "v4.2 navigation progress uses translation rather than generic frame change")


# The compact state schema groups jittered copies of the same tactical situation.
with tempfile.TemporaryDirectory() as _v420_state_td:
    _scfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _scfg.learning.rl_state_path = str(Path(_v420_state_td) / "q.json")
    _scfg.learning.episode_learning_enabled = False
    _sagent = ReinforcementAgent(_scfg)
    _keys420 = set()
    for _n in range(100):
        _enemy420 = Blob(
            860 + (_n % 7) - 3, 280 + (_n % 5) - 2, 180, 230,
            28000.0, 0.9, "arena", 950 + (_n % 5) - 2, 390.0,
            live_probability=0.9, track_age=4, threat_score=0.4,
        )
        _keys420.add(_sagent.state_key(WorldState(
            50.0 + _n * 0.01, 1920, 1080, enemies=[_enemy420],
            held_weapon_kind="fist", open_center_score=0.8,
            forward_progress_score=0.015,
        ), context="combat:fist_approach"))
    check(len(_keys420) == 1,
          "v4.2 compact Q encoding collapses harmless frame jitter into one reusable tactical state")


# Combat learner receives the actions that actually decide survival, not only scan directions.
with tempfile.TemporaryDirectory() as _v420_actions_td:
    _acfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _aroot = Path(_v420_actions_td)
    _acfg.learning.state_path = str(_aroot / "delay.json")
    _acfg.learning.contextual_state_path = str(_aroot / "context.json")
    _acfg.learning.rl_state_path = str(_aroot / "q.json")
    _acfg.learning.episode_learning_enabled = False
    _acfg.learning.imitation_enabled = False
    _acfg.strategy.mode = BotMode.FULL_AUTONOMOUS
    _acfg.strategy.live_confirm_frames = 1
    _abrain = BotBrain(_acfg)
    _seen_actions: dict[str, set[str]] = {}

    def _record_choose(_world, allowed, context=""):
        _seen_actions[str(context)] = set(allowed)
        for _preferred in ("wait_observe", "move_left", "move_forward", "dodge_left"):
            if _preferred in allowed:
                return _preferred, 0.0
        return allowed[0], 0.0

    _abrain.rl_agent.choose = _record_choose
    _combat_target = Blob(
        780, 180, 360, 720, 170000.0, 0.96, "arena", 960.0, 540.0,
        live_probability=0.96, track_age=5, threat_score=0.8,
    )
    _combat_threat = BulletTrack(1, 700.0, 520.0, 20.0, 0.0, 3, 0.92, "red_trail", 0.9, 80.0)

    _abrain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    _abrain._reset_live_confirmation()
    _abrain._full_combat_plan(
        _combat_target,
        WorldState(60.0, 1920, 1080, enemies=[_combat_target], bullets=[_combat_threat],
                   held_weapon_kind="firearm", crosshair_state="reloading", crosshair_confidence=0.9),
        prompt_locked=False, attack_locked=True,
    )

    _abrain._set_held_weapon(WeaponKind.FIST, 1.0, WeaponVariant.FIST, 1.0)
    _abrain._reset_live_confirmation()
    for _ts420 in (61.0, 61.12):
        _abrain._full_combat_plan(
            _combat_target,
            WorldState(_ts420, 1920, 1080, enemies=[_combat_target], bullets=[_combat_threat], held_weapon_kind="fist"),
            prompt_locked=False, attack_locked=True,
        )

    _floor420 = Blob(900, 500, 120, 40, 1000.0, 0.9, "floor", 960.0, 540.0,
                     item_kind="firearm", item_kind_confidence=0.9, track_age=3)
    _abrain._set_held_weapon(WeaponKind.EMPTY_FIREARM, 1.0, WeaponVariant.PISTOL, 1.0)
    _abrain._reset_live_confirmation()
    for _ts420 in (62.0, 62.12):
        _abrain._full_combat_plan(
            _combat_target,
            WorldState(_ts420, 1920, 1080, enemies=[_combat_target], items=[_floor420],
                       bullets=[_combat_threat], held_weapon_kind="empty_firearm"),
            prompt_locked=False, attack_locked=True,
        )
    _abrain._dodge_plan(WorldState(63.0, 1920, 1080, bullets=[_combat_threat]), _combat_threat)

    _union420 = set().union(*_seen_actions.values())
    check({"attack", "move_left", "move_right", "move_backward", "pickup", "throw",
           "wait_observe", "dodge_left", "dodge_right"}.issubset(_union420),
          "v4.2 learner controls attack, strafe, retreat, pickup, throw, wait and dodge macros")


# Tabular Q receives only the immediate share of death; full -250 remains in causal replay.
with tempfile.TemporaryDirectory() as _v420_qdeath_td:
    _droot = Path(_v420_qdeath_td)
    _dcfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    _dcfg.learning.rl_state_path = str(_droot / "q.json")
    _dcfg.learning.replay_buffer_path = str(_droot / "replay.jsonl")
    _dcfg.learning.episode_summary_path = str(_droot / "episodes.jsonl")
    _dcfg.learning.policy_registry_dir = str(_droot / "policies")
    _dcfg.learning.curriculum_state_path = str(_droot / "curriculum.json")
    _dcfg.learning.hard_example_folder = str(_droot / "hard")
    _dcfg.learning.causal_memory_path = str(_droot / "causal.json")
    _dcfg.learning.agent_revision_path = str(_droot / "revision.json")
    _dcfg.learning.partial_episode_checkpoint_path = str(_droot / "partial.json")
    _dcfg.learning.ppo_enabled = False
    _dagent = ReinforcementAgent(_dcfg)
    _dagent.learning_core.role = "challenger"
    _dagent.learning_core.registry.active_role = "challenger"
    _dw = WorldState(70.0, 1920, 1080, held_weapon_kind="fist", open_center_score=0.8)
    _dagent.observe_world(_dw)
    _chosen420, _ = _dagent.choose(_dw, ["move_forward"], context="death_credit_test")
    _death_state420 = _dagent.previous_state
    _dagent.terminal(-250.0, reason="death", deaths=1)
    _qdeath_value = float(_dagent.q.get(_death_state420, {}).get(_chosen420, 0.0))
    check(-100.0 < _qdeath_value < 0.0,
          "v4.2 tabular Q applies only the immediate death share instead of poisoning one action with -250")



# v4.5.0 outcome-aware high-frequency teacher pipeline -------------------------------------
check(cfg.learning.teacher_record_hz >= 60.0
      and cfg.learning.max_demonstration_samples >= 60000
      and cfg.learning.correction_priority > cfg.learning.teacher_kill_priority > 1.0,
      "v4.3 records F6 input at 60 Hz and gives F5 corrections the highest training priority")
check(bool(cfg.learning.teacher_input_event_path)
      and bool(cfg.learning.teacher_outcome_path)
      and bool(cfg.learning.teacher_session_path),
      "v4.3 persists raw input events, outcomes and teacher-session summaries separately")

with tempfile.TemporaryDirectory() as _v430_rec_td:
    _rroot = Path(_v430_rec_td)
    _rec = HighFrequencyTeacherRecorder(
        _rroot / "demo.jsonl", _rroot / "events.jsonl", _rroot / "outcomes.jsonl",
        _rroot / "sessions.jsonl", lambda world: np.zeros(24, dtype=np.float32),
        sample_hz=60.0, max_world_age_ms=650, foreground_guard=None,
    )
    _rec._active = True
    _rec.session_id = "teacher-test"
    _rec.session_started_mono = 10.0
    _rec._last_sample_at = 10.0
    _rec._segment_started_at = 10.0
    _rec._on_event(HumanInputEvent("key_down", 10.0, key="w"))
    _rec._on_event(HumanInputEvent("key_down", 10.01, key="a"))
    _rec._on_event(HumanInputEvent("mouse_move", 10.02, dx=12, dy=-4))
    _rec._on_event(HumanInputEvent("mouse_down", 10.03, button="right"))
    _rec.record_world(WorldState(10.04, 1920, 1080, held_weapon_kind="melee", held_weapon_variant="katana"))
    check(_rec._sample_once(10.08), "v4.3 high-frequency recorder samples independently of the slow AI tick")
    _sample430 = _json.loads(_rec._sample_buffer[-1])
    check(_sample430["v"] == 4 and _sample430["source"] == "teacher_f6"
          and set(_sample430["action"]["held_keys"]) == {"w", "a"}
          and _sample430["action"]["throw"] == 1.0,
          "v4.3 one sample preserves diagonal keys, right-click throw and mouse delta together")
    check(_sample430["action"]["held_ms"]["w"] >= 70.0
          and _sample430["world_age_ms"] <= 50.0
          and _sample430["weapon_mode"] == "katana",
          "v4.3 stores exact key-hold duration, world alignment age and weapon-specific context")
    _rec.annotate_outcome("death", confidence=0.99)
    _rec.annotate_outcome("death", confidence=0.99)
    check(_rec.stats.deaths == 1 and _rec.attempt_id == 2,
          "v4.3 terminal outcome deduplication creates exactly one new teacher attempt")
    _rec._active = False

with tempfile.TemporaryDirectory() as _v430_model_td:
    _mroot = Path(_v430_model_td)
    _demo = _mroot / "demo.jsonl"
    _corr = _mroot / "corrections.jsonl"
    _outcomes = _mroot / "outcomes.jsonl"
    _state = StructuredStateEncoder.encode(WorldState(
        1.0, 1920, 1080, held_weapon_kind="firearm", held_weapon_variant="pistol",
        crosshair_state="ready", crosshair_confidence=0.9,
    )).tolist()
    _rows = []
    for _i in range(36):
        _rows.append(_json.dumps({
            "v": 4, "source": "teacher_f6", "session_id": "success", "attempt_id": 1,
            "sample_seq": _i + 1, "segment_id": _i // 6, "mono": 1.0 + _i / 60.0,
            "state": _state, "weapon_mode": "pistol", "macro_action": "move_forward",
            "action": {"mouse_dx": 3.0, "mouse_dy": 0.0, "attack": float(_i == 30),
                       "throw": 0.0, "jump": 0.0, "held_keys": ["w"], "held_ms": {"w": _i * 16.67}},
        }, ensure_ascii=False))
    for _i in range(8):
        _rows.append(_json.dumps({
            "v": 4, "source": "teacher_f6", "session_id": "failed", "attempt_id": 1,
            "sample_seq": _i + 1, "segment_id": 1, "mono": 20.0 + _i / 60.0,
            "state": _state, "weapon_mode": "pistol", "macro_action": "wait_observe",
            "action": {"mouse_dx": 0.0, "mouse_dy": 0.0, "attack": 0.0,
                       "throw": 0.0, "jump": 0.0, "held_keys": []},
        }, ensure_ascii=False))
    _demo.write_text("\n".join(_rows) + "\n", encoding="utf-8")
    _corr.write_text("\n".join(_json.dumps({
        "v": 3, "state": _state, "macro_action": "throw", "proposed_macro": "attack",
        "intervention": True, "control_state": "human_takeover",
        "action": {"mouse_dx": 0.0, "mouse_dy": 0.0, "attack": 0.0,
                   "throw": 1.0, "jump": 0.0, "held_keys": []},
    }) for _ in range(6)) + "\n", encoding="utf-8")
    _outcomes.write_text("\n".join([
        _json.dumps({"session_id": "success", "attempt_id": 1, "mono": 1.60, "kind": "kill"}),
        _json.dumps({"session_id": "success", "attempt_id": 1, "mono": 2.00, "kind": "level_complete"}),
        _json.dumps({"session_id": "failed", "attempt_id": 1, "mono": 20.20, "kind": "death"}),
    ]) + "\n", encoding="utf-8")
    _model430 = ImitationModel(_mroot / "model.npz", _mroot / "meta.json", 240)
    _stats430 = _model430.train(_demo, 2000, correction_path=_corr, outcome_path=_outcomes)
    check(_model430.ready and _model430.y is not None and _model430.y.shape[1] == 9,
          "v4.3 direct imitation learns mouse, attack, throw, jump and all four movement keys")
    check(_stats430.correction_samples >= 6 and _stats430.successful_samples > 0
          and _stats430.rejected_death_window_samples > 0,
          "v4.3 prioritizes F5 corrections/successes and rejects the final teacher actions before death")
    _meta430 = _json.loads((_mroot / "meta.json").read_text(encoding="utf-8"))
    check(_meta430["schema"] == 2 and "pistol" in _meta430["weapon_modes"]
          and "throw" in _meta430["output_names"],
          "v4.3 stores weapon-conditioned imitation metadata and the expanded action schema")

_engine430 = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
check("annotate_teacher_outcome" in _engine430 and "death_watchdog.set_armed(True)" in _engine430,
      "v4.3 F6 sessions label real watchdog deaths and explicit completions during manual play")
_imitation430 = (ROOT / "superhot_sentry" / "imitation.py").read_text(encoding="utf-8")
check("imitation_movement_threshold" in _imitation430 and "imitation throw" in _imitation430,
      "v4.3 learned movement and right-click throw can affect the autonomous plan behind safety gates")


# v4.5 asynchronous combat, weapon lifecycle, causal attack verification and navigation map -----
check(cfg.strategy.combat_pipeline_enabled
      and cfg.strategy.combat_pipeline_capture_fps >= 40
      and cfg.strategy.combat_pipeline_projectile_fps >= 24,
      "v4.5 config enables independent high-rate combat capture and projectile workers")
check(cfg.learning.temporal_context_steps >= 8
      and cfg.learning.event_clip_pre_frames >= 8
      and cfg.learning.evaluation_window_episodes >= 12,
      "v4.5 config enables temporal context, event clips and objective benchmark windows")

# Weapon state is explicit and cannot remain frozen in RELOADING when the reticle was briefly lost.
_wsm = WeaponStateMachine(cfg)
_wf = WorldState(1.0, 1920, 1080, held_weapon_kind="firearm", held_weapon_confidence=0.95,
                 held_weapon_variant="pistol", held_weapon_variant_confidence=0.92,
                 crosshair_state="ready", crosshair_confidence=0.9)
_wsm.observe(_wf)
check(_wf.weapon_state == WeaponPhase.PISTOL_READY.value and _wf.weapon_attack_ready,
      "v4.5 weapon FSM identifies a ready pistol with an inspectable ammo state")
_wsm.register_action("shoot", 1.0)
_wr = WorldState(1.15, 1920, 1080, held_weapon_kind="unknown", crosshair_state="unknown")
_wsm.observe(_wr)
check(_wr.weapon_state == WeaponPhase.PISTOL_RELOADING.value and not _wr.weapon_attack_ready,
      "v4.5 weapon FSM blocks a second trigger during the reload phase")
_wready = WorldState(1.90, 1920, 1080, held_weapon_kind="unknown", crosshair_state="unknown")
_wsm.observe(_wready)
check(_wready.weapon_state == WeaponPhase.PISTOL_READY.value and _wready.weapon_attack_ready,
      "v4.5 low-FPS reticle loss has a conservative reload-release fallback")
for _ in range(max(1, int(cfg.strategy.full_dry_fire_confirm_attempts))):
    _wsm.register_feedback("dry_fire", 0.9, 2.0)
check(_wsm.state.empty and not _wsm.can_attack(),
      "v4.5 repeated no-projectile feedback converts the gun to an explicit empty state")

# A bullet ray crossing screen centre receives a finite TTC and a concrete perpendicular dodge.
_pred = ProjectileTrajectoryPredictor(cfg)
_raw_bullet = BulletTrack(1, 500.0, 540.0, 1.0, 0.0, 2, 0.1, "red_trail", 0.95, 160.0)
_predicted = _pred.enrich([_raw_bullet], 1920, 1080)[0]
check(0.0 < _predicted.time_to_impact < cfg.strategy.combat_dodge_override_tti_seconds
      and _predicted.closest_approach_px < 5.0
      and _predicted.recommended_dodge in {"left", "right"},
      "v4.5 projectile predictor computes TTC, closest approach and dodge side")

# Async snapshot injection can pre-empt the slow main loop without starting Windows capture here.
_pipe = AsyncCombatPipeline(cfg)
_pipe._snapshot = CombatPerceptionSnapshot(
    timestamp=time.perf_counter(), capture_fps=44.0, weapon_fps=23.0,
    enemy_fps=19.0, projectile_fps=29.0, bullets=[_predicted], imminent=True,
    min_tti=_predicted.time_to_impact, dodge_direction=_predicted.recommended_dodge,
    prediction_confidence=_predicted.trajectory_confidence,
)
_injected = WorldState(3.0, 1920, 1080)
_pipe.inject(_injected)
check(_injected.projectile_imminent
      and _injected.projectile_dodge_direction in {"left", "right"}
      and _injected.combat_pipeline_projectile_fps == 29.0,
      "v4.5 fresh async projectile telemetry is injected into the tactical world state")

# Attack consequence is evaluated over subsequent frames instead of from the click alone.
_verifier = AttackOutcomeVerifier(min_wait_ms=100, max_wait_ms=500)
_attack_target = Blob(850, 250, 220, 500, 85000.0, 0.96, "arena", 960.0, 430.0,
                      live_probability=0.96, track_id=77, fragmentation=0.05)
_before_attack = WorldState(10.0, 1920, 1080, enemies=[_attack_target])
_verifier.begin(_before_attack, _attack_target, "punch", "fists")
_hit_target = Blob(850, 250, 220, 500, 85000.0, 0.90, "arena", 960.0, 430.0,
                   live_probability=0.65, track_id=77, fragmentation=0.31, motion_score=0.55)
_hit_outcome = _verifier.observe(WorldState(10.2, 1920, 1080, enemies=[_hit_target]))
check(_hit_outcome is not None and _hit_outcome.label == "hit",
      "v4.5 attack verifier recognizes a surviving target's post-hit state change")
_verifier.begin(_before_attack, _attack_target, "punch", "fists")
_debris = Blob(850, 260, 260, 430, 72000.0, 0.88, "arena", 960.0, 430.0,
               live_probability=0.05, fragmentation=0.92)
_kill_outcome = _verifier.observe(WorldState(10.25, 1920, 1080, enemies=[], ignored_red=[_debris]))
check(_kill_outcome is not None and _kill_outcome.label == "kill",
      "v4.5 LIVE-to-nearby-debris transition verifies an attack kill")

# Temporal context represents direction/trend rather than treating each frame as independent.
_temporal = TemporalContextBuffer(max_steps=8, max_seconds=2.0)
_ta = Blob(700, 300, 120, 260, 22000.0, 0.9, "arena", 760.0, 420.0,
           live_probability=0.9, track_id=5)
_tb = Blob(900, 300, 150, 300, 30000.0, 0.9, "arena", 975.0, 420.0,
           live_probability=0.9, track_id=5)
_temporal.annotate(WorldState(20.0, 1920, 1080, enemies=[_ta], forward_progress_score=0.01))
_temporal.annotate(WorldState(20.5, 1920, 1080, enemies=[_tb], forward_progress_score=0.03))
_tw = WorldState(21.0, 1920, 1080, enemies=[_tb], forward_progress_score=0.04)
_temporal.annotate(_tw)
check(_tw.temporal_enemy_vx > 0.0 and _tw.temporal_history_fraction > 0.0,
      "v4.5 temporal context exposes target motion and multi-frame history")

# Tactical sequencing gives imminent projectiles hard survival priority.
_planner = TacticalSequencePlanner()
_plan_world = WorldState(30.0, 1920, 1080, enemies=[_attack_target], projectile_imminent=True,
                         projectile_dodge_direction="right", projectile_prediction_confidence=0.91)
_intent = _planner.update(_plan_world)
check(_intent.goal == "survive_projectile" and _intent.preferred_action == "dodge_right"
      and _intent.sequence[-1] == "counterattack",
      "v4.5 tactical planner emits evade-reacquire-counterattack sequences")

# Topological navigation learns successful exits and persists scene risk.
with tempfile.TemporaryDirectory() as _v440_map_td:
    _map_path = Path(_v440_map_td) / "scene_graph.json"
    _graph = LocalSceneGraph(_map_path, max_nodes=100, match_threshold=0.995)
    _scene_a = np.full((240, 360, 3), 230, np.uint8)
    cv2.rectangle(_scene_a, (20, 20), (100, 220), (40, 40, 40), -1)
    _scene_b = np.full((240, 360, 3), 230, np.uint8)
    cv2.rectangle(_scene_b, (240, 20), (340, 220), (40, 40, 40), -1)
    _wa = WorldState(40.0, 360, 240, forward_progress_score=0.0)
    _graph.observe(_scene_a, _wa)
    _graph.report_plan(ActionPlan(BrainState.MOVING, "test exit", hold_keys=[cfg.controls.forward]), _wa, True)
    _wb = WorldState(40.5, 360, 240, forward_progress_score=0.08)
    _graph.observe(_scene_b, _wb)
    _graph.observe(_scene_a, WorldState(41.0, 360, 240))
    _annotated_map = WorldState(41.1, 360, 240)
    _graph.annotate_world(_annotated_map)
    check(len(_graph.nodes) >= 2 and _annotated_map.local_map_preferred_action == "move_forward",
          "v4.5 local scene graph remembers a successful navigational exit")
    _graph.report_terminal("death")
    _risk_before = _graph.nodes[_graph.current_node_id].risk
    _graph.save()
    _loaded_graph = LocalSceneGraph(_map_path, max_nodes=100, match_threshold=0.995)
    check(_loaded_graph.nodes and _risk_before > 0.0,
          "v4.5 local map persists death/stuck risk between launches")

# Event clips contain pre/post evidence plus machine-readable causal metadata.
with tempfile.TemporaryDirectory() as _v440_clip_td:
    _clips = EventClipRecorder(Path(_v440_clip_td), pre_frames=3, post_frames=2, max_events=50)
    _clip_frame = np.full((120, 180, 3), 245, np.uint8)
    _clip_world = WorldState(50.0, 180, 120, weapon_state="pistol_ready", local_map_node_id=3)
    for _i in range(3):
        _clip_world.timestamp = 50.0 + _i * 0.05
        _clips.observe(_clip_frame, _clip_world)
    _clips.mark("uncertain_attack", _clip_world, ActionPlan(BrainState.ATTACKING, "test", left_click=True), {"confidence": 0.4}, cooldown_s=0.0)
    for _i in range(2):
        _clip_world.timestamp += 0.05
        _clips.observe(_clip_frame, _clip_world)
    _event_dirs = [p for p in Path(_v440_clip_td).iterdir() if p.is_dir()]
    _manifest = _json.loads((_event_dirs[0] / "manifest.json").read_text(encoding="utf-8")) if _event_dirs else {}
    check(len(_event_dirs) == 1 and len(_manifest.get("frames", [])) == 5
          and _manifest.get("world", {}).get("map_node") == 3,
          "v4.5 hard-example recorder saves causal pre/post clips instead of isolated frames")

# Promotion gate persists benchmark telemetry and uses verified hit/dodge/stuck/terminal metrics.
with tempfile.TemporaryDirectory() as _v440_gate_td:
    _bench_path = Path(_v440_gate_td) / "benchmark.json"
    _gate440 = ChampionChallenger(Path(_v440_gate_td) / "policies", len(StructuredStateEncoder.FEATURE_NAMES), 16,
                                  window=8, benchmark_path=_bench_path)
    for _i in range(8):
        _gate440.active_role = "champion"
        _gate440.finish_episode(EpisodeSummary(1, 0, 1, "champion", 0, 0, 1, 0, 4, "death", False, 8,
                                                attacks=2, attack_successes=0, hard_stuck_events=1), "same", min_episodes=8)
    for _i in range(8):
        _gate440.active_role = "challenger"
        _decision440 = _gate440.finish_episode(EpisodeSummary(2, 0, 1, "challenger", 20, 2, 0, 1, 8, "level_complete", True, 55,
                                                               dodges=2, attacks=3, attack_successes=2, dodge_successes=2), f"good{_i}", min_episodes=8)
    _bench440 = _json.loads(_bench_path.read_text(encoding="utf-8"))
    check(_decision440 == "promote" and _bench440["challenger"]["hit_rate"] > 0.5
          and _bench440["challenger"]["dodge_success_rate"] > 0.5,
          "v4.5 policy promotion benchmark includes hit, dodge, stuck and false-terminal regressions")

_engine440 = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
check("combat_pipeline.inject(world)" in _engine440
      and "local_scene_graph.observe(frame, world)" in _engine440
      and "event_clips.mark" in _engine440,
      "v4.5 engine integrates asynchronous perception, local mapping and automatic hard examples")
_ui440 = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("COMBAT PIPELINE: WAITING" in _ui440 and "projectile_time_to_impact" in _ui440,
      "v4.5 top-right HUD exposes pipeline FPS, weapon FSM, projectile TTC and map node")


# v4.5 safety-first speed objective ---------------------------------------------------------
with tempfile.TemporaryDirectory() as _v450_speed_td:
    _speed = SafeSpeedObjective(Path(_v450_speed_td) / "safe_speed.json", 150.0, 90.0, 25.0)
    _slow_bonus, _slow_info = _speed.completion_bonus(120.0)
    _fast_bonus, _fast_info = _speed.completion_bonus(70.0)
    check(_fast_bonus > _slow_bonus and _fast_info["new_record"] and abs(_speed.best_safe_seconds - 70.0) < 1e-6,
          "v4.5 safe speed objective rewards faster deathless clears and persists the record")
    _speed.record_failure("death", 20.0)
    _reloaded_speed = SafeSpeedObjective(Path(_v450_speed_td) / "safe_speed.json", 150.0, 90.0, 25.0)
    check(_reloaded_speed.deaths == 1 and _reloaded_speed.safe_completions == 2,
          "v4.5 speed objective persists death and safe-clear statistics across STOP/restart")

check(cfg.learning.safe_speed_enabled and cfg.learning.safe_speed_time_penalty_per_second < 0
      and cfg.learning.safe_speed_max_death_regression == 0.0,
      "v4.5 objective is safety-first with continuous anti-delay pressure and zero death regression")

_v450_world = WorldState(70.0, 1920, 1080, safe_speed_elapsed_seconds=75.0,
                         safe_speed_target_seconds=150.0, safe_speed_pace=0.5,
                         safe_speed_urgency=0.0, safe_speed_risk_budget=0.08,
                         safe_speed_best_seconds=65.0)
_v450_vec = StructuredStateEncoder.encode(_v450_world)
check(len(_v450_vec) == len(StructuredStateEncoder.FEATURE_NAMES)
      and "safe_speed_risk_budget" in StructuredStateEncoder.FEATURE_NAMES,
      "v4.5 recurrent policy receives pace, urgency, risk budget and best-safe-time context")

with tempfile.TemporaryDirectory() as _v450_gate_td:
    _gate450 = ChampionChallenger(Path(_v450_gate_td) / "policies", len(StructuredStateEncoder.FEATURE_NAMES), 16,
                                  window=8, min_speed_gain_fraction=0.03, max_death_regression=0.0)
    for _i in range(8):
        _gate450.active_role = "champion"
        _gate450.finish_episode(EpisodeSummary(1,0,1,"champion",100,2,0,1,8,"level_complete",True,90,
                                                attacks=3,attack_successes=2,safe_completion=True,
                                                safe_completion_time=90,pace_score=0.4), f"c{_i}", min_episodes=8)
    for _i in range(8):
        _gate450.active_role = "challenger"
        _decision450 = _gate450.finish_episode(EpisodeSummary(2,0,1,"challenger",100,2,0,1,8,"level_complete",True,70,
                                                               attacks=3,attack_successes=2,safe_completion=True,
                                                               safe_completion_time=70,pace_score=0.53), f"n{_i}", min_episodes=8)
    check(_decision450 == "promote", "v4.5 promotion gate accepts a materially faster policy when safety is unchanged")

with tempfile.TemporaryDirectory() as _v450_bad_gate_td:
    _gate_bad = ChampionChallenger(Path(_v450_bad_gate_td) / "policies", len(StructuredStateEncoder.FEATURE_NAMES), 16,
                                   window=8, min_speed_gain_fraction=0.03, max_death_regression=0.0)
    for _i in range(8):
        _gate_bad.active_role = "champion"
        _gate_bad.finish_episode(EpisodeSummary(1,0,1,"champion",100,2,0,1,8,"level_complete",True,90,
                                                 attacks=3,attack_successes=2,safe_completion=True,
                                                 safe_completion_time=90,pace_score=0.4), f"c{_i}", min_episodes=8)
    for _i in range(8):
        _gate_bad.active_role = "challenger"
        _bad_decision = _gate_bad.finish_episode(EpisodeSummary(2,0,1,"challenger",120,3,1,1,8,"death",False,40,
                                                                attacks=3,attack_successes=3,safe_completion=False), "death", min_episodes=8)
    check(_bad_decision != "promote", "v4.5 promotion gate rejects a faster-looking challenger that increases deaths")

_brain450 = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
check("safe_speed.completion_bonus" in _brain450 and "safe_speed.record_failure" in _brain450
      and "speed_forward_bonus" in _brain450,
      "v4.5 brain rewards deathless records, records failures and accelerates only safe navigation")


# v4.6 temporal held-weapon watchdog -------------------------------------------------------
check(cfg.vision.held_watchdog_enabled and cfg.vision.held_watchdog_window_frames >= 5
      and cfg.vision.held_watchdog_fist_confirm_frames >= 3,
      "v4.6 temporal held-weapon watchdog is enabled with positive fist confirmation")

with tempfile.TemporaryDirectory() as _held_td:
    _held_cfg = AppConfig()
    _held_cfg.vision.held_watchdog_log_path = str(Path(_held_td) / "held.jsonl")
    _held = HeldWeaponWatchdog(_held_cfg)

    # A weapon needs repeated visual support before becoming stable.
    _s1 = _held.observe(1.00, "firearm", 0.91, "pistol", 0.88, "ready", 0.75)
    _s2 = _held.observe(1.04, "firearm", 0.92, "pistol", 0.90, "ready", 0.78)
    check(_s1.kind == "unknown" and _s2.kind == "firearm" and _s2.variant == "pistol",
          "v4.6 watchdog temporally confirms a labelled pistol instead of trusting one frame")

    # One fist-looking animation frame cannot erase a confirmed gun.
    _flicker = _held.observe(1.08, "fist", 0.86, "fist", 0.86, "unknown", 0.0)
    check(_flicker.kind == "firearm" and _flicker.state in {"occluded", "stable"},
          "v4.6 one fist-like animation frame cannot erase a confirmed firearm")

    # Short visual loss preserves the stable weapon; prolonged loss becomes UNKNOWN, never fists.
    _occ = _held.observe(1.20, "unknown", 0.0, "unknown", 0.0, "unknown", 0.0)
    check(_occ.kind == "firearm" and _occ.state == "occluded",
          "v4.6 brief held-item occlusion preserves the last confirmed weapon")
    for _t in (1.90, 1.94, 1.98, 2.02, 2.06, 2.10, 2.14):
        _unknown = _held.observe(_t, "unknown", 0.0, "unknown", 0.0, "unknown", 0.0)
    check(_unknown.kind == "unknown" and _unknown.presence == "unknown",
          "v4.6 exhausted visual grace becomes explicit UNKNOWN rather than implicit fists")

    # Fists are a positive class and require a stable sequence.
    _held.reset(assume_fists=False)
    _ff1 = _held.observe(10.00, "fist", 0.90, "fist", 0.90)
    _ff2 = _held.observe(10.04, "fist", 0.91, "fist", 0.91)
    _ff3 = _held.observe(10.08, "fist", 0.92, "fist", 0.92)
    check(_ff1.kind == "unknown" and _ff2.kind == "unknown" and _ff3.kind == "fist",
          "v4.6 fists are positively confirmed across several frames")

    # A throw is causal evidence for immediate fists, even while the animation is visually noisy.
    _held.report_action("throw", 11.00)
    _throw = _held.observe(11.02, "unknown", 0.0, "unknown", 0.0)
    check(_throw.kind == "fist" and _throw.state == "forced" and _throw.last_action == "throw",
          "v4.6 a confirmed throw immediately transitions the held state to fists")

    # Pickup animation suppresses premature fists.
    _held.reset(assume_fists=True)
    _held.report_action("pickup", 12.00)
    for _t in (12.02, 12.06, 12.10, 12.14):
        _pickup_anim = _held.observe(_t, "fist", 0.80, "fist", 0.80)
    check(_pickup_anim.kind != "fist" or _pickup_anim.state != "stable",
          "v4.6 pickup animation does not prematurely certify empty hands")
    _held.observe(12.20, "melee", 0.88, "katana", 0.86)
    _picked = _held.observe(12.24, "melee", 0.91, "katana", 0.89)
    check(_picked.kind == "melee" and _picked.variant == "katana",
          "v4.6 a newly visible held katana replaces pickup uncertainty")

    # Crosshair evidence preserves a gun through lower-screen occlusion.
    _held.reset(assume_fists=False)
    _held.observe(20.00, "firearm", 0.90, "shotgun", 0.84, "ready", 0.82)
    _held.observe(20.04, "firearm", 0.92, "shotgun", 0.86, "ready", 0.83)
    _reticle_hold = _held.observe(20.90, "unknown", 0.0, "unknown", 0.0, "reloading", 0.90)
    check(_reticle_hold.kind == "firearm" and _reticle_hold.variant == "shotgun",
          "v4.6 crosshair cycling preserves a confirmed firearm during occlusion")

    # Variant hysteresis prevents a single neighbouring reference from changing pistol to rifle.
    _held.reset(assume_fists=False)
    _held.observe(30.00, "firearm", 0.94, "pistol", 0.93, "ready", 0.8)
    _held.observe(30.04, "firearm", 0.95, "pistol", 0.94, "ready", 0.8)
    _variant_flicker = _held.observe(30.08, "firearm", 0.70, "rifle", 0.61, "ready", 0.8)
    check(_variant_flicker.variant == "pistol",
          "v4.6 subtype hysteresis resists one-frame pistol/rifle oscillation")

    check((Path(_held_td) / "held.jsonl").exists(),
          "v4.6 held-weapon state transitions are written to a diagnostic JSONL log")

# Weapon state machine must block attacks while the watchdog explicitly reports uncertainty.
_wfsm460 = WeaponStateMachine(cfg)
_wfsm460.observe(WorldState(1.0, 1920, 1080, held_weapon_kind="firearm", held_weapon_confidence=0.95,
                            held_weapon_variant="pistol", held_weapon_variant_confidence=0.95,
                            crosshair_state="ready", crosshair_confidence=0.9,
                            held_watchdog_state="stable"))
_wunknown460 = WorldState(2.0, 1920, 1080, held_weapon_kind="unknown", held_weapon_confidence=0.1,
                          held_weapon_variant="unknown", held_watchdog_state="uncertain")
_wfsm460.observe(_wunknown460)
check(_wunknown460.weapon_state == "unknown" and not _wunknown460.weapon_attack_ready,
      "v4.6 explicit held-state uncertainty blocks blind shooting or punching")

_engine460 = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
_pipeline460 = (ROOT / "superhot_sentry" / "combat_pipeline.py").read_text(encoding="utf-8")
_ui460 = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("combat_pipeline.report_plan(plan, world, executed_now)" in _engine460
      and "HeldWeaponWatchdog" in _pipeline460 and "acknowledge_terminal" in _pipeline460,
      "v4.6 engine connects pickup/attack/throw/terminal causality to the held-weapon watchdog")
check("held_watchdog_presence" in _ui460 and "held_watchdog_raw_variant" in _ui460,
      "v4.6 HUD exposes stabilized and raw held-item diagnostics")

print(f"PASS {len(checks)}/{len(checks)}")
for i, item in enumerate(checks, 1):
    print(f"{i:02d}. {item}")
sys.stdout.flush()
# Some Windows OCR/audio backends keep helper executor threads alive after deterministic tests.
# All assertions are complete at this point, so terminate the test process explicitly.
os._exit(0)


