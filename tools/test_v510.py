from __future__ import annotations

import compileall
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superhot_sentry import __version__
from superhot_sentry.brain import BotBrain
from superhot_sentry.bullet_interaction import BulletInteractionMode, BulletInteractionPlanner
from superhot_sentry.config import AppConfig
from superhot_sentry.models import BrainState, BulletTrack, WeaponKind, WeaponVariant, WorldState
from superhot_sentry.scene_understanding import SceneUnderstanding
from superhot_sentry.weapon_state import WeaponPhase

checks: list[str] = []


def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


def bullet(
    track_id: int = 1,
    x: float = 960.0,
    y: float = 540.0,
    vx: float = 0.0,
    vy: float = 0.0,
    tti: float = 0.52,
    threat: float = 0.96,
    confidence: float = 0.92,
    closest: float = 12.0,
) -> BulletTrack:
    return BulletTrack(
        track_id=track_id,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        age=5,
        threat=threat,
        source="red_trail+async_prediction",
        visual_confidence=confidence,
        trail_length=95.0,
        time_to_impact=tti,
        closest_approach_px=closest,
        recommended_dodge="left",
        trajectory_confidence=confidence,
        intercept_x=960.0,
        intercept_y=540.0,
    )


def world(
    t: float,
    kind: str = "fist",
    variant: str = "fist",
    state: str = "fists",
    bullets: list[BulletTrack] | None = None,
    **kwargs,
) -> WorldState:
    return WorldState(
        timestamp=t,
        frame_width=1920,
        frame_height=1080,
        bullets=list(bullets or []),
        held_weapon_kind=kind,
        held_weapon_confidence=0.96,
        held_weapon_variant=variant,
        held_weapon_variant_confidence=0.96,
        held_watchdog_state="stable",
        held_watchdog_presence="held_object" if kind not in {"fist", "unknown"} else kind,
        weapon_state=state,
        weapon_attack_ready=True,
        projectile_imminent=bool(bullets),
        projectile_time_to_impact=min((b.time_to_impact for b in bullets or []), default=99.0),
        projectile_prediction_confidence=max((b.trajectory_confidence for b in bullets or []), default=0.0),
        **kwargs,
    )


def temp_config(td: Path) -> AppConfig:
    cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    cfg.learning.enabled = False
    cfg.learning.contextual_enabled = False
    cfg.learning.rl_enabled = False
    cfg.learning.imitation_enabled = False
    cfg.learning.episode_learning_enabled = False
    cfg.learning.state_path = str(td / "bandit.json")
    cfg.learning.contextual_state_path = str(td / "context.json")
    cfg.learning.rl_state_path = str(td / "q.json")
    cfg.learning.causal_memory_path = str(td / "causal.json")
    cfg.learning.agent_revision_path = str(td / "revision.json")
    cfg.learning.partial_episode_checkpoint_path = str(td / "partial.json")
    cfg.learning.attempt_clock_state_path = str(td / "clock.json")
    cfg.learning.safe_speed_state_path = str(td / "speed.json")
    cfg.learning.benchmark_state_path = str(td / "benchmark.json")
    cfg.learning.policy_registry_dir = str(td / "policies")
    cfg.learning.replay_buffer_path = str(td / "replay.jsonl")
    cfg.learning.episode_summary_path = str(td / "episodes.jsonl")
    cfg.learning.curriculum_state_path = str(td / "curriculum.json")
    cfg.strategy.enemy_status_state_path = str(td / "enemy_status.json")
    cfg.strategy.enemy_status_log_path = str(td / "enemy_status.jsonl")
    cfg.strategy.enemy_weapon_state_path = str(td / "enemy_weapon.json")
    cfg.strategy.enemy_weapon_log_path = str(td / "enemy_weapon.jsonl")
    cfg.strategy.bullet_interaction_state_path = str(td / "bullet_interaction.json")
    cfg.strategy.bullet_interaction_log_path = str(td / "bullet_interaction.jsonl")
    return cfg


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "configuration schema is 47")
check(cfg.strategy.bullet_interaction_enabled, "Bullet Interaction Planner is enabled")
check(cfg.strategy.bullet_interaction_slice_enabled, "katana slice is enabled")
check(cfg.strategy.bullet_interaction_parry_enabled, "melee parry is enabled")
check(cfg.strategy.bullet_interaction_cover_enabled, "local cover is enabled")
legacy = cfg.to_dict()
legacy["schema_version"] = 44
for key in [k for k in list(legacy["strategy"]) if k.startswith("bullet_interaction_")]:
    legacy["strategy"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47, "schema 44 migrates to schema 47")
check(migrated.strategy.bullet_interaction_enabled, "migration adds Bullet Interaction defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root package compiles")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    tc = temp_config(td)
    planner = BulletInteractionPlanner(tc)

    # Katana slice is the highest-priority interaction.
    b = bullet()
    wk = world(1.0, "melee", "katana", "katana_ready", [b], weapon_can_slice_bullets=True)
    decision = planner.decide(wk, b)
    check(decision.mode == BulletInteractionMode.SLICE.value, "katana selects slice")
    check(decision.confidence > 0.65, "katana slice has strong confidence")
    plan = planner.build_plan(wk, b)
    check(plan is not None and plan.state == BrainState.DEFENDING and plan.left_click, "aligned slice clicks defensively")
    check(planner.pending is not None and planner.slice_attempts == 1, "slice attempt is tracked")

    # Disappearing projectile confirms success.
    outcome_world = world(1.20, "melee", "katana", "katana_ready", [], weapon_can_slice_bullets=True)
    result = planner.observe_outcome(outcome_world)
    check(result == "success:slice", "disappearing bullet confirms slice success")
    check(planner.total_successes == 1, "successful interaction is persisted in counters")

    # Pipe/bat/empty shotgun use parry, not katana-specific slice.
    b2 = bullet(track_id=2)
    wp = world(2.0, "melee", "pipe", "melee_ready", [b2])
    check(planner.decide(wp, b2).mode == BulletInteractionMode.PARRY.value, "pipe selects parry")
    planner._last_action_at = -1e9
    pp = planner.build_plan(wp, b2)
    check(pp is not None and pp.left_click, "aligned pipe parry clicks")
    planner.pending = None
    planner._last_action_at = -1e9
    wb = world(2.5, "melee", "baseball_bat", "bat_ready", [b2])
    check(planner.decide(wb, b2).mode == BulletInteractionMode.PARRY.value, "baseball bat selects parry")
    ws = world(2.6, "empty_firearm", "shotgun", "shotgun_empty_melee", [b2])
    check(planner.decide(ws, b2).mode == BulletInteractionMode.PARRY.value, "empty shotgun selects parry")

    # Firearms/fists cannot parry and may seek physical cover.
    wf = world(3.0, "fist", "fist", "fists", [b2], cover_left_score=0.79, cover_right_score=0.28)
    cover_decision = planner.decide(wf, b2)
    check(cover_decision.mode == BulletInteractionMode.COVER_LEFT.value, "fists choose strong left cover")
    planner._last_action_at = -1e9
    cover_plan = planner.build_plan(wf, b2)
    check(cover_plan is not None and cover_plan.key_pulses[0].key == tc.controls.left, "cover plan moves toward selected barrier")

    # Bullet approaching from the left biases right cover when scores are similar.
    b_left = bullet(track_id=3, x=520.0)
    wr = world(3.5, "firearm", "pistol", "pistol_ready", [b_left], cover_left_score=0.62, cover_right_score=0.63)
    check(planner.decide(wr, b_left).mode == BulletInteractionMode.COVER_RIGHT.value, "cover side opposes lateral approach")

    # Strong central barrier can trigger a backward cover step.
    wc = world(3.7, "fist", "fist", "fists", [b2], cover_left_score=0.20, cover_center_score=0.84, cover_right_score=0.21)
    check(planner.decide(wc, b2).mode == BulletInteractionMode.COVER_BACK.value, "central barrier selects backward cover")

    # Uncertain or non-intersecting bullets preserve dodge fallback.
    weak = bullet(track_id=4, confidence=0.31)
    check(planner.decide(world(4.0, bullets=[weak]), weak).mode == BulletInteractionMode.NONE.value, "low-confidence projectile does not trigger interaction")
    miss = bullet(track_id=5, closest=260.0)
    check(planner.decide(world(4.2, bullets=[miss]), miss).mode == BulletInteractionMode.NONE.value, "projectile outside interaction radius is ignored")

    # If alignment cannot finish before impact, planner returns None for immediate dodge.
    fast = bullet(track_id=6, x=300.0, y=160.0, tti=0.23)
    fast_world = world(4.5, "melee", "katana", "katana_ready", [fast], weapon_can_slice_bullets=True)
    check(planner.build_plan(fast_world, fast) is None, "late off-axis slice falls back to dodge")

    # With enough time the same off-axis projectile produces an aim-only defense plan.
    planner._last_action_at = -1e9
    slow = bullet(track_id=7, x=700.0, y=500.0, tti=0.80)
    slow_world = world(5.0, "melee", "katana", "katana_ready", [slow], weapon_can_slice_bullets=True)
    align = planner.build_plan(slow_world, slow)
    check(align is not None and not align.left_click and (align.mouse_dx or align.mouse_dy), "planner aligns before a timed slice")

    # Pending interaction times out when the same imminent projectile remains dangerous.
    planner.pending = None
    planner._last_action_at = -1e9
    still = bullet(track_id=8)
    still_world = world(6.0, "melee", "pipe", "melee_ready", [still])
    check(planner.build_plan(still_world, still) is not None, "parry pending state starts")
    later = bullet(track_id=8, tti=0.50, threat=0.96)
    failed_world = world(7.0, "melee", "pipe", "melee_ready", [later])
    failed_world.projectile_imminent = True
    check(planner.observe_outcome(failed_world) == "failed:parry", "unchanged projectile produces parry failure")
    check(planner.total_failures == 1, "failed interaction is counted")

    state_data = json.loads(Path(tc.strategy.bullet_interaction_state_path).read_text(encoding="utf-8"))
    check(state_data["total_attempts"] >= 3 and state_data["total_successes"] >= 1, "planner state is saved atomically")
    check(Path(tc.strategy.bullet_interaction_log_path).exists(), "planner JSONL log is created")

# Cover detector distinguishes structured barrier from blank image.
blank = np.full((108, 192), 245, dtype=np.uint8)
structured = blank.copy()
structured[:, 18:30] = 35
structured[:, 30:35] = 210
blank_score = SceneUnderstanding._sector_cover_score(blank, 0, 64, 0.20)
structured_score = SceneUnderstanding._sector_cover_score(structured, 0, 64, 0.20)
check(structured_score > blank_score + 0.20, "structured vertical barrier scores above blank region")

# Brain integration: interaction outranks dodge, consumes finite melee durability, katana remains infinite.
with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    bc = temp_config(td)
    brain = BotBrain(bc)
    incoming = bullet(track_id=21)
    pipe_world = world(10.0, "melee", "pipe", "melee_ready", [incoming])
    pipe_world.weapon_melee_uses = 3
    pipe_world.projectile_imminent = True
    pipe_world.projectile_prediction_confidence = 0.92
    plan = brain.step(pipe_world)
    check(plan.state == BrainState.DEFENDING and plan.left_click, "brain parries before ordinary dodge")
    check(brain.weapon_state_machine.state.melee_uses_remaining == 2, "parry consumes one pipe durability use")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    bc = temp_config(td)
    brain = BotBrain(bc)
    incoming = bullet(track_id=22)
    katana_world = world(11.0, "melee", "katana", "katana_ready", [incoming], weapon_can_slice_bullets=True)
    katana_world.projectile_imminent = True
    katana_world.projectile_prediction_confidence = 0.92
    plan = brain.step(katana_world)
    check(plan.state == BrainState.DEFENDING and plan.left_click and "slice" in plan.reason, "brain executes katana slice")
    check(brain.weapon_state_machine.state.phase == WeaponPhase.KATANA_READY, "katana remains ready after defensive slice")
    check(brain.weapon_state_machine.state.melee_uses_remaining == -1, "katana slice does not consume durability")

# HUD and packaging hooks.
ui_text = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
brain_text = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
check('"defending": "ЗАХИСТ ВІД КУЛІ"' in ui_text, "HUD has defensive state label")
check("bullet_interaction_mode" in ui_text and "cover_left_score" in ui_text, "HUD exposes interaction and cover telemetry")
check("_bullet_interaction_plan" in brain_text, "brain integrates Bullet Interaction Planner")
check((ROOT / "superhot_sentry" / "bullet_interaction.py").exists(), "planner module is packaged")

print(f"PASS {len(checks)}/{len(checks)}")
for index, label in enumerate(checks, 1):
    print(f"{index:02d}. {label}")
