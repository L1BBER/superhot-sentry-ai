from __future__ import annotations

import compileall
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superhot_sentry import __version__
from superhot_sentry.attack_outcomes import AttackOutcome
from superhot_sentry.brain import BotBrain
from superhot_sentry.config import AppConfig
from superhot_sentry.enemy_status import EnemyCondition, EnemyStatusTracker
from superhot_sentry.models import Blob, WeaponKind, WorldState

passed = 0
failed = 0


def check(value: bool, label: str) -> None:
    global passed, failed
    if value:
        passed += 1
        print(f"PASS {passed:02d}: {label}")
    else:
        failed += 1
        print(f"FAIL {failed:02d}: {label}")


def enemy(track_id: int = 7, x: int = 900, y: int = 340, h: int = 400,
          motion: float = .10, weapon: str = "pistol") -> Blob:
    return Blob(
        x, y, 120, h, 48000, .95, "arena", x + 60, y + h * .45,
        live_probability=.96, track_age=8, fragmentation=.08, track_id=track_id,
        motion_score=motion, threat_score=.55,
        enemy_weapon_variant=weapon, enemy_weapon_confidence=.82,
    )


def world(t: float, enemies: list[Blob] | None = None, **kwargs) -> WorldState:
    return WorldState(t, 1920, 1080, enemies=list(enemies or []), **kwargs)


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "schema version is 47")
check(cfg.strategy.enemy_status_tracker_enabled, "Enemy Status Tracker enabled by default")
check(cfg.strategy.enemy_status_combo_required_hits == 3, "mixed takedown defaults to three verified hits")
legacy = cfg.to_dict()
legacy["schema_version"] = 41
for key in [k for k in list(legacy["strategy"]) if k.startswith("enemy_status_")]:
    legacy["strategy"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47 and migrated.strategy.enemy_status_tracker_enabled,
      "schema 41 profile migrates to tracker defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root Python package compiles")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    local = AppConfig.load(ROOT / "configs" / "default.yaml")
    local.strategy.enemy_status_state_path = str(td / "enemy_status.json")
    local.strategy.enemy_status_log_path = str(td / "enemy_status.jsonl")
    tracker = EnemyStatusTracker(local)

    e = enemy(10)
    w = world(1.0, [e])
    tracker.update(w)
    rec = tracker.get(10)
    check(rec is not None and rec.condition == EnemyCondition.ACTIVE.value,
          "visible red creates an ACTIVE per-track status")
    check(e.enemy_status == EnemyCondition.ACTIVE.value,
          "status is attached directly to the enemy Blob")

    # Throw hit starts the mixed combo and stuns/disarms.
    out_throw = AttackOutcome("disarm", .91, 260, 10, "weapon dropped", "throw", "throwable")
    tracker.on_attack_outcome(out_throw, w)
    rec = tracker.get(10)
    check(rec is not None and rec.combo_hits == 1 and rec.hit_sources.get("throw") == 1,
          "throw contributes one verified mixed-combo hit")
    check(rec is not None and rec.condition == EnemyCondition.DISARMED.value and rec.disarmed,
          "verified dropped weapon enters DISARMED state")
    check(w.enemy_status_combo_hits == 1 and w.enemy_status_disarmed,
          "world telemetry exposes combo and disarm")

    # Punch and melee share the same combo counter.
    w.timestamp = 1.35
    tracker.on_attack_outcome(AttackOutcome("hit", .86, 250, 10, "stagger", "punch", "fists"), w)
    w.timestamp = 1.70
    tracker.on_attack_outcome(AttackOutcome("hit", .84, 250, 10, "stagger", "melee", "pipe"), w)
    rec = tracker.get(10)
    check(rec is not None and rec.combo_hits == 3,
          "throw + punch + melee forms one 3-hit mixed sequence")
    check(rec is not None and rec.hit_sources.get("punch") == 1 and rec.hit_sources.get("melee") == 1,
          "damage sources are counted separately")

    # A miss must not erase successful hits.
    w.timestamp = 1.9
    tracker.on_attack_outcome(AttackOutcome("miss", .78, 800, 10, "no consequence", "punch", "fists"), w)
    check(tracker.get(10).combo_hits == 3, "miss preserves already verified mixed hits")

    # Recovery is only inferred after the stun deadline, not from immediate knockback motion.
    stunned_until = tracker.get(10).stunned_until
    fast_knockback = enemy(10, x=990, motion=.95, weapon="unknown")
    w_early = world(stunned_until - .05, [fast_knockback])
    tracker.update(w_early)
    check(tracker.get(10).condition in {EnemyCondition.STUNNED.value, EnemyCondition.DISARMED.value},
          "immediate knockback is not mistaken for recovery")

    recovered_enemy = enemy(10, x=1010, motion=.80, weapon="pistol")
    w_recovered = world(stunned_until + .20, [recovered_enemy])
    tracker.update(w_recovered)
    rec = tracker.get(10)
    check(rec.condition == EnemyCondition.RECOVERED.value and rec.combo_hits == 0,
          "movement after stun marks RECOVERED and resets short combo")
    check(not rec.disarmed, "visible weapon after recovery marks enemy re-armed")
    learned_before = tracker.learned_stun_seconds
    check(learned_before > 0.2, "observed recovery updates stun-duration calibration")

    # Start a new combo and simulate track-ID change after knockback.
    e20 = enemy(20, x=700, motion=.08, weapon="unknown")
    w20 = world(5.0, [e20])
    tracker.update(w20)
    tracker.on_attack_outcome(AttackOutcome("hit", .88, 250, 20, "hit", "punch", "fists"), w20)
    e21 = enemy(21, x=750, motion=.06, weapon="unknown")
    w21 = world(5.35, [e21])
    tracker.update(w21)
    check(tracker.get(21) is not None and tracker.get(21).combo_hits == 1,
          "recent stunned enemy is reacquired under a changed track ID")
    check(tracker.get(20) is not None and tracker.get(20).track_id == 21,
          "old track ID resolves through alias after safe reacquisition")
    # A delayed attack outcome still references the old ID; it must update the new track.
    tracker.on_attack_outcome(
        AttackOutcome("hit", .84, 300, 20, "delayed hit", "punch", "fists"), w21
    )
    check(tracker.get(21).combo_hits == 2,
          "delayed outcome using old track ID updates reacquired enemy")

    priority = tracker.priority_target(w21)
    check(priority is not None and priority.track_id == 21,
          "partially completed takedown becomes priority target")

    # Nearby debris marks death even when the red tracker disappears.
    anchor = tracker.get(21)
    debris = Blob(int(anchor.anchor_x - 40), int(anchor.anchor_y - 40), 100, 120, 12000, .8,
                  "arena", fragmentation=.90, live_probability=.03)
    w_dead = world(5.7, [], ignored_red=[debris])
    tracker.update(w_dead)
    check(tracker.get(21).condition == EnemyCondition.DEAD.value,
          "nearby shatter debris confirms enemy death")

    # Kill counter fallback can close the best active status.
    e30 = enemy(30, x=1100, weapon="unknown")
    w30 = world(7.0, [e30])
    tracker.update(w30)
    tracker.on_attack_outcome(AttackOutcome("hit", .83, 240, 30, "hit", "throw", "throwable"), w30)
    killed = tracker.confirm_priority_kill(w30)
    check(killed is not None and killed.kill_confirmed,
          "game kill-counter fallback closes the active enemy status")

    state = json.loads((td / "enemy_status.json").read_text(encoding="utf-8"))
    check(state["total_mixed_hits"] >= 4 and state["total_disarms"] >= 1,
          "persistent tracker state stores mixed-hit and disarm totals")
    check((td / "enemy_status.jsonl").exists(), "causal tracker events are written to JSONL")

# Fist controller must inherit a prior thrown-object hit.
with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    brain_cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    brain_cfg.learning.enabled = False
    brain_cfg.learning.contextual_enabled = False
    brain_cfg.learning.rl_enabled = False
    brain_cfg.learning.imitation_enabled = False
    brain_cfg.learning.episode_learning_enabled = False
    brain_cfg.learning.state_path = str(td / "bandit.json")
    brain_cfg.learning.contextual_state_path = str(td / "context.json")
    brain_cfg.learning.rl_state_path = str(td / "q.json")
    brain_cfg.learning.causal_memory_path = str(td / "causal.json")
    brain_cfg.learning.agent_revision_path = str(td / "revision.json")
    brain_cfg.learning.partial_episode_checkpoint_path = str(td / "partial.json")
    brain_cfg.learning.attempt_clock_state_path = str(td / "clock.json")
    brain_cfg.learning.safe_speed_state_path = str(td / "speed.json")
    brain_cfg.learning.benchmark_state_path = str(td / "benchmark.json")
    brain_cfg.learning.policy_registry_dir = str(td / "policies")
    brain_cfg.learning.replay_buffer_path = str(td / "replay.jsonl")
    brain_cfg.learning.episode_summary_path = str(td / "episodes.jsonl")
    brain_cfg.learning.curriculum_state_path = str(td / "curriculum.json")
    brain_cfg.strategy.enemy_status_state_path = str(td / "enemy_status.json")
    brain_cfg.strategy.enemy_status_log_path = str(td / "enemy_status.jsonl")
    brain = BotBrain(brain_cfg)

    target = enemy(55, x=900, h=430, weapon="unknown")
    wt = world(20.0, [target], held_weapon_kind="fist", held_weapon_confidence=.9,
               held_weapon_variant="fist", held_weapon_variant_confidence=.9,
               held_watchdog_presence="fists", held_watchdog_state="stable")
    brain.enemy_status.update(wt)
    brain.enemy_status.on_attack_outcome(
        AttackOutcome("hit", .86, 250, 55, "thrown object stagger", "throw", "throwable"), wt
    )
    brain.held_weapon = WeaponKind.FIST
    brain.held_weapon_confidence = 1.0
    brain.held_weapon_variant_confidence = 1.0
    brain.fist_combo.reset("test", wt.timestamp)
    plan = brain._full_combat_plan(target, wt, prompt_locked=False, attack_locked=False)
    check(brain.fist_combo.state.confirmed_hits == 1,
          "fist combo inherits one prior thrown-object hit")
    check(plan.left_click and "fist combo 1/3" in plan.reason,
          "bot immediately continues mixed takedown with punch 2 instead of restarting")

    # Priority target bypasses corpse-guard blacklist while combo is active.
    brain._blocked_targets = [(target.aim_point[0], target.aim_point[1], 30.0)]
    chosen = brain._choose_target(wt)
    check(chosen is not None and chosen.track_id == 55,
          "active mixed combo bypasses temporary post-hit target guard")

    # Recovery status informs tactical planner.
    record = brain.enemy_status.get(55)
    record.condition = EnemyCondition.RECOVERING.value
    brain.enemy_status.annotate(wt)
    brain.tactical_planner.update(wt)
    check(wt.tactical_goal == "finish_mixed_takedown",
          "tactical planner explicitly finishes recovering enemy")

project = ROOT
brain_source = (project / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
ui_source = (project / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("EnemyStatusTracker" in brain_source and "enemy_status.priority_target" in brain_source,
      "brain integrates tracker and target priority")
check("ENEMY {result.world.enemy_status_state" in ui_source,
      "HUD exposes enemy status and mixed combo progress")
payload_tracker = (project / "payload" / "superhot_sentry" / "enemy_status.py")
if not payload_tracker.exists():
    payload_tracker = project / "superhot_sentry" / "enemy_status.py"
check(payload_tracker.exists(), "payload contains Enemy Status Tracker")

print(f"RESULT: {passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
