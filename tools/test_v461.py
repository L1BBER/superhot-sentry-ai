from __future__ import annotations

import compileall
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superhot_sentry import __version__
from superhot_sentry.attack_outcomes import AttackOutcome, AttackOutcomeVerifier
from superhot_sentry.brain import BotBrain
from superhot_sentry.config import AppConfig
from superhot_sentry.fist_combo import FistComboController
from superhot_sentry.models import Blob, WeaponKind, WorldState

checks: list[str] = []

def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


def enemy(track_id: int = 7, x: int = 900, y: int = 360, h: int = 400, live: float = .96) -> Blob:
    return Blob(x, y, 120, h, 48000, .95, "arena", x + 60, 540,
                live_probability=live, track_age=8, fragmentation=.08, track_id=track_id,
                motion_score=.12)


def world(t: float, enemies: list[Blob] | None = None, **kwargs) -> WorldState:
    return WorldState(t, 1920, 1080, enemies=list(enemies or []), **kwargs)

cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version 5.3.0")
check(cfg.schema_version == 47, "schema version 47")
check(cfg.strategy.fist_combo_enabled and cfg.strategy.fist_combo_required_hits == 3,
      "three-punch combo enabled by default")
legacy = cfg.to_dict()
legacy["schema_version"] = 39
for key in [name for name in list(legacy["strategy"]) if name.startswith("fist_combo_")]:
    legacy["strategy"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47 and migrated.strategy.fist_combo_required_hits == 3,
      "schema 39 profiles migrate to fist-combo defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "all package Python modules compile")

combo = FistComboController(required_hits=3, combo_timeout_ms=4600,
                            target_lost_grace_ms=1000, kill_confirm_grace_ms=500,
                            reacquire_radius_fraction=.30, max_insurance_punches=2)
target = enemy()
combo.note_punch(target, 1.0)
check(combo.state.active and combo.state.target_track_id == 7 and combo.state.attempted_punches == 1,
      "first punch arms combo for one enemy track")
for i, t in enumerate((1.3, 1.7, 2.1), 1):
    combo.on_outcome(AttackOutcome("hit", .85, 260, 7, "hit", "punch", "fists"), t)
    check(combo.state.confirmed_hits == i, f"confirmed fist hit {i}/3 is counted")
check(combo.state.state == "confirming" and not combo.should_continue(2.25),
      "after third hit controller waits briefly for shatter confirmation")
check(combo.should_continue(2.75), "surviving target permits an insurance punch after kill grace")

# Reacquire a changed tracker ID after knockback.
knocked = enemy(track_id=19, x=1020, y=390, h=300)
w2 = world(2.8, [knocked])
reacquired = combo.reacquire(w2, None)
check(reacquired is not None and reacquired.track_id == 19 and combo.state.target_track_id == 19,
      "knocked enemy is reacquired under a new nearby track ID")
combo.annotate(w2)
check(w2.fist_combo_hits == 3 and w2.fist_combo_target_id == 19,
      "world telemetry exposes combo hits and target")

# Nearby debris terminates the combo as a kill.
debris = Blob(1010, 390, 150, 220, 20000, .8, "arena", fragmentation=.85, live_probability=.05)
w3 = world(3.0, [], ignored_red=[debris])
combo.update(w3)
check(combo.state.state == "complete", "nearby shatter debris completes combo")
combo.update(world(4.0, []))
check(not combo.state.active and combo.state.state == "idle", "completed combo returns to idle")

# Lost target eventually times out without contaminating the next enemy.
combo.note_punch(enemy(track_id=30), 10.0)
combo.update(world(16.0, []))
check(combo.state.state == "idle", "unresolved combo expires and resets")

# Attack outcome retains action causality for combo accounting.
verifier = AttackOutcomeVerifier(min_wait_ms=100, max_wait_ms=250)
base_target = enemy(track_id=41)
w_before = world(20.0, [base_target])
verifier.begin(w_before, base_target, "punch", "fists")
changed = enemy(track_id=41, x=900, y=360, h=400, live=.60)
changed.motion_score = .70
outcome = verifier.observe(world(20.15, [changed]))
check(outcome is not None and outcome.label == "hit" and outcome.action_kind == "punch",
      "attack outcome carries punch causality")

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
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
    brain = BotBrain(brain_cfg)
    target = enemy(track_id=55, x=900, y=350, h=430)

    # UNKNOWN with positive raw fist evidence must punch, not wait for melee readiness.
    brain.held_weapon = WeaponKind.UNKNOWN
    wf = world(30.0, [target], held_weapon_kind="unknown", held_weapon_confidence=.2,
               held_weapon_variant="unknown", held_weapon_variant_confidence=.0,
               held_watchdog_state="uncertain", held_watchdog_presence="unknown",
               held_watchdog_raw_kind="fist", held_watchdog_raw_variant="fist",
               held_watchdog_raw_confidence=.82, hotswitch_prompt_score=.9)
    plan = brain._full_combat_plan(target, wf, prompt_locked=True, attack_locked=True)
    check(plan.left_click and "punch" in plan.reason, "positive raw fists punch through brief UNKNOWN")
    check(brain.fist_combo.state.active and brain.fist_combo.state.target_track_id == 55,
          "brain punch starts tracked fist combo")

    # Clear pending evidence and verify the active combo chases the same knocked target.
    brain.pending_attack = None
    brain.attack_outcomes.pending = None
    brain.last_attack = 0.0
    knocked2 = enemy(track_id=56, x=1020, y=390, h=220)
    wc = world(31.0, [knocked2], held_weapon_kind="unknown", held_weapon_confidence=.1,
               held_watchdog_state="uncertain", held_watchdog_raw_kind="unknown",
               held_watchdog_raw_confidence=.0)
    chosen = brain.fist_combo.reacquire(wc, knocked2)
    chase = brain._full_combat_plan(chosen, wc, prompt_locked=False, attack_locked=False)
    check(brain_cfg.controls.forward in chase.hold_keys and "fist combo" in chase.reason,
          "active combo chases enemy after knockback instead of abandoning target")

    # No positive fist evidence: UNKNOWN is safe, but never routed into melee-reload waiting.
    brain.fist_combo.reset("test", 32.0)
    brain.held_weapon = WeaponKind.UNKNOWN
    wu = world(32.0, [target], held_weapon_kind="unknown", held_weapon_confidence=.1,
               held_watchdog_state="uncertain", held_watchdog_presence="unknown",
               held_watchdog_raw_kind="unknown", held_watchdog_raw_confidence=.0,
               hotswitch_prompt_score=.9)
    unknown_plan = brain._full_combat_plan(target, wu, prompt_locked=True, attack_locked=True)
    check(not unknown_plan.left_click and "UNKNOWN" in unknown_plan.reason and "reload" not in unknown_plan.reason.lower(),
          "unproven UNKNOWN tracks target without fake melee reload")

brain_text = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
ui_text = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("and not self.fist_combo.state.active" in brain_text,
      "active combo suppresses pickup pre-emption")
check("fist_combo_survivor" in brain_text,
      "active combo bypasses lingering post-hit prompt guard")
check("FISTS {result.world.fist_combo_hits}" in ui_text,
      "HUD exposes fist combo progress")

print(f"PASS {len(checks)}/{len(checks)}")
for i, label in enumerate(checks, 1):
    print(f"{i:02d}. {label}")
