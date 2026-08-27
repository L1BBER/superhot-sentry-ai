from __future__ import annotations

import compileall
import cv2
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
from superhot_sentry.combat_planner import TacticalSequencePlanner
from superhot_sentry.config import AppConfig
from superhot_sentry.enemy_weapon_state import EnemyWeaponState, EnemyWeaponStateTracker
from superhot_sentry.models import Blob, BulletTrack, WorldState
from superhot_sentry.reference_pack import VisualReferencePack
from superhot_sentry.vision import VisionEngine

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


def enemy(track_id: int, x: int = 430, y: int = 270, weapon: str = "unknown",
          conf: float = .0, hint: str = "unknown", hint_conf: float = .0,
          aim: float = .0, fire: float = .0, status: str = "active") -> Blob:
    e = Blob(
        x, y, 150, 430, 62000, .94, "arena", x + 75, 500,
        live_probability=.96, track_age=8, fragmentation=.06, track_id=track_id,
        motion_score=.20, threat_score=.50,
        enemy_weapon_variant=weapon, enemy_weapon_confidence=conf,
    )
    e.enemy_weapon_visual_state = hint
    e.enemy_weapon_state_confidence = hint_conf
    e.enemy_aiming_score = aim
    e.enemy_firing_score = fire
    e.enemy_status = status
    e.enemy_status_confidence = .85
    return e


def item(track_id: int, x: int, y: int, variant: str = "pistol") -> Blob:
    return Blob(
        x, y, 70, 35, 2200, .86, "arena", item_kind="firearm",
        item_kind_confidence=.85, item_variant=variant,
        item_variant_confidence=.84, track_id=track_id,
    )


def world(t: float, enemies: list[Blob] | None = None, items: list[Blob] | None = None,
          bullets: list[BulletTrack] | None = None) -> WorldState:
    return WorldState(t, 1920, 1080, enemies=list(enemies or []), items=list(items or []), bullets=list(bullets or []))


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "schema version is 47")
check(cfg.strategy.enemy_weapon_tracker_enabled, "Enemy Weapon State Tracker enabled by default")
check(cfg.vision.enemy_weapon_reference_enabled, "enemy weapon reference classifier enabled")
legacy = cfg.to_dict()
legacy["schema_version"] = 42
for key in [k for k in list(legacy["strategy"]) if k.startswith("enemy_weapon_")]:
    legacy["strategy"].pop(key, None)
for key in [k for k in list(legacy["vision"]) if k.startswith("enemy_weapon_reference") or k == "enemy_weapon_roi_pad_fraction"]:
    legacy["vision"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47 and migrated.strategy.enemy_weapon_tracker_enabled,
      "schema 42 profile migrates to weapon tracker defaults")
check(migrated.vision.enemy_weapon_reference_enabled,
      "schema migration adds enemy weapon vision defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root package compiles")

# User-labelled third-person references.
pack = VisualReferencePack(ROOT / "reference" / "weapons_v1" / "manifest.json")
check(len(pack._enemy_weapon_samples) >= 9, "reference pack loads labelled enemy weapon/pose samples")
manifest = json.loads((ROOT / "reference" / "weapons_v1" / "manifest.json").read_text(encoding="utf-8"))
entries = {e["id"]: e for e in manifest["entries"]}
expected = {
    "lyudyna_bez_zbroyi_na_vidstani_udaru_kulakom": ("unarmed", "unarmed"),
    "lyudyna_bez_zbroyi_tyahnetsya_za_zbroyeyu": ("unarmed", "running_to_weapon"),
    "lyudyna_z_avtomatom_blyzko": ("rifle", "armed"),
    "lyudyna_z_drobovykom": ("shotgun", "armed"),
    "lyudyna_z_pistoletom_na_vidstani_udaru_kulakom": ("pistol", "armed"),
    "lyudyna_z_bytoyu": ("baseball_bat", "armed"),
    "postril_protyvnyka": ("unknown_firearm", "firing"),
}
for entry_id, wanted in expected.items():
    image = cv2.imread(str(ROOT / entries[entry_id]["file"]))
    variant, state, confidence, _margin = pack.classify_enemy_weapon(image)
    check((variant, state) == wanted and confidence >= .80,
          f"reference {entry_id} maps to {wanted[0]}/{wanted[1]}")

# Vision attaches raw weapon evidence to a detected enemy blob.
vision = VisionEngine(cfg)
rifle_image = cv2.imread(str(ROOT / entries["lyudyna_z_avtomatom_blyzko"]["file"]))
h, w = rifle_image.shape[:2]
rifle_blob = Blob(0, 0, w, h, float(w*h*.2), .9, "arena", w*.5, h*.5,
                  live_probability=.95, track_age=6)
vision._annotate_enemy_threat(cv2.cvtColor(rifle_image, cv2.COLOR_BGR2GRAY), [rifle_blob], rifle_image)
check(rifle_blob.enemy_weapon_variant == "rifle" and rifle_blob.enemy_weapon_confidence >= .48,
      "vision writes rifle identity onto enemy Blob")
check(rifle_blob.enemy_weapon_visual_state in {"armed", "aiming"},
      "vision emits an armed/aiming state hint")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    local = AppConfig.load(ROOT / "configs" / "default.yaml")
    local.strategy.enemy_weapon_state_path = str(td / "enemy_weapon.json")
    local.strategy.enemy_weapon_log_path = str(td / "enemy_weapon.jsonl")
    tracker = EnemyWeaponStateTracker(local)

    # Two-frame firearm identity, then aiming state.
    e = enemy(10, weapon="pistol", conf=.92, hint="aiming", hint_conf=.82, aim=.84)
    tracker.update(world(1.0, [e]))
    e2 = enemy(10, weapon="pistol", conf=.91, hint="aiming", hint_conf=.83, aim=.86)
    w2 = world(1.08, [e2])
    tracker.update(w2)
    rec = tracker.get(10)
    check(rec is not None and rec.weapon_variant == "pistol", "temporal votes confirm pistol")
    check(rec is not None and rec.state == EnemyWeaponState.AIMING.value,
          "confirmed pistol aimed at player enters AIMING")
    check(e2.enemy_weapon_aiming and e2.enemy_weapon_state == EnemyWeaponState.AIMING.value,
          "stable weapon state is attached to Blob")

    # A newly observed projectile is associated with the shooter.
    bullet = BulletTrack(101, 720, 500, 900, 0, 2, .88, visual_confidence=.92, trail_length=90)
    e3 = enemy(10, weapon="pistol", conf=.91, aim=.80)
    w3 = world(1.18, [e3], bullets=[bullet])
    tracker.update(w3)
    rec = tracker.get(10)
    firing_threat = e3.threat_score
    check(rec.state == EnemyWeaponState.FIRING.value and rec.shots_observed == 1,
          "bullet trajectory associates to pistol shooter and enters FIRING")
    check(w3.enemy_weapon_state == EnemyWeaponState.FIRING.value and w3.enemy_weapon_shots_observed == 1,
          "world telemetry reports firing shooter")

    # Same bullet ID is not double-counted; post-shot state becomes reload/cycle.
    e4 = enemy(10, weapon="pistol", conf=.9, aim=.30)
    w4 = world(1.28, [e4], bullets=[bullet])
    tracker.update(w4)
    rec = tracker.get(10)
    check(rec.shots_observed == 1, "same projectile track is counted once")
    check(rec.state == EnemyWeaponState.RELOADING.value and e4.enemy_weapon_ready_in_seconds > 0.0,
          "pistol enters RELOADING after verified shot")
    check(e4.threat_score < firing_threat, "reloading shooter receives lower threat than firing shooter")

    # After the learned cycle, the armed target becomes ready/aiming again.
    ready_time = rec.expected_ready_at + .05
    e5 = enemy(10, weapon="pistol", conf=.9, hint="aiming", hint_conf=.8, aim=.82)
    tracker.update(world(ready_time, [e5]))
    check(tracker.get(10).state == EnemyWeaponState.AIMING.value,
          "enemy returns from reload to AIMING after cycle")

    # Rifle uses BURST_ACTIVE instead of a one-frame shot state.
    r1 = enemy(20, x=700, weapon="rifle", conf=.93, hint="armed", hint_conf=.8)
    tracker.update(world(3.0, [r1]))
    r2 = enemy(20, x=700, weapon="rifle", conf=.93, hint="armed", hint_conf=.8)
    tracker.update(world(3.08, [r2]))
    rifle_bullet = BulletTrack(202, 850, 500, 900, 0, 2, .9, visual_confidence=.9, trail_length=100)
    r3 = enemy(20, x=700, weapon="rifle", conf=.93)
    tracker.update(world(3.16, [r3], bullets=[rifle_bullet]))
    check(tracker.get(20).state == EnemyWeaponState.BURST_ACTIVE.value,
          "rifle shot enters BURST_ACTIVE")
    r4 = enemy(20, x=700, weapon="rifle", conf=.93)
    tracker.update(world(3.30, [r4]))
    check(tracker.get(20).state == EnemyWeaponState.BURST_ACTIVE.value,
          "rifle burst persists between projectile observations")

    # EnemyStatus disarm overrides visual black noise immediately.
    d = enemy(30, x=1000, weapon="shotgun", conf=.94, hint="armed", hint_conf=.9, status="disarmed")
    d.enemy_disarmed = True
    tracker.update(world(5.0, [d]))
    check(tracker.get(30).state == EnemyWeaponState.DISARMED.value,
          "verified disarm overrides apparent weapon silhouette")
    check(tracker.get(30).weapon_variant == "unarmed", "disarm clears stable weapon identity")

    # Stable unarmed target moving toward a floor gun becomes RUNNING_TO_WEAPON then REARMING.
    gun = item(501, 1000, 500)
    for t, x in [(6.0, 420), (6.1, 520), (6.2, 640)]:
        u = enemy(40, x=x, weapon="unarmed", conf=.92, hint="running_to_weapon", hint_conf=.9)
        tracker.update(world(t, [u], [gun]))
    check(tracker.get(40).state == EnemyWeaponState.RUNNING_TO_WEAPON.value,
          "unarmed enemy approaching floor gun enters RUNNING_TO_WEAPON")
    close = enemy(40, x=900, weapon="unarmed", conf=.92, hint="running_to_weapon", hint_conf=.9)
    tracker.update(world(6.3, [close], [gun]))
    check(tracker.get(40).state == EnemyWeaponState.REARMING.value,
          "enemy at weapon enters REARMING")
    # Weapon appearance is confirmed temporally and counted as re-arm.
    for t in (6.4, 6.5):
        armed = enemy(40, x=900, weapon="pistol", conf=.93, hint="aiming", hint_conf=.84, aim=.8)
        tracker.update(world(t, [armed], [gun]))
    check(tracker.get(40).weapon_variant == "pistol" and tracker.get(40).rearmed_count >= 1,
          "weapon reappearance confirms re-armed enemy")

    # Priority prefers active shooter, but not a reloading/disarmed target.
    idle = enemy(60, x=900, weapon="pistol", conf=.9)
    shooter = enemy(61, x=500, weapon="shotgun", conf=.9, fire=.95, hint="firing", hint_conf=.9)
    tracker.update(world(8.0, [idle, shooter]))
    tracker.update(world(8.08, [enemy(60, x=900, weapon="pistol", conf=.9),
                                enemy(61, x=500, weapon="shotgun", conf=.9, fire=.95, hint="firing", hint_conf=.9)]))
    priority = tracker.priority_target(world(8.09, [idle, shooter]))
    check(priority is not None and priority.track_id == 61, "active shooter receives weapon-state priority")

    state = json.loads((td / "enemy_weapon.json").read_text(encoding="utf-8"))
    check(state["total_shots"] >= 2 and state["total_disarms"] >= 1,
          "persistent state stores shot and disarm totals")
    check((td / "enemy_weapon.jsonl").exists(), "weapon transitions are logged to JSONL")

# Tactical planner consumes weapon state.
planner = TacticalSequencePlanner()
shooter = enemy(71, weapon="rifle", conf=.9)
shooter.enemy_weapon_state = EnemyWeaponState.BURST_ACTIVE.value
shooter.threat_score = .98
wp = world(10.0, [shooter])
wp.held_weapon_kind = "fist"
intent = planner.update(wp)
check(intent.goal == "neutralize_active_shooter", "tactical planner prioritizes active burst shooter")
runner = enemy(72, weapon="unarmed", conf=.9)
runner.enemy_weapon_state = EnemyWeaponState.RUNNING_TO_WEAPON.value
wr = world(10.2, [runner])
wr.held_weapon_kind = "fist"
check(planner.update(wr).goal == "deny_enemy_weapon", "tactical planner intercepts enemy running to gun")

# Brain target selection uses weapon priority while preserving mixed-combo priority.
with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    bc = AppConfig.load(ROOT / "configs" / "default.yaml")
    bc.learning.enabled = False
    bc.learning.contextual_enabled = False
    bc.learning.rl_enabled = False
    bc.learning.imitation_enabled = False
    bc.learning.episode_learning_enabled = False
    for attr, value in {
        "state_path": td / "bandit.json", "contextual_state_path": td / "context.json",
        "rl_state_path": td / "q.json", "causal_memory_path": td / "causal.json",
        "agent_revision_path": td / "revision.json", "partial_episode_checkpoint_path": td / "partial.json",
        "attempt_clock_state_path": td / "clock.json", "safe_speed_state_path": td / "speed.json",
        "benchmark_state_path": td / "benchmark.json", "policy_registry_dir": td / "policies",
        "replay_buffer_path": td / "replay.jsonl", "episode_summary_path": td / "episodes.jsonl",
        "curriculum_state_path": td / "curriculum.json",
    }.items():
        setattr(bc.learning, attr, str(value))
    bc.strategy.enemy_status_state_path = str(td / "status.json")
    bc.strategy.enemy_status_log_path = str(td / "status.jsonl")
    bc.strategy.enemy_weapon_state_path = str(td / "weapons.json")
    bc.strategy.enemy_weapon_log_path = str(td / "weapons.jsonl")
    brain = BotBrain(bc)
    harmless = enemy(80, x=900, weapon="unarmed", conf=.95)
    dangerous = enemy(81, x=500, weapon="pistol", conf=.95, hint="firing", hint_conf=.95, fire=.95)
    wb = world(20.0, [harmless, dangerous])
    brain.enemy_status.update(wb)
    brain.enemy_weapon_state.update(wb)
    wb.timestamp = 20.08
    harmless2 = enemy(80, x=900, weapon="unarmed", conf=.95)
    dangerous2 = enemy(81, x=500, weapon="pistol", conf=.95, hint="firing", hint_conf=.95, fire=.95)
    wb.enemies = [harmless2, dangerous2]
    brain.enemy_status.update(wb)
    brain.enemy_weapon_state.update(wb)
    check(brain._choose_target(wb).track_id == 81, "brain selects firing enemy over harmless closer target")

    # A verified mixed takedown remains stronger than weapon priority.
    wb.timestamp = 20.2
    brain.enemy_status.on_attack_outcome(
        AttackOutcome("hit", .9, 240, 80, "stagger", "punch", "fists"), wb
    )
    brain.enemy_status.annotate(wb)
    check(brain._choose_target(wb).track_id == 80,
          "unfinished mixed combo still outranks a different armed target")

brain_source = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
ui_source = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
hard_source = (ROOT / "superhot_sentry" / "hard_example_recorder.py").read_text(encoding="utf-8")
check("EnemyWeaponStateTracker" in brain_source and "enemy_weapon_state.priority_target" in brain_source,
      "brain integrates Enemy Weapon State Tracker")
check("E-WPN {result.world.enemy_weapon_variant" in ui_source,
      "HUD exposes enemy weapon state")
check('"enemy_weapon_state": world.enemy_weapon_state' in hard_source,
      "hard-example manifest records enemy weapon state")
check((ROOT / "superhot_sentry" / "enemy_weapon_state.py").exists(),
      "root contains Enemy Weapon State Tracker module")

print(f"RESULT: {passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
