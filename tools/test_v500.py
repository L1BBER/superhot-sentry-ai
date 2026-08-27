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
from superhot_sentry.brain import BotBrain
from superhot_sentry.config import AppConfig
from superhot_sentry.models import Blob, WeaponKind, WeaponVariant, WorldState
from superhot_sentry.weapon_profiles import WeaponProfileRegistry
from superhot_sentry.weapon_state import WeaponPhase, WeaponStateMachine

checks: list[str] = []


def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


def world(t: float, kind: str = "unknown", variant: str = "unknown", crosshair: str = "ready", **kwargs) -> WorldState:
    return WorldState(
        t, 1920, 1080,
        held_weapon_kind=kind,
        held_weapon_confidence=.96,
        held_weapon_variant=variant,
        held_weapon_variant_confidence=.96,
        held_watchdog_state="stable",
        held_watchdog_presence="held_object" if kind not in {"fist", "unknown"} else kind,
        crosshair_state=crosshair,
        crosshair_confidence=.92,
        **kwargs,
    )


def enemy(track_id: int, x: int = 860, h: int = 420) -> Blob:
    return Blob(
        x, 330, 130, h, 50000, .94, "arena", x + 65, 520,
        live_probability=.96, track_age=8, fragmentation=.05, track_id=track_id,
        motion_score=.12, threat_score=.45,
    )


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "configuration schema is 47")
check(cfg.strategy.weapon_profiles_enabled, "dedicated weapon profiles are enabled")
legacy = cfg.to_dict()
legacy["schema_version"] = 43
for key in [k for k in list(legacy["strategy"]) if k.startswith("weapon_katana_") or k.startswith("weapon_shotgun_")
            or k.startswith("weapon_rifle_") or k.startswith("weapon_bat_") or k == "weapon_profiles_enabled"
            or k == "weapon_baseball_bat_auto_throw_fifth"]:
    # Keep old legacy counters so migration proves the new structural fields are independently added.
    if key not in {"weapon_shotgun_min_shots", "weapon_shotgun_max_shots", "weapon_rifle_max_bullets",
                   "weapon_rifle_burst_size"}:
        legacy["strategy"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47 and migrated.strategy.weapon_profiles_enabled,
      "schema 43 profile migrates to dedicated profiles")
check(migrated.strategy.weapon_katana_infinite_durability and migrated.strategy.weapon_shotgun_pellets == 8,
      "migration adds katana and shotgun defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root package compiles")

registry = WeaponProfileRegistry(cfg)
katana = registry.get(WeaponVariant.KATANA, WeaponKind.MELEE)
shotgun = registry.get(WeaponVariant.SHOTGUN, WeaponKind.FIREARM)
rifle = registry.get(WeaponVariant.RIFLE, WeaponKind.FIREARM)
bat = registry.get(WeaponVariant.BASEBALL_BAT, WeaponKind.MELEE)
check(katana.infinite_melee and katana.initial_melee_uses == -1, "katana profile has unlimited durability")
check(katana.melee_lethal and katana.throw_lethal, "katana profile marks melee and throw as lethal")
check(katana.can_slice_bullets, "katana profile exposes bullet-slice capability")
check(shotgun.ammo_min == shotgun.ammo_max == 3, "shotgun profile starts with three shells")
check(shotgun.pellets_per_shot == 8 and shotgun.can_hit_multiple, "shotgun profile models eight-pellet multi-target spread")
check(shotgun.empty_melee_uses == 3, "empty shotgun has a separate melee durability budget")
check(rifle.ammo_max == 17 and rifle.burst_size == 4, "rifle profile models 17 rounds and four-round bursts")
check(rifle.partial_final_burst and rifle.burst_duration_ms == 520, "rifle profile supports partial final burst and burst lock")
check(bat.melee_uses == 4 and bat.auto_throw_after_melee, "baseball bat profile has four strikes then auto throw")

sm = WeaponStateMachine(cfg)

# Katana never enters generic spent state.
kw = world(1.0, "melee", "katana")
ks = sm.observe(kw)
check(ks.phase == WeaponPhase.KATANA_READY and ks.melee_uses_remaining == -1, "katana enters dedicated ready phase")
for i in range(10):
    sm.register_action("melee", 1.1 + i * .1)
check(sm.state.phase == WeaponPhase.KATANA_READY and sm.state.melee_uses_remaining == -1,
      "repeated katana strikes do not consume durability")
sm.register_feedback("weapon_broken", .95, 2.5)
check(sm.state.phase == WeaponPhase.KATANA_READY and sm.state.last_feedback == "ignored_katana_break_signal",
      "false katana break feedback is ignored")
kw2 = world(2.6, "melee", "katana")
sm.observe(kw2)
check(kw2.weapon_can_slice_bullets and kw2.weapon_melee_lethal and kw2.weapon_throw_lethal,
      "katana capabilities are exposed to the world model")

# Shotgun firearm and empty-melee phases are independent.
sm.reset()
sw = world(3.0, "firearm", "shotgun")
ss = sm.observe(sw)
check(ss.phase == WeaponPhase.SHOTGUN_READY and ss.ammo_max == 3, "shotgun enters ready state with three shells")
check(sw.weapon_pellets_per_shot == 8 and sw.weapon_spread_degrees > 0 and sw.weapon_can_hit_multiple,
      "shotgun spread telemetry reaches planner/HUD")
sm.register_action("shoot", 3.1)
check(sm.state.ammo_max == 2 and sm.state.phase == WeaponPhase.SHOTGUN_RELOADING,
      "one shotgun trigger consumes one shell and starts cycle")
for i in range(cfg.strategy.full_dry_fire_confirm_attempts):
    sm.register_feedback("dry_fire", .9, 3.2 + i * .1)
check(sm.state.phase == WeaponPhase.SHOTGUN_EMPTY_MELEE and sm.state.ammo_max == 0,
      "verified empty shotgun switches to melee mode instead of immediate throw")
check(sm.state.melee_uses_remaining == 3 and sm.can_attack("melee"),
      "empty shotgun melee starts with its own uses and is attack-ready")
for i in range(3):
    sm.register_action("melee", 4.0 + i * .1)
check(sm.state.phase == WeaponPhase.SHOTGUN_SPENT and sm.state.melee_uses_remaining == 0,
      "empty shotgun becomes spent only after melee durability is exhausted")
check(sm.should_throw(), "spent shotgun is eligible for throw/replacement")

# Rifle trigger is locked for the whole burst and consumes a partial last burst correctly.
sm.reset()
rw = world(5.0, "firearm", "rifle")
rs = sm.observe(rw)
check(rs.phase == WeaponPhase.RIFLE_READY and rs.ammo_max == 17, "rifle enters ready state with profile magazine")
sm.state.ammo_min = sm.state.ammo_max = 3
sm.register_action("shoot", 5.1)
check(sm.state.phase == WeaponPhase.RIFLE_BURST_ACTIVE and sm.state.shots_fired == 3,
      "last rifle trigger consumes only the three available rounds")
check(sm.state.burst_shots_remaining == 2 and not sm.can_attack("shoot"),
      "rifle cannot retrigger while committed burst is active")
rw_mid = world(5.2, "firearm", "rifle")
sm.observe(rw_mid)
check(rw_mid.weapon_state == "rifle_burst_active" and rw_mid.weapon_burst_seconds_left > 0,
      "world telemetry preserves active rifle burst")
rw_done = world(6.0, "firearm", "rifle", crosshair="ready")
sm.observe(rw_done)
check(sm.state.phase == WeaponPhase.RIFLE_READY and sm.state.burst_shots_remaining == 0,
      "rifle returns to ready only after burst window ends")

# Bat reserves the fifth primary attack for the game's automatic throw.
sm.reset()
bw = world(7.0, "melee", "baseball_bat")
bs = sm.observe(bw)
check(bs.phase == WeaponPhase.BAT_READY and bs.melee_uses_remaining == 4, "bat starts with four melee strikes")
for i in range(4):
    sm.register_action("melee", 7.1 + i * .1)
check(sm.state.phase == WeaponPhase.BAT_AUTO_THROW_READY and sm.state.special_action == "bat_auto_throw",
      "after four strikes bat enters dedicated fifth-attack auto-throw phase")
check(sm.suggested_action() == "bat_auto_throw" and sm.can_attack("bat_auto_throw"),
      "state machine requests primary-button bat auto throw")
check(not sm.should_throw(), "bat auto throw is not confused with ordinary RMB throw")
sm.register_action("bat_auto_throw", 8.0)
check(sm.state.phase == WeaponPhase.FISTS and sm.state.kind == WeaponKind.FIST,
      "executed bat auto throw leaves fists")

# Generic pipe retains the old finite melee behavior.
sm.reset()
pw = world(9.0, "melee", "pipe")
sm.observe(pw)
for i in range(cfg.strategy.weapon_generic_melee_strikes):
    sm.register_action("melee", 9.1 + i * .1)
check(sm.state.phase == WeaponPhase.MELEE_SPENT, "generic pipe still uses finite generic melee profile")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    bc = AppConfig.load(ROOT / "configs" / "default.yaml")
    bc.learning.enabled = False
    bc.learning.contextual_enabled = False
    bc.learning.rl_enabled = False
    bc.learning.imitation_enabled = False
    bc.learning.episode_learning_enabled = False
    bc.learning.state_path = str(td / "bandit.json")
    bc.learning.contextual_state_path = str(td / "context.json")
    bc.learning.rl_state_path = str(td / "q.json")
    bc.learning.causal_memory_path = str(td / "causal.json")
    bc.learning.agent_revision_path = str(td / "revision.json")
    bc.learning.partial_episode_checkpoint_path = str(td / "partial.json")
    bc.learning.attempt_clock_state_path = str(td / "clock.json")
    bc.learning.safe_speed_state_path = str(td / "speed.json")
    bc.learning.benchmark_state_path = str(td / "benchmark.json")
    bc.learning.policy_registry_dir = str(td / "policies")
    bc.learning.replay_buffer_path = str(td / "replay.jsonl")
    bc.learning.episode_summary_path = str(td / "episodes.jsonl")
    bc.learning.curriculum_state_path = str(td / "curriculum.json")
    bc.strategy.enemy_status_state_path = str(td / "enemy_status.json")
    bc.strategy.enemy_status_log_path = str(td / "enemy_status.jsonl")
    bc.strategy.enemy_weapon_state_path = str(td / "enemy_weapon.json")
    bc.strategy.enemy_weapon_log_path = str(td / "enemy_weapon.jsonl")
    brain = BotBrain(bc)
    target = enemy(51, h=430)

    # Dedicated rifle burst state prevents a second click.
    brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.RIFLE, 1.0)
    brain.weapon_state_machine.state.phase = WeaponPhase.RIFLE_BURST_ACTIVE
    brain.weapon_state_machine.state.burst_until = 10.5
    wr = world(10.0, "firearm", "rifle", enemies=[target], hotswitch_prompt_score=.9)
    brain.weapon_state_machine._write_world(wr, 10.0)
    plan = brain._full_combat_plan(target, wr, prompt_locked=True, attack_locked=True)
    check(not plan.left_click and "rifle burst committed" in plan.reason,
          "brain tracks during rifle burst instead of firing twice")

    # Empty shotgun chooses melee at close range.
    brain.pending_attack = None
    brain.last_attack = 0.0
    brain._set_held_weapon(WeaponKind.EMPTY_FIREARM, 1.0, WeaponVariant.SHOTGUN, 1.0)
    ws = world(11.0, "empty_firearm", "shotgun", enemies=[target], hotswitch_prompt_score=.9)
    brain.weapon_state_machine._write_world(ws, 11.0)
    plan = brain._full_combat_plan(target, ws, prompt_locked=True, attack_locked=True)
    check(plan.left_click and "melee" in plan.reason.lower(), "brain uses empty shotgun as melee before throwing it")

    # Four used bat strikes produce a left-click auto throw.
    brain.pending_attack = None
    brain.attack_outcomes.pending = None
    brain.last_attack = 0.0
    brain._set_held_weapon(WeaponKind.MELEE, 1.0, WeaponVariant.BASEBALL_BAT, 1.0)
    for i in range(4):
        brain.weapon_state_machine.register_action("melee", 12.0 + i * .1)
    brain.estimated_melee_uses = 0
    wb = world(13.0, "melee", "baseball_bat", enemies=[target], hotswitch_prompt_score=.9)
    brain.weapon_state_machine._write_world(wb, 13.0)
    plan = brain._full_combat_plan(target, wb, prompt_locked=True, attack_locked=True)
    check(plan.left_click and not plan.right_click and "auto throw" in plan.reason,
          "brain executes bat fifth attack with primary click")

    # Shotgun target scoring prefers a cluster center.
    brain.pending_attack = None
    brain._set_held_weapon(WeaponKind.FIREARM, 1.0, WeaponVariant.SHOTGUN, 1.0)
    clustered = enemy(60, x=700)
    neighbor = enemy(61, x=780)
    isolated = enemy(62, x=1200)
    wc = world(14.0, "firearm", "shotgun", enemies=[clustered, neighbor, isolated])
    check(brain._target_score(clustered, wc) > brain._target_score(isolated, wc),
          "shotgun scoring prefers targets centered in an enemy cluster")

ui_text = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
brain_text = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
check("weapon_special_action" in ui_text and "weapon_pellets_per_shot" in ui_text,
      "HUD exposes dedicated profile telemetry")
check("rifle burst committed" in brain_text and "bat_auto_throw" in brain_text,
      "brain contains dedicated rifle and bat tactics")
check((ROOT / "superhot_sentry" / "weapon_profiles.py").exists(), "dedicated profile registry module is packaged")

print(f"PASS {len(checks)}/{len(checks)}")
for index, label in enumerate(checks, 1):
    print(f"{index:02d}. {label}")
