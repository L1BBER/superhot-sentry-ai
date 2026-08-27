from __future__ import annotations

import compileall
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from superhot_sentry import __version__
from superhot_sentry.config import AppConfig
from superhot_sentry.held_weapon_watchdog import HeldWeaponWatchdog
from superhot_sentry.models import WorldState
from superhot_sentry.vision import VisionEngine
from superhot_sentry.weapon_state import WeaponStateMachine

checks: list[str] = []

def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)

cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version 5.3.0")
check(cfg.schema_version == 47, "schema version 47")
check(cfg.vision.held_watchdog_enabled and cfg.vision.held_watchdog_fist_confirm_frames >= 3,
      "temporal held-weapon watchdog enabled")
legacy = cfg.to_dict()
legacy["schema_version"] = 38
for key in [name for name in list(legacy["vision"]) if name.startswith("held_watchdog_")]:
    legacy["vision"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47 and migrated.vision.held_watchdog_enabled,
      "schema 38 profiles migrate to held-watchdog defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "all package Python modules compile")


# Exercise the labelled held-object screenshots through the actual fused visual detector.
manifest = json.loads((ROOT / "reference" / "weapons_v1" / "manifest.json").read_text(encoding="utf-8"))

def entry_image(entry_id: str) -> np.ndarray:
    entry = next(row for row in manifest["entries"] if row["id"] == entry_id)
    image = cv2.imread(str(ROOT / entry["file"]), cv2.IMREAD_COLOR)
    if image is None:
        raise AssertionError(f"missing reference image: {entry_id}")
    return image

def held_canvas(entry_id: str) -> np.ndarray:
    image = entry_image(entry_id)
    canvas = np.full((720, 1280, 3), 245, dtype=np.uint8)
    ih, iw = image.shape[:2]
    scale = min(0.72 * 720 / ih, 0.65 * 1280 / iw, 1.0)
    resized = cv2.resize(image, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA)
    rh, rw = resized.shape[:2]
    x, y = 1280 - rw - 30, 720 - rh
    canvas[y:y + rh, x:x + rw] = resized
    return canvas

vision = VisionEngine(cfg)
visual_results: list[bool] = []
for entry_id, expected_kind, expected_variant in (
    ("avtomat_v_rukakh", "firearm", "rifle"),
    ("drobovyk_v_rukakh", "firearm", "shotgun"),
    ("katana_v_rukakh", "melee", "katana"),
    ("truba_v_rukakh", "melee", "pipe"),
    ("klaviatura_v_rukakh", "melee", "throwable"),
    ("systemnyy_blok_v_rukakh", "melee", "throwable"),
):
    canvas = held_canvas(entry_id)
    kind, confidence, variant, _variant_confidence = vision._held_weapon_state(
        canvas, cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    )
    visual_results.append(kind == expected_kind and variant == expected_variant and confidence >= 0.55)
check(all(visual_results), "labelled held-object screenshots classify into correct tactical variants")

fist_results: list[bool] = []
for fist_path in sorted((ROOT / "reference" / "weapons_v1" / "held_fist").glob("*.jpg")):
    image = cv2.imread(str(fist_path), cv2.IMREAD_COLOR)
    if image is None:
        fist_results.append(False)
        continue
    kind, confidence, variant, _variant_confidence = vision._held_weapon_state(
        image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )
    fist_results.append(kind == "fist" and variant == "fist" and confidence >= 0.64)
check(len(fist_results) >= 8 and all(fist_results), "all bundled fist poses are positively recognized as fists")

# End-to-end: raw visual classifications must become stable only after temporal confirmation.
with tempfile.TemporaryDirectory() as td_visual:
    cfg_visual = AppConfig.load(ROOT / "configs" / "default.yaml")
    cfg_visual.vision.held_watchdog_log_path = str(Path(td_visual) / "visual_held.jsonl")
    end_to_end = HeldWeaponWatchdog(cfg_visual)
    canvas = held_canvas("drobovyk_v_rukakh")
    raw = vision._held_weapon_state(canvas, cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY))
    first = end_to_end.observe(40.0, *raw, "ready", .8)
    second = end_to_end.observe(40.04, *raw, "ready", .8)
    check(first.kind == "unknown" and second.kind == "firearm" and second.variant == "shotgun",
          "labelled screenshot flows through raw vision into stable watchdog state")

with tempfile.TemporaryDirectory() as td:
    cfg2 = AppConfig()
    cfg2.vision.held_watchdog_log_path = str(Path(td) / "held.jsonl")
    held = HeldWeaponWatchdog(cfg2)

    s1 = held.observe(1.00, "firearm", .91, "pistol", .88, "ready", .75)
    s2 = held.observe(1.04, "firearm", .92, "pistol", .90, "ready", .78)
    check(s1.kind == "unknown" and s2.kind == "firearm" and s2.variant == "pistol",
          "weapon requires temporal confirmation")

    flicker = held.observe(1.08, "fist", .86, "fist", .86)
    check(flicker.kind == "firearm", "one fist-like frame cannot erase a gun")

    occ = held.observe(1.20, "unknown", 0, "unknown", 0)
    check(occ.kind == "firearm" and occ.state == "occluded", "short occlusion preserves weapon")
    for t in (1.90, 1.94, 1.98, 2.02, 2.06, 2.10, 2.14):
        unknown = held.observe(t, "unknown", 0, "unknown", 0)
    check(unknown.kind == "unknown" and unknown.presence == "unknown",
          "long visual loss becomes UNKNOWN, not fists")

    held.reset(assume_fists=False)
    f1 = held.observe(10.00, "fist", .90, "fist", .90)
    f2 = held.observe(10.04, "fist", .91, "fist", .91)
    f3 = held.observe(10.08, "fist", .92, "fist", .92)
    check(f1.kind == "unknown" and f2.kind == "unknown" and f3.kind == "fist",
          "fists are a positive multi-frame class")

    held.report_action("throw", 11.0)
    thrown = held.observe(11.02, "unknown", 0, "unknown", 0)
    check(thrown.kind == "fist" and thrown.state == "forced", "throw causally forces fists")

    held.reset(assume_fists=True)
    held.report_action("pickup", 12.0)
    for t in (12.02, 12.06, 12.10, 12.14):
        pickup_anim = held.observe(t, "fist", .80, "fist", .80)
    check(pickup_anim.state != "stable", "pickup animation cannot prematurely certify fists")
    held.observe(12.20, "melee", .88, "katana", .86)
    picked = held.observe(12.24, "melee", .91, "katana", .89)
    check(picked.kind == "melee" and picked.variant == "katana", "pickup resolves to katana")

    held.reset(assume_fists=False)
    held.observe(20.0, "firearm", .90, "shotgun", .84, "ready", .82)
    held.observe(20.04, "firearm", .92, "shotgun", .86, "ready", .83)
    reticle = held.observe(20.90, "unknown", 0, "unknown", 0, "reloading", .90)
    check(reticle.kind == "firearm" and reticle.variant == "shotgun",
          "crosshair cycling preserves firearm identity")

    held.reset(assume_fists=False)
    held.observe(30.0, "firearm", .94, "pistol", .93, "ready", .8)
    held.observe(30.04, "firearm", .95, "pistol", .94, "ready", .8)
    variant = held.observe(30.08, "firearm", .70, "rifle", .61, "ready", .8)
    check(variant.variant == "pistol", "variant hysteresis rejects one-frame rifle flicker")
    check((Path(td) / "held.jsonl").exists(), "watchdog writes JSONL transitions")

fsm = WeaponStateMachine(cfg)
fsm.observe(WorldState(1.0, 1920, 1080, held_weapon_kind="firearm", held_weapon_confidence=.95,
                       held_weapon_variant="pistol", held_weapon_variant_confidence=.95,
                       crosshair_state="ready", crosshair_confidence=.9,
                       held_watchdog_state="stable"))
wu = WorldState(2.0, 1920, 1080, held_weapon_kind="unknown", held_weapon_confidence=.1,
                held_weapon_variant="unknown", held_watchdog_state="uncertain")
fsm.observe(wu)
check(wu.weapon_state == "unknown" and not wu.weapon_attack_ready,
      "explicit uncertainty blocks blind attacks")

engine = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
pipeline = (ROOT / "superhot_sentry" / "combat_pipeline.py").read_text(encoding="utf-8")
ui = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("combat_pipeline.report_plan(plan, world, executed_now)" in engine and "HeldWeaponWatchdog" in pipeline,
      "engine feeds action causality to watchdog")
check("held_watchdog_presence" in ui and "held_watchdog_raw_variant" in ui,
      "HUD exposes stable and raw diagnostics")

print(f"PASS {len(checks)}/{len(checks)}")
for i, label in enumerate(checks, 1):
    print(f"{i:02d}. {label}")
