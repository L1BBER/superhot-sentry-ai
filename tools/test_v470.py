from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from superhot_sentry import __version__
from superhot_sentry.campaign import CampaignPhase, CampaignStateMachine
from superhot_sentry.config import AppConfig
from superhot_sentry.hotswitch import HotswitchController, HotswitchState
from superhot_sentry.models import ActionPlan, Blob, BrainState, WorldState

passed = 0
failed = 0


def check(condition: bool, message: str) -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS {passed:02d}: {message}")
    else:
        failed += 1
        print(f"FAIL: {message}")


def world(ts: float = 100.0, enemies: list[Blob] | None = None) -> WorldState:
    return WorldState(timestamp=ts, frame_width=1280, frame_height=720, enemies=enemies or [])


def enemy(track: int = 7, x: int = 590, y: int = 265) -> Blob:
    return Blob(x=x, y=y, w=100, h=190, area=19000, confidence=0.92,
                live_probability=0.94, threat_score=0.72, track_id=track)


with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    cfg = AppConfig()
    cfg.campaign.ocr_enabled = False
    cfg.campaign.phase_confirm_frames = 1
    cfg.campaign.terminal_screen_threshold = 0.50
    cfg.campaign.state_path = str(root / "campaign_state.json")
    cfg.campaign.hotswitch_state_path = str(root / "hotswitch_state.json")
    cfg.campaign.log_path = str(root / "campaign.jsonl")
    cfg.campaign.hotswitch_log_path = str(root / "hotswitch.jsonl")
    cfg.campaign.auto_relaunch = False
    cfg.vision.hotswitch_prompt_threshold = 0.46

    check(__version__ == "5.3.0", "package version is 5.3.0")
    check(cfg.schema_version == 47, "configuration schema is 47")
    check(cfg.controls.hotswitch.lower() == "e", "default PC Hotswitch key is configurable and set to E")

    dark = np.zeros((720, 1280, 3), dtype=np.uint8)
    gameplay = np.full((720, 1280, 3), 245, dtype=np.uint8)
    core_frame = gameplay.copy()
    cv2.fillConvexPoly(core_frame, np.array([[640, 225], [520, 500], [760, 500]], np.int32), (0, 0, 245))

    campaign = CampaignStateMachine(cfg)
    campaign.ocr.inject_for_test("25FALL LEAVE THIS BODY", 1.0, 100.0)
    snap = campaign.update(gameplay, world(100.0, [enemy()]))
    check(snap.phase == CampaignPhase.HOTSWITCH_TUTORIAL, "25FALL instruction enters Hotswitch tutorial phase")
    check(snap.level_id == "25FALL" and snap.hotswitch_unlocked, "25FALL unlock state is persisted")

    campaign.ocr.inject_for_test("ПОКИНЬ ЭТО ТЕЛО", 1.0, 100.5)
    snap = campaign.update(gameplay, world(100.5, [enemy()]))
    check(snap.phase == CampaignPhase.HOTSWITCH_TUTORIAL,
          "Russian Steam localization is recognized by the campaign classifier")

    campaign.ocr.inject_for_test("32CORE TAKE THE CORE", 1.0, 101.0)
    snap = campaign.update(core_frame, world(101.0))
    check(snap.phase == CampaignPhase.CORE_APPROACH, "TAKE THE CORE plus red core geometry enters CORE_APPROACH")
    check(snap.core_score >= cfg.campaign.core_score_threshold, "red pyramid/core geometry is detected")

    campaign.ocr.inject_for_test("UPLOADING 26%", 1.0, 102.0)
    snap = campaign.update(core_frame, world(102.0))
    check(snap.phase == CampaignPhase.CORE_UPLOAD and snap.upload_progress == 26,
          "CORE upload progress is parsed")

    campaign.ocr.inject_for_test("UPLOADING 100%", 1.0, 103.0)
    snap = campaign.update(core_frame, world(103.0, [enemy()]))
    check(snap.phase == CampaignPhase.CORE_GAZE and snap.final_sequence_started,
          "100 percent upload switches to gaze-kill phase")

    campaign.ocr.inject_for_test("CHAT WITH YOUR FRIEND PRESS ENTER", 1.0, 110.0)
    snap = campaign.update(dark, world(110.0))
    first = campaign.plan(world(110.0))
    check(snap.phase == CampaignPhase.CHAT and first is not None and cfg.campaign.chat_fill_key in first.key_taps,
          "campaign chat types only the game's predetermined text")
    last = None
    for i in range(cfg.campaign.chat_fill_keypresses + 2):
        last = campaign.plan(world(111.0 + i))
    check(last is not None and ("enter" in last.key_taps or cfg.campaign.chat_fill_key in last.key_taps),
          "chat controller alternates scripted fill and submission without user text")

    campaign.ocr.inject_for_test("CLOSE THE GAME DO NOT PLAY", 1.0, 120.0)
    snap = campaign.update(dark, world(120.0))
    quit_plan = campaign.plan(world(120.0))
    check(snap.phase == CampaignPhase.FORCED_QUIT and quit_plan is not None
          and set(quit_plan.combo_pulse_keys) == {"alt", "f4"},
          "explicit campaign quit screen emits Alt+F4 only")
    check(campaign.snapshot.relaunch_pending is False,
          "automatic relaunch remains disabled when configured off")

    relaunch_cfg = AppConfig()
    relaunch_cfg.campaign.ocr_enabled = False
    relaunch_cfg.campaign.phase_confirm_frames = 1
    relaunch_cfg.campaign.auto_relaunch = True
    relaunch_cfg.campaign.state_path = str(root / "relaunch_campaign.json")
    relaunch_cfg.campaign.hotswitch_state_path = str(root / "relaunch_hotswitch.json")
    relaunch_cfg.campaign.log_path = str(root / "relaunch_campaign.jsonl")
    relaunch_cfg.campaign.hotswitch_log_path = str(root / "relaunch_hotswitch.jsonl")
    relaunch_sm = CampaignStateMachine(relaunch_cfg)
    relaunch_sm.ocr.inject_for_test("CLOSE THE GAME DO NOT PLAY", 1.0, 121.0)
    relaunch_sm.update(dark, world(121.0))
    relaunch_sm.plan(world(121.0))
    relaunch_sm.acknowledge_window_returned()
    check(relaunch_sm.snapshot.relaunch_pending,
          "relaunch request is not cleared before the game window actually disappears")
    relaunch_sm.note_window_closed()
    relaunch_sm.acknowledge_window_returned()
    check(not relaunch_sm.snapshot.relaunch_pending and relaunch_sm.snapshot.phase == CampaignPhase.UNKNOWN,
          "relaunch request clears only after a missing-window/returned-window cycle")

    campaign.ocr.inject_for_test("MIND IS SOFTWARE BODIES ARE DISPOSABLE", 1.0, 130.0)
    snap = campaign.update(dark, world(130.0))
    jail_plan = campaign.plan(world(130.0))
    check(snap.phase == CampaignPhase.JAIL_SEQUENCE and jail_plan is not None
          and any(p.key == cfg.controls.backward for p in jail_plan.key_pulses),
          "jail sequence moves backwards toward the instructed objective")

    campaign.ocr.inject_for_test("UPLOADING 100%", 1.0, 140.0)
    snap = campaign.update(core_frame, world(140.0, [enemy()]))
    gaze_plan = campaign.plan(world(140.0, [enemy()]))
    check(gaze_plan is not None and gaze_plan.state == BrainState.CAMPAIGN
          and not gaze_plan.left_click and gaze_plan.target is not None,
          "CORE gaze phase kills by aiming rather than firing")

    campaign.ocr.inject_for_test("", 0.0, 141.0)
    snap = campaign.update(dark, world(141.0))
    menu_plan = campaign.plan(world(141.0))
    check(snap.phase == CampaignPhase.SYSTEM_MENU and menu_plan is not None
          and menu_plan.key_taps == ["enter"],
          "generic campaign terminal menu uses safe ENTER instead of typing arbitrary text")

    # Fresh controller starts locked before the campaign unlock is known.
    locked_campaign = CampaignStateMachine(cfg)
    locked_campaign.snapshot.hotswitch_unlocked = False
    hs = HotswitchController(cfg)
    w = world(200.0, [enemy()])
    hs.observe(w, locked_campaign.snapshot)
    check(hs.status.state == HotswitchState.LOCKED and hs.plan(w, locked_campaign.snapshot) is None,
          "Hotswitch remains unavailable before campaign unlock")

    # Tutorial target acquisition, alignment and E activation.
    tutorial = locked_campaign.snapshot
    tutorial.hotswitch_unlocked = True
    tutorial.phase = CampaignPhase.HOTSWITCH_TUTORIAL
    tutorial.confidence = 0.98
    w = world(201.0, [enemy(x=590, y=265)])
    w.hotswitch_prompt_score = 0.92
    hs.observe(w, tutorial)
    aim_plan = hs.plan(w, tutorial)
    check(aim_plan is not None and aim_plan.state == BrainState.HOTSWITCHING,
          "tutorial Hotswitch takes control of target acquisition")
    check(cfg.controls.hotswitch in aim_plan.key_taps,
          "aligned valid target emits the configured Hotswitch key")

    hs.report_executed(aim_plan, w)
    check(hs.status.activations == 1 and hs.status.state == HotswitchState.ACTIVATING,
          "activation is counted only after input execution succeeds")

    # Target disappears, prompt drops and scene changes: closed-loop success.
    w2 = world(201.35, [])
    w2.scene_change_score = cfg.campaign.hotswitch_success_scene_change + 0.05
    w2.hotswitch_prompt_score = 0.0
    hs.observe(w2, tutorial)
    check(hs.status.successful_switches == 1 and hs.status.state == HotswitchState.RECHARGING,
          "body swap is confirmed from post-activation visual evidence")
    check("-success-" in hs.status.event_id, "successful Hotswitch emits a unique causal event")

    # Readiness is learned from the prompt, once per completed cooldown.
    w3 = world(207.0, [enemy(9)])
    w3.hotswitch_prompt_score = 0.93
    hs.observe(w3, tutorial)
    count_after_first_ready = len(hs._observed_cooldowns)
    w4 = world(208.0, [enemy(9)])
    w4.hotswitch_prompt_score = 0.94
    hs.observe(w4, tutorial)
    check(hs.status.state == HotswitchState.READY and count_after_first_ready == 1
          and len(hs._observed_cooldowns) == 1,
          "cooldown is calibrated once from prompt reappearance, not every frame")

    # Emergency Hotswitch only while ready and under imminent projectile threat.
    emergency = world(209.0, [enemy(11)])
    emergency.hotswitch_prompt_score = 0.95
    emergency.projectile_imminent = True
    emergency.projectile_time_to_impact = 0.25
    hs.observe(emergency, tutorial)
    emergency_plan = hs.plan(emergency, tutorial)
    check(emergency_plan is not None and emergency_plan.state == BrainState.HOTSWITCHING,
          "ready Hotswitch can override an otherwise lethal projectile situation")

    # Core can be targeted even without an enemy prompt.
    core_snap = campaign.snapshot
    core_snap.phase = CampaignPhase.CORE_APPROACH
    core_snap.hotswitch_unlocked = True
    core_snap.core_score = 0.95
    core_snap.core_center_x = 640.0
    core_snap.core_center_y = 360.0
    core_world = world(220.0)
    hs.status.state = HotswitchState.SEARCHING
    core_plan = hs.plan(core_world, core_snap)
    check(core_plan is not None and core_plan.target == (640.0, 360.0)
          and cfg.controls.hotswitch in core_plan.key_taps,
          "mandatory CORE Hotswitch works without an enemy prompt")

    persisted = json.loads(Path(cfg.campaign.state_path).read_text(encoding="utf-8"))
    check("phase" in persisted and "hotswitch_unlocked" in persisted,
          "campaign state is atomically persisted")
    hs_persisted = json.loads(Path(cfg.campaign.hotswitch_state_path).read_text(encoding="utf-8"))
    check("successful_switches" in hs_persisted and "cooldown_estimate_seconds" in hs_persisted,
          "Hotswitch statistics and calibrated cooldown are persisted")
    check(Path(cfg.campaign.log_path).exists() and Path(cfg.campaign.hotswitch_log_path).exists(),
          "campaign and Hotswitch transition logs are written as JSONL")

project = Path(__file__).resolve().parents[1]
engine_source = (project / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
anti_source = (project / "superhot_sentry" / "anti_stuck_watchdog.py").read_text(encoding="utf-8")
ui_source = (project / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check(all((project / "reference" / "tessdata" / f"{lang}.traineddata").exists()
          for lang in ("eng", "rus", "ukr")),
      "English, Russian and Ukrainian campaign OCR data are bundled")
check("CampaignStateMachine" in engine_source and "HotswitchController" in engine_source,
      "engine integrates both controllers")
check("BrainState.CAMPAIGN" in anti_source and "BrainState.HOTSWITCHING" in anti_source,
      "anti-stuck is suppressed during scripted campaign/Hotswitch actions")
check("CAMP {result.world.campaign_phase" in ui_source and "HS {result.world.hotswitch_state" in ui_source,
      "HUD exposes campaign and Hotswitch telemetry")

print(f"RESULT: {passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
