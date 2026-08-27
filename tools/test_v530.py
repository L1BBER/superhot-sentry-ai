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
from superhot_sentry.active_game_time import ActiveGameTimeTracker
from superhot_sentry.agent_progress import SafeSpeedObjective
from superhot_sentry.config import AppConfig
from superhot_sentry.learning_core import EpisodeSummary, StructuredStateEncoder, ChampionChallenger
from superhot_sentry.local_scene_graph import LocalSceneGraph
from superhot_sentry.models import ActionPlan, Blob, BrainState, BulletTrack, KeyPulse, WorldState

checks: list[str] = []


def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


def make_world(t: float, *, motion: float = 0.0, progress: float = 0.0, phase: str = "combat") -> WorldState:
    return WorldState(
        timestamp=t,
        frame_width=320,
        frame_height=180,
        motion_fraction=motion,
        forward_progress_score=progress,
        campaign_phase=phase,
        transition_state="none",
        level_identity_id="04DROP",
        safe_speed_elapsed_seconds=t,
        active_game_elapsed_seconds=0.0,
    )


def frame_a() -> np.ndarray:
    image = np.full((180, 320, 3), 242, dtype=np.uint8)
    image[:, 25:50] = 20
    image[40:150, 145:175] = 100
    return image


def frame_b() -> np.ndarray:
    image = np.full((180, 320, 3), 238, dtype=np.uint8)
    image[20:45, :] = 35
    image[78:108, 50:270] = 112
    return image


def temp_config(td: Path) -> AppConfig:
    cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    cfg.learning.active_game_time_state_path = str(td / "active_game_time.json")
    cfg.learning.active_game_time_log_path = str(td / "active_game_time.jsonl")
    cfg.learning.active_game_time_save_interval_seconds = 0.01
    cfg.learning.safe_speed_state_path = str(td / "safe_speed.json")
    return cfg


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "configuration schema is 47")
check(cfg.learning.active_game_time_enabled, "active game time is enabled")
check(cfg.learning.active_game_time_state_path == "runtime/active_game_time.json", "active time has a persistent state file")
check(cfg.learning.active_game_time_target_seconds == 90.0, "active time has a separate target")
check(cfg.learning.active_game_time_penalty_per_second < 0.0, "active movement has a small continuous cost")
check(cfg.learning.active_game_time_max_regression_fraction <= 0.05, "promotion limits active-time regression")
legacy = cfg.to_dict()
legacy["schema_version"] = 46
for key in [key for key in list(legacy["learning"]) if key.startswith("active_game_time_")]:
    legacy["learning"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47, "schema 46 migrates to schema 47")
check(migrated.learning.active_game_time_enabled, "migration restores active-time defaults")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root package compiles")

with tempfile.TemporaryDirectory() as raw:
    td = Path(raw)
    tc = temp_config(td)
    tracker = ActiveGameTimeTracker(tc)

    w0 = make_world(10.0)
    tracker.observe(w0)
    check(w0.active_game_delta_seconds == 0.0, "first observation establishes the clock without charging time")
    tracker.observe(w0)
    check(w0.active_game_delta_seconds == 0.0, "duplicate annotation of one frame is idempotent")

    idle = make_world(10.2)
    tracker.observe(idle)
    check(0.0 < idle.active_game_delta_seconds < 0.02, "idle world advances only at the tiny baseline rate")
    idle_before = idle.active_game_elapsed_seconds

    move = ActionPlan(BrainState.MOVING, "forward", key_pulses=[KeyPulse("w", 200)])
    tracker.report_plan(move, True, now=10.2)
    moving = make_world(10.4, progress=0.03)
    tracker.observe(moving)
    check(moving.active_game_delta_seconds > 0.15, "translation advances active time close to full speed")
    check(moving.active_game_command_rate >= 0.95, "translation command rate is exposed")
    check(moving.active_game_source in {"translation", "visual"}, "active-time source explains translation")
    check(moving.active_game_elapsed_seconds > idle_before, "active time accumulates monotonically")

    tracker.report_plan(ActionPlan(BrainState.AIMING, "turn", mouse_dx=90), True, now=10.4)
    camera = make_world(10.5)
    tracker.observe(camera)
    check(camera.active_game_delta_seconds > 0.002, "camera motion advances active time")
    check(camera.active_game_command_rate > 0.0, "camera command rate is measured")

    tracker.report_plan(ActionPlan(BrainState.ATTACKING, "punch", left_click=True), True, now=10.5)
    attack = make_world(10.6)
    tracker.observe(attack)
    check(attack.active_game_delta_seconds > 0.04, "attack pulse advances active time")

    visual = make_world(10.8, motion=0.12)
    tracker.observe(visual)
    check(visual.active_game_visual_rate > 0.3, "visible world motion independently estimates game-time flow")

    paused = make_world(11.0, motion=0.5, phase="chat")
    tracker.observe(paused)
    check(paused.active_game_delta_seconds == 0.0, "campaign UI is excluded from active gameplay time")
    check(paused.active_game_source == "paused", "paused source is explicit")

    tracker.save()
    check(Path(tc.learning.active_game_time_state_path).exists(), "active-time state is saved atomically")
    restored = ActiveGameTimeTracker(tc)
    check(abs(restored.snapshot.active_seconds - tracker.snapshot.active_seconds) < 1e-6, "active episode survives process restart")
    terminal_value = restored.terminal("death", paused)
    check(terminal_value > 0.0, "terminal reports the completed active duration")
    restored.reset_episode("death", level_id="04DROP")
    check(restored.snapshot.active_seconds == 0.0, "terminal reset starts a fresh active episode")
    check(Path(tc.learning.active_game_time_log_path).exists(), "active-time JSONL diagnostics are written")

with tempfile.TemporaryDirectory() as raw:
    td = Path(raw)
    objective = SafeSpeedObjective(
        td / "safe.json", target_seconds=150.0, max_time_bonus=90.0,
        max_improvement_bonus=25.0, active_target_seconds=90.0,
        max_active_bonus=45.0, max_active_improvement_bonus=12.0,
    )
    bonus1, info1 = objective.completion_bonus(100.0, 60.0)
    check(bonus1 > 0.0 and info1["active_time_bonus"] > 0.0, "safe completion rewards active-game efficiency")
    bonus2, info2 = objective.completion_bonus(99.0, 50.0)
    check(info2["new_active_record"], "lower active time establishes a new active record")
    check(info2["active_improvement_bonus"] > 0.0, "active record improvement receives a bounded bonus")
    saved = json.loads((td / "safe.json").read_text(encoding="utf-8"))
    check(saved["version"] == 2, "safe-speed state migrates to dual-clock format")
    check(saved["best_safe_active_seconds"] == 50.0, "best active clear persists")

with tempfile.TemporaryDirectory() as raw:
    td = Path(raw)
    graph = LocalSceneGraph(td / "04DROP.json", level_id="04DROP", route_min_completions=1)
    wa = make_world(1.0)
    wa.active_game_elapsed_seconds = 0.4
    graph.observe(frame_a(), wa)
    graph.report_plan(ActionPlan(BrainState.MOVING, "forward", hold_keys=["w"]), wa, True)
    wb = make_world(4.0, progress=0.04)
    wb.active_game_elapsed_seconds = 1.8
    graph.observe(frame_b(), wb)
    graph.report_terminal("level_complete")
    check(graph.best_safe_active_seconds > 0.0, "per-level route stores best active clear time")
    graph2 = LocalSceneGraph(td / "04DROP.json", level_id="04DROP", route_min_completions=1)
    revisit = make_world(5.0)
    graph2.observe(frame_a(), revisit)
    check(revisit.level_route_best_active_seconds > 0.0, "route active record reloads")
    check(revisit.level_route_remaining_active_seconds >= 0.0, "route exposes estimated remaining active time")

check("active_game_pace" in StructuredStateEncoder.FEATURE_NAMES, "RL state includes active-game pace")
check("active_game_wall_ratio" in StructuredStateEncoder.FEATURE_NAMES, "RL state sees active/wall time ratio")
encoded = StructuredStateEncoder.encode(make_world(2.0))
check(len(encoded) == len(StructuredStateEncoder.FEATURE_NAMES), "expanded state encoder keeps a stable vector size")

# Benchmark aggregation keeps wall and active speed separate.
fast = EpisodeSummary(1, 0.0, 1.0, "challenger", 10.0, 1, 0, 1, 10, "level_complete", True,
                      duration_seconds=80.0, safe_completion=True, safe_completion_time=80.0,
                      pace_score=0.46, active_completion_time=42.0, active_pace_score=0.53)
slow = EpisodeSummary(2, 0.0, 1.0, "champion", 10.0, 1, 0, 1, 10, "level_complete", True,
                      duration_seconds=82.0, safe_completion=True, safe_completion_time=82.0,
                      pace_score=0.45, active_completion_time=55.0, active_pace_score=0.39)
stats = ChampionChallenger._window_stats([ChampionChallenger._row(fast, "arena")])
check(stats["avg_safe_active_time"] == 42.0, "benchmark reports average safe active time")
check(stats["avg_active_pace_score"] == 0.53, "benchmark reports active pace score")
check(ChampionChallenger._window_stats([ChampionChallenger._row(fast, "arena")])["score"] >
      ChampionChallenger._window_stats([ChampionChallenger._row(slow, "arena")])["score"],
      "otherwise equal policy scores better with lower active time")

brain_text = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
learning_text = (ROOT / "superhot_sentry" / "learning_core.py").read_text(encoding="utf-8")
ui_text = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
engine_text = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
check("ActiveGameTimeTracker" in brain_text, "brain integrates active game time")
check("completion_bonus(safe_elapsed, active_elapsed)" in brain_text, "completion reward consumes both clocks")
check("active_game_time_penalty_per_second" in learning_text, "learner applies a separate active-time cost")
check("active_completion_time" in learning_text and "active_gain" in learning_text, "promotion gate compares active clear time")
check("ACTIVE" in ui_text and "active_game_activity_rate" in ui_text, "HUD exposes active time and rate")
check("active_game_elapsed_seconds" in engine_text, "experience metadata includes active time")
check((ROOT / "superhot_sentry" / "active_game_time.py").exists(), "active-game-time module is packaged")

print(f"PASS {len(checks)}/{len(checks)}")
for index, label in enumerate(checks, 1):
    print(f"{index:02d}. {label}")
