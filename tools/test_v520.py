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
from superhot_sentry.campaign import CampaignPhase, CampaignSnapshot
from superhot_sentry.config import AppConfig
from superhot_sentry.level_identification import LevelIdentifier, sanitize_level_id
from superhot_sentry.level_routes import LevelRouteMemory
from superhot_sentry.local_scene_graph import LocalSceneGraph
from superhot_sentry.models import ActionPlan, BrainState, WorldState

checks: list[str] = []


def check(value: bool, label: str) -> None:
    if not value:
        raise AssertionError(label)
    checks.append(label)


def frame_a() -> np.ndarray:
    img = np.full((180, 320, 3), 242, dtype=np.uint8)
    img[:, 30:55] = 25
    img[35:145, 145:175] = 92
    return img


def frame_b() -> np.ndarray:
    img = np.full((180, 320, 3), 238, dtype=np.uint8)
    img[18:48, :] = 38
    img[75:105, 55:265] = 110
    return img


def world(t: float, phase: str = "combat", elapsed: float = 0.0) -> WorldState:
    return WorldState(
        timestamp=t,
        frame_width=320,
        frame_height=180,
        campaign_phase=phase,
        level_elapsed_seconds=elapsed,
        safe_speed_elapsed_seconds=elapsed,
        transition_state="none",
        navigation_confidence=0.8,
        open_center_score=0.8,
        forward_progress_score=0.03,
    )


def temp_config(td: Path) -> AppConfig:
    cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
    cfg.campaign.level_identity_state_path = str(td / "level_identification.json")
    cfg.campaign.level_identity_log_path = str(td / "level_identification.jsonl")
    cfg.campaign.level_identity_confirm_frames = 2
    cfg.campaign.level_identity_switch_confirm_frames = 3
    cfg.campaign.level_identity_scene_similarity = 0.88
    cfg.campaign.level_identity_scene_margin = 0.005
    cfg.campaign.level_identity_learn_interval_seconds = 0.0
    cfg.campaign.level_identity_fingerprint_merge_similarity = 0.99
    cfg.strategy.level_route_directory = str(td / "routes")
    cfg.strategy.level_route_min_identity_confidence = 0.60
    cfg.strategy.level_route_max_loaded_levels = 3
    cfg.strategy.level_route_min_completions = 1
    cfg.strategy.level_route_death_lookback = 2
    return cfg


cfg = AppConfig.load(ROOT / "configs" / "default.yaml")
check(__version__ == "5.3.0", "package version is 5.3.0")
check(cfg.schema_version == 47, "configuration schema is 47")
check(cfg.campaign.level_identification_enabled, "level identification is enabled")
check(cfg.strategy.level_route_memory_enabled, "per-level route memory is enabled")
check(cfg.strategy.level_route_directory == "runtime/level_routes", "route memory has a dedicated directory")
legacy = cfg.to_dict()
legacy["schema_version"] = 45
for key in [k for k in list(legacy["strategy"]) if k.startswith("level_route_")]:
    legacy["strategy"].pop(key, None)
for key in [k for k in list(legacy["campaign"]) if k.startswith("level_identity_") or k == "level_identification_enabled"]:
    legacy["campaign"].pop(key, None)
migrated = AppConfig.from_dict(legacy)
check(migrated.schema_version == 47, "schema 45 migrates to schema 47")
check(migrated.strategy.level_route_memory_enabled, "migration restores route defaults")
check(migrated.campaign.level_identification_enabled, "migration restores identity defaults")
check(sanitize_level_id("25fall") == "25FALL", "level IDs are normalized")
check(sanitize_level_id("../../runtime") == "unknown", "unsafe level IDs are rejected")
check(compileall.compile_dir(ROOT / "superhot_sentry", quiet=1), "root package compiles")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    tc = temp_config(td)
    identifier = LevelIdentifier(tc)
    w = world(1.0)
    campaign = CampaignSnapshot(
        phase=CampaignPhase.COMBAT,
        confidence=0.95,
        level_id="25FALL",
        text="25FALL LEAVE THIS BODY",
        text_confidence=0.91,
    )
    snap = identifier.update(frame_a(), w, campaign)
    check(snap.level_id == "25FALL" and snap.source == "explicit_ocr", "explicit OCR identifies a level immediately")
    check(w.level_identity_id == "25FALL" and w.level_identity_confidence >= 0.82, "identity is annotated on WorldState")
    state = json.loads(Path(tc.campaign.level_identity_state_path).read_text(encoding="utf-8"))
    check(len(state["records"]["25FALL"]["fingerprints"]) >= 1, "confirmed level learns a scene fingerprint")

    # A new process can identify the same level from the scene after the title disappeared.
    identifier2 = LevelIdentifier(tc)
    blank_campaign = CampaignSnapshot(phase=CampaignPhase.COMBAT, confidence=0.72, level_id="unknown", text="", text_confidence=0.0)
    for i in range(3):
        w2 = world(3.0 + i)
        snap2 = identifier2.update(frame_a(), w2, blank_campaign)
    check(snap2.level_id == "25FALL", "scene fingerprint identifies a retry without title OCR")
    check(snap2.source in {"scene_fingerprint", "sequence_hint", "explicit_ocr"}, "scene identification reports its source")

    # A dissimilar room cannot overwrite the confirmed identity in a single frame.
    previous = snap2.level_id
    snap3 = identifier2.update(frame_b(), world(7.0), blank_campaign)
    check(snap3.level_id == previous, "one dissimilar frame cannot switch levels")

    identifier2.report_terminal("level_complete")
    check(identifier2.snapshot.transition_pending, "completion marks level transition pending")
    check(Path(tc.campaign.level_identity_log_path).exists(), "identity JSONL log is created")

with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    tc = temp_config(td)
    routes = LevelRouteMemory(tc)
    check(routes.set_level("01KICK", 0.95), "route memory switches to first confirmed level")
    wa = world(1.0, elapsed=1.0)
    routes.observe(frame_a(), wa)
    plan = ActionPlan(BrainState.MOVING, "known safe exit", hold_keys=["w"])
    routes.report_plan(plan, wa, True)
    wb = world(5.0, elapsed=5.0)
    routes.observe(frame_b(), wb)
    routes.report_terminal("level_complete")
    check((Path(tc.strategy.level_route_directory) / "01KICK.json").exists(), "first level route is stored in its own file")

    # Reload and revisit the origin: the successful action should be preferred.
    routes2 = LevelRouteMemory(tc)
    routes2.set_level("01KICK", 0.95)
    revisit = world(10.0, elapsed=0.5)
    routes2.observe(frame_a(), revisit)
    check(revisit.level_route_next_action == "move_forward", "completed route recommends its successful exit")
    check(revisit.level_route_confidence > 0.4, "successful route has useful confidence")
    check(revisit.level_route_best_safe_seconds > 0.0, "per-level best safe time is persisted")
    check(revisit.level_route_completions == 1, "per-level completion count is persisted")

    # A second level gets a separate graph and cannot inherit the first level's W recommendation.
    routes2.set_level("02ALLEY", 0.95)
    other = world(12.0, elapsed=0.5)
    routes2.observe(frame_a(), other)
    check(other.level_route_level_id == "02ALLEY", "second level selects its own route bucket")
    check(other.level_route_next_action == "unknown", "route recommendations do not leak between levels")
    routes2.save()
    check((Path(tc.strategy.level_route_directory) / "02ALLEY.json").exists(), "second level has a separate route file")

    # Low-confidence identity is isolated in UNIDENTIFIED and cannot contaminate a confirmed route.
    routes2.set_level("03WRONG", 0.20)
    low = world(13.0, elapsed=0.2)
    routes2.observe(frame_b(), low)
    check(low.level_route_level_id == "UNIDENTIFIED", "low-confidence scenes use an isolated route bucket")

# Direct graph death credit is local to the recent route tail.
with tempfile.TemporaryDirectory() as td_raw:
    td = Path(td_raw)
    graph = LocalSceneGraph(td / "level.json", max_nodes=100, match_threshold=0.88, level_id="04DROP", route_min_completions=1, route_death_lookback=1)
    wa = world(1.0, elapsed=1.0)
    graph.observe(frame_a(), wa)
    graph.report_plan(ActionPlan(BrainState.MOVING, "forward", hold_keys=["w"]), wa, True)
    wb = world(3.0, elapsed=3.0)
    graph.observe(frame_b(), wb)
    graph.report_terminal("death")
    origin = next(node for node in graph.nodes.values() if node.route_actions)
    stats = origin.route_actions["move_forward"]
    check(stats.failed_attempts == 1, "death penalizes the recent route action")

engine_text = (ROOT / "superhot_sentry" / "engine.py").read_text(encoding="utf-8")
brain_text = (ROOT / "superhot_sentry" / "brain.py").read_text(encoding="utf-8")
ui_text = (ROOT / "superhot_sentry" / "ui.py").read_text(encoding="utf-8")
check("LevelIdentifier" in engine_text and "LevelRouteMemory" in engine_text, "engine integrates level identity and route memory")
check("campaign.adopt_level_identity" in engine_text, "scene identity is shared with campaign state")
check("level_route_policy_weight" in brain_text, "navigation policy consumes learned per-level routes")
check("level_identity_source" in ui_text and "level_route_next_action" in ui_text, "HUD exposes level and route diagnostics")
check((ROOT / "superhot_sentry" / "level_identification.py").exists(), "level identification module is packaged")
check((ROOT / "superhot_sentry" / "level_routes.py").exists(), "level route manager is packaged")

print(f"PASS {len(checks)}/{len(checks)}")
for index, label in enumerate(checks, 1):
    print(f"{index:02d}. {label}")
