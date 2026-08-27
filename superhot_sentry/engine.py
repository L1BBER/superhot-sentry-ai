from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .brain import BotBrain
from .audio import AudioListener
from .video_training import VideoFolderTrainer
from .capture import CaptureManager
from .death_watchdog import DeathWatchdog, DeathWatchdogEvent
from .anti_stuck_watchdog import AntiStuckEvent, AntiStuckWatchdog, build_recovery_plan
from .combat_pipeline import AsyncCombatPipeline
from .level_identification import LevelIdentifier
from .level_routes import LevelRouteMemory
from .temporal_context import TemporalContextBuffer
from .hard_example_recorder import EventClipRecorder
from .campaign import CampaignPhase, CampaignStateMachine
from .config import AppConfig
from .hotswitch import HotswitchController
from .input_win import InputController, InputResult
from .imitation import CorrectionControlState, ImitationLearningSystem
from .human_input import HumanInputEvent
from .models import ActionPlan, BrainState, WorldState
from .vision import VisionEngine
from .world_model import PersistentWorldModel
from .scene_understanding import SceneUnderstanding
from .windowing import GameWindow, WindowInfo


@dataclass(slots=True)
class TickResult:
    raw_frame: np.ndarray
    debug_frame: np.ndarray
    world: WorldState
    plan: ActionPlan
    input_result: InputResult
    window: WindowInfo


class BotEngine:
    def __init__(self, config: AppConfig, logger: logging.Logger | None = None) -> None:
        self.config = config
        self.log = logger or logging.getLogger("superhot_sentry")
        self.window = GameWindow(config.window.title_contains)
        self.capture = CaptureManager(config.capture.backend)
        self.vision = VisionEngine(config)
        self.brain = BotBrain(config)
        self.world_model = PersistentWorldModel(config)
        self.scene = SceneUnderstanding(config)
        self.input = InputController(
            focus_guard=self.window.is_foreground if config.window.require_foreground else None,
            focus_recover=self.window.focus if config.window.require_foreground else None,
            max_hold_ms=config.safety.max_key_hold_ms,
            backend=config.controls.input_backend,
        )
        self.imitation = ImitationLearningSystem(config, self.window.is_foreground)
        self.imitation.set_takeover_callback(self._on_human_takeover)
        self.audio = AudioListener(config, self.log)
        self.video_trainer = VideoFolderTrainer(config)
        self.audio.start()
        self.capture_failures = 0
        self._capture_lock = threading.RLock()
        self._vision_lock = threading.RLock()
        # Serializes online learning and STOP checkpoints so a final tick cannot overwrite
        # or partially write the persisted policy while F9 is saving it.
        self._learning_lock = threading.RLock()
        self.last_frame: np.ndarray | None = None
        self.last_frame_time: float = 0.0
        self._last_frame_lock = threading.RLock()
        self._last_correction_proposal: ActionPlan | None = None
        self._death_watchdog_active = False
        self._pending_anti_stuck_event: AntiStuckEvent | None = None
        self._anti_stuck_processed_ids: set[str] = set()
        self._teacher_completion_latched = False
        self._teacher_last_observed_kills: int | None = None
        self.death_watchdog = DeathWatchdog(config, logger=self.log)
        self.anti_stuck_watchdog = AntiStuckWatchdog(config, logger=self.log)
        self.combat_pipeline = AsyncCombatPipeline(config, logger=self.log)
        self.level_identifier = LevelIdentifier(config, logger=self.log)
        self.local_scene_graph = LevelRouteMemory(config)
        self.temporal_context = TemporalContextBuffer(
            config.learning.temporal_context_steps, config.learning.temporal_context_seconds
        )
        self.event_clips = EventClipRecorder(
            config.learning.event_clip_folder,
            config.learning.event_clip_pre_frames,
            config.learning.event_clip_post_frames,
            config.learning.event_clip_max_events,
        )
        self._last_miss_count = 0
        self._last_death_count = 0
        self.campaign = CampaignStateMachine(config, logger=self.log)
        self.hotswitch = HotswitchController(config, logger=self.log)
        self._last_hotswitch_event_id = ""
        if bool(config.vision.death_watchdog_enabled):
            self.death_watchdog.start()
        if bool(config.strategy.anti_stuck_enabled):
            self.anti_stuck_watchdog.start()
        if bool(config.strategy.combat_pipeline_enabled):
            self.combat_pipeline.start()

    def set_bot_active(self, active: bool) -> None:
        self._death_watchdog_active = bool(active)
        if bool(self.config.vision.death_watchdog_enabled):
            self.death_watchdog.set_armed(bool(active))
        if bool(self.config.strategy.anti_stuck_enabled):
            self.anti_stuck_watchdog.set_armed(bool(active))
        if bool(self.config.strategy.combat_pipeline_enabled):
            self.combat_pipeline.set_armed(bool(active))
        if not active:
            self._pending_anti_stuck_event = None
            self._anti_stuck_processed_ids.clear()

    def _inject_death_watchdog(self, world: WorldState) -> DeathWatchdogEvent | None:
        status = self.death_watchdog.status()
        world.death_watchdog_state = status.state
        world.death_watchdog_confidence = status.score
        world.death_watchdog_fps = status.capture_fps
        event = self.death_watchdog.poll_event()
        if event is None:
            return None
        world.death_watchdog_event_id = event.event_id
        world.death_watchdog_confidence = event.confidence
        world.death_watchdog_fps = event.capture_fps
        world.death_confidence = max(world.death_confidence, event.confidence)
        world.transition_glitch_confidence = max(world.transition_glitch_confidence, event.peak_score)
        # Override a stale main-loop GLITCH state. The independent watcher already observed the
        # complete CRT -> clear sequence and emits only once after the game has auto-restarted.
        world.transition_state = "death"
        self.log.warning(
            "Injected death watchdog event %s (peak %.3f, %d ms, %.1f FPS)",
            event.event_id, event.peak_score, event.active_duration_ms, event.capture_fps,
        )
        return event

    def _inject_anti_stuck(self, world: WorldState) -> AntiStuckEvent | None:
        status = self.anti_stuck_watchdog.status()
        world.anti_stuck_state = status.state
        world.anti_stuck_kind = status.kind
        world.anti_stuck_stage = status.stage
        world.anti_stuck_confidence = status.confidence
        world.anti_stuck_seconds = status.stuck_seconds
        world.anti_stuck_progress_score = status.progress_score
        world.anti_stuck_fps = status.capture_fps
        if self._pending_anti_stuck_event is not None:
            return self._pending_anti_stuck_event
        event = self.anti_stuck_watchdog.poll_event()
        if event is None:
            return None
        world.anti_stuck_event_id = event.event_id
        world.anti_stuck_state = "normal" if event.event_type == "recovered" else ("hard_reset" if event.hard_reset else "recovery")
        world.anti_stuck_kind = event.kind
        world.anti_stuck_stage = event.stage
        world.anti_stuck_confidence = event.confidence
        world.anti_stuck_seconds = event.stuck_seconds
        world.anti_stuck_progress_score = event.progress_score
        world.anti_stuck_fps = event.capture_fps
        if event.event_type == "recovered":
            reward = self.brain.register_anti_stuck_recovery(event.stage, event.kind)
            self.log.info(
                "Anti-stuck recovery %s succeeded at stage %d; reward %.2f",
                event.kind, event.stage, reward,
            )
            return None
        self._pending_anti_stuck_event = event
        return event

    def find_window(self) -> WindowInfo | None:
        return self.window.find()

    def _on_human_takeover(self, event: HumanInputEvent) -> None:
        preserve = {event.preserve_key} if event.preserve_key else set()
        self.input.suspend_for_human(preserve_keys=preserve)

    def _attach_audio(self, world: WorldState) -> None:
        audio = self.audio.snapshot()
        world.audio = audio
        if audio.enabled:
            world.death_confidence = max(
                world.death_confidence,
                world.death_text_confidence,
                audio.death_score * float(self.config.audio.death_fusion_weight),
            )
            world.level_complete_confidence = max(
                world.level_complete_confidence,
                audio.completion_score * float(self.config.audio.completion_fusion_weight),
            )

    def tick(self, execute_input: bool = True) -> TickResult:
        with self._learning_lock:
            return self._tick_serialized(execute_input=execute_input)

    def _tick_serialized(self, execute_input: bool = True) -> TickResult:
        info = self.window.info(client_area=self.config.window.capture_client_area)
        if info is None:
            info = self.find_window()
        if info is None:
            self.campaign.note_window_closed()
            if self.campaign.maybe_relaunch():
                raise RuntimeError("Campaign relaunch: Steam запуск SUPERHOT очікується")
            raise RuntimeError(f"Window containing '{self.config.window.title_contains}' was not found")
        self.campaign.acknowledge_window_returned()
        with self._capture_lock:
            frame = self.capture.grab(info.rect)
        if frame is None or frame.size == 0:
            self.capture_failures += 1
            if self.capture_failures >= self.config.safety.stop_on_capture_failure_count:
                raise RuntimeError("Screen capture failed repeatedly")
            raise RuntimeError("Screen capture returned no frame")
        self.capture_failures = 0
        with self._last_frame_lock:
            self.last_frame = frame
            self.last_frame_time = time.perf_counter()
        with self._vision_lock:
            world = self.vision.analyze(frame)
            self.scene.update(frame, world)
            self.world_model.update(world)
            if bool(self.config.strategy.combat_pipeline_enabled):
                self.combat_pipeline.inject(world)
            # Route memory and level fingerprints need the current attempt clock before the main
            # policy runs; annotate early, then the later call remains an idempotent refresh.
            self.brain.annotate_level_timer(world)
            campaign_snapshot = self.campaign.update(frame, world)
            identity = self.level_identifier.update(frame, world, campaign_snapshot)
            if identity.level_id != "unknown" and identity.confidence >= 0.72:
                self.campaign.adopt_level_identity(identity.level_id, identity.confidence, identity.source)
                world.campaign_level_id = identity.level_id
            if bool(self.config.strategy.local_scene_graph_enabled) and bool(self.config.strategy.level_route_memory_enabled):
                route_level = "unknown" if identity.transition_pending else identity.level_id
                route_confidence = 0.0 if identity.transition_pending else identity.confidence
                self.local_scene_graph.set_level(route_level, route_confidence)
                self.local_scene_graph.observe(frame, world)
            self.temporal_context.annotate(world)
            completion_threshold = float(self.config.vision.level_complete_template_threshold)
            if world.level_complete_confidence >= completion_threshold:
                self.death_watchdog.note_explicit_completion(
                    max(0.5, float(self.config.vision.transition_completion_veto_ms) / 1000.0)
                )
            watchdog_event = self._inject_death_watchdog(world)
            self._attach_audio(world)
            anti_stuck_event = None if watchdog_event is not None else self._inject_anti_stuck(world)
            self.hotswitch.observe(world, campaign_snapshot)
            if world.hotswitch_event_id and world.hotswitch_event_id != self._last_hotswitch_event_id:
                self._last_hotswitch_event_id = world.hotswitch_event_id
                if "-success-" in world.hotswitch_event_id:
                    self.brain.register_hotswitch_success(world)
                    # A body swap invalidates camera, pickup, local-navigation and enemy locks.
                    self.input.release_all()
                    self.scene.reset(frame)
                    self.world_model.reset_level()
                    self.local_scene_graph.report_terminal("hotswitch")
                    self.temporal_context.reset()
                    self.event_clips.mark(
                        "hotswitch_success", world,
                        ActionPlan(BrainState.HOTSWITCHING, "confirmed body swap"),
                        {"event_id": world.hotswitch_event_id}, cooldown_s=0.1,
                    )
            before_kills = self.brain.stats.confirmed_kill_events
            before_deaths = self.brain.stats.deaths
            before_completions = self.brain.stats.level_completions
            if world.held_weapon_kind == "unknown" and world.held_watchdog_state not in {"uncertain", "occluded"}:
                world.held_weapon_kind = self.brain.held_weapon.value
                world.held_weapon_confidence = max(world.held_weapon_confidence, self.brain.held_weapon_confidence)
            self.brain.annotate_level_timer(world)
            self.brain.rl_agent.observe_world(world)
            pre_correction_state = self.imitation.correction_control_state()
            terminal_visible = (
                world.death_confidence >= float(self.config.vision.death_template_threshold)
                or world.level_complete_confidence >= float(self.config.vision.level_complete_template_threshold)
            )
            anti_stuck_hard_reset = False
            freeze_bot_policy = (
                self.imitation.correction_recording
                and pre_correction_state in {
                    CorrectionControlState.HUMAN_TAKEOVER,
                    CorrectionControlState.RETURNING_TO_BOT,
                }
                and not terminal_visible
            )
            campaign_plan = None if terminal_visible else self.campaign.plan(world)
            hotswitch_plan = None if terminal_visible else self.hotswitch.plan(world, campaign_snapshot)
            if freeze_bot_policy:
                if self._last_correction_proposal is None:
                    plan = ActionPlan(BrainState.WAITING, "F5 human takeover: no prior bot proposal")
                else:
                    plan = copy.deepcopy(self._last_correction_proposal)
                    plan.reason = f"{plan.reason} | proposal frozen during human control"
            elif campaign_plan is not None:
                # Scripted campaign UI and story actions outrank combat/anti-stuck. CORE approach
                # intentionally returns no campaign plan so HotswitchController can take control.
                self.input.release_all()
                plan = campaign_plan
            elif hotswitch_plan is not None:
                self.input.release_all()
                plan = hotswitch_plan
            elif anti_stuck_event is not None and not terminal_visible:
                self.input.release_all()
                is_new_anti_event = anti_stuck_event.event_id not in self._anti_stuck_processed_ids
                if is_new_anti_event:
                    self._anti_stuck_processed_ids.add(anti_stuck_event.event_id)
                    if len(self._anti_stuck_processed_ids) > 256:
                        self._anti_stuck_processed_ids.clear()
                        self._anti_stuck_processed_ids.add(anti_stuck_event.event_id)
                    self.brain.prepare_anti_stuck_recovery(anti_stuck_event.stage, anti_stuck_event.kind)
                    if anti_stuck_event.hard_reset:
                        penalty = self.brain.register_hard_stuck(anti_stuck_event.kind)
                    else:
                        penalty = self.brain.register_anti_stuck_event(anti_stuck_event.stage, anti_stuck_event.kind)
                else:
                    penalty = 0.0
                anti_stuck_hard_reset = bool(anti_stuck_event.hard_reset)
                plan = build_recovery_plan(anti_stuck_event, self.config)
                if is_new_anti_event:
                    plan.reason += f" • causal penalty {penalty:.1f}"
                else:
                    plan.reason += " • retry after input/focus failure"
            else:
                plan = self.brain.step(world)
                if self.imitation.correction_recording and pre_correction_state == CorrectionControlState.BOT_CONTROL:
                    self._last_correction_proposal = copy.deepcopy(plan)
            if self.brain.stats.confirmed_kill_events > before_kills:
                self.audio.reinforce("kill")
            if self.brain.stats.deaths > before_deaths:
                self.death_watchdog.acknowledge_terminal()
                self.anti_stuck_watchdog.acknowledge_terminal()
                self.combat_pipeline.acknowledge_terminal("death")
                self._pending_anti_stuck_event = None
                self.audio.reinforce("death", seconds_back=0.9)
                self.local_scene_graph.report_terminal("death")
                self.level_identifier.report_terminal("death")
                self.event_clips.mark("death", world, plan, {"watchdog": world.death_watchdog_event_id}, cooldown_s=0.1)
            if self.brain.stats.level_completions > before_completions:
                self.death_watchdog.note_explicit_completion(
                    max(0.5, float(self.config.vision.transition_completion_veto_ms) / 1000.0)
                )
                self.death_watchdog.acknowledge_terminal()
                self.anti_stuck_watchdog.acknowledge_terminal()
                self.combat_pipeline.acknowledge_terminal("level_complete")
                self._pending_anti_stuck_event = None
                self.audio.reinforce("completion", seconds_back=1.2)
                self.local_scene_graph.report_terminal("level_complete")
                self.level_identifier.report_terminal("level_complete")
                self.event_clips.mark("level_complete", world, plan, cooldown_s=0.1)
            if self.brain.stats.deaths > before_deaths or self.brain.stats.level_completions > before_completions:
                self.world_model.reset_level()
                self.scene.reset_level()
                self.vision.reset()
            rule_clicked = plan.left_click
            if not freeze_bot_policy and plan.state not in {BrainState.CAMPAIGN, BrainState.HOTSWITCHING}:
                plan = self.imitation.assist(world, plan)
                if plan.left_click and not rule_clicked:
                    self.brain.register_external_attack(world, plan.target)
                if self.imitation.last_generated_jump:
                    self.brain.register_external_jump(world)
            correction_state = CorrectionControlState.OFF
            correction_remaining = 0.0
            if self.imitation.correction_recording:
                self.imitation.record_correction(world, plan)
                correction_state, correction_remaining = self.imitation.correction_status()
                plan.reason = f"{plan.reason} | {correction_state.display}"
            debug = self.vision.draw_debug(frame, world, plan.state.value)

        if plan.state == BrainState.RESTARTING:
            self.vision.reset()
        if not execute_input:
            input_result = InputResult(False, "preview mode")
        elif self.imitation.correction_recording and correction_state != CorrectionControlState.BOT_CONTROL:
            # The callback already releases held bot keys at the first physical event. Keep the
            # controller blocked throughout HUMAN TAKEOVER and the visible return delay.
            self.input.suspend_for_human()
            suffix = f" ({correction_remaining:.1f}s)" if correction_remaining > 0 else ""
            input_result = InputResult(False, correction_state.display + suffix)
        else:
            self.input.resume_bot_control()
            if self.imitation.correction_recording:
                self.imitation.mark_bot_input_window()
            input_result = self.input.execute(plan)
            if self.imitation.correction_recording:
                self.imitation.mark_bot_input_window()
        executed_now = bool(execute_input and input_result.executed)
        if executed_now:
            self.brain.register_executed_plan(plan)
            self.scene.register_executed_plan(plan, world.timestamp)
            self.hotswitch.report_executed(plan, world)
        if bool(self.config.strategy.combat_pipeline_enabled):
            self.combat_pipeline.report_plan(plan, world, executed_now)
        self.temporal_context.report_plan(plan, executed_now)
        if bool(self.config.strategy.local_scene_graph_enabled):
            self.local_scene_graph.report_plan(plan, world, executed_now)
        self.event_clips.observe(frame, world, plan)
        if world.held_weapon_kind == "unknown" or (world.held_weapon_confidence < 0.42 and world.weapon_state not in {"fists", "unknown"}):
            self.event_clips.mark("weapon_uncertain", world, plan, cooldown_s=2.0)
        if world.projectile_imminent and plan.state != BrainState.DODGING:
            self.event_clips.mark("missed_dodge_override", world, plan, cooldown_s=1.2)
        if self.brain.stats.misses > self._last_miss_count:
            self.event_clips.mark("attack_miss", world, plan, {"outcome": world.last_attack_outcome}, cooldown_s=0.2)
        self._last_miss_count = self.brain.stats.misses
        if anti_stuck_event is not None:
            self.event_clips.mark("anti_stuck_" + anti_stuck_event.kind, world, plan, {"stage": anti_stuck_event.stage}, cooldown_s=0.2)
        if not anti_stuck_hard_reset and plan.state not in {BrainState.CAMPAIGN, BrainState.HOTSWITCHING}:
            self.brain.rl_agent.observe_execution(
                world, plan, executed=executed_now, frame=frame, source="bot",
                metadata={
                    "attack_outcome": world.last_attack_outcome,
                    "weapon_state": world.weapon_state,
                    "projectile_tti": world.projectile_time_to_impact,
                    "map_node": world.local_map_node_id,
                    "level_id": world.level_identity_id,
                    "route_action": world.level_route_next_action,
                    "route_confidence": world.level_route_confidence,
                    "wall_elapsed_seconds": world.safe_speed_elapsed_seconds,
                    "active_game_elapsed_seconds": world.active_game_elapsed_seconds,
                    "active_game_activity_rate": world.active_game_activity_rate,
                    "active_game_source": world.active_game_source,
                    "tactical_stage": world.tactical_stage,
                },
            )
        self.anti_stuck_watchdog.report_context(
            world, plan, executed=bool(execute_input and input_result.executed)
        )
        if anti_stuck_event is not None and execute_input and input_result.executed:
            self._pending_anti_stuck_event = None
        if anti_stuck_hard_reset and execute_input and input_result.executed:
            # Hard-stuck restart is a terminal learning event but does not reset the independent timer.
            self.anti_stuck_watchdog.acknowledge_terminal()
            self.local_scene_graph.report_terminal("hard_stuck")
            self.level_identifier.report_terminal("hard_stuck")
            self.world_model.reset_level()
            self.scene.reset_level()
            self.vision.reset()
            self.brain.prepare_full_autonomous_session(preserve_expected_restart=True)
        if self.brain.stats.deaths > before_deaths:
            self.brain.rl_agent.mine_terminal(frame, world, "death")
        elif self.brain.stats.level_completions > before_completions:
            self.brain.rl_agent.mine_terminal(frame, world, "level_complete")
        if execute_input and input_result.executed and (plan.mouse_dx or plan.mouse_dy or plan.state.value == "dodging"):
            with self._vision_lock:
                self.vision.notify_camera_motion(2)
        return TickResult(frame, debug, world, plan, input_result, info)


    def prepare_full_autonomous_session(self, frame: np.ndarray | None = None) -> None:
        """Reset persistent control state and use the current view as the visual horizon anchor."""
        if frame is None:
            frame, _ = self.latest_frame_copy()
        self.world_model.reset_level()
        self.vision.reset()
        self.scene.reset(frame)
        self.local_scene_graph.reset_episode()
        self.brain.prepare_full_autonomous_session()
        # Learned state, causal rollout and persistent timer intentionally survive STOP/F7.



    def teacher_tick(self) -> TickResult:
        with self._learning_lock:
            return self._teacher_tick_serialized()

    def _teacher_tick_serialized(self) -> TickResult:
        """Analyze the live game and record the user's actions without sending any bot input."""
        info = self.window.info(client_area=self.config.window.capture_client_area)
        if info is None:
            info = self.find_window()
        if info is None:
            raise RuntimeError(f"Window containing '{self.config.window.title_contains}' was not found")
        with self._capture_lock:
            frame = self.capture.grab(info.rect)
        if frame is None or frame.size == 0:
            raise RuntimeError("Screen capture returned no frame")
        with self._last_frame_lock:
            self.last_frame = frame
            self.last_frame_time = time.perf_counter()
        with self._vision_lock:
            world = self.vision.analyze(frame)
            self.scene.update(frame, world)
            self.world_model.update(world)
            self.brain.annotate_level_timer(world)
            campaign_snapshot = self.campaign.update(frame, world)
            identity = self.level_identifier.update(frame, world, campaign_snapshot)
            if identity.level_id != "unknown" and identity.confidence >= 0.72:
                self.campaign.adopt_level_identity(identity.level_id, identity.confidence, identity.source)
                world.campaign_level_id = identity.level_id
            if bool(self.config.strategy.local_scene_graph_enabled) and bool(self.config.strategy.level_route_memory_enabled):
                route_level = "unknown" if identity.transition_pending else identity.level_id
                route_confidence = 0.0 if identity.transition_pending else identity.confidence
                self.local_scene_graph.set_level(route_level, route_confidence)
                self.local_scene_graph.observe(frame, world)
            self.hotswitch.observe(world, campaign_snapshot)
            completion_threshold = float(self.config.vision.level_complete_template_threshold)
            if world.level_complete_confidence >= completion_threshold:
                self.death_watchdog.note_explicit_completion(
                    max(0.5, float(self.config.vision.transition_completion_veto_ms) / 1000.0)
                )
            watchdog_event = self._inject_death_watchdog(world)
            self._attach_audio(world)
            self.brain.annotate_level_timer(world)
            self.brain.rl_agent.observe_world(world)
            if watchdog_event is not None:
                self.imitation.annotate_teacher_outcome(
                    "death", confidence=watchdog_event.confidence,
                    metadata={"event_id": watchdog_event.event_id, "peak": watchdog_event.peak_score},
                )
                self.death_watchdog.acknowledge_terminal()
                self.world_model.reset_level()
                self.scene.reset_level()
                self.vision.reset()
                self._teacher_last_observed_kills = None
                self._teacher_completion_latched = False
            elif world.level_complete_confidence >= completion_threshold and not self._teacher_completion_latched:
                self.imitation.annotate_teacher_outcome(
                    "level_complete", confidence=world.level_complete_confidence,
                    metadata={"source": "vision"},
                )
                self._teacher_completion_latched = True
                self._teacher_last_observed_kills = None
            elif world.level_complete_confidence < completion_threshold * 0.30 and world.transition_state == "none":
                self._teacher_completion_latched = False
            observed = world.observed_kills
            if observed is not None:
                if self._teacher_last_observed_kills is not None and observed > self._teacher_last_observed_kills:
                    for _ in range(min(4, observed - self._teacher_last_observed_kills)):
                        self.imitation.annotate_teacher_outcome(
                            "kill", confidence=0.99, metadata={"source": "game_counter"}
                        )
                self._teacher_last_observed_kills = observed
            recorded = self.imitation.record(world)
            reason = "TEACHER 60 Hz: exact W/A/S/D, clicks, throw, SPACE and mouse timeline"
            if recorded:
                reason += " • sample saved"
            plan = ActionPlan(BrainState.WAITING, reason)
            debug = self.vision.draw_debug(frame, world, "teacher")
        return TickResult(frame, debug, world, plan, InputResult(False, "teacher mode: bot input disabled"), info)

    def start_teacher_mode(self) -> None:
        self.input.release_all()
        self._teacher_completion_latched = False
        self._teacher_last_observed_kills = None
        if bool(self.config.vision.death_watchdog_enabled):
            self.death_watchdog.set_armed(True)
        if bool(self.config.strategy.combat_pipeline_enabled):
            self.combat_pipeline.set_armed(True)
        self.imitation.start_recording()

    def stop_teacher_mode(self, train: bool = True):
        self.input.release_all()
        stats = self.imitation.stop_recording(train=train)
        if bool(self.config.vision.death_watchdog_enabled):
            self.death_watchdog.set_armed(bool(self._death_watchdog_active))
        if bool(self.config.strategy.combat_pipeline_enabled):
            self.combat_pipeline.set_armed(bool(self._death_watchdog_active))
        if train:
            self.brain.rl_agent.train_temporal_from_demonstrations(
                self.config.learning.demonstration_path, epochs=7
            )
        return stats

    def start_correction_mode(self) -> None:
        self.input.release_all()
        self.input.resume_bot_control()
        self._last_correction_proposal = None
        self.imitation.start_correction()

    def stop_correction_mode(self, train: bool = True) -> int:
        samples = self.imitation.stop_correction()
        self.input.resume_bot_control()
        self._last_correction_proposal = None
        if train and self.config.learning.correction_auto_train:
            self.imitation.train()
            self.brain.rl_agent.train_temporal_from_demonstrations(
                self.config.learning.correction_demonstration_path, epochs=10
            )
        return samples

    def train_imitation(self):
        return self.imitation.train()

    def clear_imitation(self, include_demonstrations: bool = True) -> None:
        self.imitation.clear(include_demonstrations=include_demonstrations)

    def capture_preview(self) -> tuple[np.ndarray, WindowInfo]:
        info = self.window.info(client_area=self.config.window.capture_client_area) or self.find_window()
        if info is None:
            raise RuntimeError(f"Window containing '{self.config.window.title_contains}' was not found")
        with self._capture_lock:
            frame = self.capture.grab(info.rect)
        if frame is None:
            raise RuntimeError("Could not capture SUPERHOT")
        with self._last_frame_lock:
            self.last_frame = frame
            self.last_frame_time = time.perf_counter()
        return frame, info

    def latest_frame_copy(self) -> tuple[np.ndarray | None, float]:
        with self._last_frame_lock:
            frame = None if self.last_frame is None else self.last_frame.copy()
            return frame, self.last_frame_time

    def analyze_preview(self, frame: np.ndarray) -> tuple[WorldState, np.ndarray]:
        with self._vision_lock:
            world = self.vision.analyze(frame)
            self.scene.update(frame, world)
            self.world_model.update(world)
            self._attach_audio(world)
            debug = self.vision.draw_debug(frame, world, "preview")
        return world, debug

    def save_combat_reference_from_frame(self, frame: np.ndarray, path: str | Path) -> Path:
        with self._vision_lock:
            target = self.vision.combat_anchor.save_reference(frame, path)
            self.config.vision.combat_reference_path = str(target).replace("\\", "/")
        return target

    def save_corner_reference(self, path: str | Path | None = None) -> Path:
        frame, _ = self.capture_preview()
        target = self.vision.position_anchor.save_reference(frame, path)
        self.config.vision.position_reference_path = str(target).replace("\\", "/")
        return target

    def clear_corner_reference(self) -> None:
        self.vision.position_anchor.clear_reference()

    def save_combat_reference(self, path: str | Path | None = None) -> Path:
        frame, _ = self.capture_preview()
        target = self.vision.combat_anchor.save_reference(frame, path)
        self.config.vision.combat_reference_path = str(target).replace("\\", "/")
        return target

    def clear_combat_reference(self) -> None:
        self.vision.combat_anchor.clear_reference()

    def save_death_template(self, path: str | Path | None = None) -> Path:
        if self.last_frame is None:
            frame, _ = self.capture_preview()
        else:
            frame = self.last_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        x1, y1, x2, y2 = self.config.rois.death.to_pixels(w, h)
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError("Death ROI is empty")
        crop = cv2.resize(crop, (480, 270), interpolation=cv2.INTER_AREA)
        target = Path(path or self.config.vision.death_template_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), crop):
            raise RuntimeError(f"Could not write template: {target}")
        self.vision.reload_death_template()
        return target

    def train_from_videos(self, progress=None):
        report = self.video_trainer.train(progress=progress)
        if report.training_accuracy > 0:
            self.vision.reload_visual_model()
        return report

    def ensure_video_folder(self) -> Path:
        return self.video_trainer.ensure_folder()

    def save_completion_template(self, path: str | Path | None = None) -> Path:
        if self.last_frame is None:
            frame, _ = self.capture_preview()
        else:
            frame = self.last_frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        x1, y1, x2, y2 = self.config.rois.death.to_pixels(w, h)
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError("Completion ROI is empty")
        crop = cv2.resize(crop, (480, 270), interpolation=cv2.INTER_AREA)
        target = Path(path or self.config.vision.level_complete_template_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), crop):
            raise RuntimeError(f"Could not write completion template: {target}")
        self.vision.reload_completion_template()
        return target

    def checkpoint_learning(self) -> None:
        """Save adaptive state without ending the current learning episode."""
        try:
            with self._learning_lock:
                self.brain.checkpoint_progress()
                self.audio.memory.save() if hasattr(self.audio, "memory") else None
        except Exception as exc:
            self.log.warning("Learning checkpoint failed: %s", exc)

    def stop(self) -> None:
        self.set_bot_active(False)
        self.death_watchdog.stop()
        self.anti_stuck_watchdog.stop()
        self.combat_pipeline.stop()
        self.local_scene_graph.save()
        self.level_identifier._save()
        self.checkpoint_learning()
        try:
            self.imitation.stop_recording(train=False)
            self.imitation.stop_correction()
        except Exception:
            pass
        self.input.release_all()
        self.input.resume_bot_control()
        self.audio.stop()
        self.capture.close()
