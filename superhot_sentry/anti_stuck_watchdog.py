from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import CaptureManager
from .config import AppConfig
from .models import ActionPlan, BrainState, KeyPulse, WorldState
from .windowing import GameWindow


@dataclass(slots=True)
class AntiStuckContext:
    timestamp: float = 0.0
    plan_state: str = "waiting"
    signature: str = "idle"
    movement_intent: bool = False
    combat_active: bool = False
    terminal_active: bool = False
    pickup_active: bool = False
    aim_active: bool = False
    reload_active: bool = False
    enemies: int = 0
    threats: int = 0
    open_left: float = 0.0
    open_center: float = 0.0
    open_right: float = 0.0
    wall_ahead: float = 0.0
    main_progress: float = 0.0


@dataclass(slots=True)
class AntiStuckEvent:
    event_id: str
    event_type: str  # stuck | recovered
    emitted_at_epoch: float
    observed_at_perf: float
    kind: str
    stage: int
    confidence: float
    stuck_seconds: float
    progress_score: float
    scene_key: str
    recommended_side: int
    capture_fps: float = 0.0
    hard_reset: bool = False
    source: str = "anti_stuck_watchdog"


@dataclass(slots=True)
class AntiStuckStatus:
    state: str = "normal"
    kind: str = "none"
    stage: int = 0
    confidence: float = 0.0
    stuck_seconds: float = 0.0
    progress_score: float = 0.0
    capture_fps: float = 0.0
    armed: bool = False
    last_event_id: str = ""
    recovery_count: int = 0


class StuckMemory:
    """Persistent scene -> recovery outcome memory.

    It does not try to build a metric map. A compact visual scene hash is enough to remember
    whether escaping left or right worked better near a previously seen wall, car or corner.
    """

    def __init__(self, path: str | Path, max_scenes: int = 1200) -> None:
        self.path = Path(path)
        self.max_scenes = max(100, int(max_scenes))
        self.scenes: dict[str, dict[str, float | int]] = {}
        self.total_events = 0
        self.load()

    def recommend_side(self, scene_key: str, fallback: int) -> int:
        row = self.scenes.get(scene_key)
        if not row:
            return 1 if fallback >= 0 else -1
        left = float(row.get("left_success", 0.0)) - 0.75 * float(row.get("left_failure", 0.0))
        right = float(row.get("right_success", 0.0)) - 0.75 * float(row.get("right_failure", 0.0))
        if abs(left - right) < 0.20:
            return 1 if fallback >= 0 else -1
        return 1 if right > left else -1

    def record(self, scene_key: str, side: int, stage: int, success: bool, kind: str) -> None:
        if not scene_key:
            return
        now = time.time()
        row = self.scenes.setdefault(scene_key, {
            "left_success": 0.0,
            "left_failure": 0.0,
            "right_success": 0.0,
            "right_failure": 0.0,
            "hard_resets": 0,
            "events": 0,
            "last_seen": now,
            "best_stage": 0,
        })
        prefix = "right" if side >= 0 else "left"
        key = f"{prefix}_{'success' if success else 'failure'}"
        row[key] = float(row.get(key, 0.0)) + 1.0
        row["events"] = int(row.get("events", 0)) + 1
        row["last_seen"] = now
        if success:
            best = int(row.get("best_stage", 0))
            row["best_stage"] = int(stage) if best <= 0 else min(best, int(stage))
        if kind == "hard_stuck":
            row["hard_resets"] = int(row.get("hard_resets", 0)) + 1
        self.total_events += 1
        self._trim()
        self.save()

    def _trim(self) -> None:
        if len(self.scenes) <= self.max_scenes:
            return
        ranked = sorted(
            self.scenes.items(),
            key=lambda item: (int(item[1].get("events", 0)), float(item[1].get("last_seen", 0.0))),
            reverse=True,
        )[: self.max_scenes]
        self.scenes = dict(ranked)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "total_events": self.total_events,
                "scenes": self.scenes,
                "saved_at": time.time(),
            }
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    def load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            scenes = raw.get("scenes", {})
            if isinstance(scenes, dict):
                self.scenes = {str(k): dict(v) for k, v in scenes.items() if isinstance(v, dict)}
            self.total_events = max(0, int(raw.get("total_events", 0)))
        except Exception:
            self.scenes = {}
            self.total_events = 0


class AntiStuckStateMachine:
    """Pure state machine fed by visual progress and high-level action context.

    NORMAL -> RECOVERY stage 1..3 -> HARD RESET. A real visual displacement during recovery emits
    a recovered event and returns to NORMAL. Terminal/combat states explicitly suppress detection.
    """

    def __init__(self, config: AppConfig, memory: StuckMemory | None = None) -> None:
        cfg = config.strategy
        self.cfg = cfg
        self.memory = memory
        self.action_history: deque[tuple[float, str]] = deque(maxlen=64)
        self.reset()

    def reset(self) -> None:
        self.state = "normal"
        self.kind = "none"
        self.stage = 0
        self.suspect_since = -1e9
        self.recovery_started_at = -1e9
        self.recovery_deadline = -1e9
        self.scene_key = ""
        self.side = 1
        self.recovery_progress_frames = 0
        self.last_progress = 0.0
        self.last_event_id = ""
        self.action_history.clear()

    @staticmethod
    def _confidence(duration: float, threshold: float, progress: float, progress_threshold: float) -> float:
        time_score = min(1.0, max(0.0, duration / max(0.1, threshold)))
        still_score = min(1.0, max(0.0, (progress_threshold - progress) / max(1e-5, progress_threshold)))
        return float(np.clip(0.55 * time_score + 0.45 * still_score, 0.0, 1.0))

    def _same_action_count(self, now: float, seconds: float = 3.5) -> tuple[str, int, float]:
        recent = [(ts, sig) for ts, sig in self.action_history if now - ts <= seconds]
        if not recent:
            return "", 0, 0.0
        signature = recent[-1][1]
        run: list[tuple[float, str]] = []
        for row in reversed(recent):
            if row[1] != signature:
                break
            run.append(row)
        if not run:
            return signature, 0, 0.0
        duration = max(0.0, run[0][0] - run[-1][0])
        return signature, len(run), duration

    def _cycle_repeats(self, now: float) -> int:
        recent = [sig for ts, sig in self.action_history if now - ts <= 4.5]
        for size in (2, 3, 4):
            need = size * max(2, int(self.cfg.anti_stuck_cycle_repeats))
            if len(recent) < need:
                continue
            tail = recent[-need:]
            pattern = tail[:size]
            # A run of one identical action is handled by the dedicated aim/pickup/scan logic.
            # A cycle must contain at least two distinct signatures.
            if len(set(pattern)) >= 2 and all(tail[i:i + size] == pattern for i in range(0, need, size)):
                return max(2, int(self.cfg.anti_stuck_cycle_repeats))
        return 0

    def _make_event(
        self,
        now: float,
        *,
        event_type: str,
        kind: str,
        stage: int,
        confidence: float,
        stuck_seconds: float,
        progress: float,
        scene_key: str,
        side: int,
        hard_reset: bool = False,
    ) -> AntiStuckEvent:
        event = AntiStuckEvent(
            event_id=uuid.uuid4().hex[:12],
            event_type=event_type,
            emitted_at_epoch=time.time(),
            observed_at_perf=float(now),
            kind=str(kind),
            stage=int(stage),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            stuck_seconds=max(0.0, float(stuck_seconds)),
            progress_score=max(0.0, float(progress)),
            scene_key=str(scene_key),
            recommended_side=1 if side >= 0 else -1,
            hard_reset=bool(hard_reset),
        )
        self.last_event_id = event.event_id
        return event

    def update(
        self,
        *,
        progress: float,
        scene_key: str,
        now: float,
        context: AntiStuckContext,
    ) -> AntiStuckEvent | None:
        now = float(now)
        progress = max(0.0, float(progress))
        self.last_progress = progress
        if context.signature:
            if not self.action_history or self.action_history[-1][1] != context.signature or now - self.action_history[-1][0] >= 0.12:
                self.action_history.append((now, context.signature))

        if context.terminal_active:
            self.reset()
            return None

        success_threshold = float(self.cfg.anti_stuck_recovery_success_threshold)
        if self.state == "recovery":
            if progress >= success_threshold:
                self.recovery_progress_frames += 1
            else:
                self.recovery_progress_frames = max(0, self.recovery_progress_frames - 1)
            if self.recovery_progress_frames >= max(2, int(self.cfg.anti_stuck_recovery_success_frames)):
                if self.memory is not None:
                    self.memory.record(self.scene_key, self.side, self.stage, True, self.kind)
                event = self._make_event(
                    now,
                    event_type="recovered",
                    kind=self.kind,
                    stage=self.stage,
                    confidence=1.0,
                    stuck_seconds=max(0.0, now - self.recovery_started_at),
                    progress=progress,
                    scene_key=self.scene_key,
                    side=self.side,
                )
                self.reset()
                return event
            if now < self.recovery_deadline:
                return None
            if self.memory is not None:
                self.memory.record(self.scene_key, self.side, self.stage, False, self.kind)
            next_stage = self.stage + 1
            hard = next_stage > max(1, int(self.cfg.anti_stuck_max_recovery_stage))
            if hard:
                self.state = "hard_reset"
                self.kind = "hard_stuck"
                self.stage = next_stage
                if self.memory is not None:
                    self.memory.record(self.scene_key, self.side, self.stage, False, "hard_stuck")
                return self._make_event(
                    now,
                    event_type="stuck",
                    kind="hard_stuck",
                    stage=next_stage,
                    confidence=1.0,
                    stuck_seconds=max(0.0, now - self.suspect_since),
                    progress=progress,
                    scene_key=self.scene_key,
                    side=self.side,
                    hard_reset=True,
                )
            self.stage = next_stage
            self.side *= -1
            self.recovery_started_at = now
            self.recovery_deadline = now + max(0.8, float(self.cfg.anti_stuck_recovery_timeout_seconds))
            self.recovery_progress_frames = 0
            return self._make_event(
                now,
                event_type="stuck",
                kind=self.kind,
                stage=self.stage,
                confidence=min(1.0, 0.78 + 0.07 * self.stage),
                stuck_seconds=max(0.0, now - self.suspect_since),
                progress=progress,
                scene_key=self.scene_key,
                side=self.side,
            )

        if self.state == "hard_reset":
            return None

        # Real combat, a death transition, a level clear or a reload are legitimate reasons not to
        # translate. Aim loops are handled separately below and require repeated identical actions.
        protected = context.terminal_active or context.reload_active or context.threats > 0
        physical_candidate = context.movement_intent and not protected
        physical_limit = max(0.5, float(self.cfg.anti_stuck_physical_confirm_seconds))
        logical_limit = max(0.8, float(self.cfg.anti_stuck_logical_confirm_seconds))
        idle_limit = max(1.5, float(self.cfg.anti_stuck_idle_confirm_seconds))
        progress_threshold = max(1e-5, float(self.cfg.anti_stuck_visual_progress_threshold))

        signature, same_count, same_duration = self._same_action_count(now)
        cycle_repeats = self._cycle_repeats(now)
        logical_kind = "none"
        logical_candidate = False
        if same_count >= max(4, int(self.cfg.anti_stuck_same_action_repeats)) and same_duration >= logical_limit:
            if context.pickup_active or signature.startswith("pickup"):
                logical_kind = "pickup_loop"
                logical_candidate = True
            elif context.aim_active or signature.startswith("aim"):
                logical_kind = "aim_loop"
                logical_candidate = True
            elif signature.startswith("scan") or signature.startswith("turn"):
                logical_kind = "spin_loop"
                logical_candidate = True
        if cycle_repeats >= max(2, int(self.cfg.anti_stuck_cycle_repeats)):
            logical_kind = "action_cycle"
            logical_candidate = True

        # A real reload can legitimately repeat the same aim/hold action for a few seconds. Do not
        # let the logical-loop detector interrupt it; physical blocking is already protected above.
        if context.reload_active:
            logical_kind = "none"
            logical_candidate = False

        idle_candidate = (
            not context.movement_intent
            and not context.combat_active
            and context.enemies <= 0
            and context.threats <= 0
            and progress < progress_threshold
        )

        active_kind = "none"
        threshold = physical_limit
        candidate = False
        if physical_candidate and progress < progress_threshold:
            active_kind = "physical_block"
            candidate = True
            threshold = physical_limit
        elif logical_candidate and progress < max(progress_threshold * 1.8, 0.012):
            active_kind = logical_kind
            candidate = True
            threshold = logical_limit
        elif idle_candidate:
            active_kind = "idle_stall"
            candidate = True
            threshold = idle_limit

        if not candidate:
            self.suspect_since = -1e9
            self.kind = "none"
            return None
        if self.suspect_since < -1e8 or self.kind != active_kind:
            self.suspect_since = now
            self.kind = active_kind
            return None
        duration = max(0.0, now - self.suspect_since)
        if duration < threshold:
            return None

        fallback_side = 1 if context.open_right >= context.open_left else -1
        side = self.memory.recommend_side(scene_key, fallback_side) if self.memory is not None else fallback_side
        self.state = "recovery"
        self.stage = 1
        self.scene_key = scene_key
        self.side = side
        self.recovery_started_at = now
        self.recovery_deadline = now + max(0.8, float(self.cfg.anti_stuck_recovery_timeout_seconds))
        self.recovery_progress_frames = 0
        confidence = self._confidence(duration, threshold, progress, progress_threshold)
        return self._make_event(
            now,
            event_type="stuck",
            kind=active_kind,
            stage=1,
            confidence=max(0.72, confidence),
            stuck_seconds=duration,
            progress=progress,
            scene_key=scene_key,
            side=side,
        )


class AntiStuckWatchdog:
    """Independent visual/action watchdog with persistent recovery memory."""

    def __init__(self, config: AppConfig, logger=None) -> None:
        self.config = config
        self.logger = logger
        self.window = GameWindow(config.window.title_contains)
        self.capture = CaptureManager(config.strategy.anti_stuck_capture_backend)
        self.memory = StuckMemory(
            config.strategy.anti_stuck_memory_path,
            config.strategy.anti_stuck_memory_max_scenes,
        )
        self.machine = AntiStuckStateMachine(config, self.memory)
        self._stop = threading.Event()
        self._armed = threading.Event()
        self._thread: threading.Thread | None = None
        self._events: queue.Queue[AntiStuckEvent] = queue.Queue(maxsize=12)
        self._lock = threading.RLock()
        self._context = AntiStuckContext()
        self._status = AntiStuckStatus()
        self._fps_ema = 0.0
        self._last_frame_at: float | None = None
        self._previous_gray: np.ndarray | None = None
        self._progress_ema = 0.0
        self._camera_motion_ema = 0.0
        self._raw_change_ema = 0.0
        self._last_diag_log = -1e9
        self.log_path = Path(config.strategy.anti_stuck_log_path)
        self.frame_dir = Path(config.strategy.anti_stuck_frame_dir)
        self._incident_frame: np.ndarray | None = None

    @staticmethod
    def _plan_signature(plan: ActionPlan) -> str:
        if plan.state == BrainState.PICKING_UP:
            return "pickup"
        if plan.state == BrainState.AIMING:
            return "aim"
        if plan.state == BrainState.EXPLORING and plan.mouse_dx:
            return "scan_right" if plan.mouse_dx > 0 else "scan_left"
        if plan.state == BrainState.RESTARTING:
            return "restart"
        keys = set(plan.hold_keys) | set(plan.combo_pulse_keys) | set(plan.key_taps) | {p.key for p in plan.key_pulses}
        if keys:
            return "move:" + "+".join(sorted(keys))
        if plan.left_click:
            return "attack"
        if plan.right_click:
            return "throw"
        if plan.mouse_dx or plan.mouse_dy:
            return "turn"
        return plan.state.value

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="AntiStuckWatchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._armed.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def set_armed(self, armed: bool) -> None:
        with self._lock:
            if armed:
                self.machine.reset()
                self._drain_events()
                self._previous_gray = None
                self._progress_ema = 0.0
                self._camera_motion_ema = 0.0
                self._raw_change_ema = 0.0
                self._armed.set()
            else:
                self._armed.clear()
                self.machine.reset()
                self._drain_events()
                self._previous_gray = None
                self._progress_ema = 0.0
                self._camera_motion_ema = 0.0
                self._raw_change_ema = 0.0
            self._status = AntiStuckStatus(armed=bool(armed))

    def acknowledge_terminal(self) -> None:
        with self._lock:
            self.machine.reset()
            self._drain_events()
            self._previous_gray = None
            self._progress_ema = 0.0
            self._camera_motion_ema = 0.0
            self._raw_change_ema = 0.0
            self._status.state = "normal"
            self._status.kind = "none"
            self._status.stage = 0

    def report_context(self, world: WorldState, plan: ActionPlan, executed: bool) -> None:
        translation = {
            self.config.controls.forward,
            self.config.controls.backward,
            self.config.controls.left,
            self.config.controls.right,
        }
        keys = set(plan.hold_keys) | set(plan.combo_pulse_keys) | set(plan.key_taps) | {p.key for p in plan.key_pulses}
        terminal = (
            world.transition_state in {"glitch", "classifying", "death", "complete"}
            or world.death_confidence >= float(self.config.vision.death_template_threshold)
            or world.level_complete_confidence >= float(self.config.vision.level_complete_template_threshold)
            or plan.state in {
                BrainState.RESTARTING, BrainState.LEVEL_COMPLETE,
                BrainState.CAMPAIGN, BrainState.HOTSWITCHING,
            }
        )
        context = AntiStuckContext(
            timestamp=float(world.timestamp),
            plan_state=plan.state.value,
            signature=self._plan_signature(plan),
            movement_intent=bool(executed and translation.intersection(keys)),
            combat_active=bool(world.enemies or world.threats or plan.state in {BrainState.ATTACKING, BrainState.DODGING}),
            terminal_active=terminal,
            pickup_active=plan.state == BrainState.PICKING_UP or "pickup" in plan.reason.lower(),
            aim_active=plan.state == BrainState.AIMING,
            reload_active=world.crosshair_state == "reloading" and world.crosshair_confidence >= 0.35,
            enemies=len(world.enemies),
            threats=len(world.threats),
            open_left=float(world.open_left_score),
            open_center=float(world.open_center_score),
            open_right=float(world.open_right_score),
            wall_ahead=float(world.wall_ahead_score),
            main_progress=float(world.forward_progress_score),
        )
        with self._lock:
            self._context = context

    def poll_event(self) -> AntiStuckEvent | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def status(self) -> AntiStuckStatus:
        with self._lock:
            return AntiStuckStatus(**asdict(self._status))

    def _drain_events(self) -> None:
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return

    @staticmethod
    def _small_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray = cv2.resize(gray, (192, 108), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    @staticmethod
    def _scene_key(gray: np.ndarray) -> str:
        tiny = cv2.resize(gray, (16, 9), interpolation=cv2.INTER_AREA)
        bits = tiny >= float(np.mean(tiny))
        packed = np.packbits(bits.reshape(-1).astype(np.uint8))
        return packed.tobytes().hex()

    def _visual_progress(self, gray: np.ndarray) -> tuple[float, float, float]:
        """Return (translation/parallax, camera motion, raw pixel change).

        A camera pan changes most pixels and was previously counted as successful recovery. We fit
        one global affine motion, then use residual parallax and affine scale change as evidence that
        the player actually translated through the 3-D scene.
        """
        previous = self._previous_gray
        self._previous_gray = gray.copy()
        if previous is None:
            return 1.0, 0.0, 1.0
        raw_change = float(np.mean(cv2.absdiff(gray, previous))) / 255.0
        translation_score = 0.0
        camera_motion = 0.0
        try:
            points = cv2.goodFeaturesToTrack(
                previous, maxCorners=180, qualityLevel=0.015, minDistance=6, blockSize=5
            )
            min_features = max(8, int(self.config.strategy.anti_stuck_translation_min_features))
            if points is not None and len(points) >= min_features:
                nxt, status, _err = cv2.calcOpticalFlowPyrLK(
                    previous, gray, points, None,
                    winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                )
                ok = status.reshape(-1) > 0
                src = points.reshape(-1, 2)[ok]
                dst = nxt.reshape(-1, 2)[ok]
                if len(src) >= min_features:
                    matrix, inliers = cv2.estimateAffinePartial2D(
                        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                        maxIters=600, confidence=0.98, refineIters=5,
                    )
                    if matrix is not None:
                        predicted = cv2.transform(src.reshape(1, -1, 2), matrix).reshape(-1, 2)
                        residual = np.linalg.norm(dst - predicted, axis=1)
                        median_residual = float(np.median(residual))
                        a, b = float(matrix[0, 0]), float(matrix[0, 1])
                        scale = (a * a + b * b) ** 0.5
                        angle = abs(float(np.degrees(np.arctan2(b, a))))
                        global_shift = float(np.hypot(matrix[0, 2], matrix[1, 2]))
                        residual_floor = float(self.config.strategy.anti_stuck_translation_residual_px)
                        parallax = max(0.0, median_residual - residual_floor) / 4.5
                        zoom = abs(scale - 1.0) * 18.0
                        translation_score = float(np.clip(max(parallax, zoom), 0.0, 1.0))
                        camera_motion = float(np.clip((global_shift + angle * 2.5) / 35.0, 0.0, 1.0))
        except Exception:
            translation_score = 0.0

        # Sparse white rooms can have too few trackable corners.  Remove global screen translation
        # with phase correlation, then measure only scale/perspective left in an affine ECC fit.
        # This keeps a mouse-only pan at zero while still recognising forward/backward movement.
        if translation_score < 0.01:
            try:
                prev32 = previous.astype(np.float32) / 255.0
                curr32 = gray.astype(np.float32) / 255.0
                shift, response = cv2.phaseCorrelate(prev32, curr32)
                global_shift = float(np.hypot(shift[0], shift[1]))
                camera_motion = max(camera_motion, float(np.clip(global_shift / 28.0, 0.0, 1.0)))
                align = np.float32([[1.0, 0.0, -float(shift[0])], [0.0, 1.0, -float(shift[1])]])
                aligned = cv2.warpAffine(
                    gray, align, (previous.shape[1], previous.shape[0]),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
                )
                warp = np.eye(2, 3, dtype=np.float32)
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
                correlation, warp = cv2.findTransformECC(
                    prev32, aligned.astype(np.float32) / 255.0, warp,
                    cv2.MOTION_AFFINE, criteria, None, 5,
                )
                singular = np.linalg.svd(warp[:, :2], compute_uv=False)
                if (
                    float(correlation) >= 0.55
                    and float(response) >= 0.02
                    and np.all(np.isfinite(singular))
                    and float(singular.min()) >= 0.75
                    and float(singular.max()) <= 1.25
                ):
                    scale_change = float(np.max(np.abs(singular - 1.0)))
                    translation_score = max(
                        translation_score,
                        float(np.clip(max(0.0, scale_change - 0.003) * 18.0, 0.0, 1.0)),
                    )
            except Exception:
                pass

        # Tiny raw changes are compression noise, never player translation.
        if raw_change < 0.002:
            translation_score = 0.0
        return translation_score, camera_motion, raw_change

    def _write_log(self, payload: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Anti-stuck log write failed: %s", exc)

    def _save_frame(self, event: AntiStuckEvent) -> None:
        if not bool(self.config.strategy.anti_stuck_save_frames) or self._incident_frame is None:
            return
        try:
            self.frame_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.frame_dir / f"{event.event_id}_{event.kind}_s{event.stage}.jpg"), self._incident_frame)
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Anti-stuck frame save failed: %s", exc)

    def _queue_event(self, event: AntiStuckEvent) -> None:
        event.capture_fps = float(self._fps_ema)
        try:
            self._events.put_nowait(event)
        except queue.Full:
            try:
                self._events.get_nowait()
            except queue.Empty:
                pass
            self._events.put_nowait(event)
        self._save_frame(event)
        self._write_log({"type": event.event_type, **asdict(event)})
        if self.logger is not None:
            if event.event_type == "recovered":
                self.logger.info("Anti-stuck recovered %s at stage %d", event.kind, event.stage)
            else:
                self.logger.warning(
                    "Anti-stuck detected %s stage %d (%.1fs, progress %.4f)",
                    event.kind, event.stage, event.stuck_seconds, event.progress_score,
                )

    def _run(self) -> None:
        target_fps = max(6.0, min(30.0, float(self.config.strategy.anti_stuck_target_fps)))
        target_dt = 1.0 / target_fps
        failure_log_at = -1e9
        while not self._stop.is_set():
            if not self._armed.is_set():
                self._stop.wait(0.08)
                continue
            started = time.perf_counter()
            try:
                info = self.window.info(client_area=self.config.window.capture_client_area)
                if info is None:
                    info = self.window.find()
                if info is None or (self.config.window.require_foreground and not self.window.is_foreground()):
                    frame = None
                else:
                    frame = self.capture.grab(info.rect)
            except Exception as exc:
                frame = None
                if started - failure_log_at > 2.0:
                    failure_log_at = started
                    self._write_log({"type": "capture_error", "timestamp": time.time(), "message": str(exc)})
            if frame is not None and frame.size:
                now = time.perf_counter()
                if self._last_frame_at is not None:
                    instant = 1.0 / max(1e-4, now - self._last_frame_at)
                    self._fps_ema = instant if self._fps_ema <= 0 else self._fps_ema * 0.88 + instant * 0.12
                self._last_frame_at = now
                gray = self._small_gray(frame)
                raw_progress, camera_motion, raw_change = self._visual_progress(gray)
                self._progress_ema = raw_progress if self._progress_ema <= 0 else self._progress_ema * 0.72 + raw_progress * 0.28
                self._camera_motion_ema = camera_motion if self._camera_motion_ema <= 0 else self._camera_motion_ema * 0.75 + camera_motion * 0.25
                self._raw_change_ema = raw_change if self._raw_change_ema <= 0 else self._raw_change_ema * 0.75 + raw_change * 0.25
                scene_key = self._scene_key(gray)
                with self._lock:
                    context = AntiStuckContext(**asdict(self._context))
                    before = self.machine.state
                    event = self.machine.update(
                        progress=self._progress_ema,
                        scene_key=scene_key,
                        now=now,
                        context=context,
                    )
                    after = self.machine.state
                    stuck_seconds = 0.0
                    if self.machine.suspect_since > -1e8:
                        stuck_seconds = max(0.0, now - self.machine.suspect_since)
                    self._status = AntiStuckStatus(
                        state=after,
                        kind=self.machine.kind,
                        stage=self.machine.stage,
                        confidence=(event.confidence if event is not None else 0.0),
                        stuck_seconds=stuck_seconds,
                        progress_score=self._progress_ema,
                        capture_fps=self._fps_ema,
                        armed=True,
                        last_event_id=self._status.last_event_id,
                        recovery_count=self.memory.total_events,
                    )
                    if event is not None:
                        self._status.last_event_id = event.event_id
                        self._incident_frame = frame.copy()
                if before != after:
                    self._write_log({
                        "type": "state_transition",
                        "timestamp": time.time(),
                        "perf_timestamp": now,
                        "state_before": before,
                        "state_after": after,
                        "kind": self.machine.kind,
                        "stage": self.machine.stage,
                        "translation_progress": self._progress_ema,
                        "camera_motion": self._camera_motion_ema,
                        "raw_change": self._raw_change_ema,
                        "capture_fps": self._fps_ema,
                        "signature": context.signature,
                    })
                elif after != "normal" and now - self._last_diag_log >= 0.5:
                    self._last_diag_log = now
                    self._write_log({
                        "type": "active_sample",
                        "timestamp": time.time(),
                        "state": after,
                        "kind": self.machine.kind,
                        "stage": self.machine.stage,
                        "translation_progress": self._progress_ema,
                        "camera_motion": self._camera_motion_ema,
                        "raw_change": self._raw_change_ema,
                        "capture_fps": self._fps_ema,
                        "signature": context.signature,
                    })
                if event is not None:
                    self._queue_event(event)
            elapsed = time.perf_counter() - started
            if elapsed < target_dt:
                self._stop.wait(target_dt - elapsed)
        self.memory.save()
        self.capture.close()


def build_recovery_plan(event: AntiStuckEvent, config: AppConfig) -> ActionPlan:
    """Deterministic multi-stage recovery used by the engine after a watchdog event."""

    side_key = config.controls.right if event.recommended_side >= 0 else config.controls.left
    direction_name = "right" if event.recommended_side >= 0 else "left"
    stage = max(1, int(event.stage))
    cfg = config.strategy
    if event.hard_reset:
        return ActionPlan(
            BrainState.RESTARTING,
            f"ANTI-STUCK hard reset after {event.stuck_seconds:.1f}s ({event.kind}); timer preserved",
            key_pulses=[KeyPulse(config.controls.restart, max(1000, int(cfg.anti_stuck_hard_reset_hold_ms)))],
            sleep_after_ms=max(300, int(cfg.restart_wait_ms)),
        )
    if stage == 1:
        return ActionPlan(
            BrainState.RECOVERING,
            f"ANTI-STUCK R1 {event.kind}: back+{direction_name}, small turn",
            mouse_dx=(1 if event.recommended_side >= 0 else -1) * int(cfg.anti_stuck_stage1_turn_px),
            combo_pulse_keys=[config.controls.backward, side_key],
            combo_pulse_ms=max(250, int(cfg.anti_stuck_stage1_move_ms)),
            sleep_after_ms=80,
        )
    if stage == 2:
        return ActionPlan(
            BrainState.RECOVERING,
            f"ANTI-STUCK R2 {event.kind}: rotate and enter alternate sector",
            mouse_dx=(1 if event.recommended_side >= 0 else -1) * int(cfg.anti_stuck_stage2_turn_px),
            combo_pulse_keys=[side_key, config.controls.forward],
            combo_pulse_ms=max(450, int(cfg.anti_stuck_stage2_move_ms)),
            sleep_after_ms=100,
        )
    return ActionPlan(
        BrainState.RECOVERING,
        f"ANTI-STUCK R3 {event.kind}: reverse diagonal + jump + hard turn",
        mouse_dx=(1 if event.recommended_side >= 0 else -1) * int(cfg.anti_stuck_stage3_turn_px),
        combo_pulse_keys=[config.controls.backward, side_key, config.controls.jump],
        combo_pulse_ms=max(650, int(cfg.anti_stuck_stage3_move_ms)),
        sleep_after_ms=120,
    )
