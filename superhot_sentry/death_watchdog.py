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
from .windowing import GameWindow


@dataclass(slots=True)
class DeathWatchdogEvent:
    event_id: str
    emitted_at_epoch: float
    observed_at_perf: float
    confidence: float
    peak_score: float
    active_duration_ms: int
    active_samples: int
    capture_fps: float
    source: str = "crt_watchdog"


@dataclass(slots=True)
class DeathWatchdogStatus:
    state: str = "idle"
    score: float = 0.0
    peak_score: float = 0.0
    capture_fps: float = 0.0
    armed: bool = False
    last_event_id: str = ""


class CrtGlitchDetector:
    """Small stateless detector suitable for a dedicated high-frequency thread."""

    @staticmethod
    def _count_true_runs(values: np.ndarray, minimum_length: int = 3) -> int:
        values = np.asarray(values, dtype=bool).ravel()
        runs = 0
        index = 0
        while index < values.size:
            if not values[index]:
                index += 1
                continue
            end = index + 1
            while end < values.size and values[end]:
                end += 1
            if end - index >= minimum_length:
                runs += 1
            index = end
        return runs

    @classmethod
    def score(cls, frame: np.ndarray | None) -> float:
        if frame is None or frame.size == 0:
            return 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        crop = gray[int(h * 0.05):int(h * 0.95), int(w * 0.08):int(w * 0.92)]
        if crop.size == 0:
            return 0.0
        # 720 px is enough for the broad scan-line structure and keeps 30 FPS inexpensive.
        if crop.shape[1] > 720:
            ratio = 720.0 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        white = crop >= 220
        dark = crop <= 40
        row_white = white.mean(axis=1)
        strong_rows = row_white >= 0.45
        runs = cls._count_true_runs(strong_rows, minimum_length=max(2, crop.shape[0] // 360))
        gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
        horizontal_edge_ratio = float(np.mean(np.abs(gy))) / max(1e-6, float(np.mean(np.abs(gx))))

        clip = lambda value: float(max(0.0, min(1.0, value)))
        features = (
            clip((float(white.mean()) - 0.28) / 0.25),
            clip((float(dark.mean()) - 0.10) / 0.25),
            clip((float(np.mean(strong_rows)) - 0.12) / 0.45),
            clip((float(runs) - 3.0) / 7.0),
            clip((float(row_white.std()) - 0.15) / 0.16),
            clip((horizontal_edge_ratio - 1.0) / 0.70),
        )
        weights = (0.18, 0.20, 0.22, 0.18, 0.14, 0.08)
        return float(sum(weight * value for weight, value in zip(weights, features)))


class DeathWatchdogStateMachine:
    """IDLE -> ACTIVE -> PENDING -> LATCHED state machine independent of the AI loop."""

    def __init__(self, config: AppConfig) -> None:
        cfg = config.vision
        self.threshold = float(cfg.death_watchdog_threshold)
        self.strong_threshold = float(cfg.death_watchdog_strong_threshold)
        self.continue_threshold = float(cfg.death_watchdog_continue_threshold)
        self.clear_threshold = float(cfg.death_watchdog_clear_threshold)
        self.confirm_hits = max(1, int(cfg.death_watchdog_confirm_hits))
        self.confirm_window = max(self.confirm_hits, int(cfg.death_watchdog_confirm_window))
        self.clear_frames_required = max(1, int(cfg.death_watchdog_clear_frames))
        self.rearm_frames_required = max(1, int(cfg.death_watchdog_rearm_frames))
        self.minimum_active_seconds = max(0.05, int(cfg.death_watchdog_min_active_ms) / 1000.0)
        self.post_clear_delay_seconds = max(0.0, int(cfg.death_watchdog_post_clear_delay_ms) / 1000.0)
        self.cooldown_seconds = max(0.1, int(cfg.death_watchdog_cooldown_ms) / 1000.0)
        self.hit_window: deque[bool] = deque(maxlen=self.confirm_window)
        self.reset()

    def reset(self) -> None:
        self.state = "idle"
        self.hit_window.clear()
        self.started_at = -1e9
        self.last_glitch_at = -1e9
        self.pending_until = -1e9
        self.cooldown_until = -1e9
        self.peak_score = 0.0
        self.active_samples = 0
        self.clear_frames = 0
        self.normal_frames = 0

    def latch_external(self, now: float) -> None:
        self.state = "latched"
        self.cooldown_until = float(now) + self.cooldown_seconds
        self.normal_frames = 0
        self.clear_frames = 0
        self.hit_window.clear()

    def _begin_active(self, score: float, now: float) -> None:
        self.state = "active"
        self.started_at = float(now)
        self.last_glitch_at = float(now)
        self.peak_score = float(score)
        self.active_samples = 1
        self.clear_frames = 0
        self.normal_frames = 0

    def update(self, score: float, now: float, completion_veto: bool = False) -> DeathWatchdogEvent | None:
        score = float(max(0.0, min(1.0, score)))
        now = float(now)

        if self.state == "idle":
            self.hit_window.append(score >= self.threshold)
            if score >= self.strong_threshold or sum(self.hit_window) >= self.confirm_hits:
                self._begin_active(score, now)
            return None

        if self.state == "active":
            if score >= self.continue_threshold:
                self.last_glitch_at = now
                self.peak_score = max(self.peak_score, score)
                self.active_samples += 1
                self.clear_frames = 0
                return None
            self.clear_frames += 1
            if self.clear_frames < self.clear_frames_required:
                return None
            active_duration = max(0.0, self.last_glitch_at - self.started_at)
            # A single bright flash or one compressed frame is not a death transition.
            if active_duration < self.minimum_active_seconds or self.active_samples < 2:
                self.latch_external(now)
                return None
            self.state = "pending"
            self.pending_until = now + self.post_clear_delay_seconds
            return None

        if self.state == "pending":
            # A fragmented CRT sequence may briefly dip below the clear threshold. Merge it.
            if score >= self.continue_threshold:
                self.state = "active"
                self.last_glitch_at = now
                self.peak_score = max(self.peak_score, score)
                self.active_samples += 1
                self.clear_frames = 0
                return None
            if completion_veto:
                self.latch_external(now)
                return None
            if now < self.pending_until:
                return None
            duration_ms = int(round(max(0.0, self.last_glitch_at - self.started_at) * 1000.0))
            confidence = max(0.995, min(1.0, 0.97 + self.peak_score * 0.03))
            event = DeathWatchdogEvent(
                event_id=uuid.uuid4().hex[:12],
                emitted_at_epoch=time.time(),
                observed_at_perf=now,
                confidence=confidence,
                peak_score=self.peak_score,
                active_duration_ms=duration_ms,
                active_samples=self.active_samples,
                capture_fps=0.0,
            )
            self.state = "latched"
            self.cooldown_until = now + self.cooldown_seconds
            self.normal_frames = 0
            return event

        # LATCHED: one event per CRT. Rearm only after a stable normal scene.
        if score < self.clear_threshold:
            self.normal_frames += 1
        else:
            self.normal_frames = 0
        if now >= self.cooldown_until and self.normal_frames >= self.rearm_frames_required:
            self.reset()
        return None


class DeathWatchdog:
    """Independent 30 FPS screen watcher that publishes confirmed death events."""

    def __init__(self, config: AppConfig, logger=None) -> None:
        self.config = config
        self.logger = logger
        # The capture object is created and used only by this thread. This avoids sharing DXCam/MSS
        # handles with the slow AI thread and makes the watchdog genuinely independent.
        self.window = GameWindow(config.window.title_contains)
        self.capture = CaptureManager(config.vision.death_watchdog_capture_backend)
        self.detector = CrtGlitchDetector()
        self.machine = DeathWatchdogStateMachine(config)
        self._stop = threading.Event()
        self._armed = threading.Event()
        self._thread: threading.Thread | None = None
        self._events: queue.Queue[DeathWatchdogEvent] = queue.Queue(maxsize=8)
        self._lock = threading.RLock()
        self._completion_veto_until = -1e9
        self._status = DeathWatchdogStatus()
        self._fps_ema = 0.0
        self._last_frame_at: float | None = None
        self._last_diag_log = -1e9
        self._peak_frame: np.ndarray | None = None
        self._clear_frame: np.ndarray | None = None
        self.log_path = Path(config.vision.death_watchdog_log_path)
        self.frame_dir = Path(config.vision.death_watchdog_frame_dir)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="DeathWatchdog", daemon=True)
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
                self._peak_frame = None
                self._clear_frame = None
                self._armed.set()
            else:
                self._armed.clear()
                self.machine.reset()
                self._drain_events()
                self._peak_frame = None
                self._clear_frame = None
            self._status.armed = bool(armed)
            self._status.state = self.machine.state

    def note_explicit_completion(self, ttl_seconds: float = 4.2) -> None:
        with self._lock:
            self._completion_veto_until = max(
                self._completion_veto_until,
                time.perf_counter() + max(0.25, float(ttl_seconds)),
            )

    def acknowledge_terminal(self) -> None:
        with self._lock:
            self.machine.latch_external(time.perf_counter())
            self._drain_events()
            self._status.state = self.machine.state

    def poll_event(self) -> DeathWatchdogEvent | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def status(self) -> DeathWatchdogStatus:
        with self._lock:
            return DeathWatchdogStatus(**asdict(self._status))

    def _drain_events(self) -> None:
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return

    def _write_log(self, payload: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Death watchdog log write failed: %s", exc)

    def _save_event_frames(self, event: DeathWatchdogEvent) -> None:
        if not bool(self.config.vision.death_watchdog_save_frames):
            return
        try:
            self.frame_dir.mkdir(parents=True, exist_ok=True)
            if self._peak_frame is not None:
                cv2.imwrite(str(self.frame_dir / f"{event.event_id}_crt_peak.jpg"), self._peak_frame)
            if self._clear_frame is not None:
                cv2.imwrite(str(self.frame_dir / f"{event.event_id}_post_clear.jpg"), self._clear_frame)
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Death watchdog frame save failed: %s", exc)

    def _queue_event(self, event: DeathWatchdogEvent) -> None:
        event.capture_fps = float(self._fps_ema)
        try:
            self._events.put_nowait(event)
        except queue.Full:
            try:
                self._events.get_nowait()
            except queue.Empty:
                pass
            self._events.put_nowait(event)
        self._save_event_frames(event)
        self._write_log({
            "type": "death_confirmed",
            **asdict(event),
            "state": self.machine.state,
        })
        if self.logger is not None:
            self.logger.warning(
                "Death watchdog confirmed %s: peak %.3f, %d ms, %.1f FPS",
                event.event_id, event.peak_score, event.active_duration_ms, event.capture_fps,
            )

    def _run(self) -> None:
        target_fps = max(8.0, min(60.0, float(self.config.vision.death_watchdog_target_fps)))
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
                if info is None:
                    frame = None
                elif self.config.window.require_foreground and not self.window.is_foreground():
                    frame = None
                else:
                    frame = self.capture.grab(info.rect)
            except Exception as exc:
                frame = None
                if started - failure_log_at > 2.0:
                    failure_log_at = started
                    self._write_log({
                        "type": "capture_error",
                        "timestamp": time.time(),
                        "message": str(exc),
                    })
            if frame is not None and frame.size:
                now = time.perf_counter()
                if self._last_frame_at is not None:
                    instant = 1.0 / max(1e-4, now - self._last_frame_at)
                    self._fps_ema = instant if self._fps_ema <= 0 else self._fps_ema * 0.88 + instant * 0.12
                self._last_frame_at = now
                score = self.detector.score(frame)
                with self._lock:
                    before = self.machine.state
                    completion_veto = now <= self._completion_veto_until
                    previous_peak = self.machine.peak_score
                    event = self.machine.update(score, now, completion_veto=completion_veto)
                    after = self.machine.state
                    if after == "active" and (self._peak_frame is None or score >= previous_peak):
                        self._peak_frame = frame.copy()
                    if before in {"active", "pending"} and after in {"pending", "latched"}:
                        self._clear_frame = frame.copy()
                    self._status = DeathWatchdogStatus(
                        state=after,
                        score=score,
                        peak_score=self.machine.peak_score,
                        capture_fps=self._fps_ema,
                        armed=True,
                        last_event_id=self._status.last_event_id,
                    )
                    if event is not None:
                        self._status.last_event_id = event.event_id
                if before != after:
                    self._write_log({
                        "type": "state_transition",
                        "timestamp": time.time(),
                        "perf_timestamp": now,
                        "capture_fps": self._fps_ema,
                        "crt_score": score,
                        "peak_score": self.machine.peak_score,
                        "state_before": before,
                        "state_after": after,
                        "completion_veto": completion_veto,
                    })
                elif after != "idle" and now - self._last_diag_log >= 0.50:
                    self._last_diag_log = now
                    self._write_log({
                        "type": "active_sample",
                        "timestamp": time.time(),
                        "perf_timestamp": now,
                        "capture_fps": self._fps_ema,
                        "crt_score": score,
                        "peak_score": self.machine.peak_score,
                        "state": after,
                        "completion_veto": completion_veto,
                    })
                if event is not None:
                    self._queue_event(event)
                    self._peak_frame = None
                    self._clear_frame = None
            elapsed = time.perf_counter() - started
            if elapsed < target_dt:
                self._stop.wait(target_dt - elapsed)
        self.capture.close()
