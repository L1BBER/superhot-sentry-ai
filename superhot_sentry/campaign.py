from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AppConfig
from .models import ActionPlan, BrainState, KeyPulse, WorldState


class CampaignPhase(str, Enum):
    UNKNOWN = "unknown"
    COMBAT = "combat"
    LEVEL_INTRO = "level_intro"
    HOTSWITCH_TUTORIAL = "hotswitch_tutorial"
    HOTSWITCH_COMBAT = "hotswitch_combat"
    CHAT = "chat"
    PASSWORD_INPUT = "password_input"
    SYSTEM_MENU = "system_menu"
    FORCED_QUIT = "forced_quit"
    RELAUNCH_REQUIRED = "relaunch_required"
    JAIL_SEQUENCE = "jail_sequence"
    CORE_APPROACH = "core_approach"
    CORE_UPLOAD = "core_upload"
    CORE_COMBAT = "core_combat"
    CORE_GAZE = "core_gaze"
    FINAL_BODY = "final_body"
    LEVEL_TRANSITION = "level_transition"


@dataclass(slots=True)
class CampaignSnapshot:
    phase: CampaignPhase = CampaignPhase.UNKNOWN
    confidence: float = 0.0
    level_id: str = "unknown"
    text: str = ""
    text_confidence: float = 0.0
    terminal_score: float = 0.0
    core_score: float = 0.0
    core_center_x: float = 0.0
    core_center_y: float = 0.0
    upload_progress: int = -1
    hotswitch_unlocked: bool = False
    relaunch_pending: bool = False
    core_cycles: int = 0
    final_sequence_started: bool = False
    updated_at: float = 0.0


class _CampaignOCR:
    """Low-frequency non-blocking OCR for campaign/system screens.

    The combat loop never waits for Tesseract.  Missing OCR is safe: geometric/core and existing
    combat detectors continue to work, while text-only campaign automation remains conservative.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.available = False
        self.status = "campaign OCR disabled"
        self._pytesseract = None
        self._output = None
        self._language = "eng"
        self._tessdata_dir: Path | None = None
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._last_run = -1e9
        self._text = ""
        self._confidence = 0.0
        self._updated_at = -1e9
        self._initialize()

    def _initialize(self) -> None:
        if not bool(self.config.campaign.ocr_enabled):
            return
        try:
            import pytesseract
            from pytesseract import Output
        except Exception:
            self.status = "pytesseract unavailable"
            return
        candidates = [
            self.config.vision.tesseract_path.strip(),
            shutil.which("tesseract") or "",
            os.path.expandvars(r"%ProgramFiles%\Tesseract-OCR\tesseract.exe"),
            os.path.expandvars(r"%LocalAppData%\Programs\Tesseract-OCR\tesseract.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Tesseract-OCR\tesseract.exe"),
        ]
        executable = next((p for p in candidates if p and Path(p).exists()), "")
        if not executable:
            self.status = "Tesseract not found"
            return
        pytesseract.pytesseract.tesseract_cmd = executable
        requested = [str(v).strip() for v in self.config.campaign.ocr_languages if str(v).strip()]
        bundled = Path(self.config.campaign.ocr_tessdata_dir)
        if not bundled.is_absolute():
            bundled = Path.cwd() / bundled
        bundled_languages = [lang for lang in requested if (bundled / f"{lang}.traineddata").exists()]
        if bundled_languages:
            self._language = "+".join(bundled_languages)
            self._tessdata_dir = bundled
        else:
            try:
                installed = set(pytesseract.get_languages(config=""))
            except Exception:
                installed = {"eng"}
            available = [lang for lang in requested if lang in installed]
            self._language = "+".join(available or (["eng"] if "eng" in installed else list(installed)[:1]))
        self._pytesseract = pytesseract
        self._output = Output
        self.available = True
        source = f" bundled {self._tessdata_dir}" if self._tessdata_dir is not None else ""
        self.status = f"campaign OCR ready: {Path(executable).name} [{self._language}]{source}"

    @staticmethod
    def _normalize(text: str) -> str:
        text = str(text or "").upper().replace("\n", " ")
        text = re.sub(r"[^A-ZА-ЯЁІЇЄ0-9%._ -]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _prepare(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        # Campaign text is usually large, high-contrast terminal text.  Downscaling huge frames
        # keeps OCR bounded and avoids starving the combat workers.
        scale = min(1.4, max(0.55, 1280.0 / max(1, gray.shape[1])))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return clahe

    def _process(self, frame: np.ndarray, timestamp: float) -> None:
        try:
            prepared = self._prepare(frame)
            tessdata_cfg = (
                f'--tessdata-dir "{self._tessdata_dir}" ' if self._tessdata_dir is not None else ""
            )
            data = self._pytesseract.image_to_data(
                prepared,
                lang=self._language,
                output_type=self._output.DICT,
                config=tessdata_cfg + "--psm 11",
                timeout=max(0.6, float(self.config.campaign.ocr_timeout_seconds)),
            )
            words: list[str] = []
            confidences: list[float] = []
            for raw, conf in zip(data.get("text", []), data.get("conf", [])):
                word = self._normalize(str(raw))
                try:
                    score = float(conf)
                except (TypeError, ValueError):
                    continue
                if not word or score < 12:
                    continue
                words.append(word)
                confidences.append(max(0.0, min(100.0, score)))
            text = self._normalize(" ".join(words))
            confidence = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
        except Exception as exc:
            text = ""
            confidence = 0.0
            with self._lock:
                self.status = f"campaign OCR error: {exc}"
        with self._lock:
            self._text = text
            self._confidence = float(confidence)
            self._updated_at = float(timestamp)

    def read(self, frame: np.ndarray, timestamp: float) -> tuple[str, float, float]:
        with self._lock:
            current = (self._text, self._confidence, self._updated_at)
            if not self.available:
                return current
            interval = max(120, int(self.config.campaign.ocr_interval_ms)) / 1000.0
            if timestamp - self._last_run < interval:
                return current
            if self._worker is not None and self._worker.is_alive():
                return current
            self._last_run = timestamp
            worker = threading.Thread(
                target=self._process,
                args=(frame.copy(), float(timestamp)),
                name="SHSentryCampaignOCR",
                daemon=True,
            )
            self._worker = worker
        worker.start()
        return current

    def inject_for_test(self, text: str, confidence: float = 1.0, timestamp: float | None = None) -> None:
        with self._lock:
            self._text = self._normalize(text)
            self._confidence = float(confidence)
            self._updated_at = time.perf_counter() if timestamp is None else float(timestamp)


class CampaignStateMachine:
    """Detect and automate the non-combat layers of the original SUPERHOT campaign."""

    LEVEL_RE = re.compile(r"\b(\d{2}[A-Z]{3,12})\b")
    PERCENT_RE = re.compile(r"\b(100|[1-9]?\d)\s*%")

    def __init__(self, config: AppConfig, logger=None) -> None:
        self.config = config
        self.log = logger
        self.path = Path(config.campaign.state_path)
        self.event_log_path = Path(config.campaign.log_path)
        self.ocr = _CampaignOCR(config)
        self.snapshot = CampaignSnapshot(updated_at=time.perf_counter())
        self._candidate = CampaignPhase.UNKNOWN
        self._candidate_hits = 0
        self._last_phase_change = -1e9
        self._last_action_at = -1e9
        self._chat_keystrokes = 0
        self._forced_quit_sent = False
        self._relaunch_started_at = -1e9
        self._window_was_missing = False
        self._last_core_upload = -1
        self._load()

    def _write_log(self, event: str, **extra: Any) -> None:
        payload = {
            "epoch": time.time(),
            "event": str(event),
            "phase": self.snapshot.phase.value,
            "level_id": self.snapshot.level_id,
            "confidence": self.snapshot.confidence,
            **extra,
        }
        try:
            self.event_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.snapshot.level_id = str(raw.get("level_id", "unknown"))
        self.snapshot.hotswitch_unlocked = bool(raw.get("hotswitch_unlocked", False))
        self.snapshot.relaunch_pending = bool(raw.get("relaunch_pending", False))
        self.snapshot.core_cycles = int(raw.get("core_cycles", 0) or 0)
        self.snapshot.final_sequence_started = bool(raw.get("final_sequence_started", False))
        try:
            self.snapshot.phase = CampaignPhase(str(raw.get("phase", CampaignPhase.UNKNOWN.value)))
        except Exception:
            self.snapshot.phase = CampaignPhase.UNKNOWN

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self.snapshot)
        payload["phase"] = self.snapshot.phase.value
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temp.replace(self.path)
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except Exception:
                pass

    @staticmethod
    def _terminal_score(frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        dark = float(np.mean(small < 48))
        bright = float(np.mean(small > 185))
        edges = cv2.Canny(small, 45, 110)
        edge_fraction = float(np.mean(edges > 0))
        # DOS/chat screens are mostly dark with sparse bright glyphs and many short edges.
        score = 0.56 * min(1.0, dark / 0.62) + 0.24 * min(1.0, bright / 0.10) + 0.20 * min(1.0, edge_fraction / 0.12)
        if bright > 0.68:  # white gameplay arena
            score *= 0.22
        return float(max(0.0, min(1.0, score)))

    @staticmethod
    def _core_geometry(frame: np.ndarray) -> tuple[float, tuple[float, float]]:
        if frame.size == 0:
            return 0.0, (0.0, 0.0)
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        a = cv2.inRange(hsv, (0, 90, 60), (14, 255, 255))
        b = cv2.inRange(hsv, (164, 90, 60), (179, 255, 255))
        red = cv2.bitwise_or(a, b)
        x1, x2 = int(w * 0.18), int(w * 0.82)
        y1, y2 = int(h * 0.10), int(h * 0.90)
        crop = red[y1:y2, x1:x2]
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_score = 0.0
        best_center = (w / 2.0, h / 2.0)
        frame_area = float(w * h)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < frame_area * 0.0012:
                continue
            perimeter = max(1.0, float(cv2.arcLength(contour, True)))
            approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
            bx, by, bw, bh = cv2.boundingRect(contour)
            if bw < 8 or bh < 8:
                continue
            fill = area / max(1.0, float(bw * bh))
            vertices = len(approx)
            triangular = 1.0 if vertices == 3 else 0.76 if vertices == 4 else 0.42 if vertices <= 6 else 0.0
            cx = x1 + bx + bw / 2.0
            cy = y1 + by + bh / 2.0
            center_distance = ((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) ** 0.5 / max(1.0, (w * w + h * h) ** 0.5)
            centered = max(0.0, 1.0 - center_distance / 0.42)
            size = min(1.0, area / max(1.0, frame_area * 0.055))
            score = 0.42 * triangular + 0.22 * min(1.0, fill / 0.62) + 0.21 * centered + 0.15 * size
            if score > best_score:
                best_score = score
                best_center = (float(cx), float(cy))
        return float(max(0.0, min(1.0, best_score))), best_center

    @staticmethod
    def _contains(text: str, *phrases: str) -> bool:
        return any(phrase in text for phrase in phrases)

    def _level_from_text(self, text: str) -> str:
        match = self.LEVEL_RE.search(text)
        if not match:
            return self.snapshot.level_id
        value = match.group(1)
        # Avoid treating random OCR fragments as a level label.
        return value if value[:2].isdigit() else self.snapshot.level_id

    def _classify(self, text: str, text_conf: float, terminal: float, core: float, world: WorldState) -> tuple[CampaignPhase, float, int]:
        upload = -1
        match = self.PERCENT_RE.search(text)
        if match:
            upload = int(match.group(1))

        explicit = max(float(text_conf), 0.76)
        upload_text = self._contains(
            text,
            "UPLOADING", "UPLOAD", "ЗАВАНТАЖ", "ЗАВАНТАЖЕН", "ЗАГРУЗ", "ЗАГРУЖЕН",
        )
        core_context = (
            self.snapshot.level_id == "32CORE"
            or self.snapshot.phase in {
                CampaignPhase.CORE_APPROACH, CampaignPhase.CORE_UPLOAD,
                CampaignPhase.CORE_COMBAT, CampaignPhase.CORE_GAZE,
            }
            or core >= 0.38
        )
        if upload >= 100 and (upload_text or core_context):
            return CampaignPhase.CORE_GAZE, min(1.0, explicit + 0.12), upload
        if upload_text or (upload >= 0 and core_context):
            return CampaignPhase.CORE_UPLOAD, min(1.0, explicit + 0.10), upload
        if self._contains(
            text,
            "TAKE THE CORE", "HOTSWITCH INTO THE CORE", "I WILL HOTSWITCH",
            "В ЯДРО", "ПЕРЕКЛЮЧИСЬ В ЯДРО", "ВОЙДИ В ЯДРО", "ЯДРО",
        ) and core >= 0.38:
            return CampaignPhase.CORE_APPROACH, min(1.0, explicit + 0.08), upload
        if self._contains(
            text,
            "LEAVE THIS BODY", "LEAVE THE BODY", "ПОКИНЬ ЦЕ ТІЛО",
            "ПОКИНЬ ТЕЛО", "ПОКИНЬ ЭТО ТЕЛО", "ОСТАВЬ ЭТО ТЕЛО",
        ):
            return CampaignPhase.HOTSWITCH_TUTORIAL, min(1.0, explicit + 0.12), upload
        if self._contains(
            text,
            "ACCESS DENIED", "THEY DRAGGED YOU OUT", "DRAGGED YOU OUT",
            "ДОСТУП ЗАПРЕЩЕН", "ТЕБЯ ВЫБРОСИЛИ", "ТЕБЯ ВИТЯГЛИ",
        ):
            return CampaignPhase.CORE_COMBAT, min(1.0, explicit + 0.08), upload
        if self._contains(
            text,
            "MIND IS SOFTWARE", "BODIES ARE DISPOSABLE", "SYSTEM WILL SET YOU FREE",
            "РАЗУМ ЭТО ПРОГРАММА", "ТЕЛА РАСХОДНЫЙ МАТЕРИАЛ",
            "СИСТЕМА ОСВОБОДИТ ТЕБЯ", "РОЗУМ ЦЕ ПРОГРАМА",
        ):
            return CampaignPhase.JAIL_SEQUENCE, explicit, upload
        if self._contains(
            text,
            "FREE YOUR MIND", "SHOOT YOURSELF", "PHYSICAL BODY", "ONE OF US",
            "ОСВОБОДИ СВОЙ РАЗУМ", "ЗАСТРЕЛИСЬ", "ФИЗИЧЕСКОЕ ТЕЛО",
            "ОДИН ИЗ НАС", "ЗВІЛЬНИ СВІЙ РОЗУМ", "ФІЗИЧНЕ ТІЛО",
        ):
            return CampaignPhase.FINAL_BODY, explicit, upload
        if self._contains(
            text,
            "QUIT THE GAME", "CLOSE THE GAME", "EXIT THE GAME", "YOU ARE FORCED", "DO NOT PLAY",
            "ЗАКРОЙ ИГРУ", "ВЫЙДИ ИЗ ИГРЫ", "НЕ ИГРАЙ", "ЗАКРИЙ ГРУ", "ВИЙДИ З ГРИ",
        ) and terminal >= 0.52:
            return CampaignPhase.FORCED_QUIT, explicit, upload
        if self._contains(
            text,
            "PASSWORD", "ENTER PASSWORD", "ACCESS CODE", "PASSCODE",
            "ПАРОЛЬ", "ВВЕДИ ПАРОЛЬ", "КОД ДОСТУПА", "ВВЕДІТЬ ПАРОЛЬ",
        ):
            return CampaignPhase.PASSWORD_INPUT, explicit, upload
        if self._contains(
            text,
            "PRESS ENTER", "SEND MESSAGE", "MESSAGE", "CHAT", "FRIEND",
            "НАЖМИ ENTER", "ОТПРАВИТЬ СООБЩЕНИЕ", "СООБЩЕНИЕ", "ЧАТ", "ДРУГ",
            "НАТИСНИ ENTER", "НАДІСЛАТИ ПОВІДОМЛЕННЯ", "ПОВІДОМЛЕННЯ",
        ) and terminal >= 0.45:
            return CampaignPhase.CHAT, max(0.60, text_conf), upload
        if self._contains(
            text,
            "HAND OVER THE CONTROL", "CLICK TO CONTINUE", "PRESS ANY KEY", "CONTINUE",
            "ПЕРЕДАЙ УПРАВЛЕНИЕ", "НАЖМИ ЛЮБУЮ КЛАВИШУ", "ПРОДОЛЖИТЬ",
            "ПЕРЕДАЙ КЕРУВАННЯ", "НАТИСНИ БУДЬ ЯКУ КЛАВІШУ", "ПРОДОВЖИТИ",
        ) and terminal >= 0.38:
            return CampaignPhase.LEVEL_INTRO, max(0.58, text_conf), upload

        level = self.snapshot.level_id
        if self.snapshot.final_sequence_started and world.enemies and core >= 0.34:
            return CampaignPhase.CORE_GAZE, 0.82, upload
        if core >= float(self.config.campaign.core_score_threshold):
            if world.enemies:
                return CampaignPhase.CORE_COMBAT, max(0.58, core), upload
            return CampaignPhase.CORE_APPROACH, max(0.62, core), upload
        if world.hotswitch_prompt_score >= float(self.config.vision.hotswitch_prompt_threshold):
            phase = CampaignPhase.HOTSWITCH_TUTORIAL if level == "25FALL" else CampaignPhase.HOTSWITCH_COMBAT
            return phase, max(0.62, float(world.hotswitch_prompt_score)), upload
        if world.transition_state in {"glitch", "classifying"}:
            return CampaignPhase.LEVEL_TRANSITION, max(0.65, world.transition_glitch_confidence), upload
        if world.enemies or world.held_weapon_confidence >= 0.45 or world.red_fraction >= 0.001:
            return CampaignPhase.COMBAT, 0.72, upload
        if terminal >= float(self.config.campaign.terminal_screen_threshold):
            return CampaignPhase.SYSTEM_MENU, terminal, upload
        return CampaignPhase.UNKNOWN, max(0.18, 1.0 - terminal), upload

    def update(self, frame: np.ndarray, world: WorldState) -> CampaignSnapshot:
        now = float(world.timestamp)
        text, text_conf, text_ts = self.ocr.read(frame, now)
        if now - text_ts > max(1.2, int(self.config.campaign.ocr_stale_ms) / 1000.0):
            text_conf *= 0.35
        terminal = self._terminal_score(frame)
        core_score, core_center = self._core_geometry(frame)
        level_id = self._level_from_text(text)
        phase, confidence, upload = self._classify(text, text_conf, terminal, core_score, world)

        required = max(1, int(self.config.campaign.phase_confirm_frames))
        explicit_phase = confidence >= float(self.config.campaign.explicit_phase_confidence)
        if phase == self._candidate:
            self._candidate_hits += 1
        else:
            self._candidate = phase
            self._candidate_hits = 1
        if explicit_phase or self._candidate_hits >= required or self.snapshot.phase == CampaignPhase.UNKNOWN:
            previous_phase = self.snapshot.phase
            if self.snapshot.phase != phase:
                self._last_phase_change = now
                self._chat_keystrokes = 0
                if phase != CampaignPhase.FORCED_QUIT:
                    self._forced_quit_sent = False
            self.snapshot.phase = phase
            self.snapshot.confidence = float(confidence)
            if previous_phase != phase:
                self._write_log(
                    "phase_transition",
                    previous=previous_phase.value,
                    current=phase.value,
                    text=text[:180],
                    terminal_score=terminal,
                    core_score=core_score,
                    upload=upload,
                )

        self.snapshot.level_id = level_id
        self.snapshot.text = text[:320]
        self.snapshot.text_confidence = float(text_conf)
        self.snapshot.terminal_score = float(terminal)
        self.snapshot.core_score = float(core_score)
        self.snapshot.core_center_x = float(core_center[0])
        self.snapshot.core_center_y = float(core_center[1])
        self.snapshot.upload_progress = int(upload)
        if level_id == "25FALL" or phase in {CampaignPhase.HOTSWITCH_TUTORIAL, CampaignPhase.HOTSWITCH_COMBAT, CampaignPhase.CORE_APPROACH, CampaignPhase.CORE_UPLOAD, CampaignPhase.CORE_COMBAT, CampaignPhase.CORE_GAZE}:
            self.snapshot.hotswitch_unlocked = True
        if upload >= 100 or phase == CampaignPhase.CORE_GAZE:
            self.snapshot.final_sequence_started = True
        if phase == CampaignPhase.CORE_UPLOAD and upload >= 0 and self._last_core_upload >= 0 and upload < self._last_core_upload:
            self.snapshot.core_cycles += 1
        if upload >= 0:
            self._last_core_upload = upload
        self.snapshot.updated_at = now
        self._annotate(world)
        self._save()
        return self.snapshot

    def adopt_level_identity(self, level_id: str, confidence: float, source: str) -> None:
        """Accept a strongly resolved scene identity when the title OCR is no longer visible."""
        value = str(level_id or "").upper().strip()
        if not self.LEVEL_RE.fullmatch(value) or float(confidence) < 0.72:
            return
        if value == self.snapshot.level_id:
            return
        previous = self.snapshot.level_id
        self.snapshot.level_id = value
        self.snapshot.confidence = max(float(self.snapshot.confidence), min(1.0, float(confidence)))
        self._write_log("level_identity_adopted", previous=previous, current=value, source=str(source))
        self._save()

    def _annotate(self, world: WorldState) -> None:
        s = self.snapshot
        world.campaign_phase = s.phase.value
        world.campaign_confidence = s.confidence
        world.campaign_level_id = s.level_id
        world.campaign_text = s.text
        world.campaign_text_confidence = s.text_confidence
        world.campaign_terminal_score = s.terminal_score
        world.campaign_core_score = s.core_score
        world.campaign_core_center_x = s.core_center_x
        world.campaign_core_center_y = s.core_center_y
        world.campaign_upload_progress = s.upload_progress
        world.campaign_hotswitch_unlocked = s.hotswitch_unlocked
        world.campaign_relaunch_pending = s.relaunch_pending
        world.campaign_core_cycles = s.core_cycles

    def plan(self, world: WorldState) -> ActionPlan | None:
        if not bool(self.config.campaign.enabled):
            return None
        if world.transition_state in {"glitch", "classifying", "death"} or world.death_confidence >= float(self.config.vision.death_template_threshold):
            return None
        now = float(world.timestamp)
        phase = self.snapshot.phase
        cooldown = max(0.08, int(self.config.campaign.ui_action_interval_ms) / 1000.0)

        if phase in {CampaignPhase.CHAT, CampaignPhase.PASSWORD_INPUT}:
            if now - self._last_action_at < cooldown:
                return ActionPlan(BrainState.CAMPAIGN, f"campaign {phase.value}: waiting for UI response")
            self._last_action_at = now
            # SUPERHOT campaign chat advances its predetermined text from arbitrary key presses;
            # ENTER submits it.  Do not inject private/user text.
            required = max(1, int(self.config.campaign.chat_fill_keypresses))
            if self._chat_keystrokes < required:
                self._chat_keystrokes += 1
                return ActionPlan(BrainState.CAMPAIGN, f"campaign {phase.value}: fill scripted text {self._chat_keystrokes}/{required}", key_taps=[self.config.campaign.chat_fill_key])
            self._chat_keystrokes = 0
            return ActionPlan(BrainState.CAMPAIGN, f"campaign {phase.value}: submit", key_taps=["enter"])

        if phase in {CampaignPhase.SYSTEM_MENU, CampaignPhase.LEVEL_INTRO}:
            if now - self._last_action_at < cooldown:
                return ActionPlan(BrainState.CAMPAIGN, f"campaign {phase.value}: waiting for UI response")
            self._last_action_at = now
            if phase == CampaignPhase.LEVEL_INTRO:
                return ActionPlan(BrainState.CAMPAIGN, "campaign intro/hand-over-control", left_click=True)
            # Generic terminal menus are advanced with ENTER only.  Never type arbitrary text into
            # a non-chat screen and never choose a visible QUIT item without an explicit story cue.
            return ActionPlan(BrainState.CAMPAIGN, "campaign system menu: safe confirm", key_taps=["enter"])

        if phase == CampaignPhase.FORCED_QUIT and bool(self.config.campaign.auto_forced_quit):
            if self._forced_quit_sent and now - self._last_action_at < 2.0:
                return ActionPlan(BrainState.CAMPAIGN, "forced quit already sent; waiting for window to close")
            self._forced_quit_sent = True
            self._last_action_at = now
            self.snapshot.relaunch_pending = bool(self.config.campaign.auto_relaunch)
            self._save()
            self._write_log("forced_quit_sent", relaunch_pending=self.snapshot.relaunch_pending)
            return ActionPlan(
                BrainState.CAMPAIGN,
                "explicit campaign forced-quit screen: Alt+F4",
                combo_pulse_keys=["alt", "f4"],
                combo_pulse_ms=max(45, int(self.config.campaign.forced_quit_hold_ms)),
            )

        if phase == CampaignPhase.JAIL_SEQUENCE:
            if now - self._last_action_at < cooldown:
                return ActionPlan(BrainState.CAMPAIGN, "jail sequence: continue backing toward objective")
            self._last_action_at = now
            return ActionPlan(
                BrainState.CAMPAIGN,
                "campaign jail/repetition sequence: move backwards as instructed",
                key_pulses=[KeyPulse(self.config.controls.backward, int(self.config.campaign.jail_backward_pulse_ms))],
            )

        if phase == CampaignPhase.CORE_GAZE and world.enemies:
            target = min(world.enemies, key=lambda e: ((e.aim_point[0] - world.center[0]) ** 2 + (e.aim_point[1] - world.center[1]) ** 2))
            dx = int(np.clip((target.aim_point[0] - world.center[0]) * self.config.strategy.aim_gain_x, -self.config.strategy.max_mouse_step_px, self.config.strategy.max_mouse_step_px))
            dy_raw = (target.aim_point[1] - world.center[1]) * self.config.strategy.aim_gain_y
            dy = int(np.clip(-dy_raw if self.config.strategy.invert_y else dy_raw, -self.config.strategy.max_mouse_step_px, self.config.strategy.max_mouse_step_px))
            return ActionPlan(BrainState.CAMPAIGN, f"CORE gaze execution: look at enemy #{target.track_id}", mouse_dx=dx, mouse_dy=dy, target=target.aim_point)

        if phase == CampaignPhase.FINAL_BODY and world.enemies:
            target = min(world.enemies, key=lambda e: ((e.aim_point[0] - world.center[0]) ** 2 + (e.aim_point[1] - world.center[1]) ** 2))
            dx = int(np.clip((target.aim_point[0] - world.center[0]) * self.config.strategy.aim_gain_x, -self.config.strategy.max_mouse_step_px, self.config.strategy.max_mouse_step_px))
            dy_raw = (target.aim_point[1] - world.center[1]) * self.config.strategy.aim_gain_y
            dy = int(np.clip(-dy_raw if self.config.strategy.invert_y else dy_raw, -self.config.strategy.max_mouse_step_px, self.config.strategy.max_mouse_step_px))
            aligned = abs(dx) <= self.config.strategy.aim_tolerance_px and abs(dy) <= self.config.strategy.aim_tolerance_px
            return ActionPlan(BrainState.CAMPAIGN, "final physical-body sequence", mouse_dx=dx, mouse_dy=dy, left_click=aligned, target=target.aim_point)
        return None

    def note_window_closed(self) -> None:
        if self.snapshot.relaunch_pending:
            self._window_was_missing = True
            self.snapshot.phase = CampaignPhase.RELAUNCH_REQUIRED
            self._save()

    def maybe_relaunch(self) -> bool:
        if not (bool(self.config.campaign.auto_relaunch) and self.snapshot.relaunch_pending):
            return False
        now = time.perf_counter()
        if now - self._relaunch_started_at < max(2.0, float(self.config.campaign.relaunch_retry_seconds)):
            return True
        self._relaunch_started_at = now
        uri = f"steam://rungameid/{int(self.config.campaign.steam_app_id)}"
        try:
            if os.name == "nt":
                os.startfile(uri)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._write_log("steam_relaunch_requested", uri=uri)
            return True
        except Exception as exc:
            if self.log is not None:
                self.log.warning("Campaign relaunch failed: %s", exc)
            return False

    def acknowledge_window_returned(self) -> None:
        # Do not clear relaunch_pending during the few frames between sending Alt+F4 and the game
        # process actually closing.  A missing-window observation must happen first.
        if self.snapshot.relaunch_pending and self._window_was_missing:
            self.snapshot.relaunch_pending = False
            self.snapshot.phase = CampaignPhase.UNKNOWN
            self._forced_quit_sent = False
            self._window_was_missing = False
            self._save()
            self._write_log("window_returned")
