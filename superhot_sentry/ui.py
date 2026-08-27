from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .engine import BotEngine, TickResult
from .imitation import CorrectionControlState
from .models import BotMode, RectN


DARK_QSS = """
QWidget { background: #101216; color: #e9edf2; font-family: Segoe UI; font-size: 10pt; }
QMainWindow { background: #0c0e12; }
QGroupBox { border: 1px solid #2b3038; border-radius: 8px; margin-top: 12px; padding-top: 8px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #f2f4f7; }
QPushButton { background: #252a32; border: 1px solid #3a414c; border-radius: 6px; padding: 8px 14px; }
QPushButton:hover { background: #303641; }
QPushButton:pressed { background: #191d23; }
QPushButton#primary { background: #d22f3f; border-color: #ef5260; font-weight: 700; }
QPushButton#primary:hover { background: #e33b4b; }
QPushButton#danger { background: #681e27; border-color: #a83340; font-weight: 700; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit { background: #171a20; border: 1px solid #343b45; border-radius: 5px; padding: 5px 8px; min-height: 24px; }
QComboBox QAbstractItemView { background:#171a20; selection-background-color:#343b45; }
QScrollArea { border: none; background: transparent; }
QTabWidget::pane { border: 1px solid #282d34; border-radius: 8px; }
QTabBar::tab { background: #191c22; border: 1px solid #282d34; padding: 9px 16px; margin-right: 2px; }
QTabBar::tab:selected { background: #282d35; color: white; }
QSlider::groove:horizontal { height: 5px; background: #2a3038; border-radius: 2px; }
QSlider::handle:horizontal { background: #e24452; width: 15px; margin: -5px 0; border-radius: 7px; }
QLabel#statusGood { color: #68d391; font-weight: 700; }
QLabel#statusBad { color: #ff6b78; font-weight: 700; }
QLabel#metric { font-size: 18pt; font-weight: 750; }
"""


class QtLogHandler(logging.Handler, QObject):
    message = Signal(str)

    def __init__(self) -> None:
        logging.Handler.__init__(self)
        QObject.__init__(self)

    def emit(self, record: logging.LogRecord) -> None:
        self.message.emit(self.format(record))


class PreviewWidget(QLabel):
    roi_selected = Signal(float, float, float, float)

    def __init__(self, selectable: bool = False) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setStyleSheet("background:#07090c; border:1px solid #2f3540; border-radius:8px;")
        self._image_size = (1, 1)
        self._pixmap_rect = QRect()
        self._drag_start: QPoint | None = None
        self._drag_end: QPoint | None = None
        self.selectable = selectable
        self.setText("Очікування кадру…")

    def set_bgr(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        qimage = QImage(rgb.data, w, h, channels * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage)
        scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled)
        self._image_size = (w, h)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._pixmap_rect = QRect(x, y, scaled.width(), scaled.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.selectable and event.button() == Qt.LeftButton and self._pixmap_rect.contains(event.position().toPoint()):
            self._drag_start = event.position().toPoint()
            self._drag_end = self._drag_start
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            self._drag_end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_start is None or self._drag_end is None:
            return
        a, b = self._drag_start, event.position().toPoint()
        self._drag_start = self._drag_end = None
        x1, x2 = sorted((a.x(), b.x()))
        y1, y2 = sorted((a.y(), b.y()))
        r = self._pixmap_rect
        x1, x2 = max(r.left(), x1), min(r.right(), x2)
        y1, y2 = max(r.top(), y1), min(r.bottom(), y2)
        if x2 - x1 > 8 and y2 - y1 > 8:
            self.roi_selected.emit(
                (x1 - r.left()) / max(1, r.width()),
                (y1 - r.top()) / max(1, r.height()),
                (x2 - r.left()) / max(1, r.width()),
                (y2 - r.top()) / max(1, r.height()),
            )
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._drag_start is not None and self._drag_end is not None:
            painter = QPainter(self)
            painter.setPen(QPen(QColor("#ff4052"), 2, Qt.DashLine))
            painter.fillRect(QRect(self._drag_start, self._drag_end).normalized(), QColor(255, 50, 70, 45))
            painter.end()


class EngineThread(QThread):
    frame = Signal(object)
    telemetry = Signal(object)
    status = Signal(str, bool)
    log_message = Signal(str)

    def __init__(self, engine: BotEngine) -> None:
        super().__init__()
        self.engine = engine
        self._running_bot = threading.Event()
        self._teacher_mode = threading.Event()
        self._stop_event = threading.Event()
        self._preview_only = True

    def set_running(self, running: bool) -> None:
        self._preview_only = not running
        self.engine.set_bot_active(running)
        if running:
            self._teacher_mode.clear()
            self._running_bot.set()
        else:
            self._running_bot.clear()
            self.engine.input.release_all()

    def set_teacher_mode(self, recording: bool) -> None:
        self.engine.set_bot_active(False)
        self._running_bot.clear()
        if recording:
            self._teacher_mode.set()
        else:
            self._teacher_mode.clear()
        self.engine.input.release_all()

    def emergency_stop(self) -> None:
        self.engine.set_bot_active(False)
        self._running_bot.clear()
        self._teacher_mode.clear()
        self._preview_only = True
        self.engine.input.release_all()
        self.status.emit("Аварійно зупинено", False)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._running_bot.set()

    def run(self) -> None:
        target_dt = 1.0 / max(5, self.engine.config.capture.target_fps)
        debug_dt = 1.0 / max(2, self.engine.config.capture.debug_fps)
        last_debug_emit = -1e9
        while not self._stop_event.is_set():
            started = time.perf_counter()
            try:
                if self._teacher_mode.is_set():
                    result = self.engine.teacher_tick()
                    now_emit = time.perf_counter()
                    if now_emit - last_debug_emit >= debug_dt:
                        self.frame.emit(result.debug_frame); last_debug_emit = now_emit
                    self.telemetry.emit(result)
                    self.status.emit("TEACHER: запис твоєї гри активний", True)
                elif self._running_bot.is_set():
                    result = self.engine.tick(execute_input=True)
                    now_emit = time.perf_counter()
                    if now_emit - last_debug_emit >= debug_dt:
                        self.frame.emit(result.debug_frame); last_debug_emit = now_emit
                    self.telemetry.emit(result)
                    if not result.input_result.executed:
                        correction_pause = result.input_result.reason.startswith("CORRECTION:")
                        self.status.emit(result.input_result.reason, correction_pause)
                else:
                    raw, info = self.engine.capture_preview()
                    world, debug = self.engine.analyze_preview(raw)
                    now_emit = time.perf_counter()
                    if now_emit - last_debug_emit >= debug_dt:
                        self.frame.emit(debug); last_debug_emit = now_emit
                    self.status.emit(f"Знайдено: {info.title} | {self.engine.capture.backend_name}", True)
            except Exception as exc:
                self.engine.input.release_all()
                self.log_message.emit(str(exc))
                self.status.emit(str(exc), False)
                time.sleep(0.35)
            elapsed = time.perf_counter() - started
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
        self.engine.stop()


class HotkeyListener(QObject):
    correction_requested = Signal()
    teacher_requested = Signal()
    start_requested = Signal()
    pause_requested = Signal()
    emergency = Signal()

    def __init__(self, correction_hotkey: str, teacher_hotkey: str, start_hotkey: str, pause_hotkey: str, emergency_hotkey: str) -> None:
        super().__init__()
        self.correction_hotkey = correction_hotkey
        self.teacher_hotkey = teacher_hotkey
        self.start_hotkey = start_hotkey
        self.pause_hotkey = pause_hotkey
        self.emergency_hotkey = emergency_hotkey
        self._listener = None

    def start(self) -> None:
        try:
            from pynput import keyboard

            bindings = {
                self.correction_hotkey: lambda: self.correction_requested.emit(),
                self.teacher_hotkey: lambda: self.teacher_requested.emit(),
                self.start_hotkey: lambda: self.start_requested.emit(),
                self.pause_hotkey: lambda: self.pause_requested.emit(),
                self.emergency_hotkey: lambda: self.emergency.emit(),
            }
            self._listener = keyboard.GlobalHotKeys(bindings)
            self._listener.start()
        except Exception:
            pass

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()


class MetricCard(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setMinimumHeight(92)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet("QFrame{background:#171a20;border:1px solid #2b313a;border-radius:8px;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(3)
        self.title = QLabel(title)
        self.title.setStyleSheet("color:#9ba6b4;")
        self.title.setWordWrap(True)
        self.value = QLabel("0")
        self.value.setObjectName("metric")
        self.value.setWordWrap(True)
        self.value.setMinimumHeight(34)
        layout.addWidget(self.title)
        layout.addWidget(self.value)



class GameOverlay(QWidget):
    """Small click-through HUD positioned over the SUPERHOT client area."""

    STATE_UA = {
        "stopped": "ЗУПИНЕНО",
        "paused": "ПАУЗА",
        "waiting": "ОЧІКУВАННЯ",
        "advancing_time": "РУХ ЧАСУ",
        "aiming": "НАВЕДЕННЯ",
        "attacking": "УДАР КАТАНОЮ",
        "recovering": "ПЕРЕВІРКА КІЛА",
        "dodging": "УХИЛЕННЯ",
        "defending": "ЗАХИСТ ВІД КУЛІ",
        "picking_up": "ПІДБІР ЗБРОЇ",
        "restarting": "ПЕРЕЗАПУСК",
        "positioning": "КОНТРОЛЬ ПОЗИЦІЇ",
        "jumping": "СТРИБОК / СКАНУВАННЯ",
        "exploring": "ОГЛЯД АРЕНИ",
        "moving": "РУХ",
        "listening": "СКАНУВАННЯ / СЛУХ",
        "level_complete": "РІВЕНЬ ПРОЙДЕНО",
        "hotswitching": "HOTSWITCH",
        "campaign": "КАМПАНІЯ",
    }

    def __init__(self, config: AppConfig) -> None:
        flags = Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus
        if hasattr(Qt, "WindowTransparentForInput"):
            flags |= Qt.WindowTransparentForInput
        super().__init__(None, flags)
        self.config = config
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setWindowTitle("SUPERHOT Sentry Overlay")
        self.setFixedWidth(365)

        frame = QFrame(self)
        self.card = frame
        frame.setObjectName("overlayCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(3)

        top = QHBoxLayout()
        self.live_dot = QLabel("●")
        self.live_dot.setStyleSheet("color:#ff4052;font-size:14pt;")
        self.title = QLabel("SUPERHOT SENTRY")
        self.title.setStyleSheet("font-weight:800;letter-spacing:1px;")
        self.hotkey = QLabel("F6 навчання • F7 старт • F8 пауза • F9 стоп")
        self.hotkey.setStyleSheet("color:#85909e;font-size:8pt;")
        top.addWidget(self.live_dot)
        top.addWidget(self.title)
        top.addStretch()
        layout.addLayout(top)
        layout.addWidget(self.hotkey)

        # Prominent attempt/timer strip requested by the user. The overlay is click-through and
        # excluded from capture, so these values stay readable without contaminating bot vision.
        attempt_strip = QHBoxLayout()
        attempt_strip.setSpacing(10)
        self.iteration_box = QFrame()
        self.iteration_box.setObjectName("iterationBox")
        ib = QVBoxLayout(self.iteration_box); ib.setContentsMargins(10, 5, 10, 6); ib.setSpacing(0)
        self.iteration_caption = QLabel("ІТЕРАЦІЯ AI")
        self.iteration_caption.setStyleSheet("font-size:8pt;color:#94a0ae;font-weight:700;")
        self.iteration_value = QLabel("1")
        self.iteration_value.setStyleSheet("font-size:20pt;font-weight:900;color:#ffffff;")
        ib.addWidget(self.iteration_caption); ib.addWidget(self.iteration_value)
        self.restart_box = QFrame()
        self.restart_box.setObjectName("restartBox")
        rb = QVBoxLayout(self.restart_box); rb.setContentsMargins(10, 5, 10, 6); rb.setSpacing(0)
        self.restart_caption = QLabel("ДО ПЕРЕЗАПУСКУ")
        self.restart_caption.setStyleSheet("font-size:8pt;color:#94a0ae;font-weight:700;")
        self.restart_timer = QLabel("02:30")
        self.restart_timer.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.restart_timer.setStyleSheet("font-size:20pt;font-weight:900;color:#ffffff;")
        rb.addWidget(self.restart_caption); rb.addWidget(self.restart_timer)
        attempt_strip.addWidget(self.iteration_box, 1)
        attempt_strip.addWidget(self.restart_box, 1)
        layout.addLayout(attempt_strip)

        self.anti_stuck = QLabel("ANTI-STUCK: NORMAL")
        self.anti_stuck.setAlignment(Qt.AlignCenter)
        self.anti_stuck.setStyleSheet(
            "font-size:8pt;font-weight:800;color:#68d391;background:rgba(255,255,255,10);"
            "border:1px solid rgba(255,255,255,22);border-radius:5px;padding:4px 7px;"
        )
        layout.addWidget(self.anti_stuck)

        self.combat_status = QLabel("COMBAT PIPELINE: WAITING")
        self.combat_status.setAlignment(Qt.AlignCenter)
        self.combat_status.setWordWrap(True)
        self.combat_status.setStyleSheet(
            "font-size:7.5pt;font-weight:700;color:#8fb9ff;background:rgba(255,255,255,7);"
            "border-radius:4px;padding:3px 6px;"
        )
        layout.addWidget(self.combat_status)

        stats = QHBoxLayout()
        self.kills = QLabel("0")
        self.kills.setStyleSheet("font-size:27pt;font-weight:900;color:#ffffff;")
        self.kills_caption = QLabel("КІЛИ")
        kills_box = QVBoxLayout(); kills_box.setSpacing(0); kills_box.addWidget(self.kills); kills_box.addWidget(self.kills_caption)
        self.state = QLabel("ОЧІКУВАННЯ")
        self.state.setWordWrap(True)
        self.state.setStyleSheet("font-size:12pt;font-weight:800;color:#f4f6f8;")
        self.details = QLabel("live 0 • prompt 0.00")
        self.details.setStyleSheet("font-size:8pt;color:#94a0ae;")
        state_box = QVBoxLayout(); state_box.addStretch(); state_box.addWidget(self.state); state_box.addWidget(self.details); state_box.addStretch()
        stats.addLayout(kills_box)
        stats.addSpacing(18)
        stats.addLayout(state_box, 1)
        layout.addLayout(stats)

        self.reason = QLabel("Бот готовий")
        self.reason.setWordWrap(True)
        self.reason.setStyleSheet("font-size:8pt;color:#b8c0ca;")
        layout.addWidget(self.reason)
        self._set_theme("idle")
        self.adjustSize()

    def _set_theme(self, mode: str) -> None:
        themes = {
            "running": ("54,209,124,220", "#36d17c"),
            "teacher": ("166,92,255,220", "#a65cff"),
            "paused": ("222,171,62,210", "#deab3e"),
            "error": ("255,65,82,220", "#ff4152"),
            "idle": ("124,135,149,190", "#7c8795"),
        }
        border_rgba, accent = themes.get(mode, themes["idle"])
        self.card.setStyleSheet(
            f"QFrame#overlayCard{{background:rgba(10,12,16,232);border:2px solid rgba({border_rgba});"
            "border-radius:12px;} QFrame#iterationBox,QFrame#restartBox{background:rgba(255,255,255,12);"
            "border:1px solid rgba(255,255,255,26);border-radius:7px;} "
            "QLabel{background:transparent;color:#eef2f6;font-family:Segoe UI;}"
        )
        self.live_dot.setStyleSheet(f"color:{accent};font-size:14pt;")
        self.kills_caption.setStyleSheet(f"font-size:9pt;font-weight:700;color:{accent};")

    def set_running(self) -> None:
        self._set_theme("running")
        self.state.setText("ПРАЦЮЄ")
        self.reason.setText("F8 — пауза • F9 — стоп")

    def set_teacher(self) -> None:
        self._set_theme("teacher")
        self.state.setText("НАВЧАННЯ З ТВОЄЇ ГРИ")
        self.reason.setText("Грай вручну • F6 — завершити запис і навчити модель")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_windows_flags)

    def _apply_windows_flags(self) -> None:
        if platform.system() != "Windows":
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
            if self.config.overlay.exclude_from_capture:
                # Windows 10 2004+: keeps the HUD out of DXCam/MSS screenshots.
                user32.SetWindowDisplayAffinity(hwnd, 0x11)  # WDA_EXCLUDEFROMCAPTURE
        except Exception:
            pass

    def position_for(self, rect: tuple[int, int, int, int]) -> None:
        left, top, right, bottom = rect
        w, h = self.width(), self.height()
        mx, my = self.config.overlay.margin_x, self.config.overlay.margin_y
        anchor = self.config.overlay.anchor
        x = right - w - mx if "right" in anchor else left + mx
        y = bottom - h - my if "bottom" in anchor else top + my
        self.move(int(x), int(y))

    def update_telemetry(self, result: TickResult, stats, running: bool, weapon_label: str = "—") -> None:
        self.position_for(result.window.rect)
        self.kills.setText("—" if stats.displayed_kills is None else str(stats.displayed_kills))
        state_key = result.plan.state.value if running else "paused"
        self.state.setText(self.STATE_UA.get(state_key, state_key.upper()))
        self._set_theme("running" if running else "paused")
        ocr = result.world.observed_kills
        ocr_text = f" • game {ocr}" if ocr is not None else ""
        remaining = max(0, int(round(result.world.level_remaining_seconds)))
        timer_text = f"{remaining // 60:02d}:{remaining % 60:02d}"
        self.iteration_value.setText(str(max(1, int(stats.attempt_iteration))))
        self.restart_timer.setText(timer_text)
        if remaining <= 15:
            timer_color = "#ff4052"
        elif remaining <= 45:
            timer_color = "#deab3e"
        else:
            timer_color = "#ffffff"
        self.restart_timer.setStyleSheet(f"font-size:20pt;font-weight:900;color:{timer_color};")
        anti_state = str(result.world.anti_stuck_state or "normal")
        anti_kind = str(result.world.anti_stuck_kind or "none")
        anti_stage = max(0, int(result.world.anti_stuck_stage))
        if anti_state == "normal":
            anti_text = "ANTI-STUCK: NORMAL"
            anti_color = "#68d391"
        elif anti_state == "hard_reset":
            anti_text = f"ANTI-STUCK: HARD RESET • {anti_kind}"
            anti_color = "#ff4052"
        else:
            anti_text = f"ANTI-STUCK: RECOVERY {anti_stage} • {anti_kind} • {result.world.anti_stuck_seconds:.1f}s"
            anti_color = "#deab3e"
        self.anti_stuck.setText(anti_text.upper())
        self.anti_stuck.setStyleSheet(
            f"font-size:8pt;font-weight:800;color:{anti_color};background:rgba(255,255,255,10);"
            "border:1px solid rgba(255,255,255,22);border-radius:5px;padding:4px 7px;"
        )
        tti = float(result.world.projectile_time_to_impact)
        tti_text = "—" if tti >= 90.0 else f"{tti:.2f}s"
        self.combat_status.setText(
            f"PIPE {result.world.combat_pipeline_capture_fps:.0f}/"
            f"{result.world.combat_pipeline_enemy_fps:.0f}/"
            f"{result.world.combat_pipeline_projectile_fps:.0f} FPS • "
            f"{result.world.weapon_profile.upper()}/{result.world.weapon_state.upper()} • "
            f"HELD {result.world.held_watchdog_presence.upper()}/"
            f"{result.world.held_watchdog_state.upper()} • FISTS {result.world.fist_combo_hits}/"
            f"{result.world.fist_combo_required_hits} {result.world.fist_combo_state.upper()} • "
            f"ENEMY {result.world.enemy_status_state.upper()} "
            f"{result.world.enemy_status_combo_hits}/{result.world.enemy_status_combo_required_hits}"
            f"{' DISARMED' if result.world.enemy_status_disarmed else ''} • "
            f"E-WPN {result.world.enemy_weapon_variant.upper()}/{result.world.enemy_weapon_state.upper()} "
            f"{result.world.enemy_weapon_ready_in_seconds:.1f}s • TTC {tti_text} • "
            f"BULLET {result.world.bullet_interaction_mode.upper()} "
            f"{result.world.bullet_interaction_confidence:.2f} • "
            f"LVL {result.world.level_identity_id} {result.world.level_identity_confidence:.2f} • "
            f"ROUTE {result.world.level_route_next_action.upper()} {result.world.level_route_confidence:.2f} • "
            f"MAP {result.world.local_map_node_id} • {result.world.tactical_stage.upper()} • "
            f"CAMP {result.world.campaign_phase.upper()}/{result.world.campaign_level_id} • "
            f"HS {result.world.hotswitch_state.upper()} {result.world.hotswitch_cooldown_remaining_seconds:.1f}s • "
            f"WALL {result.world.safe_speed_elapsed_seconds:.1f}/{result.world.safe_speed_target_seconds:.0f}s • "
            f"ACTIVE {result.world.active_game_elapsed_seconds:.1f}/{result.world.active_game_target_seconds:.0f}s"
        )
        self.details.setText(
            f"live {len(result.world.enemies)} • bullets {len(result.world.bullets)} "
            f"(threats {len(result.world.threats)}) • weapon {weapon_label} • timer {timer_text} • "
            f"reticle {result.world.crosshair_state} {result.world.crosshair_orientation_degrees:.0f}° • "
            f"profile {result.world.weapon_profile} special {result.world.weapon_special_action} "
            f"pellets {result.world.weapon_pellets_per_shot} spread {result.world.weapon_spread_degrees:.1f}° "
            f"burst {result.world.weapon_burst_remaining}/{result.world.weapon_burst_size} "
            f"{result.world.weapon_burst_seconds_left:.2f}s • "
            f"held raw {result.world.held_watchdog_raw_variant}/{result.world.held_watchdog_raw_kind} "
            f"{result.world.held_watchdog_raw_confidence:.2f} stable {result.world.held_watchdog_stable_for_seconds:.1f}s • "
            f"fist combo #{result.world.fist_combo_target_id or '—'} "
            f"{result.world.fist_combo_hits}/{result.world.fist_combo_required_hits} "
            f"attempts {result.world.fist_combo_attempts} {result.world.fist_combo_state} • "
            f"enemy #{result.world.enemy_status_target_id or '—'} {result.world.enemy_status_state} "
            f"mixed {result.world.enemy_status_combo_hits}/{result.world.enemy_status_combo_required_hits} "
            f"src {result.world.enemy_status_last_damage_source} recovery {result.world.enemy_status_recovery_probability:.2f} "
            f"stun~{result.world.enemy_status_learned_stun_seconds:.2f}s • "
            f"enemy weapon #{result.world.enemy_weapon_target_id or '—'} "
            f"{result.world.enemy_weapon_variant}/{result.world.enemy_weapon_state} "
            f"aim {result.world.enemy_weapon_aiming_score:.2f} fire {result.world.enemy_weapon_firing_score:.2f} "
            f"shots {result.world.enemy_weapon_shots_observed} item #{result.world.enemy_weapon_target_item_id or '—'} • "
            f"bullet interaction {result.world.bullet_interaction_mode} #{result.world.bullet_interaction_target_id or '—'} "
            f"conf {result.world.bullet_interaction_confidence:.2f} tti {result.world.bullet_interaction_tti_seconds:.2f}s "
            f"cover {result.world.bullet_interaction_cover_score:.2f} result {result.world.bullet_interaction_last_result} • "
            f"cover L/C/R {result.world.cover_left_score:.2f}/{result.world.cover_center_score:.2f}/{result.world.cover_right_score:.2f} • "
            f"idle {result.world.idle_seconds:.1f}s • anti {result.world.anti_stuck_progress_score:.3f}/{result.world.anti_stuck_fps:.0f}fps • "
            f"wall pace {result.world.safe_speed_pace:.2f} • active pace {result.world.active_game_pace:.2f} "
            f"rate {result.world.active_game_activity_rate:.2f} src {result.world.active_game_source} • "
            f"risk {result.world.safe_speed_risk_budget:.2f} • best wall/active "
            f"{result.world.safe_speed_best_seconds:.1f}/{result.world.active_game_best_seconds:.1f}s • "
            f"prompt {result.world.hotswitch_prompt_score:.2f} • "
            f"level {result.world.level_identity_id} src {result.world.level_identity_source} "
            f"scene {result.world.level_identity_scene_similarity:.3f} stable {result.world.level_identity_stable_for_seconds:.1f}s "
            f"next {result.world.level_identity_expected_next} • route {result.world.level_route_level_id} "
            f"{result.world.level_route_next_action} conf {result.world.level_route_confidence:.2f} "
            f"safe W/A {result.world.level_route_best_safe_seconds:.1f}/{result.world.level_route_best_active_seconds:.1f}s "
            f"remain W/A {result.world.level_route_remaining_seconds:.1f}/{result.world.level_route_remaining_active_seconds:.1f}s "
            f"shortcut {result.world.level_route_shortcut_score:.2f} completed {result.world.level_route_completions}/{result.world.level_route_attempts} • "
            f"campaign {result.world.campaign_phase}/{result.world.campaign_level_id} "
            f"core {result.world.campaign_core_score:.2f} upload {result.world.campaign_upload_progress}% • "
            f"hotswitch {result.world.hotswitch_successes}/{result.world.hotswitch_activations} "
            f"{result.world.hotswitch_state} • "
            f"home {result.world.combat_similarity:.2f}{ocr_text}"
        )
        if self.config.overlay.show_reason:
            self.reason.setText(result.plan.reason[:150] if result.plan.reason else "—")
        if self.config.overlay.enabled and not self.isVisible():
            self.show()

    def set_paused(self) -> None:
        self.state.setText("ПАУЗА")
        self.reason.setText("F5 — виправлення • F6 — учитель • F7 — продовжити • F9 — стоп")
        self._set_theme("paused")

    def set_error(self, text: str) -> None:
        self.state.setText("ПОМИЛКА / СТОП")
        self.reason.setText(text)
        self._set_theme("error")

class MainWindow(QMainWindow):
    def __init__(self, config_path: str | Path) -> None:
        super().__init__()
        self.config_path = Path(config_path)
        self.config = AppConfig.load(self.config_path)
        self.engine = BotEngine(self.config)
        self.thread = EngineThread(self.engine)
        self.hotkeys = HotkeyListener(
            self.config.controls.correction_hotkey,
            self.config.controls.teacher_hotkey,
            self.config.controls.start_hotkey,
            self.config.controls.pause_hotkey,
            self.config.controls.emergency_hotkey,
        )
        self.latest_frame: np.ndarray | None = None
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.session_log_path = log_dir / time.strftime("bot_%Y-%m-%d_%H-%M-%S.log")
        self._session_log = self.session_log_path.open("a", encoding="utf-8", buffering=1)
        self.is_running_bot = False
        self.is_teacher_mode = False
        self.is_correction_mode = False
        self.setWindowTitle("SUPERHOT Sentry AI 5.3.0")
        self.resize(1500, 900)
        self.setMinimumSize(1024, 680)
        self.setStyleSheet(DARK_QSS)
        self._build_ui()
        self.overlay = GameOverlay(self.config)
        self._connect()
        self.thread.start()
        self.hotkeys.start()

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("SUPERHOT SENTRY AI 5.3")
        title.setFont(QFont("Segoe UI", 18, QFont.Bold))
        subtitle = QLabel("Enemy Status Tracker • Hotswitch • campaign state machine • combat learning")
        subtitle.setStyleSheet("color:#9aa4b2;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        self.status_label = QLabel("Ініціалізація…")
        self.status_label.setObjectName("statusBad")
        self.status_label.setWordWrap(True)
        self.status_label.setMaximumWidth(460)
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(self.status_label)
        outer.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._dashboard_tab(), "Панель")
        self.tabs.addTab(self._corner_tab(), "Стрибки")
        self.tabs.addTab(self._calibration_tab(), "Калібрування")
        self.tabs.addTab(self._vision_tab(), "Комп’ютерний зір")
        self.tabs.addTab(self._learning_tab(), "Навчання та журнал")
        outer.addWidget(self.tabs)
        self.setCentralWidget(root)

    def _dashboard_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controls = QHBoxLayout()
        self.correction_button = QPushButton("✎ Виправляти помилки бота  [F5]")
        self.correction_button.setStyleSheet("background:#234f5e;border-color:#3d879d;font-weight:700;")
        self.teacher_button = QPushButton("● Навчатися з моєї гри  [F6]")
        self.teacher_button.setStyleSheet("background:#542f7d;border-color:#8d55cc;font-weight:700;")
        self.start_button = QPushButton("▶ Запустити автономного бота  [F7]")
        self.start_button.setObjectName("primary")
        self.pause_button = QPushButton("Ⅱ Пауза  [F8]")
        self.stop_button = QPushButton("■ Аварійна зупинка  [F9]")
        self.stop_button.setObjectName("danger")
        self.focus_button = QPushButton("Фокус на SUPERHOT")
        self.input_test_button = QPushButton("Тест вводу")
        self.save_button = QPushButton("Зберегти налаштування")
        controls.addWidget(self.correction_button)
        controls.addWidget(self.teacher_button)
        controls.addWidget(self.start_button)
        controls.addWidget(self.pause_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.focus_button)
        controls.addWidget(self.input_test_button)
        controls.addStretch()
        controls.addWidget(self.save_button)
        layout.addLayout(controls)

        splitter = QSplitter(Qt.Horizontal)
        self.preview = PreviewWidget(False)
        splitter.addWidget(self.preview)
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(590)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right = QWidget()
        right.setMinimumWidth(570)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 4, 8, 8)
        right_layout.setSpacing(10)
        metric_grid = QGridLayout()
        self.kills_card = MetricCard("Кіли — тільки число з гри")
        self.attacks_card = MetricCard("Атаки")
        self.rate_card = MetricCard("Точність")
        self.deaths_card = MetricCard("Смерті")
        self.fps_card = MetricCard("Аналіз FPS")
        self.state_card = MetricCard("Стан")
        self.weapon_card = MetricCard("Зброя")
        self.disarms_card = MetricCard("Роззброєння")
        self.timer_card = MetricCard("Таймер рівня")
        self.timeouts_card = MetricCard("Тайм-аути")
        self.failed_attempts_card = MetricCard("Невдалі спроби")
        metric_grid.addWidget(self.kills_card, 0, 0)
        metric_grid.addWidget(self.attacks_card, 0, 1)
        metric_grid.addWidget(self.rate_card, 1, 0)
        metric_grid.addWidget(self.deaths_card, 1, 1)
        metric_grid.addWidget(self.fps_card, 2, 0)
        metric_grid.addWidget(self.state_card, 2, 1)
        metric_grid.addWidget(self.weapon_card, 3, 0)
        metric_grid.addWidget(self.disarms_card, 3, 1)
        metric_grid.addWidget(self.timer_card, 4, 0, 1, 2)
        metric_grid.addWidget(self.timeouts_card, 5, 0)
        metric_grid.addWidget(self.failed_attempts_card, 5, 1)
        right_layout.addLayout(metric_grid)
        self.ocr_status_label = QLabel("OCR: ініціалізація…")
        self.ocr_status_label.setWordWrap(True)
        self.ocr_status_label.setStyleSheet("background:#141820;border:1px solid #2f3742;border-radius:7px;padding:8px;color:#b8c5d4;")
        right_layout.addWidget(self.ocr_status_label)
        self.ai_status_label = QLabel("AI / audio: ініціалізація…")
        self.ai_status_label.setWordWrap(True)
        self.ai_status_label.setStyleSheet("background:#101b16;border:1px solid #265943;border-radius:7px;padding:8px;color:#bdebd3;")
        right_layout.addWidget(self.ai_status_label)

        quick = QGroupBox("Швидкі параметри")
        form = QFormLayout(quick)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(7)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Повний автономний AI — W/A/S/D, jump, зброя, restart", BotMode.FULL_AUTONOMOUS.value)
        self.mode_combo.addItem("Ручна позиція → стрибки → сканування", BotMode.CORNER_KATANA.value)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(self.config.strategy.mode.value)))
        self.wall_keys_edit = QLineEdit(", ".join(self.config.controls.wall_hold_keys))
        self.wall_keys_edit.setPlaceholderText("a, s")
        self.hold_wall_check = QCheckBox("Постійно утримувати A+S (не рекомендовано)")
        self.hold_wall_check.setChecked(self.config.strategy.hold_wall_keys)
        self.wall_pulse_spin = QSpinBox(); self.wall_pulse_spin.setRange(5, 120); self.wall_pulse_spin.setValue(self.config.strategy.wall_pulse_ms); self.wall_pulse_spin.setSuffix(" ms")
        self.wall_interval_spin = QSpinBox(); self.wall_interval_spin.setRange(50, 1500); self.wall_interval_spin.setSingleStep(25); self.wall_interval_spin.setValue(self.config.strategy.wall_pulse_interval_ms); self.wall_interval_spin.setSuffix(" ms")
        self.smart_wall_check = QCheckBox("Розумне прискорення A+S (рекомендовано)")
        self.smart_wall_check.setChecked(self.config.strategy.smart_wall_pulses)
        self.smart_max_pulse_spin = QSpinBox(); self.smart_max_pulse_spin.setRange(120, 1500); self.smart_max_pulse_spin.setSingleStep(20); self.smart_max_pulse_spin.setValue(self.config.strategy.smart_max_pulse_ms); self.smart_max_pulse_spin.setSuffix(" ms")
        self.smart_full_speed_spin = QDoubleSpinBox(); self.smart_full_speed_spin.setRange(3.0, 30.0); self.smart_full_speed_spin.setSingleStep(0.5); self.smart_full_speed_spin.setDecimals(1); self.smart_full_speed_spin.setValue(self.config.strategy.smart_full_speed_after_s); self.smart_full_speed_spin.setSuffix(" s")
        self.input_backend_combo = QComboBox()
        for label, value in (("Авто (рекомендовано)", "auto"), ("Scan code / DirectInput", "scancode"), ("Virtual key", "virtual_key"), ("Legacy fallback", "legacy")):
            self.input_backend_combo.addItem(label, value)
        self.input_backend_combo.setCurrentIndex(max(0, self.input_backend_combo.findData(self.config.controls.input_backend)))
        self.overlay_check = QCheckBox("Показувати HUD поверх гри")
        self.overlay_check.setChecked(self.config.overlay.enabled)
        self.aim_tolerance = QSpinBox()
        self.aim_tolerance.setRange(5, 180)
        self.aim_tolerance.setValue(self.config.strategy.aim_tolerance_px)
        self.learning_check = QCheckBox("Увімкнути reinforcement learning")
        self.learning_check.setChecked(self.config.learning.enabled)
        self.audio_check = QCheckBox("Слухати звук гри через Windows loopback")
        self.audio_check.setChecked(self.config.audio.enabled)
        self.weapon_policy_combo = QComboBox()
        self.weapon_policy_combo.addItem("Автовизначення", "auto")
        self.weapon_policy_combo.addItem("Катана / багаторазова зброя", "katana")
        self.weapon_policy_combo.addItem("Вогнепальна зброя", "firearm")
        policy_index = max(0, self.weapon_policy_combo.findData(self.config.strategy.adaptive_weapon_policy))
        self.weapon_policy_combo.setCurrentIndex(policy_index)
        for field in (
            self.mode_combo, self.wall_keys_edit, self.wall_pulse_spin, self.wall_interval_spin,
            self.smart_max_pulse_spin, self.smart_full_speed_spin, self.input_backend_combo,
            self.aim_tolerance, self.weapon_policy_combo,
        ):
            field.setMinimumWidth(220)
        form.addRow("Режим:", self.mode_combo)
        form.addRow("Метод вводу:", self.input_backend_combo)
        form.addRow("", self.overlay_check)
        form.addRow("Допуск прицілу, px:", self.aim_tolerance)
        form.addRow("", self.learning_check)
        form.addRow("", self.audio_check)
        right_layout.addWidget(quick)

        notice = QLabel(
            "Повний AI: F7 запускає агента з доступом до W/A/S/D, SPACE, миші, підбору/кидка зброї та R. "
            "Смерть дає великий штраф, кіл і проходження рівня — нагороду. Цільова частота зору — 90 циклів/с, "
            "а preview оновлюється рідше, щоб не гальмувати аналіз. F9 миттєво відпускає всі клавіші."
        )
        notice.setWordWrap(True)
        notice.setStyleSheet("background:#21191b;border:1px solid #63313a;border-radius:8px;padding:10px;color:#f6c7cd;")
        right_layout.addWidget(notice)
        right_layout.addStretch()
        right_scroll.setWidget(right)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setCollapsible(1, False)
        splitter.setSizes([930, 550])
        layout.addWidget(splitter, 1)
        return tab

    def _corner_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        intro = QLabel(
            "У простому режимі нічого калібрувати не треба: ти сам виставляєш позицію та приціл, а F7 "
            "запам’ятовує поточний ракурс. Далі бот використовує тільки SPACE та мишу: сканує кожен кадр, "
            "перериває стрибок при появі живого ворога, вбиває цілі й повертає камеру до стартового кута."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("background:#142019;border:1px solid #2f7d50;border-radius:9px;padding:12px;color:#d9f5e4;")
        layout.addWidget(intro)

        wizard = QGroupBox("Старе автоматичне вирівнювання (не потрібне у простому режимі)")
        wizard_layout = QVBoxLayout(wizard)
        steps = QLabel(
            "У режимі ручної позиції ці еталони вручну зберігати не треба. Постав позицію та курсор у грі й натисни F7 — поточний бойовий ракурс буде захоплено автоматично.\n"
            "Налаштування нижче залишені лише для діагностики та старих профілів."
        )
        steps.setWordWrap(True)
        wizard_layout.addWidget(steps)

        align_row = QHBoxLayout()
        self.capture_position_button = QPushButton("1. Зберегти вирівнювання")
        self.capture_position_button.setObjectName("primary")
        self.check_position_button = QPushButton("Перевірити")
        self.clear_position_button = QPushButton("Скинути")
        align_row.addWidget(self.capture_position_button)
        align_row.addWidget(self.check_position_button)
        align_row.addWidget(self.clear_position_button)
        align_row.addStretch()
        wizard_layout.addLayout(align_row)
        self.position_reference_label = QLabel("Вирівнювання: перевірка…")
        self.position_reference_label.setWordWrap(True)
        self.position_reference_label.setStyleSheet("background:#11161d;border:1px solid #303946;border-radius:7px;padding:9px;")
        wizard_layout.addWidget(self.position_reference_label)

        combat_row = QHBoxLayout()
        self.capture_combat_button = QPushButton("2. Зберегти бойовий погляд")
        self.capture_combat_button.setObjectName("primary")
        self.check_combat_button = QPushButton("Перевірити")
        self.clear_combat_button = QPushButton("Скинути")
        combat_row.addWidget(self.capture_combat_button)
        combat_row.addWidget(self.check_combat_button)
        combat_row.addWidget(self.clear_combat_button)
        combat_row.addStretch()
        wizard_layout.addLayout(combat_row)
        self.combat_reference_label = QLabel("Бойовий погляд: перевірка…")
        self.combat_reference_label.setWordWrap(True)
        self.combat_reference_label.setStyleSheet("background:#11161d;border:1px solid #303946;border-radius:7px;padding:9px;")
        wizard_layout.addWidget(self.combat_reference_label)
        wizard.setVisible(False)
        layout.addWidget(wizard)

        jumps = QGroupBox("Цикл стрибків із перевіркою кадрів")
        jump_form = QFormLayout(jumps)
        jump_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        jump_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.corner_jump_cycle_check = QCheckBox("Увімкнути цикл SPACE → сканування → удар")
        self.corner_jump_cycle_check.setChecked(self.config.strategy.corner_jump_cycle)
        self.corner_jump_hold_spin = QSpinBox(); self.corner_jump_hold_spin.setRange(25, 220); self.corner_jump_hold_spin.setValue(self.config.strategy.corner_jump_hold_ms); self.corner_jump_hold_spin.setSuffix(" ms")
        self.corner_jump_air_spin = QSpinBox(); self.corner_jump_air_spin.setRange(120, 1000); self.corner_jump_air_spin.setValue(self.config.strategy.corner_jump_air_ms); self.corner_jump_air_spin.setSuffix(" ms")
        self.corner_jump_settle_spin = QSpinBox(); self.corner_jump_settle_spin.setRange(50, 800); self.corner_jump_settle_spin.setValue(self.config.strategy.corner_jump_settle_ms); self.corner_jump_settle_spin.setSuffix(" ms")
        self.corner_jump_interval_spin = QSpinBox(); self.corner_jump_interval_spin.setRange(40, 1200); self.corner_jump_interval_spin.setValue(self.config.strategy.corner_jump_interval_ms); self.corner_jump_interval_spin.setSuffix(" ms")
        self.corner_enemy_clear_spin = QSpinBox(); self.corner_enemy_clear_spin.setRange(2, 15); self.corner_enemy_clear_spin.setValue(self.config.strategy.corner_enemy_clear_frames); self.corner_enemy_clear_spin.setSuffix(" кадрів")
        self.corner_realign_spin = QSpinBox(); self.corner_realign_spin.setRange(0, 100); self.corner_realign_spin.setValue(self.config.strategy.corner_realign_every_jumps); self.corner_realign_spin.setSpecialValueText("Лише при дрейфі"); self.corner_realign_spin.setSuffix(" стрибків")
        self.combat_good_similarity_spin = QDoubleSpinBox(); self.combat_good_similarity_spin.setDecimals(2); self.combat_good_similarity_spin.setRange(0.35, 0.98); self.combat_good_similarity_spin.setSingleStep(0.01); self.combat_good_similarity_spin.setValue(self.config.vision.combat_good_similarity)
        self.combat_min_similarity_spin = QDoubleSpinBox(); self.combat_min_similarity_spin.setDecimals(2); self.combat_min_similarity_spin.setRange(0.20, 0.90); self.combat_min_similarity_spin.setSingleStep(0.01); self.combat_min_similarity_spin.setValue(self.config.vision.combat_min_similarity)
        jump_form.addRow("Утримання SPACE:", self.corner_jump_hold_spin)
        jump_form.addRow("Перевірка під час польоту:", self.corner_jump_air_spin)
        jump_form.addRow("Очікування приземлення:", self.corner_jump_settle_spin)
        jump_form.addRow("Мінімальна пауза до нового стрибка:", self.corner_jump_interval_spin)
        jump_form.addRow("Кадрів без ворога перед стрибком:", self.corner_enemy_clear_spin)
        jump_form.addRow("Старе вирівнювання кожні:", self.corner_realign_spin)
        jump_form.addRow("Бойовий ракурс зафіксовано від:", self.combat_good_similarity_spin)
        jump_form.addRow("Нижче цього — повторне наведення:", self.combat_min_similarity_spin)
        layout.addWidget(jumps)

        controls = QGroupBox("Старі параметри руху A (не використовуються)")
        form = QFormLayout(controls)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.corner_lock_check = QCheckBox("Дозволити короткі A-імпульси тільки для відновлення позиції")
        self.corner_lock_check.setChecked(self.config.strategy.corner_position_lock)
        self.corner_key_edit = QLineEdit(self.config.controls.corner_advance_key)
        self.corner_key_edit.setMaximumWidth(100)
        self.corner_pulse_spin = QSpinBox(); self.corner_pulse_spin.setRange(30, 650); self.corner_pulse_spin.setValue(self.config.strategy.corner_pulse_ms); self.corner_pulse_spin.setSuffix(" ms")
        self.corner_correction_spin = QSpinBox(); self.corner_correction_spin.setRange(20, 300); self.corner_correction_spin.setValue(self.config.strategy.corner_correction_pulse_ms); self.corner_correction_spin.setSuffix(" ms")
        self.corner_interval_spin = QSpinBox(); self.corner_interval_spin.setRange(45, 1000); self.corner_interval_spin.setValue(self.config.strategy.corner_pulse_interval_ms); self.corner_interval_spin.setSuffix(" ms")
        self.corner_offset_spin = QSpinBox(); self.corner_offset_spin.setRange(80, 700); self.corner_offset_spin.setValue(self.config.strategy.corner_view_offset_px); self.corner_offset_spin.setSuffix(" px")
        self.corner_edge_tolerance_spin = QSpinBox(); self.corner_edge_tolerance_spin.setRange(5, 80); self.corner_edge_tolerance_spin.setValue(self.config.strategy.corner_edge_tolerance_px); self.corner_edge_tolerance_spin.setSuffix(" px")
        self.corner_good_similarity_spin = QDoubleSpinBox(); self.corner_good_similarity_spin.setDecimals(2); self.corner_good_similarity_spin.setRange(0.45, 0.98); self.corner_good_similarity_spin.setSingleStep(0.01); self.corner_good_similarity_spin.setValue(self.config.vision.position_good_similarity)
        self.corner_min_similarity_spin = QDoubleSpinBox(); self.corner_min_similarity_spin.setDecimals(2); self.corner_min_similarity_spin.setRange(0.25, 0.90); self.corner_min_similarity_spin.setSingleStep(0.01); self.corner_min_similarity_spin.setValue(self.config.vision.position_min_similarity)
        self.corner_ignore_others_check = QCheckBox("Ігнорувати ворогів поза зеленим проходом")
        self.corner_ignore_others_check.setChecked(self.config.strategy.corner_ignore_nonlane_enemies)
        self.corner_disable_dodge_check = QCheckBox("Не ухилятися, щоб не залишати sweet spot")
        self.corner_disable_dodge_check.setChecked(self.config.strategy.corner_disable_dodge)
        form.addRow("", self.corner_lock_check)
        form.addRow("Клавіша корекції:", self.corner_key_edit)
        form.addRow("Основний імпульс A:", self.corner_pulse_spin)
        form.addRow("Коригувальний імпульс:", self.corner_correction_spin)
        form.addRow("Пауза між корекціями:", self.corner_interval_spin)
        form.addRow("Зміщення погляду для напряму A:", self.corner_offset_spin)
        form.addRow("Допуск краю кута:", self.corner_edge_tolerance_spin)
        form.addRow("Точна позиція від:", self.corner_good_similarity_spin)
        form.addRow("Мінімальна безпечна схожість:", self.corner_min_similarity_spin)
        form.addRow("", self.corner_ignore_others_check)
        form.addRow("", self.corner_disable_dodge_check)
        controls.setVisible(False)
        layout.addWidget(controls)

        safety = QLabel(
            "Вистав позицію та приціл у грі й натисни F7, коли перед кутом немає живого ворога. "
            "У стандартному режимі A/S/W/D не натискаються: бот працює тільки зі SPACE та мишею. "
            "Після атаки він повертає камеру до автоматично запам’ятованого ракурсу."
        )
        safety.setWordWrap(True)
        safety.setStyleSheet("color:#b9c3cf;padding:6px;")
        layout.addWidget(safety)
        layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        QTimer.singleShot(0, self.update_position_reference_status)
        return tab

    def _calibration_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        top = QHBoxLayout()
        self.window_edit = QLineEdit(self.config.window.title_contains)
        self.find_button = QPushButton("Знайти вікно")
        self.roi_combo = QComboBox()
        for key, label in (
            ("front_spawn", "Передній спавн"),
            ("left_lane", "Лівий прохід"),
            ("corner_lane", "Новий кут — вороги для атаки"),
            ("position_anchor", "Новий кут — геометрія позиції"),
            ("arena", "Робоча зона"),
            ("floor_items", "Предмети на підлозі"),
            ("danger_center", "Зона попадання кулі"),
            ("death", "Центр екрана смерті"),
            ("kill_counter", "Спливаючий лічильник кілів"),
            ("hotswitch_top", "Верхній напис Hotswitch"),
            ("hotswitch_bottom", "Нижній напис Hotswitch"),
        ):
            self.roi_combo.addItem(label, key)
        self.roi_value = QLabel("Протягни рамку мишею на кадрі")
        self.death_button = QPushButton("Зберегти екран смерті")
        self.completion_button = QPushButton("Зберегти екран проходження")
        top.addWidget(QLabel("Назва вікна містить:"))
        top.addWidget(self.window_edit, 1)
        top.addWidget(self.find_button)
        top.addSpacing(20)
        top.addWidget(QLabel("Редагована зона:"))
        top.addWidget(self.roi_combo)
        top.addWidget(self.death_button)
        top.addWidget(self.completion_button)
        layout.addLayout(top)
        layout.addWidget(self.roi_value)
        self.calibration_preview = PreviewWidget(True)
        layout.addWidget(self.calibration_preview, 1)
        hint = QLabel(
            "Калібрування: вибери зону у списку й обведи її на кадрі. Передній спавн має охоплювати дверний отвір; "
            "лівий прохід — лише коридор, звідки реально виходять вороги. Для нового spot зелена corner_lane має "
            "охоплювати тільки місце виходу з-за кута, а position_anchor — довгий край білої стіни та шви підлоги."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#aab3bf;")
        layout.addWidget(hint)
        return tab

    def _vision_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QGridLayout(content)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(14)
        red_group = QGroupBox("Червоні вороги / сигнал спавну")
        red_form = QFormLayout(red_group)
        red_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        red_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.sat_spin = QSpinBox(); self.sat_spin.setRange(0, 255); self.sat_spin.setValue(self.config.vision.red_s_min)
        self.val_spin = QSpinBox(); self.val_spin.setRange(0, 255); self.val_spin.setValue(self.config.vision.red_v_min)
        self.spawn_sat_spin = QSpinBox(); self.spawn_sat_spin.setRange(0, 255); self.spawn_sat_spin.setValue(self.config.vision.spawn_s_min)
        self.spawn_val_spin = QSpinBox(); self.spawn_val_spin.setRange(0, 255); self.spawn_val_spin.setValue(self.config.vision.spawn_v_min)
        self.enemy_area_spin = QSpinBox(); self.enemy_area_spin.setRange(20, 20000); self.enemy_area_spin.setValue(self.config.vision.min_enemy_area_px)
        self.enemy_height_fraction_spin = QDoubleSpinBox(); self.enemy_height_fraction_spin.setDecimals(3); self.enemy_height_fraction_spin.setRange(0.10, 0.70); self.enemy_height_fraction_spin.setSingleStep(0.01); self.enemy_height_fraction_spin.setValue(self.config.vision.min_enemy_height_fraction)
        self.enemy_area_fraction_spin = QDoubleSpinBox(); self.enemy_area_fraction_spin.setDecimals(4); self.enemy_area_fraction_spin.setRange(0.001, 0.10); self.enemy_area_fraction_spin.setSingleStep(0.001); self.enemy_area_fraction_spin.setValue(self.config.vision.min_enemy_area_fraction)
        self.katana_range_spin = QDoubleSpinBox(); self.katana_range_spin.setDecimals(3); self.katana_range_spin.setRange(0.10, 0.70); self.katana_range_spin.setSingleStep(0.01); self.katana_range_spin.setValue(self.config.strategy.katana_attack_min_height_fraction)
        self.spawn_fraction_spin = QDoubleSpinBox(); self.spawn_fraction_spin.setDecimals(5); self.spawn_fraction_spin.setRange(0.00001, 0.2); self.spawn_fraction_spin.setSingleStep(0.0005); self.spawn_fraction_spin.setValue(self.config.vision.spawn_red_fraction)
        red_form.addRow("Насиченість тіла ворога:", self.sat_spin)
        red_form.addRow("Яскравість тіла ворога:", self.val_spin)
        red_form.addRow("Насиченість світіння спавну:", self.spawn_sat_spin)
        red_form.addRow("Яскравість світіння спавну:", self.spawn_val_spin)
        red_form.addRow("Мінімальна площа контуру, px:", self.enemy_area_spin)
        red_form.addRow("Мін. висота живого силуету:", self.enemy_height_fraction_spin)
        red_form.addRow("Мін. частка площі силуету:", self.enemy_area_fraction_spin)
        red_form.addRow("Дальність удару катаною:", self.katana_range_spin)
        red_form.addRow("Поріг червоного спавну:", self.spawn_fraction_spin)

        bullet_group = QGroupBox("Кулі та ухилення")
        bullet_form = QFormLayout(bullet_group)
        bullet_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        bullet_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.dark_spin = QSpinBox(); self.dark_spin.setRange(10, 180); self.dark_spin.setValue(self.config.vision.dark_value_max)
        self.diff_spin = QSpinBox(); self.diff_spin.setRange(2, 80); self.diff_spin.setValue(self.config.vision.bullet_diff_threshold)
        self.threat_spin = QDoubleSpinBox(); self.threat_spin.setDecimals(3); self.threat_spin.setRange(0.02, 0.4); self.threat_spin.setValue(self.config.vision.bullet_threat_radius_fraction)
        self.dodge_spin = QSpinBox(); self.dodge_spin.setRange(10, 150); self.dodge_spin.setValue(self.config.strategy.dodge_pulse_ms)
        self.jump_check = QCheckBox("Додавати стрибок для критичних загроз")
        self.jump_check.setChecked(self.config.strategy.enable_jump_dodge)
        bullet_form.addRow("Макс. яскравість темного об’єкта:", self.dark_spin)
        bullet_form.addRow("Чутливість руху:", self.diff_spin)
        bullet_form.addRow("Радіус небезпеки:", self.threat_spin)
        bullet_form.addRow("Імпульс ухилення, ms:", self.dodge_spin)
        bullet_form.addRow("", self.jump_check)

        aim_group = QGroupBox("Прицілювання")
        aim_form = QFormLayout(aim_group)
        aim_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        aim_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.gain_x_spin = QDoubleSpinBox(); self.gain_x_spin.setRange(0.05, 2.0); self.gain_x_spin.setSingleStep(0.02); self.gain_x_spin.setValue(self.config.strategy.aim_gain_x)
        self.gain_y_spin = QDoubleSpinBox(); self.gain_y_spin.setRange(0.05, 2.0); self.gain_y_spin.setSingleStep(0.02); self.gain_y_spin.setValue(self.config.strategy.aim_gain_y)
        self.max_step_spin = QSpinBox(); self.max_step_spin.setRange(10, 600); self.max_step_spin.setValue(self.config.strategy.max_mouse_step_px)
        self.invert_check = QCheckBox("Інвертувати вертикаль")
        self.invert_check.setChecked(self.config.strategy.invert_y)
        aim_form.addRow("Коефіцієнт X:", self.gain_x_spin)
        aim_form.addRow("Коефіцієнт Y:", self.gain_y_spin)
        aim_form.addRow("Макс. крок миші:", self.max_step_spin)
        aim_form.addRow("", self.invert_check)

        safety_group = QGroupBox("Безпека")
        safety_form = QFormLayout(safety_group)
        safety_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        safety_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.foreground_check = QCheckBox("Працювати лише в активному вікні SUPERHOT")
        self.foreground_check.setChecked(self.config.window.require_foreground)
        self.restart_seconds = QDoubleSpinBox(); self.restart_seconds.setRange(0, 300); self.restart_seconds.setValue(self.config.strategy.no_enemy_restart_seconds); self.restart_seconds.setSuffix(" s")
        self.max_hold_spin = QSpinBox(); self.max_hold_spin.setRange(20, 2000); self.max_hold_spin.setValue(self.config.safety.max_key_hold_ms); self.max_hold_spin.setSuffix(" ms")
        safety_form.addRow("", self.foreground_check)
        safety_form.addRow("Рестарт без ворогів через:", self.restart_seconds)
        safety_form.addRow("Макс. тривалість імпульсу:", self.max_hold_spin)

        layout.addWidget(red_group, 0, 0)
        layout.addWidget(bullet_group, 0, 1)
        layout.addWidget(aim_group, 1, 0)
        layout.addWidget(safety_group, 1, 1)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        return tab

    def _learning_tab(self) -> QWidget:
        tab = QWidget()
        outer = QVBoxLayout(tab)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)

        teacher = QGroupBox("Навчання з твоєї гри — imitation learning")
        teacher_form = QFormLayout(teacher)
        teacher_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        teacher_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.imitation_check = QCheckBox("Використовувати навчену модель під час автоматичної гри")
        self.imitation_check.setChecked(self.config.learning.imitation_enabled)
        self.imitation_confidence_spin = QDoubleSpinBox()
        self.imitation_confidence_spin.setRange(0.10, 0.95)
        self.imitation_confidence_spin.setSingleStep(0.02)
        self.imitation_confidence_spin.setDecimals(2)
        self.imitation_confidence_spin.setValue(self.config.learning.imitation_min_confidence)
        self.imitation_blend_spin = QDoubleSpinBox()
        self.imitation_blend_spin.setRange(0.0, 1.0)
        self.imitation_blend_spin.setSingleStep(0.05)
        self.imitation_blend_spin.setDecimals(2)
        self.imitation_blend_spin.setValue(self.config.learning.imitation_blend)
        self.imitation_stats_label = QLabel("Модель ще не навчена")
        self.imitation_stats_label.setWordWrap(True)
        self.teacher_tab_button = QPushButton("● Почати / завершити запис гри  [F6]")
        self.teacher_tab_button.setStyleSheet("background:#542f7d;border-color:#8d55cc;font-weight:700;")
        self.train_imitation_button = QPushButton("Проаналізувати записи та перебудувати модель")
        self.clear_imitation_button = QPushButton("Видалити записи та imitation-модель")
        teacher_form.addRow("", self.imitation_check)
        teacher_form.addRow("Мінімальна довіра моделі:", self.imitation_confidence_spin)
        teacher_form.addRow("Сила домішування дій:", self.imitation_blend_spin)
        teacher_form.addRow("Статистика:", self.imitation_stats_label)
        teacher_form.addRow("", self.teacher_tab_button)
        teacher_form.addRow("", self.train_imitation_button)
        teacher_form.addRow("", self.clear_imitation_button)
        layout.addWidget(teacher)

        adaptive = QGroupBox("Навчання на помилках — contextual reinforcement")
        form = QFormLayout(adaptive)
        self.contextual_check = QCheckBox("Підбирати таймінг і вертикальну поправку окремо для різних ситуацій")
        self.contextual_check.setChecked(self.config.learning.contextual_enabled)
        self.best_delay_label = QLabel("—")
        self.contextual_label = QLabel("—")
        self.contextual_label.setWordWrap(True)
        self.learning_path_label = QLabel(self.config.learning.state_path)
        self.reset_learning_button = QPushButton("Скинути навчання на помилках")
        form.addRow("", self.contextual_check)
        form.addRow("Загальний найкращий таймінг:", self.best_delay_label)
        form.addRow("Контекстна політика:", self.contextual_label)
        form.addRow("Файл стану:", self.learning_path_label)
        form.addRow("", self.reset_learning_button)
        layout.addWidget(adaptive)

        video_group = QGroupBox("Навчання з відео — trainable vision")
        video_form = QFormLayout(video_group)
        self.video_folder_label = QLabel(str(Path(self.config.learning.video_folder).resolve()))
        self.video_folder_label.setWordWrap(True)
        self.open_video_folder_button = QPushButton("Відкрити папку training_videos")
        self.train_video_button = QPushButton("Навчити зір з усіх відео в папці")
        self.train_video_button.setObjectName("primary")
        self.video_training_status = QLabel("Відео навчає LIVE/DEBRIS-класифікатор. Точні дії записує F6.")
        self.video_training_status.setWordWrap(True)
        video_form.addRow("Папка:", self.video_folder_label)
        video_form.addRow("", self.open_video_folder_button)
        video_form.addRow("", self.train_video_button)
        video_form.addRow("Статус:", self.video_training_status)
        layout.addWidget(video_group)

        info = QLabel(
            "F6 вмикає режим учителя: бот не надсилає команд, а незалежний recorder на 60 Гц записує "
            "точні W/A/S/D, діагоналі, тривалість утримання, рух миші, ЛКМ, ПКМ і SPACE. Кожен фрагмент "
            "прив’язується до зброї, прицілу та результату: кіл, смерть або проходження. Дії безпосередньо "
            "перед смертю не копіюються як правильні, успішні фрагменти мають більшу вагу, а F5-корекції "
            "мають найвищий пріоритет. Захисні LIVE/CRT/terminal-фільтри завжди мають пріоритет над imitation."
        )
        info.setWordWrap(True)
        info.setStyleSheet("background:#171327;border:1px solid #523879;border-radius:8px;padding:10px;color:#d8c7ef;")
        layout.addWidget(info)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(2000)
        self.log_box.setMinimumHeight(280)
        layout.addWidget(self.log_box, 1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        QTimer.singleShot(0, self.update_imitation_status)
        return tab

    def _connect(self) -> None:
        self.correction_button.clicked.connect(self.toggle_correction_mode)
        self.teacher_button.clicked.connect(self.toggle_teacher_mode)
        self.start_button.clicked.connect(self.start_bot)
        self.pause_button.clicked.connect(self.pause_bot)
        self.stop_button.clicked.connect(self.emergency_stop)
        self.focus_button.clicked.connect(lambda: self.engine.window.focus())
        self.input_test_button.clicked.connect(self.test_input)
        self.save_button.clicked.connect(self.save_config)
        self.find_button.clicked.connect(self.find_window)
        self.calibration_preview.roi_selected.connect(self.set_selected_roi)
        self.death_button.clicked.connect(self.capture_death_template)
        self.completion_button.clicked.connect(self.capture_completion_template)
        self.thread.frame.connect(self.on_frame)
        self.thread.telemetry.connect(self.on_telemetry)
        self.thread.status.connect(self.on_status)
        self.thread.log_message.connect(self.append_log)
        self.hotkeys.correction_requested.connect(self.toggle_correction_mode)
        self.hotkeys.teacher_requested.connect(self.toggle_teacher_mode)
        self.hotkeys.start_requested.connect(self.start_bot)
        self.hotkeys.pause_requested.connect(self.pause_bot)
        self.hotkeys.emergency.connect(self.emergency_stop)
        self.reset_learning_button.clicked.connect(self.reset_learning)
        self.teacher_tab_button.clicked.connect(self.toggle_teacher_mode)
        self.train_imitation_button.clicked.connect(self.train_imitation_model)
        self.clear_imitation_button.clicked.connect(self.clear_imitation_data)
        self.open_video_folder_button.clicked.connect(self.open_video_folder)
        self.train_video_button.clicked.connect(self.train_from_videos)
        self.capture_position_button.clicked.connect(self.capture_corner_reference)
        self.check_position_button.clicked.connect(self.check_corner_reference)
        self.clear_position_button.clicked.connect(self.clear_corner_reference)
        self.capture_combat_button.clicked.connect(self.capture_combat_reference)
        self.check_combat_button.clicked.connect(self.check_combat_reference)
        self.clear_combat_button.clicked.connect(self.clear_combat_reference)

    def apply_ui_to_config(self) -> None:
        self.config.window.title_contains = self.window_edit.text().strip() or "SUPERHOT"
        self.config.window.require_foreground = self.foreground_check.isChecked()
        self.config.strategy.mode = BotMode(self.mode_combo.currentData())
        self.config.strategy.manual_jump_mode = self.config.strategy.mode == BotMode.CORNER_KATANA
        raw_wall_keys = self.wall_keys_edit.text().replace("+", ",").replace(";", ",")
        parsed_wall_keys = [part.strip().lower() for part in raw_wall_keys.split(",") if part.strip()]
        self.config.controls.wall_hold_keys = parsed_wall_keys or ["a", "s"]
        self.config.strategy.hold_wall_keys = self.hold_wall_check.isChecked()
        self.config.strategy.wall_pulse_ms = self.wall_pulse_spin.value()
        self.config.strategy.wall_pulse_interval_ms = self.wall_interval_spin.value()
        self.config.strategy.smart_wall_pulses = self.smart_wall_check.isChecked()
        self.config.strategy.smart_max_pulse_ms = self.smart_max_pulse_spin.value()
        self.config.strategy.smart_full_speed_after_s = self.smart_full_speed_spin.value()
        self.config.controls.input_backend = self.input_backend_combo.currentData()
        self.config.overlay.enabled = self.overlay_check.isChecked()
        if hasattr(self, "overlay") and not self.config.overlay.enabled:
            self.overlay.hide()
        self.config.strategy.aim_tolerance_px = self.aim_tolerance.value()
        self.config.strategy.adaptive_weapon_policy = self.weapon_policy_combo.currentData()
        self.config.learning.enabled = self.learning_check.isChecked()
        self.config.learning.rl_enabled = self.learning_check.isChecked()
        previous_audio_enabled = self.config.audio.enabled
        self.config.audio.enabled = self.audio_check.isChecked()
        if hasattr(self, "engine") and self.config.audio.enabled != previous_audio_enabled:
            if self.config.audio.enabled:
                self.engine.audio.start()
            else:
                self.engine.audio.stop()
        self.config.learning.imitation_enabled = self.imitation_check.isChecked()
        self.config.learning.imitation_min_confidence = self.imitation_confidence_spin.value()
        self.config.learning.imitation_blend = self.imitation_blend_spin.value()
        self.config.learning.contextual_enabled = self.contextual_check.isChecked()
        self.config.vision.red_s_min = self.sat_spin.value()
        self.config.vision.red_v_min = self.val_spin.value()
        self.config.vision.spawn_s_min = self.spawn_sat_spin.value()
        self.config.vision.spawn_v_min = self.spawn_val_spin.value()
        self.config.vision.min_enemy_area_px = self.enemy_area_spin.value()
        self.config.vision.min_enemy_height_fraction = self.enemy_height_fraction_spin.value()
        self.config.vision.min_enemy_area_fraction = self.enemy_area_fraction_spin.value()
        self.config.strategy.katana_attack_min_height_fraction = self.katana_range_spin.value()
        self.config.vision.spawn_red_fraction = self.spawn_fraction_spin.value()
        self.config.vision.dark_value_max = self.dark_spin.value()
        self.config.vision.bullet_diff_threshold = self.diff_spin.value()
        self.config.vision.bullet_threat_radius_fraction = self.threat_spin.value()
        self.config.strategy.dodge_pulse_ms = self.dodge_spin.value()
        self.config.strategy.enable_jump_dodge = self.jump_check.isChecked()
        self.config.strategy.aim_gain_x = self.gain_x_spin.value()
        self.config.strategy.aim_gain_y = self.gain_y_spin.value()
        self.config.strategy.max_mouse_step_px = self.max_step_spin.value()
        self.config.strategy.invert_y = self.invert_check.isChecked()
        self.config.strategy.no_enemy_restart_seconds = self.restart_seconds.value()
        self.config.strategy.corner_position_lock = self.corner_lock_check.isChecked()
        self.config.controls.corner_advance_key = (self.corner_key_edit.text().strip().lower() or "a")
        self.config.strategy.corner_pulse_ms = self.corner_pulse_spin.value()
        self.config.strategy.corner_correction_pulse_ms = self.corner_correction_spin.value()
        self.config.strategy.corner_pulse_interval_ms = self.corner_interval_spin.value()
        self.config.strategy.corner_view_offset_px = self.corner_offset_spin.value()
        self.config.strategy.corner_edge_tolerance_px = self.corner_edge_tolerance_spin.value()
        self.config.vision.position_good_similarity = self.corner_good_similarity_spin.value()
        self.config.vision.position_min_similarity = min(self.corner_min_similarity_spin.value(), self.config.vision.position_good_similarity - 0.03)
        self.config.strategy.corner_ignore_nonlane_enemies = self.corner_ignore_others_check.isChecked()
        self.config.strategy.corner_disable_dodge = self.corner_disable_dodge_check.isChecked()
        self.config.strategy.corner_jump_cycle = self.corner_jump_cycle_check.isChecked()
        self.config.strategy.corner_jump_hold_ms = self.corner_jump_hold_spin.value()
        self.config.strategy.corner_jump_air_ms = self.corner_jump_air_spin.value()
        self.config.strategy.corner_jump_settle_ms = self.corner_jump_settle_spin.value()
        self.config.strategy.corner_jump_interval_ms = self.corner_jump_interval_spin.value()
        self.config.strategy.corner_enemy_clear_frames = self.corner_enemy_clear_spin.value()
        self.config.strategy.corner_realign_every_jumps = self.corner_realign_spin.value()
        self.config.vision.combat_good_similarity = self.combat_good_similarity_spin.value()
        self.config.vision.combat_min_similarity = min(
            self.combat_min_similarity_spin.value(), self.config.vision.combat_good_similarity - 0.03
        )
        self.config.safety.max_key_hold_ms = max(
            self.max_hold_spin.value(), self.config.strategy.smart_max_pulse_ms,
            self.config.strategy.corner_pulse_ms, self.config.strategy.corner_jump_hold_ms
        )
        if self.max_hold_spin.value() != self.config.safety.max_key_hold_ms:
            self.max_hold_spin.setValue(self.config.safety.max_key_hold_ms)
        self.engine.window.title_contains = self.config.window.title_contains
        self.engine.input.focus_guard = self.engine.window.is_foreground if self.config.window.require_foreground else None
        self.engine.input.focus_recover = self.engine.window.focus if self.config.window.require_foreground else None
        self.engine.input.max_hold_ms = self.config.safety.max_key_hold_ms
        self.engine.input.backend = self.config.controls.input_backend

    def test_input(self) -> None:
        self.apply_ui_to_config()
        info = self.engine.window.info() or self.engine.find_window()
        if info is None:
            QMessageBox.warning(self, "SUPERHOT не знайдено", "Спочатку запусти гру.")
            return
        self.showMinimized()
        QApplication.processEvents()
        if not self.engine.window.focus():
            self.append_log("Тест вводу: Windows не дозволив перевести фокус на SUPERHOT")
            self.overlay.set_error("Не вдалося сфокусувати SUPERHOT. Клацни по грі та повтори F7.")
            self.showNormal()
            return
        time.sleep(0.20)
        from .models import ActionPlan, BrainState, KeyPulse
        if self.config.strategy.mode == BotMode.CORNER_KATANA:
            plan = ActionPlan(
                BrainState.JUMPING,
                "manual jump/input test",
                mouse_dx=12,
                key_pulses=[KeyPulse(self.config.controls.jump, min(55, self.config.strategy.corner_jump_hold_ms))],
            )
        else:
            plan = ActionPlan(
                BrainState.ADVANCING,
                "manual legacy input test",
                mouse_dx=12,
                combo_pulse_keys=self.config.controls.wall_hold_keys,
                combo_pulse_ms=min(35, self.config.strategy.wall_pulse_ms + 8),
            )
        result = self.engine.input.execute(plan)
        time.sleep(0.04)
        self.engine.input.move_mouse(-12, 0)
        self.append_log("Тест вводу: " + ("виконано" if result.executed else result.reason))
        if not result.executed:
            self.overlay.set_error(result.reason)

    def save_config(self) -> None:
        self.apply_ui_to_config()
        self.config.save(self.config_path)
        self.append_log(f"Налаштування збережені: {self.config_path}")

    def update_imitation_status(self) -> None:
        if not hasattr(self, "imitation_stats_label"):
            return
        model = self.engine.imitation.model
        stats = model.stats
        pred = self.engine.imitation.last_prediction
        ready = "ГОТОВА" if model.ready else "НЕ ГОТОВА"
        self.imitation_stats_label.setText(
            f"Модель: {ready} • samples {stats.model_samples} • записів {stats.samples} • "
            f"ударів {stats.attacks} • стрибків {stats.jumps} • рухів миші {stats.mouse_samples} • "
            f"остання довіра {pred.confidence:.2f}"
        )

    def train_imitation_model(self) -> None:
        self.apply_ui_to_config()
        try:
            stats = self.engine.train_imitation()
            self.update_imitation_status()
            if self.engine.imitation.model.ready:
                self.append_log(
                    f"Imitation-модель перебудована: {stats.model_samples} samples, "
                    f"{stats.attacks} ударів, {stats.jumps} стрибків"
                )
                QMessageBox.information(self, "Навчання завершено", "Модель проаналізувала записи та готова допомагати автономному режиму.")
            else:
                QMessageBox.warning(
                    self, "Замало даних",
                    "Потрібно хоча б кілька реальних ударів/стрибків. Увімкни F6, пограй 1–3 хвилини та натисни F6 ще раз."
                )
        except Exception as exc:
            QMessageBox.critical(self, "Помилка навчання", str(exc))

    def clear_imitation_data(self) -> None:
        if QMessageBox.question(
            self, "Видалити imitation-дані",
            "Видалити всі записи твоєї гри та навчену модель? Контекстне навчання на помилках залишиться."
        ) != QMessageBox.Yes:
            return
        try:
            self.engine.clear_imitation(include_demonstrations=True)
            self.update_imitation_status()
            self.append_log("Записи гри та imitation-модель видалено")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def toggle_correction_mode(self) -> None:
        """DAgger-style intervention recording while the autonomous policy keeps proposing actions."""
        if self.is_correction_mode:
            self.is_correction_mode = False
            try:
                samples = self.engine.stop_correction_mode(train=True)
                self.append_log(f"F5: correction session завершено; samples {samples}; recurrent policy updated")
            except Exception as exc:
                self.append_log(f"F5 correction stop/train error: {exc}")
            self.correction_button.setText("✎ Виправляти помилки бота  [F5]")
            self.on_status("Режим виправлення завершено; challenger policy оновлена", True)
            return
        if self.is_teacher_mode:
            self.toggle_teacher_mode()
        if not self.is_running_bot:
            self.start_bot()
        if not self.is_running_bot:
            return
        try:
            self.engine.start_correction_mode()
        except Exception as exc:
            QMessageBox.critical(self, "Не вдалося почати виправлення", str(exc))
            return
        self.is_correction_mode = True
        self.correction_button.setText("■ Завершити виправлення і навчити  [F5]")
        self.on_status("CORRECTION: BOT CONTROL — втруться будь-якою дією", True)
        native = "native physical-input hook" if self.engine.imitation.correction_recorder.using_native_monitor else "fallback input listener"
        self.append_log(
            "F5: exclusive takeover активний; фізична дія зупиняє SendInput, "
            f"бот повернеться після паузи; detector: {native}"
        )

    def toggle_teacher_mode(self) -> None:
        if self.is_teacher_mode:
            self.is_teacher_mode = False
            self.thread.set_teacher_mode(False)
            try:
                stats = self.engine.stop_teacher_mode(train=True)
                self.append_log(
                    f"F6: запис завершено; session samples {self.engine.imitation.recorder.session_samples}; "
                    f"model samples {stats.model_samples}"
                )
            except Exception as exc:
                self.append_log(f"Запис зупинено, але навчання не вдалося: {exc}")
            self.teacher_button.setText("● Навчатися з моєї гри  [F6]")
            if hasattr(self, "teacher_tab_button"):
                self.teacher_tab_button.setText("● Почати / завершити запис гри  [F6]")
            self.overlay.set_paused()
            self.showNormal()
            self.activateWindow()
            self.on_status("Запис завершено; модель оновлена", True)
            self.update_imitation_status()
            return

        if self.is_correction_mode:
            self.toggle_correction_mode()
        if self.is_running_bot:
            self.is_running_bot = False
            self.thread.set_running(False)
        self.apply_ui_to_config()
        info = self.engine.window.info() or self.engine.find_window()
        if info is None:
            QMessageBox.warning(self, "SUPERHOT не знайдено", "Запусти гру перед режимом навчання.")
            return
        self.showMinimized()
        QApplication.processEvents()
        if not self.engine.window.focus():
            self.showNormal()
            self.overlay.set_error("Не вдалося сфокусувати SUPERHOT для режиму навчання")
            return
        try:
            self.engine.start_teacher_mode()
        except Exception as exc:
            self.showNormal()
            QMessageBox.critical(self, "Не вдалося почати запис", str(exc))
            return
        self.is_teacher_mode = True
        self.thread.set_teacher_mode(True)
        self.teacher_button.setText("■ Завершити запис і навчити  [F6]")
        if hasattr(self, "teacher_tab_button"):
            self.teacher_tab_button.setText("■ Завершити запис і навчити  [F6]")
        if self.config.overlay.enabled:
            self.overlay.show()
            self.overlay.set_teacher()
        self.on_status("TEACHER MODE: грай вручну, бот лише записує", True)
        self.append_log("F6: 60 Hz recorder активний; точні W/A/S/D, hold duration, ЛКМ/ПКМ, SPACE, миша та outcomes")

    def start_bot(self) -> None:
        if self.is_teacher_mode:
            self.toggle_teacher_mode()
        if self.is_running_bot:
            return
        self.apply_ui_to_config()
        info = self.engine.window.info() or self.engine.find_window()
        if info is None:
            QMessageBox.warning(self, "SUPERHOT не знайдено", "Запусти гру та натисни «Знайти вікно».")
            return
        # Minimize the control panel before focusing the game. This avoids the Qt window
        # stealing focus between SendInput calls; the click-through overlay remains visible.
        _, frame_time_before_focus = self.engine.latest_frame_copy()
        self.showMinimized()
        QApplication.processEvents()
        if not self.engine.window.focus():
            self.showNormal()
            self.overlay.show()
            self.overlay.set_error("Не вдалося сфокусувати SUPERHOT. Клацни по вікну гри та натисни F7.")
            self.on_status("Помилка фокусу SUPERHOT", False)
            self.append_log("Запуск скасовано: Windows не дозволив сфокусувати вікно гри")
            return
        # Wait for minimisation/focus animations to finish and require a genuinely later frame.
        # The previous 25 ms acceptance window could anchor the horizon to the Sentry control panel
        # still covering the game, making every later wall look like a ±240 px pitch error.
        frame = None
        earliest_clean_time = time.perf_counter() + 0.45
        deadline = time.perf_counter() + 1.80
        while time.perf_counter() < deadline:
            candidate, candidate_time = self.engine.latest_frame_copy()
            if (
                time.perf_counter() >= earliest_clean_time
                and self.engine.window.is_foreground()
                and candidate is not None and candidate.size
                and candidate_time > frame_time_before_focus + 0.30
            ):
                frame = candidate
                break
            time.sleep(0.035)
        if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
            # Treat the camera pose chosen by the user at F7 as the neutral horizon. The safe
            # patrol controller returns to this pitch after aiming/pickups and never scans vertically.
            self.engine.prepare_full_autonomous_session(frame)
        if self.config.strategy.mode == BotMode.CORNER_KATANA and self.config.strategy.manual_jump_mode:
            try:
                if frame is None:
                    raise RuntimeError("Не отримано свіжий кадр SUPERHOT після фокусування")
                path = self.engine.save_combat_reference_from_frame(frame, "runtime/manual_start_view.png")
                self.engine.brain.prepare_manual_jump_session()
                self.append_log(f"F7: поточну позицію залишено без змін; бойовий ракурс запам’ятано: {path}")
            except Exception as exc:
                self.showNormal()
                self.overlay.show()
                self.overlay.set_error("Не вдалося запам’ятати ракурс. Наведися на видимий край кута й натисни F7 ще раз.")
                self.on_status("Помилка захоплення початкового ракурсу", False)
                self.append_log(f"Запуск скасовано: {exc}")
                return
        self.is_running_bot = True
        self.thread.set_running(True)
        if self.config.overlay.enabled:
            self.overlay.show()
            self.overlay.set_running()
        self.start_button.setText("✓ Автономний AI працює  [F7]")
        self.on_status("БОТ ПРАЦЮЄ", True)
        if self.config.strategy.mode == BotMode.FULL_AUTONOMOUS:
            self.append_log("F7: повний AI запущено — W/A/S/D, SPACE, миша, зброя, слух і R дозволені")
        else:
            self.append_log("Бот запущено: ручна позиція зафіксована, активовано стрибки та сканування")

    def pause_bot(self) -> None:
        if self.is_teacher_mode:
            self.toggle_teacher_mode()
            return
        if not self.is_running_bot:
            self.append_log("Пауза F8 проігнорована: бот уже не працює")
            return
        self.is_running_bot = False
        self.thread.set_running(False)
        try:
            self.engine.checkpoint_learning()
            self.append_log(f"Навчання збережено • AI revision {self.engine.brain.rl_agent.policy_revision}")
        except Exception as exc:
            self.append_log(f"Помилка checkpoint під час паузи: {exc}")
        self.start_button.setText("▶ Запустити автономного бота  [F7]")
        self.on_status("Пауза / лише аналіз", True)
        self.append_log("Бот поставлено на паузу клавішею F8")
        self.overlay.set_paused()
        self.showNormal()
        self.activateWindow()

    def emergency_stop(self) -> None:
        if self.is_teacher_mode:
            self.is_teacher_mode = False
            self.thread.set_teacher_mode(False)
            try:
                self.engine.stop_teacher_mode(train=False)
            except Exception:
                pass
        self.is_running_bot = False
        self.thread.emergency_stop()
        try:
            self.engine.checkpoint_learning()
            revision = self.engine.brain.rl_agent.policy_revision
            self.append_log(f"STOP checkpoint: навчання, причинні зв’язки, rollout і таймер збережено • AI revision {revision}")
        except Exception as exc:
            self.append_log(f"STOP checkpoint error: {exc}")
        self.teacher_button.setText("● Навчатися з моєї гри  [F6]")
        if hasattr(self, "teacher_tab_button"):
            self.teacher_tab_button.setText("● Почати / завершити запис гри  [F6]")
        self.start_button.setText("▶ Запустити автономного бота  [F7]")
        self.append_log("АВАРІЙНА ЗУПИНКА: клавіші відпущено, прогрес збережено")
        self.overlay.set_error("Аварійна зупинка F9 — усі клавіші відпущено")
        self.showNormal()

    def find_window(self) -> None:
        self.apply_ui_to_config()
        info = self.engine.find_window()
        if info:
            self.on_status(f"Знайдено гру: {info.title} • {info.process_name or 'невідомий процес'} • {info.width}×{info.height}", True)
            self.append_log(f"Вікно гри: {info.title}, процес {info.process_name}, клас {info.class_name}, область {info.rect}")
        else:
            self.on_status("Вікно SUPERHOT не знайдено", False)

    def set_selected_roi(self, x1: float, y1: float, x2: float, y2: float) -> None:
        key = self.roi_combo.currentData()
        rect = RectN(x1, y1, x2, y2).normalized()
        setattr(self.config.rois, key, rect)
        self.roi_value.setText(f"{key}: [{rect.x1:.4f}, {rect.y1:.4f}, {rect.x2:.4f}, {rect.y2:.4f}]")
        self.config.save(self.config_path)
        self.append_log(f"ROI {key} оновлено")

    def update_position_reference_status(self) -> None:
        if hasattr(self, "position_reference_label"):
            anchor = self.engine.vision.position_anchor
            if anchor.ready:
                self.position_reference_label.setText(
                    f"Вирівнювання готове: {anchor.path}. Це ракурс униз для точного повернення в sweet spot."
                )
            else:
                self.position_reference_label.setText(
                    "Вирівнювання відсутнє. Стань у правильну точку, подивись униз як на першому фото та збережи еталон."
                )
        if hasattr(self, "combat_reference_label"):
            anchor = self.engine.vision.combat_anchor
            if anchor.ready:
                self.combat_reference_label.setText(
                    f"Бойовий погляд готовий: {anchor.path}. Після вирівнювання бот повернеться саме до цього кута."
                )
            else:
                self.combat_reference_label.setText(
                    "Бойовий погляд відсутній. Не рухаючись із sweet spot, наведися на кут та збережи другий еталон."
                )

    def capture_corner_reference(self) -> None:
        self.apply_ui_to_config()
        answer = QMessageBox.question(
            self,
            "Зберегти вирівнювання",
            "Ти стоїш у точному sweet spot і дивишся вниз як на першому фото? Не зберігай цей кадр із неправильного місця.",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path = self.engine.save_corner_reference("runtime/corner_alignment_reference.png")
            self.config.vision.position_reference_path = str(path).replace("\\", "/")
            self.engine.vision.position_anchor.set_path(path)
            self.config.save(self.config_path)
            self.update_position_reference_status()
            self.append_log(f"Еталон вирівнювання збережено: {path}")
            QMessageBox.information(self, "Готово", "Перший еталон збережено. Тепер, не рухаючись, поверни камеру на кут і збережи бойовий погляд.")
        except Exception as exc:
            QMessageBox.critical(self, "Не вдалося зберегти вирівнювання", str(exc))

    def capture_combat_reference(self) -> None:
        self.apply_ui_to_config()
        answer = QMessageBox.question(
            self,
            "Зберегти бойовий погляд",
            "Ти не рухав персонажа після першого еталона й зараз дивишся точно на кут, звідки виходять вороги?",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path = self.engine.save_combat_reference("runtime/corner_combat_reference.png")
            self.config.vision.combat_reference_path = str(path).replace("\\", "/")
            self.engine.vision.combat_anchor.set_path(path)
            self.config.save(self.config_path)
            self.update_position_reference_status()
            self.append_log(f"Еталон бойового погляду збережено: {path}")
            QMessageBox.information(self, "Готово", "Діагностичний еталон збережено. У простому режимі F7 все одно захопить поточний ракурс заново.")
        except Exception as exc:
            QMessageBox.critical(self, "Не вдалося зберегти бойовий погляд", str(exc))

    def check_corner_reference(self) -> None:
        try:
            frame, _ = self.engine.capture_preview()
            reading = self.engine.vision.position_anchor.analyze(frame)
            self.position_reference_label.setText(
                f"Вирівнювання: ready={reading.ready} • схожість={reading.similarity:.2f} • "
                f"край={reading.edge_x if reading.edge_x is not None else '—'} • confidence={reading.edge_confidence:.2f}"
            )
            if not reading.ready:
                QMessageBox.warning(self, "Еталон відсутній", "Спочатку збережи ракурс вирівнювання.")
            elif reading.edge_confidence < self.config.vision.position_edge_min_confidence:
                QMessageBox.warning(self, "Край не видно", "Поверни камеру до ракурсу вирівнювання.")
            else:
                QMessageBox.information(self, "Перевірка", f"Схожість вирівнювання: {reading.similarity:.2f}")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def check_combat_reference(self) -> None:
        try:
            frame, _ = self.engine.capture_preview()
            reading = self.engine.vision.combat_anchor.analyze(frame)
            self.combat_reference_label.setText(
                f"Бойовий погляд: ready={reading.ready} • схожість={reading.similarity:.2f} • "
                f"край={reading.edge_x if reading.edge_x is not None else '—'} • confidence={reading.edge_confidence:.2f}"
            )
            if not reading.ready:
                QMessageBox.warning(self, "Еталон відсутній", "Спочатку збережи бойовий погляд.")
            elif reading.edge_confidence < self.config.vision.position_edge_min_confidence:
                QMessageBox.warning(self, "Край не видно", "Поверни камеру на кут як у бойовому еталоні.")
            else:
                QMessageBox.information(self, "Перевірка", f"Схожість бойового погляду: {reading.similarity:.2f}")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def clear_corner_reference(self) -> None:
        if QMessageBox.question(self, "Скинути вирівнювання", "Видалити еталон ракурсу вниз?") != QMessageBox.Yes:
            return
        self.engine.clear_corner_reference()
        self.config.vision.position_reference_path = "runtime/corner_alignment_reference.png"
        self.engine.vision.position_anchor.set_path(self.config.vision.position_reference_path)
        self.config.save(self.config_path)
        self.update_position_reference_status()
        self.append_log("Еталон вирівнювання видалено")

    def clear_combat_reference(self) -> None:
        if QMessageBox.question(self, "Скинути бойовий погляд", "Видалити еталон погляду на кут?") != QMessageBox.Yes:
            return
        self.engine.clear_combat_reference()
        self.config.vision.combat_reference_path = "runtime/corner_combat_reference.png"
        self.engine.vision.combat_anchor.set_path(self.config.vision.combat_reference_path)
        self.config.save(self.config_path)
        self.update_position_reference_status()
        self.append_log("Еталон бойового погляду видалено")

    def capture_death_template(self) -> None:
        answer = QMessageBox.question(
            self,
            "Шаблон смерті",
            "Поточний кадр справді показує екран після смерті/рестарту?",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path = self.engine.save_death_template()
            self.append_log(f"Шаблон смерті збережено: {path}")
            QMessageBox.information(self, "Готово", f"Шаблон збережено:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def capture_completion_template(self) -> None:
        answer = QMessageBox.question(
            self,
            "Шаблон проходження",
            "Поточний кадр справді показує екран успішного проходження рівня?",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path = self.engine.save_completion_template()
            self.append_log(f"Шаблон проходження збережено: {path}")
            QMessageBox.information(self, "Готово", f"Шаблон збережено:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def open_video_folder(self) -> None:
        try:
            folder = self.engine.ensure_video_folder().resolve()
            self.video_folder_label.setText(str(folder))
            if platform.system() == "Windows":
                os.startfile(str(folder))
            else:
                self.append_log(f"Папка відео: {folder}")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка папки", str(exc))

    def train_from_videos(self) -> None:
        self.apply_ui_to_config()
        self.train_video_button.setEnabled(False)
        self.video_training_status.setText("Обробка відео… це може тривати кілька хвилин")
        QApplication.processEvents()
        try:
            report = self.engine.train_from_videos(progress=lambda text: (self.video_training_status.setText(text), QApplication.processEvents()))
            self.video_training_status.setText(report.message)
            self.append_log("Video training: " + report.message)
            if report.training_accuracy > 0:
                QMessageBox.information(self, "Навчання завершено", report.message)
            else:
                QMessageBox.warning(self, "Навчання не завершено", report.message)
        except Exception as exc:
            self.video_training_status.setText(str(exc))
            QMessageBox.critical(self, "Помилка навчання з відео", str(exc))
        finally:
            self.train_video_button.setEnabled(True)

    def reset_learning(self) -> None:
        try:
            Path(self.config.learning.state_path).unlink(missing_ok=True)
            Path(self.config.learning.contextual_state_path).unlink(missing_ok=True)
            Path(self.config.learning.rl_state_path).unlink(missing_ok=True)
            Path(self.config.learning.replay_buffer_path).unlink(missing_ok=True)
            Path(self.config.learning.episode_summary_path).unlink(missing_ok=True)
            Path(self.config.learning.curriculum_state_path).unlink(missing_ok=True)
            Path(self.config.learning.correction_demonstration_path).unlink(missing_ok=True)
            shutil.rmtree(self.config.learning.policy_registry_dir, ignore_errors=True)
            shutil.rmtree(self.config.learning.hard_example_folder, ignore_errors=True)
            self.engine.brain.learner = self.engine.brain.learner.__class__(
                self.config.learning.attack_delay_arms_ms,
                self.config.learning.exploration,
                self.config.learning.state_path,
            )
            self.engine.brain.contextual_learner = self.engine.brain.contextual_learner.__class__(
                self.config.learning.contextual_state_path,
                max(0.35, self.config.learning.exploration * 0.88),
            )
            from .rl_agent import ReinforcementAgent
            self.engine.brain.rl_agent = ReinforcementAgent(self.config)
            self.append_log("Q/replay/PPO/curriculum/champion-challenger скинуто; записи F6 і відео-модель не видалені")
        except Exception as exc:
            QMessageBox.critical(self, "Помилка", str(exc))

    def on_frame(self, frame: np.ndarray) -> None:
        self.latest_frame = frame
        self.preview.set_bgr(frame)
        self.calibration_preview.set_bgr(frame)

    def on_telemetry(self, result: TickResult) -> None:
        stats = self.engine.brain.stats
        self.kills_card.value.setText("—" if stats.displayed_kills is None else str(stats.displayed_kills))
        self.attacks_card.value.setText(str(stats.attacks))
        self.rate_card.value.setText(f"{stats.hit_rate * 100:.1f}%")
        self.deaths_card.value.setText(str(stats.deaths))
        self.fps_card.value.setText(f"{result.world.fps:.1f}")
        self.state_card.value.setText(GameOverlay.STATE_UA.get(result.plan.state.value, result.plan.state.value))
        self.weapon_card.value.setText(self.engine.brain.current_weapon_label)
        self.disarms_card.value.setText(str(stats.disarms))
        remaining = max(0, int(round(result.world.level_remaining_seconds)))
        timer_text = f"{remaining // 60}:{remaining % 60:02d}"
        urgency_pct = int(round(result.world.level_urgency * 100.0))
        self.timer_card.value.setText(f"{timer_text}  •  urgency {urgency_pct}%")
        self.timeouts_card.value.setText(str(stats.timeouts))
        self.failed_attempts_card.value.setText(str(stats.failed_attempts))
        ocr = self.engine.vision.kill_ocr
        raw = "—" if ocr.last_raw_value is None else str(ocr.last_raw_value)
        self.ocr_status_label.setText(
            f"{ocr.status}  •  сире читання: {raw}  •  completion {result.world.level_complete_confidence:.2f}  •  "
            f"move-hint {result.world.movement_hint_confidence:.2f} • "
            f"reticle {result.world.crosshair_state} {result.world.crosshair_orientation_degrees:.1f}° "
            f"q={result.world.crosshair_confidence:.2f} • prevented shots {stats.prevented_early_shots} • "
            f"візуальні зникнення (не кіли): {stats.visual_confirmations}"
        )
        a = result.world.audio
        self.ai_status_label.setText(
            f"Мета: вбити всіх червоних, мінімізувати смерті • {self.engine.brain.rl_agent.summary()} • "
            f"weapon {self.engine.brain.current_weapon_label} • timer {timer_text} • urgency {urgency_pct}% • "
            f"reticle {result.world.crosshair_state} {result.world.crosshair_orientation_degrees:.0f}° • "
            f"profile {result.world.weapon_profile} special {result.world.weapon_special_action} "
            f"pellets {result.world.weapon_pellets_per_shot} spread {result.world.weapon_spread_degrees:.1f}° "
            f"burst {result.world.weapon_burst_remaining}/{result.world.weapon_burst_size} "
            f"{result.world.weapon_burst_seconds_left:.2f}s • "
            f"idle {result.world.idle_seconds:.1f}s • scans {result.world.scan_streak} • "
            f"disarms {stats.disarms} • timeouts {stats.timeouts} • failed {stats.failed_attempts} • "
            f"last reward {stats.last_reward:+.2f} • episodes {stats.episodes} • "
            f"audio: {a.status}; event {a.event} {a.event_confidence:.2f}; gunshot {a.gunshot_score:.2f}"
        )
        if hasattr(self, "position_reference_label"):
            ready = "ГОТОВО" if result.world.position_reference_ready else "НЕМАЄ"
            edge = "—" if result.world.position_edge_x is None else f"{result.world.position_edge_x:.0f}px"
            self.position_reference_label.setText(
                f"Еталон: {ready}  •  схожість {result.world.position_similarity:.2f}  •  "
                f"край {edge} / confidence {result.world.position_edge_confidence:.2f}"
            )
        self.overlay.update_telemetry(result, stats, self.is_running_bot, self.engine.brain.current_weapon_label)
        if self.is_teacher_mode:
            self.overlay.set_teacher()
            self.overlay.details.setText(
                f"samples {self.engine.imitation.recorder.session_samples} • live {len(result.world.enemies)} • "
                f"prompt {result.world.hotswitch_prompt_score:.2f}"
            )
        elif self.is_correction_mode:
            correction_state, remaining = self.engine.imitation.correction_status()
            self.overlay.state.setText(correction_state.display)
            if correction_state == CorrectionControlState.HUMAN_TAKEOVER:
                self.overlay._set_theme("teacher")
                self.overlay.reason.setText("Бот повністю відпустив керування • покажи правильну дію")
            elif correction_state == CorrectionControlState.RETURNING_TO_BOT:
                self.overlay._set_theme("paused")
                self.overlay.reason.setText(f"Не втручайся • повернення бота через {remaining:.1f} с")
            else:
                self.overlay._set_theme("running")
                self.overlay.reason.setText("Бот діє • будь-який фізичний ввід негайно передає контроль тобі")
            hook = "native" if self.engine.imitation.correction_recorder.using_native_monitor else "fallback"
            self.overlay.details.setText(
                f"F5 exclusive • {hook} hook • {self.engine.brain.rl_agent.summary()}"
            )
        best_ms, mean, pulls = self.engine.brain.learner.best()
        self.best_delay_label.setText(f"{best_ms} ms • reward {mean:.3f} • {pulls} samples")
        contextual = self.engine.brain.contextual_learner.best_summary()
        if contextual is None:
            self.contextual_label.setText("Ще немає завершених атак у контекстній моделі")
        else:
            key, profile, reward, count = contextual
            self.contextual_label.setText(
                f"{key} → delay {profile.delay_ms} ms, Y {profile.vertical_bias_fraction:+.3f}; "
                f"reward {reward:.3f}, samples {count}; updates {self.engine.brain.contextual_learner.total_updates}"
            )
        self.update_imitation_status()
        if result.plan.reason and stats.frames % 12 == 0:
            self.append_log(result.plan.reason)

    def on_status(self, text: str, good: bool) -> None:
        self.status_label.setText(text)
        if not good and hasattr(self, "overlay"):
            self.overlay.set_error(text)
        self.status_label.setObjectName("statusGood" if good else "statusBad")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

    def append_log(self, text: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {text}"
        self.log_box.appendPlainText(line)
        try:
            self._session_log.write(line + "\n")
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        if self.is_correction_mode:
            try:
                self.engine.stop_correction_mode(train=True)
            except Exception:
                pass
        self.is_correction_mode = False
        if self.is_teacher_mode:
            try:
                self.engine.stop_teacher_mode(train=True)
            except Exception:
                pass
        self.is_teacher_mode = False
        self.is_running_bot = False
        self.thread.shutdown()
        self.thread.wait(2500)
        self.hotkeys.stop()
        self.engine.stop()
        self.overlay.close()
        self.config.save(self.config_path)
        try:
            self._session_log.close()
        except Exception:
            pass
        super().closeEvent(event)


def run_app(config_path: str = "configs/default.yaml") -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SUPERHOT Sentry AI")
    window = MainWindow(config_path)
    window.show()
    return app.exec()
