from __future__ import annotations

import ctypes
import platform
import time
from ctypes import wintypes
from dataclasses import dataclass
import threading

from .human_input import BOT_INPUT_TAG

from .models import ActionPlan


if platform.system() == "Windows":
    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", INPUTUNION)]


@dataclass(slots=True)
class InputResult:
    executed: bool
    reason: str = ""


class InputController:
    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010

    SPECIAL_VK = {
        "space": 0x20,
        "enter": 0x0D,
        "esc": 0x1B,
        "escape": 0x1B,
        "shift": 0x10,
        "ctrl": 0x11,
        "alt": 0x12,
        "tab": 0x09,
        "up": 0x26,
        "down": 0x28,
        "left": 0x25,
        "right": 0x27,
        "f4": 0x73,
        "f8": 0x77,
        "f9": 0x78,
    }

    def __init__(self, focus_guard=None, focus_recover=None, max_hold_ms: int = 180, backend: str = "auto") -> None:
        self.focus_guard = focus_guard
        self.focus_recover = focus_recover
        self.max_hold_ms = max(1, int(max_hold_ms))
        self.backend = backend
        self._held: set[str] = set()
        self._state_lock = threading.RLock()
        self._human_suspended = threading.Event()
        self.enabled = platform.system() == "Windows"

    def _can_send(self, ignore_human_suspend: bool = False) -> bool:
        if not self.enabled:
            return False
        if self._human_suspended.is_set() and not ignore_human_suspend:
            return False
        if self.focus_guard is None:
            return True
        try:
            if bool(self.focus_guard()):
                return True
        except Exception:
            pass
        # Windows may reject SetForegroundWindow on the first request after a global hotkey.
        # Recover focus once, then verify it instead of immediately disabling all input.
        if self.focus_recover is not None:
            try:
                self.focus_recover()
                time.sleep(0.075)
                return bool(self.focus_guard())
            except Exception:
                return False
        return False

    def _send(self, input_obj) -> bool:
        if not self.enabled:
            return False
        sent = ctypes.windll.user32.SendInput(1, ctypes.byref(input_obj), ctypes.sizeof(input_obj))
        return sent == 1

    def _vk(self, key: str) -> int:
        """Return a layout-independent virtual key.

        v1.1 used VkKeyScanW('a'). With a Ukrainian/Russian keyboard layout that can return -1,
        and because held keys were sent before the mouse, the entire action plan aborted. ASCII
        letters/digits map directly to VK_A..VK_Z / VK_0..VK_9 and work regardless of layout.
        """
        key = key.lower().strip()
        if key in self.SPECIAL_VK:
            return self.SPECIAL_VK[key]
        if len(key) == 1 and "a" <= key <= "z":
            return ord(key.upper())
        if len(key) == 1 and "0" <= key <= "9":
            return ord(key)
        raise ValueError(f"Unsupported key: {key}")

    def _keyboard_input(self, key: str, key_up: bool, backend: str | None = None) -> bool:
        backend = (backend or self.backend or "auto").lower()
        vk = self._vk(key)
        flags_up = self.KEYEVENTF_KEYUP if key_up else 0

        if backend in {"auto", "scancode"}:
            scan = ctypes.windll.user32.MapVirtualKeyW(vk, 0)
            inp = INPUT(
                type=self.INPUT_KEYBOARD,
                ki=KEYBDINPUT(0, scan, self.KEYEVENTF_SCANCODE | flags_up, 0, BOT_INPUT_TAG),
            )
            if self._send(inp):
                return True
            if backend == "scancode":
                return False

        if backend in {"auto", "virtual_key"}:
            inp = INPUT(type=self.INPUT_KEYBOARD, ki=KEYBDINPUT(vk, 0, flags_up, 0, BOT_INPUT_TAG))
            if self._send(inp):
                return True
            if backend == "virtual_key":
                return False

        if backend in {"auto", "legacy"}:
            ctypes.windll.user32.keybd_event(vk, 0, flags_up, BOT_INPUT_TAG)
            return True
        return False

    def key_down(self, key: str) -> bool:
        if not self._can_send():
            return False
        normalized = key.lower().strip()
        ok = self._keyboard_input(normalized, False)
        if ok:
            with self._state_lock:
                self._held.add(normalized)
        return ok

    def key_up(self, key: str, ignore_guard: bool = False, ignore_human_suspend: bool = False) -> bool:
        if not self.enabled:
            return False
        if self.human_suspended and not ignore_human_suspend:
            return False
        if not ignore_guard and not self._can_send(ignore_human_suspend=ignore_human_suspend):
            return False
        normalized = key.lower().strip()
        ok = self._keyboard_input(normalized, True)
        with self._state_lock:
            self._held.discard(normalized)
        return ok

    def _effective_tap_duration_ms(self, key: str, milliseconds: int) -> int:
        requested = max(5, int(milliseconds))
        normalized = key.lower().strip()
        # A timeout restart is intentionally a long R hold. Keep the normal safety cap for every
        # other pulse, while guaranteeing the user-requested two-second restart even if an older
        # config still has the former 650 ms cap in memory.
        if normalized == "r" and requested == 2000:
            return 2000
        return min(self.max_hold_ms, requested)

    def tap_key(self, key: str, milliseconds: int = 28) -> bool:
        normalized = key.lower().strip()
        duration = self._effective_tap_duration_ms(normalized, milliseconds)
        with self._state_lock:
            already_held = normalized in self._held
        if already_held:
            time.sleep(duration / 1000.0)
            return True
        if not self.key_down(normalized):
            return False
        time.sleep(duration / 1000.0)
        return self.key_up(normalized, ignore_guard=True)

    def pulse_keys(self, keys: list[str], milliseconds: int) -> bool:
        """Press a key combination simultaneously, then release it completely."""
        duration = min(self.max_hold_ms, max(5, int(milliseconds)))
        normalized = list(dict.fromkeys(k.lower().strip() for k in keys if k and k.strip()))
        if not normalized:
            return True
        newly_pressed: list[str] = []
        try:
            for key in normalized:
                if key in self._held:
                    continue
                if not self.key_down(key):
                    return False
                newly_pressed.append(key)
            time.sleep(duration / 1000.0)
            return True
        finally:
            for key in reversed(newly_pressed):
                self.key_up(key, ignore_guard=True)

    def sync_held(self, desired_keys: list[str]) -> bool:
        desired = {key.lower().strip() for key in desired_keys if key and key.strip()}
        with self._state_lock:
            held_snapshot = set(self._held)
        for key in list(held_snapshot - desired):
            if not self.key_up(key, ignore_guard=True):
                return False
        with self._state_lock:
            held_snapshot = set(self._held)
        for key in sorted(desired - held_snapshot):
            if not self.key_down(key):
                return False
        return True

    def move_mouse(self, dx: int, dy: int) -> bool:
        if not self._can_send():
            return False
        inp = INPUT(type=self.INPUT_MOUSE, mi=MOUSEINPUT(int(dx), int(dy), 0, self.MOUSEEVENTF_MOVE, 0, BOT_INPUT_TAG))
        if self._send(inp):
            return True
        if self.backend in {"auto", "legacy"}:
            ctypes.windll.user32.mouse_event(self.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, BOT_INPUT_TAG)
            return True
        return False

    def click(self, button: str) -> bool:
        if not self._can_send():
            return False
        button = button.lower()
        if button == "left":
            down, up = self.MOUSEEVENTF_LEFTDOWN, self.MOUSEEVENTF_LEFTUP
        elif button == "right":
            down, up = self.MOUSEEVENTF_RIGHTDOWN, self.MOUSEEVENTF_RIGHTUP
        else:
            raise ValueError(f"Unsupported mouse button: {button}")
        a = INPUT(type=self.INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, down, 0, BOT_INPUT_TAG))
        b = INPUT(type=self.INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, up, 0, BOT_INPUT_TAG))
        if self._send(a):
            time.sleep(0.012)
            return self._send(b)
        if self.backend in {"auto", "legacy"}:
            ctypes.windll.user32.mouse_event(down, 0, 0, 0, BOT_INPUT_TAG)
            time.sleep(0.012)
            ctypes.windll.user32.mouse_event(up, 0, 0, 0, BOT_INPUT_TAG)
            return True
        return False

    @property
    def human_suspended(self) -> bool:
        return self._human_suspended.is_set()

    def suspend_for_human(self, preserve_keys: set[str] | None = None) -> None:
        """Block future bot SendInput and release only keys owned by the bot.

        If the physical intervention started with the same key the bot was holding, emitting an
        injected key-up for that key would cancel the player's fresh key-down. Such keys are
        therefore forgotten by the bot and left for the player's physical key-up event.
        """
        preserve = {str(k).lower().strip() for k in (preserve_keys or set())}
        self._human_suspended.set()
        with self._state_lock:
            held_snapshot = set(self._held)
        for key in held_snapshot:
            if key in preserve:
                with self._state_lock:
                    self._held.discard(key)
                continue
            try:
                self.key_up(key, ignore_guard=True, ignore_human_suspend=True)
            except Exception:
                with self._state_lock:
                    self._held.discard(key)

    def resume_bot_control(self) -> None:
        self._human_suspended.clear()

    def execute(self, plan: ActionPlan) -> InputResult:
        if self.human_suspended:
            return InputResult(False, "CORRECTION: HUMAN TAKEOVER")
        if not self._can_send():
            self.release_all()
            return InputResult(False, "SUPERHOT window is not focused")
        try:
            if not self.sync_held(plan.hold_keys):
                if self.human_suspended:
                    return InputResult(False, "CORRECTION: HUMAN TAKEOVER")
                self.release_all()
                return InputResult(False, "could not synchronize held movement keys")

            if plan.mouse_dx or plan.mouse_dy:
                if not self.move_mouse(plan.mouse_dx, plan.mouse_dy):
                    return InputResult(False, "mouse movement failed")

            if plan.left_click and not self.click("left"):
                return InputResult(False, "left click failed")
            if plan.right_click and not self.click("right"):
                return InputResult(False, "right click failed")

            if plan.combo_pulse_keys:
                if not self.pulse_keys(plan.combo_pulse_keys, plan.combo_pulse_ms):
                    return InputResult(False, f"combo pulse failed: {'+'.join(plan.combo_pulse_keys)}")
            for pulse in plan.key_pulses:
                if not self.tap_key(pulse.key, pulse.milliseconds):
                    return InputResult(False, f"key pulse failed: {pulse.key}")
            for key in plan.key_taps:
                if not self.tap_key(key):
                    return InputResult(False, f"key tap failed: {key}")
            if plan.sleep_after_ms:
                time.sleep(max(0, plan.sleep_after_ms) / 1000.0)
            return InputResult(True)
        except Exception as exc:
            if self.human_suspended:
                return InputResult(False, "CORRECTION: HUMAN TAKEOVER")
            self.release_all()
            return InputResult(False, f"input error: {exc}")

    def release_all(self) -> None:
        with self._state_lock:
            held_snapshot = list(self._held)
        for key in held_snapshot:
            try:
                self.key_up(key, ignore_guard=True, ignore_human_suspend=True)
            except Exception:
                with self._state_lock:
                    self._held.discard(key)
