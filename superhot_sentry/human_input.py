from __future__ import annotations

import ctypes
import platform
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable


# SendInput marks its own events with this value as an additional safeguard. The Windows
# low-level hook also checks the system INJECTED flag, so correction mode sees physical input
# instead of mistaking the bot's own mouse/keyboard commands for a human intervention.
BOT_INPUT_TAG = 0x53484F54  # ASCII-ish "SHOT"


@dataclass(slots=True, frozen=True)
class HumanInputEvent:
    kind: str
    timestamp: float
    key: str | None = None
    button: str | None = None
    dx: int = 0
    dy: int = 0

    @property
    def preserve_key(self) -> str | None:
        if self.kind == "key_down" and self.key in {"w", "a", "s", "d", "space"}:
            return self.key
        return None


class NativeHumanInputMonitor:
    """Windows-only low-level input monitor that rejects injected bot events.

    pynput's public callbacks do not reliably expose the LLKHF/LLMHF injected flags. For F5
    exclusive takeover we therefore use WH_KEYBOARD_LL and WH_MOUSE_LL directly. Hook callbacks
    only enqueue tiny event records; a separate dispatcher invokes Python application code so the
    Windows hook is never held while keys are released or UI state is updated.
    """

    WH_KEYBOARD_LL = 13
    WH_MOUSE_LL = 14
    HC_ACTION = 0
    WM_QUIT = 0x0012
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_SYSKEYDOWN = 0x0104
    WM_SYSKEYUP = 0x0105
    WM_MOUSEMOVE = 0x0200
    WM_LBUTTONDOWN = 0x0201
    WM_RBUTTONDOWN = 0x0204
    LLKHF_INJECTED = 0x10
    LLMHF_INJECTED = 0x01

    VK_TO_NAME = {
        0x57: "w",
        0x41: "a",
        0x53: "s",
        0x44: "d",
        0x20: "space",
    }

    def __init__(
        self,
        callback: Callable[[HumanInputEvent], None],
        max_cursor_jump: int = 420,
    ) -> None:
        self.callback = callback
        self.max_cursor_jump = max(50, int(max_cursor_jump))
        self._hook_thread: threading.Thread | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._events: queue.Queue[HumanInputEvent | None] = queue.Queue(maxsize=4096)
        self._thread_id = 0
        self._error: BaseException | None = None
        self._keyboard_hook = None
        self._mouse_hook = None
        self._keyboard_proc = None
        self._mouse_proc = None
        self._last_mouse: tuple[int, int] | None = None

    @staticmethod
    def supported() -> bool:
        return platform.system() == "Windows"

    @staticmethod
    def is_injected(flags: int, extra_info: int, mouse: bool = False) -> bool:
        mask = NativeHumanInputMonitor.LLMHF_INJECTED if mouse else NativeHumanInputMonitor.LLKHF_INJECTED
        return bool(int(flags) & mask) or int(extra_info) == BOT_INPUT_TAG

    @property
    def running(self) -> bool:
        return bool(self._hook_thread and self._hook_thread.is_alive() and self._ready.is_set() and not self._error)

    def start(self, timeout: float = 1.5) -> bool:
        if not self.supported():
            return False
        if self.running:
            return True
        self._ready.clear()
        self._stopped.clear()
        self._events = queue.Queue(maxsize=4096)
        self._error = None
        self._last_mouse = None
        self._dispatch_thread = threading.Thread(target=self._dispatch_loop, name="F5HumanDispatch", daemon=True)
        self._hook_thread = threading.Thread(target=self._hook_loop, name="F5NativeHooks", daemon=True)
        self._dispatch_thread.start()
        self._hook_thread.start()
        self._ready.wait(max(0.2, float(timeout)))
        if self._error is not None:
            self.stop()
            raise RuntimeError(f"native human-input hook failed: {self._error}") from self._error
        return self.running

    def _enqueue(self, event: HumanInputEvent) -> None:
        try:
            self._events.put_nowait(event)
        except queue.Full:
            # Mouse movement can be extremely dense. Dropping one delta is safer than blocking a
            # Windows low-level hook and getting it removed by the OS.
            pass

    def _dispatch_loop(self) -> None:
        while not self._stopped.is_set():
            try:
                event = self._events.get(timeout=0.20)
            except queue.Empty:
                continue
            if event is None:
                break
            try:
                self.callback(event)
            except Exception:
                # Input monitoring must not die because a consumer is shutting down.
                continue

    def _hook_loop(self) -> None:  # pragma: no cover - exercised on Windows, syntax-tested elsewhere
        try:
            from ctypes import wintypes

            ULONG_PTR = ctypes.c_size_t
            LRESULT = ctypes.c_ssize_t
            HHOOK = ctypes.c_void_p

            class POINT(ctypes.Structure):
                _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

            class KBDLLHOOKSTRUCT(ctypes.Structure):
                _fields_ = [
                    ("vkCode", wintypes.DWORD),
                    ("scanCode", wintypes.DWORD),
                    ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ULONG_PTR),
                ]

            class MSLLHOOKSTRUCT(ctypes.Structure):
                _fields_ = [
                    ("pt", POINT),
                    ("mouseData", wintypes.DWORD),
                    ("flags", wintypes.DWORD),
                    ("time", wintypes.DWORD),
                    ("dwExtraInfo", ULONG_PTR),
                ]

            HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            kernel32.GetModuleHandleW.restype = wintypes.HMODULE
            kernel32.GetCurrentThreadId.restype = wintypes.DWORD
            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
            user32.SetWindowsHookExW.restype = HHOOK
            user32.CallNextHookEx.argtypes = [HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
            user32.CallNextHookEx.restype = LRESULT
            user32.UnhookWindowsHookEx.argtypes = [HHOOK]
            user32.UnhookWindowsHookEx.restype = wintypes.BOOL

            def keyboard_proc(n_code, w_param, l_param):
                if n_code == self.HC_ACTION:
                    data = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    if not self.is_injected(data.flags, data.dwExtraInfo, mouse=False):
                        name = self.VK_TO_NAME.get(int(data.vkCode))
                        if name is not None:
                            message = int(w_param)
                            if message in (self.WM_KEYDOWN, self.WM_SYSKEYDOWN):
                                self._enqueue(HumanInputEvent("key_down", time.perf_counter(), key=name))
                            elif message in (self.WM_KEYUP, self.WM_SYSKEYUP):
                                self._enqueue(HumanInputEvent("key_up", time.perf_counter(), key=name))
                return user32.CallNextHookEx(self._keyboard_hook, n_code, w_param, l_param)

            def mouse_proc(n_code, w_param, l_param):
                if n_code == self.HC_ACTION:
                    data = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                    if not self.is_injected(data.flags, data.dwExtraInfo, mouse=True):
                        message = int(w_param)
                        now = time.perf_counter()
                        if message == self.WM_MOUSEMOVE:
                            point = (int(data.pt.x), int(data.pt.y))
                            if self._last_mouse is not None:
                                dx = point[0] - self._last_mouse[0]
                                dy = point[1] - self._last_mouse[1]
                                if (dx or dy) and abs(dx) <= self.max_cursor_jump and abs(dy) <= self.max_cursor_jump:
                                    self._enqueue(HumanInputEvent("mouse_move", now, dx=dx, dy=dy))
                            self._last_mouse = point
                        elif message == self.WM_LBUTTONDOWN:
                            self._enqueue(HumanInputEvent("mouse_down", now, button="left"))
                        elif message == self.WM_RBUTTONDOWN:
                            self._enqueue(HumanInputEvent("mouse_down", now, button="right"))
                return user32.CallNextHookEx(self._mouse_hook, n_code, w_param, l_param)

            self._keyboard_proc = HOOKPROC(keyboard_proc)
            self._mouse_proc = HOOKPROC(mouse_proc)
            module = kernel32.GetModuleHandleW(None)
            self._keyboard_hook = user32.SetWindowsHookExW(self.WH_KEYBOARD_LL, self._keyboard_proc, module, 0)
            self._mouse_hook = user32.SetWindowsHookExW(self.WH_MOUSE_LL, self._mouse_proc, module, 0)
            if not self._keyboard_hook or not self._mouse_hook:
                raise ctypes.WinError()

            self._thread_id = int(kernel32.GetCurrentThreadId())
            self._ready.set()
            message = wintypes.MSG()
            while not self._stopped.is_set() and user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(message))
                user32.DispatchMessageW(ctypes.byref(message))
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            try:
                if self._keyboard_hook:
                    ctypes.windll.user32.UnhookWindowsHookEx(self._keyboard_hook)
                if self._mouse_hook:
                    ctypes.windll.user32.UnhookWindowsHookEx(self._mouse_hook)
            except Exception:
                pass
            self._keyboard_hook = self._mouse_hook = None
            self._ready.set()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread_id and self.supported():
            try:
                ctypes.windll.user32.PostThreadMessageW(int(self._thread_id), self.WM_QUIT, 0, 0)
            except Exception:
                pass
        try:
            self._events.put_nowait(None)
        except queue.Full:
            pass
        current = threading.current_thread()
        for thread in (self._hook_thread, self._dispatch_thread):
            if thread is not None and thread is not current:
                thread.join(timeout=0.8)
        self._hook_thread = None
        self._dispatch_thread = None
        self._thread_id = 0
