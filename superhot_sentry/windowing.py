from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class WindowInfo:
    handle: int
    title: str
    rect: tuple[int, int, int, int]
    process_name: str = ""
    class_name: str = ""

    @property
    def width(self) -> int:
        return max(0, self.rect[2] - self.rect[0])

    @property
    def height(self) -> int:
        return max(0, self.rect[3] - self.rect[1])


class GameWindow:
    """Find and control the actual SUPERHOT game window.

    Older builds searched only by title substring. Because the control panel itself is named
    "SUPERHOT Sentry AI", the bot could select and recursively capture its own Qt window. This
    resolver excludes the current process and Sentry/overlay windows, then strongly prefers the
    SUPERHOT executable and Unity's window class.
    """

    EXCLUDED_TITLE_PARTS = ("sentry", "overlay")
    EXCLUDED_PROCESS_NAMES = ("python.exe", "pythonw.exe", "py.exe")

    def __init__(self, title_contains: str = "SUPERHOT") -> None:
        self.title_contains = title_contains
        self._hwnd: int | None = None
        self._own_pid = os.getpid()

    @property
    def supported(self) -> bool:
        return platform.system() == "Windows"

    @staticmethod
    def _process_name(hwnd: int) -> str:
        if platform.system() != "Windows":
            return ""
        try:
            import win32api
            import win32con
            import win32process

            _thread_id, pid = win32process.GetWindowThreadProcessId(hwnd)
            access = win32con.PROCESS_QUERY_INFORMATION | win32con.PROCESS_VM_READ
            handle = win32api.OpenProcess(access, False, pid)
            try:
                path = win32process.GetModuleFileNameEx(handle, 0)
            finally:
                win32api.CloseHandle(handle)
            return Path(path).name
        except Exception:
            return ""

    @staticmethod
    def _pid(hwnd: int) -> int:
        try:
            import win32process

            return int(win32process.GetWindowThreadProcessId(hwnd)[1])
        except Exception:
            return -1

    @staticmethod
    def _class_name(hwnd: int) -> str:
        try:
            import win32gui

            return str(win32gui.GetClassName(hwnd) or "")
        except Exception:
            return ""

    def _candidate_score(self, hwnd: int, title: str, process_name: str, class_name: str) -> float | None:
        title_l = title.casefold().strip()
        needle = self.title_contains.casefold().strip()
        process_l = process_name.casefold()
        class_l = class_name.casefold()

        if not title_l or needle not in title_l:
            return None
        if self._pid(hwnd) == self._own_pid:
            return None
        if any(part in title_l for part in self.EXCLUDED_TITLE_PARTS):
            return None
        if process_l in self.EXCLUDED_PROCESS_NAMES:
            return None
        if class_l.startswith("qt"):
            return None

        is_game_process = process_l.startswith("superhot")
        is_unity = class_l == "unitywndclass"
        is_exact_title = title_l == needle
        if not (is_game_process or is_unity or is_exact_title):
            return None

        area = self._window_area(hwnd)
        score = min(80.0, area / 40000.0)
        if is_game_process:
            score += 300.0
        if process_l == "superhot.exe":
            score += 80.0
        if is_unity:
            score += 150.0
        if is_exact_title:
            score += 70.0
        # Short titles are more likely to be the game than a launcher/dialog.
        score += max(0.0, 30.0 - len(title) * 0.5)
        return score

    def find(self) -> WindowInfo | None:
        if not self.supported:
            return None
        import win32gui

        matches: list[tuple[float, int, str, str, str]] = []

        def callback(hwnd: int, _extra: object) -> None:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            title = win32gui.GetWindowText(hwnd)
            process_name = self._process_name(hwnd)
            class_name = self._class_name(hwnd)
            score = self._candidate_score(hwnd, title, process_name, class_name)
            if score is not None:
                matches.append((score, hwnd, title, process_name, class_name))

        win32gui.EnumWindows(callback, None)
        if not matches:
            self._hwnd = None
            return None
        matches.sort(key=lambda item: item[0], reverse=True)
        self._hwnd = matches[0][1]
        return self.info()

    def _window_area(self, hwnd: int) -> int:
        import win32gui

        try:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            return max(0, right - left) * max(0, bottom - top)
        except Exception:
            return 0

    def info(self, client_area: bool = True) -> WindowInfo | None:
        if not self.supported or not self._hwnd:
            return None
        import win32gui

        if not win32gui.IsWindow(self._hwnd):
            self._hwnd = None
            return None
        # Never keep using a handle that now belongs to our own process or Sentry UI.
        title = win32gui.GetWindowText(self._hwnd)
        process_name = self._process_name(self._hwnd)
        class_name = self._class_name(self._hwnd)
        if self._candidate_score(self._hwnd, title, process_name, class_name) is None:
            self._hwnd = None
            return None
        if client_area:
            left, top = win32gui.ClientToScreen(self._hwnd, (0, 0))
            right_client, bottom_client = win32gui.GetClientRect(self._hwnd)[2:]
            right, bottom = win32gui.ClientToScreen(self._hwnd, (right_client, bottom_client))
        else:
            left, top, right, bottom = win32gui.GetWindowRect(self._hwnd)
        return WindowInfo(self._hwnd, title, (left, top, right, bottom), process_name, class_name)

    def is_foreground(self) -> bool:
        if not self.supported or not self._hwnd:
            return False
        try:
            import win32gui

            foreground = int(win32gui.GetForegroundWindow() or 0)
            if foreground == int(self._hwnd):
                return True
            if not foreground:
                return False
            # Unity can briefly expose a child/owned window as foreground. Treat any window from
            # the same SUPERHOT process as focused, but never accept the Sentry/overlay process.
            target_pid = self._pid(int(self._hwnd))
            foreground_pid = self._pid(foreground)
            if target_pid > 0 and foreground_pid == target_pid:
                return True
            GA_ROOT = 2
            return int(win32gui.GetAncestor(foreground, GA_ROOT) or 0) == int(self._hwnd)
        except Exception:
            return False

    def focus(self) -> bool:
        if not self.supported:
            return False
        if not self._hwnd and self.find() is None:
            return False
        import ctypes
        import time
        import win32api
        import win32con
        import win32gui
        import win32process

        hwnd = int(self._hwnd)
        user32 = ctypes.windll.user32
        for _attempt in range(3):
            try:
                if self.is_foreground():
                    return True
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

                foreground = int(win32gui.GetForegroundWindow() or 0)
                current_thread = int(win32api.GetCurrentThreadId())
                target_thread = int(win32process.GetWindowThreadProcessId(hwnd)[0])
                foreground_thread = int(win32process.GetWindowThreadProcessId(foreground)[0]) if foreground else 0
                attached_current = False
                attached_foreground = False
                try:
                    if target_thread and target_thread != current_thread:
                        attached_current = bool(user32.AttachThreadInput(current_thread, target_thread, True))
                    if foreground_thread and foreground_thread not in (current_thread, target_thread):
                        attached_foreground = bool(user32.AttachThreadInput(foreground_thread, target_thread, True))

                    # A harmless ALT press unlocks SetForegroundWindow on systems enforcing the
                    # foreground-lock timeout. It is released immediately.
                    user32.keybd_event(0x12, 0, 0, 0)
                    user32.keybd_event(0x12, 0, 0x0002, 0)
                    win32gui.BringWindowToTop(hwnd)
                    win32gui.SetForegroundWindow(hwnd)
                    try:
                        win32gui.SetActiveWindow(hwnd)
                        win32gui.SetFocus(hwnd)
                    except Exception:
                        pass
                finally:
                    if attached_foreground:
                        user32.AttachThreadInput(foreground_thread, target_thread, False)
                    if attached_current:
                        user32.AttachThreadInput(current_thread, target_thread, False)
                time.sleep(0.07)
                if self.is_foreground():
                    return True
            except Exception:
                time.sleep(0.05)
        return self.is_foreground()
