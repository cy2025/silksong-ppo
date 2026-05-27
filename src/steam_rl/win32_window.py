from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Win32WindowInfo:
    hwnd: int
    title: str
    x: int
    y: int
    width: int
    height: int


def is_windows() -> bool:
    return sys.platform == "win32"


def require_windows() -> None:
    if not is_windows():
        raise RuntimeError("Win32 window helpers can only run on Windows.")


def set_process_dpi_aware() -> None:
    if not is_windows():
        return

    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness(2)
        return
    except OSError:
        pass
    except AttributeError:
        pass

    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SetProcessDPIAware()
    except OSError:
        pass
    except AttributeError:
        pass


def parse_hwnd(value: str | int) -> int:
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError("Empty window id.")
    return int(text, 0)


@lru_cache(maxsize=1)
def _user32() -> ctypes.WinDLL:
    require_windows()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.SetActiveWindow.argtypes = [wintypes.HWND]
    user32.SetActiveWindow.restype = wintypes.HWND
    user32.SetFocus.argtypes = [wintypes.HWND]
    user32.SetFocus.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.c_void_p]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    return user32


@lru_cache(maxsize=1)
def _kernel32() -> ctypes.WinDLL:
    require_windows()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    return kernel32


def _hwnd_value(hwnd: int | wintypes.HWND) -> int:
    value = getattr(hwnd, "value", hwnd)
    return int(value or 0)


def _raise_last_error(message: str) -> None:
    error = ctypes.get_last_error()
    if error:
        raise OSError(error, message)
    raise RuntimeError(message)


def is_window(hwnd: int) -> bool:
    user32 = _user32()
    return bool(user32.IsWindow(wintypes.HWND(hwnd)))


def window_title(hwnd: int) -> str:
    user32 = _user32()
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""

    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(wintypes.HWND(hwnd), buffer, length + 1)
    return buffer.value


def window_rect(hwnd: int) -> tuple[int, int, int, int]:
    set_process_dpi_aware()
    user32 = _user32()
    rect = wintypes.RECT()
    if not user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        _raise_last_error(f"Failed to read window rectangle for hwnd={hwnd}.")
    return (
        int(rect.left),
        int(rect.top),
        int(rect.right - rect.left),
        int(rect.bottom - rect.top),
    )


def client_rect(hwnd: int) -> tuple[int, int, int, int]:
    set_process_dpi_aware()
    user32 = _user32()
    rect = wintypes.RECT()
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        _raise_last_error(f"Failed to read client rectangle for hwnd={hwnd}.")

    point = wintypes.POINT(rect.left, rect.top)
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(point)):
        _raise_last_error(f"Failed to convert client origin for hwnd={hwnd}.")

    return (
        int(point.x),
        int(point.y),
        int(rect.right - rect.left),
        int(rect.bottom - rect.top),
    )


def get_window_info(hwnd: int) -> Win32WindowInfo:
    x, y, width, height = window_rect(hwnd)
    return Win32WindowInfo(
        hwnd=hwnd,
        title=window_title(hwnd) or "<unknown>",
        x=x,
        y=y,
        width=width,
        height=height,
    )


def get_client_info(hwnd: int) -> Win32WindowInfo:
    x, y, width, height = client_rect(hwnd)
    return Win32WindowInfo(
        hwnd=hwnd,
        title=window_title(hwnd) or "<unknown>",
        x=x,
        y=y,
        width=width,
        height=height,
    )


def list_visible_windows() -> list[Win32WindowInfo]:
    set_process_dpi_aware()
    user32 = _user32()
    windows: list[Win32WindowInfo] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_proc_type
    def callback(hwnd: wintypes.HWND, _lparam: wintypes.LPARAM) -> wintypes.BOOL:
        if not user32.IsWindowVisible(hwnd):
            return True
        hwnd_int = _hwnd_value(hwnd)
        title = window_title(hwnd_int)
        if not title:
            return True
        try:
            windows.append(get_window_info(hwnd_int))
        except (OSError, RuntimeError):
            return True
        return True

    if not user32.EnumWindows(callback, 0):
        _raise_last_error("Failed to enumerate visible windows.")
    return windows


def find_windows_by_title(title: str) -> list[Win32WindowInfo]:
    needle = title.casefold().strip()
    if not needle:
        raise ValueError("game.window_title is required when game.window_id is not set.")

    matches = [
        info
        for info in list_visible_windows()
        if needle in info.title.casefold()
    ]
    return sorted(matches, key=lambda item: item.width * item.height, reverse=True)


def active_window() -> int:
    user32 = _user32()
    hwnd = _hwnd_value(user32.GetForegroundWindow())
    if not hwnd:
        _raise_last_error("No foreground window is available.")
    return hwnd


def focus_window(hwnd: int, settle_seconds: float = 0.2) -> None:
    set_process_dpi_aware()
    user32 = _user32()
    kernel32 = _kernel32()

    if not is_window(hwnd):
        raise RuntimeError(f"Window id is not valid on this desktop: {hwnd}")

    sw_restore = 9
    sw_show = 5
    user32.ShowWindow(wintypes.HWND(hwnd), sw_restore)
    user32.ShowWindow(wintypes.HWND(hwnd), sw_show)
    user32.BringWindowToTop(wintypes.HWND(hwnd))

    current_thread = int(kernel32.GetCurrentThreadId())
    foreground_hwnd = _hwnd_value(user32.GetForegroundWindow())
    foreground_thread = int(user32.GetWindowThreadProcessId(wintypes.HWND(foreground_hwnd), None))
    target_thread = int(user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), None))

    attached_threads: list[int] = []
    for thread_id in {foreground_thread, target_thread}:
        if thread_id and thread_id != current_thread:
            if user32.AttachThreadInput(thread_id, current_thread, True):
                attached_threads.append(thread_id)

    try:
        user32.SetForegroundWindow(wintypes.HWND(hwnd))
        user32.SetActiveWindow(wintypes.HWND(hwnd))
        user32.SetFocus(wintypes.HWND(hwnd))
    finally:
        for thread_id in attached_threads:
            user32.AttachThreadInput(thread_id, current_thread, False)

    time.sleep(settle_seconds)
    if _hwnd_value(user32.GetForegroundWindow()) != hwnd:
        raise RuntimeError(
            "Failed to focus the game window. Click the game once, then retry; "
            "also make sure Python and the game are running at the same privilege level."
        )
