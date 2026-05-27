from __future__ import annotations

import ctypes
import sys
import time
from abc import ABC, abstractmethod
from ctypes import wintypes
from typing import Any


class _KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [
        ("ki", _KeybdInput),
        ("mi", _MouseInput),
        ("hi", _HardwareInput),
    ]


class _Input(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _InputUnion),
    ]


class Controller(ABC):
    @abstractmethod
    def perform(self, keys: list[str], hold_seconds: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_held(self, keys: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def release_all(self) -> None:
        raise NotImplementedError


class DryRunController(Controller):
    def __init__(self) -> None:
        self.held: set[str] = set()

    def perform(self, keys: list[str], hold_seconds: float) -> None:
        print(f"[dry-run] keys={keys} hold={hold_seconds:.3f}s")

    def set_held(self, keys: list[str]) -> None:
        next_held = set(keys)
        pressed = sorted(next_held - self.held)
        released = sorted(self.held - next_held)
        if pressed or released:
            print(f"[dry-run] press={pressed} release={released}")
        self.held = next_held

    def release_all(self) -> None:
        if self.held:
            print(f"[dry-run] release_all={sorted(self.held)}")
        self.held.clear()


class SendInputController(Controller):
    def __init__(self, key_map: dict[str, str]) -> None:
        if sys.platform != "win32":
            raise RuntimeError("This project is configured for Windows training only.")

        self.key_map = key_map
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        self.user32.MapVirtualKeyW.restype = wintypes.UINT
        self.user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
        self.user32.SendInput.restype = wintypes.UINT
        self.special_keys = {
            "backspace": 0x08,
            "tab": 0x09,
            "enter": 0x0D,
            "return": 0x0D,
            "shift": 0x10,
            "ctrl": 0x11,
            "control": 0x11,
            "alt": 0x12,
            "escape": 0x1B,
            "esc": 0x1B,
            "space": 0x20,
            "left": 0x25,
            "up": 0x26,
            "right": 0x27,
            "down": 0x28,
            "insert": 0x2D,
            "delete": 0x2E,
            "home": 0x24,
            "end": 0x23,
            "pageup": 0x21,
            "pagedown": 0x22,
        }
        self.extended_keys = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}
        self.held_keys: set[str] = set()

    def _resolve_vk(self, key: str) -> int:
        mapped = self.key_map.get(key, key)
        normalized = str(mapped).strip()
        lowered = normalized.casefold()
        if lowered in self.special_keys:
            return self.special_keys[lowered]
        if len(normalized) == 1 and normalized.isascii():
            if normalized.isalpha():
                return ord(normalized.upper())
            if normalized.isdigit():
                return ord(normalized)
        if lowered.startswith("f") and lowered[1:].isdigit():
            number = int(lowered[1:])
            if 1 <= number <= 24:
                return 0x6F + number
        raise ValueError(f"Unsupported Windows key name: {mapped!r}")

    def _send_vk(self, vk: int, key_up: bool) -> None:
        input_keyboard = 1
        keyeventf_extendedkey = 0x0001
        keyeventf_keyup = 0x0002
        keyeventf_scancode = 0x0008
        mapvk_vk_to_vsc = 0

        scan_code = self.user32.MapVirtualKeyW(vk, mapvk_vk_to_vsc)
        flags = keyeventf_scancode
        if vk in self.extended_keys:
            flags |= keyeventf_extendedkey
        if key_up:
            flags |= keyeventf_keyup

        event = _Input(
            type=input_keyboard,
            union=_InputUnion(
                ki=_KeybdInput(
                    wVk=0,
                    wScan=scan_code,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = self.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event))
        if sent != 1:
            error = ctypes.get_last_error()
            raise OSError(error, f"SendInput failed for virtual key {vk}.")

    def perform(self, keys: list[str], hold_seconds: float) -> None:
        resolved = [self._resolve_vk(key) for key in keys]
        if not resolved:
            time.sleep(hold_seconds)
            return

        for vk in resolved:
            self._send_vk(vk, key_up=False)
        time.sleep(hold_seconds)
        for vk in reversed(resolved):
            self._send_vk(vk, key_up=True)

    def set_held(self, keys: list[str]) -> None:
        next_held = set(keys)
        for key in sorted(self.held_keys - next_held):
            self._send_vk(self._resolve_vk(key), key_up=True)
        for key in sorted(next_held - self.held_keys):
            self._send_vk(self._resolve_vk(key), key_up=False)
        self.held_keys = next_held

    def release_all(self) -> None:
        for key in sorted(self.held_keys, reverse=True):
            self._send_vk(self._resolve_vk(key), key_up=True)
        self.held_keys.clear()


def build_controller(config: dict[str, Any]) -> Controller:
    control_config = config.get("control", {})
    backend = str(control_config.get("backend", "sendinput")).casefold()
    key_map = control_config.get("key_map", {})

    if backend in {"sendinput", "auto"}:
        return SendInputController(key_map)
    if backend == "dry_run":
        return DryRunController()

    raise ValueError(f"Unsupported control.backend for Windows training: {backend}")
