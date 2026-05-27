from __future__ import annotations

import argparse
from dataclasses import dataclass

from steam_rl.win32_window import active_window
from steam_rl.win32_window import find_windows_by_title
from steam_rl.win32_window import get_client_info
from steam_rl.win32_window import list_visible_windows
from steam_rl.win32_window import parse_hwnd


@dataclass(frozen=True)
class WindowInfo:
    window_id: str
    name: str
    x: int
    y: int
    width: int
    height: int


def _info(window_id: str) -> WindowInfo:
    info = get_client_info(parse_hwnd(window_id))
    return WindowInfo(
        window_id=str(info.hwnd),
        name=info.title,
        x=info.x,
        y=info.y,
        width=info.width,
        height=info.height,
    )


def _print_info(info: WindowInfo) -> None:
    print(f"window_id: {info.window_id}")
    print(f"name: {info.name}")
    print("game:")
    print(f"  window_id: {info.window_id}")
    print("capture:")
    print('  mode: "window"')
    print("# Current resolved game client rectangle:")
    print("# capture:")
    print('#   mode: "region"')
    print("#   region:")
    print(f"#     left: {info.x}")
    print(f"#     top: {info.y}")
    print(f"#     width: {info.width}")
    print(f"#     height: {info.height}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the HWND and capture config for a visible Windows game window.")
    parser.add_argument("--name", help="Window title substring to search for.")
    parser.add_argument("--id", help="Window HWND.")
    parser.add_argument("--focused", action="store_true", help="Use the currently focused window.")
    parser.add_argument("--list", action="store_true", help="List visible windows and exit.")
    args = parser.parse_args()

    if args.list:
        for info in list_visible_windows():
            print(f"{info.hwnd}\t{info.width}x{info.height}+{info.x}+{info.y}\t{info.title}")
        return

    if args.focused:
        _print_info(_info(str(active_window())))
        return

    if args.id:
        _print_info(_info(args.id))
        return

    if args.name:
        matches = find_windows_by_title(args.name)
        if not matches:
            raise SystemExit(f"No visible window matched: {args.name}")
        _print_info(_info(str(matches[0].hwnd)))
        if len(matches) > 1:
            print(f"# Note: {len(matches)} windows matched; printed the largest one.")
        return

    raise SystemExit("Use one of: --list, --focused, --id HWND, --name WINDOW_TITLE")


if __name__ == "__main__":
    main()
