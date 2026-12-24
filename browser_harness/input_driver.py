from datetime import datetime
from pathlib import Path
import re
import subprocess
import time
from pynput.keyboard import Controller as KeyboardController, Key
from pynput.mouse import Button, Controller as MouseController

from browser_harness.config import settings
from browser_harness.schemas import ScreenAction

SPECIAL_KEYS = {
    "enter": Key.enter,
    "return": Key.enter,
    "tab": Key.tab,
    "esc": Key.esc,
    "escape": Key.esc,
    "space": Key.space,
    "backspace": Key.backspace,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "cmd": Key.cmd,
    "command": Key.cmd,
    "ctrl": Key.ctrl,
    "alt": Key.alt,
    "shift": Key.shift,
}


def capture_screenshot(output_dir: str, tag: str) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", tag)[:40]
    path = out / f"{ts}_{safe_tag}.png"
    subprocess.run(
        ["screencapture", "-x", str(path)],
        check=True,
        timeout=10,
    )
    return path


class OSInputDriver:
    def __init__(self) -> None:
        self.mouse = MouseController()
        self.keyboard = KeyboardController()

    def _resolve_key(self, name: str):
        key = name.strip().lower()
        if key in SPECIAL_KEYS:
            return SPECIAL_KEYS[key]
        if len(key) == 1:
            return key
        raise ValueError(f"Unsupported key: {name}")

    def execute(self, action: ScreenAction) -> str:
        act = action.action
        if act == "click_xy":
            self.mouse.position = (action.x, action.y)
            self.mouse.click(Button.left, 1)
            time.sleep(settings.action_delay_sec)
            return f"click_xy ({action.x}, {action.y})"

        if act == "type_text":
            self.keyboard.type(action.text)
            time.sleep(settings.action_delay_sec)
            return f'type_text "{action.text}"'

        if act == "type_xy":
            self.mouse.position = (action.x, action.y)
            self.mouse.click(Button.left, 1)
            time.sleep(0.15)
            self.keyboard.type(action.text)
            time.sleep(settings.action_delay_sec)
            return f'type_xy ({action.x}, {action.y}) "{action.text}"'

        if act == "press":
            key = self._resolve_key(action.text)
            self.keyboard.press(key)
            self.keyboard.release(key)
            time.sleep(settings.action_delay_sec)
            return f"press {action.text}"

        if act == "hotkey":
            parts = [self._resolve_key(p) for p in action.text.split("+")]
            for p in parts:
                self.keyboard.press(p)
            try:
                time.sleep(0.05)
            finally:
                for p in reversed(parts):
                    self.keyboard.release(p)
            time.sleep(settings.action_delay_sec)
            return f"hotkey {action.text}"

        if act == "scroll":
            dy = -6 if action.direction != "up" else 6
            self.mouse.scroll(0, dy)
            time.sleep(settings.action_delay_sec)
            return f"scroll {action.direction or 'down'}"

        if act == "wait":
            time.sleep(2.0)
            return "wait 2s"

        if act == "done":
            return f"done: {action.summary or ''}"

        return "noop: unhandled"