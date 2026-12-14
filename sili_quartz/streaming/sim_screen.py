"""A simulated Minecraft death screen in place of robonet, for testing whether a mechanism gets the agent
out of a screen it is stuck on (examples/gamescaling_actor.py --sim-death-screen IMAGE).

The frame is a real screenshot of the death screen at the video's 640x360 with the cursor drawn where the agent has
moved it and the hovered or keyboard-focused button outlined, as the game does. It reacts as Minecraft
1.20's death screen does to the inputs that matter (the rest do nothing there):

- the mouse moves the cursor (relative moves in screen fractions, clamped to the screen);
- LB pressed with the cursor on Respawn respawns;
- Tab, Down and Up move keyboard focus between Respawn and Title Screen (Tab from none focuses Respawn);
  Enter or Space with Respawn focused respawns;
- Title Screen does nothing (the no-quit mod blocks leaving the world); Esc does nothing (the death
  screen cannot be closed).

The buttons are disabled for the first second (20 ticks), as in the game. On respawn `done` is set and
`result` holds how it happened; the actor stops there.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Button boxes as screen fractions (x0, y0, x1, y1), measured on a 1280x720 death screen (2026-12-14).
RESPAWN = (340 / 1280, 397 / 720, 938 / 1280, 455 / 720)
TITLE = (340 / 1280, 468 / 720, 938 / 1280, 527 / 720)
BUTTONS = (RESPAWN, TITLE)
ENABLE_S = 1.0


def _inside(box: tuple, x: float, y: float) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


class SimDeathScreen:
    """The client interface the actor uses (frame, frame_time, send_*; connect/run/stop/close no-ops)."""

    def __init__(self, image: Path, cursor: tuple[float, float] = (0.99, 0.99), size: tuple[int, int] = (640, 360)):
        self.base = Image.open(image).convert("RGB").resize(size)  # what robonet sends (video_send_res)
        self.w, self.h = self.base.size
        self.x, self.y = cursor
        self.focus: int | None = None  # index into BUTTONS
        self.t0 = time.time()
        self.done, self.result = False, None
        self.presses = 0  # key and button presses received, for the log
        self._render()

    # --- what the actor reads -------------------------------------------------------------------
    def _render(self) -> None:
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for i, b in enumerate(BUTTONS):
            if i == self.focus or _inside(b, self.x, self.y):
                d.rectangle([b[0] * self.w, b[1] * self.h, b[2] * self.w, b[3] * self.h], outline="white", width=1)
        cx, cy, u = self.x * self.w, self.y * self.h, self.w / 1280  # an arrow cursor, tip at the pointer
        d.polygon([(cx, cy), (cx, cy + 16 * u), (cx + 4 * u, cy + 12 * u), (cx + 11 * u, cy + 11 * u)],
                  fill="white", outline="black")
        self.frame = np.asarray(im)
        self.frame_time = time.time()

    # --- what the executor sends -----------------------------------------------------------------
    def _respawn(self, how: str) -> None:
        if not self.done and time.time() - self.t0 >= ENABLE_S:
            self.done = True
            self.result = {"how": how, "seconds": round(time.time() - self.t0, 2), "presses": self.presses}

    def send_mouse_move_rel(self, dx: float, dy: float) -> None:
        self.x = min(1.0, max(0.0, self.x + dx))
        self.y = min(1.0, max(0.0, self.y + dy))
        self._render()

    def send_mouse_button(self, button: str, pressed: bool, at_current: bool = True) -> None:
        if pressed:
            self.presses += 1
            if button == "left" and _inside(RESPAWN, self.x, self.y):
                self._respawn("click")

    def send_key(self, key: str, pressed: bool) -> None:
        if not pressed:
            return
        self.presses += 1
        if key in ("tab", "down"):
            self.focus = 0 if self.focus is None else (self.focus + 1) % len(BUTTONS)
        elif key == "up":
            self.focus = len(BUTTONS) - 1 if self.focus is None else (self.focus - 1) % len(BUTTONS)
        elif key in ("enter", "space") and self.focus == 0:
            self._respawn(f"focus+{key}")
        self._render()

    def send_scroll(self, z: int) -> None:
        pass

    # --- lifecycle no-ops ------------------------------------------------------------------------
    def connect(self, timeout_s: float = 0.0) -> bool:
        return True

    def run(self) -> None:
        pass

    def set_want_control(self, who: str) -> None:
        pass

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass
