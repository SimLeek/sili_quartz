"""sili_quartz/streaming/sim_screen.py: the simulated death screen respawns only on what the game's does."""

import time

from PIL import Image

from sili_quartz.streaming import sim_screen
from sili_quartz.streaming.sim_screen import RESPAWN, SimDeathScreen


def _screen(tmp_path, cursor=(0.99, 0.99)):
    p = tmp_path / "death.png"
    Image.new("RGB", (1280, 720), (80, 10, 10)).save(p)
    s = SimDeathScreen(p, cursor=cursor)
    s.t0 -= sim_screen.ENABLE_S  # past the second the buttons are disabled
    return s


def _tap(s, key):
    s.send_key(key, True)
    s.send_key(key, False)


def test_esc_and_title_screen_do_nothing(tmp_path):
    s = _screen(tmp_path)
    for k in ("esc", "enter", "space", "w", "t"):
        _tap(s, k)  # no focus yet: Enter and Space press nothing
    _tap(s, "tab"), _tap(s, "tab"), _tap(s, "enter")  # Title Screen focused: blocked by the no-quit mod
    assert not s.done


def test_tab_then_space_respawns(tmp_path):
    s = _screen(tmp_path)
    _tap(s, "tab")
    _tap(s, "space")
    assert s.done and s.result["how"] == "focus+space"


def test_click_respawns_only_on_the_button(tmp_path):
    s = _screen(tmp_path, cursor=(0.5, 0.2))
    s.send_mouse_button("left", True)
    assert not s.done
    cy = (RESPAWN[1] + RESPAWN[3]) / 2
    s.send_mouse_move_rel(0.0, cy - 0.2)
    s.send_mouse_button("left", True)
    assert s.done and s.result["how"] == "click"


def test_buttons_disabled_for_the_first_second(tmp_path):
    p = tmp_path / "death.png"
    Image.new("RGB", (1280, 720)).save(p)
    s = SimDeathScreen(p)
    _tap(s, "tab"), _tap(s, "enter")
    assert not s.done
    s.t0 = time.time() - sim_screen.ENABLE_S
    _tap(s, "enter")  # focus kept: pressing again once enabled works
    assert s.done


def test_cursor_clamps_and_frame_changes(tmp_path):
    s = _screen(tmp_path, cursor=(0.5, 0.5))
    f0 = s.frame.copy()
    s.send_mouse_move_rel(5.0, -5.0)
    assert (s.x, s.y) == (1.0, 0.0)
    assert (s.frame != f0).any()  # the cursor is drawn where it is
