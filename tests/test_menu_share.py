import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


def _probe():
    path = Path(__file__).resolve().parents[1] / "tools" / "probes" / "menu_share.py"
    spec = importlib.util.spec_from_file_location("menu_share", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hud_frames_are_world_and_dimmed_or_buttons_are_menus(tmp_path):
    m = _probe()
    world = np.full((360, 640, 3), 40, np.uint8)
    world[305:315, 200:300] = (230, 30, 30)      # hearts
    world[340:350, 200:440] = 235                # bright hotbar
    menu_dim = (world * 0.4).astype(np.uint8)    # pause-style dimming
    menu_button = np.full((360, 640, 3), 20, np.uint8)
    menu_button[335:350, 280:545] = 200          # a "Done" button where the hotbar would be
    for name, img in (("w", world), ("d", menu_dim), ("b", menu_button)):
        Image.fromarray(img).save(tmp_path / f"{name}.png")
    assert m.in_world(tmp_path / "w.png")
    assert not m.in_world(tmp_path / "d.png") and not m.in_world(tmp_path / "b.png")


def test_summary_reports_share_trend_entries_and_longest_stay():
    m = _probe()
    flags = [False] * 20 + [True] * 60 + [False, False, False, True] + [True] * 16  # 100 frames
    s = m.summarize(flags)
    assert s["frames"] == 100 and s["menu_share"] == 0.23
    assert s["menu_share_first"] == 1.0 and s["menu_share_last"] == 0.15
    assert s["longest_menu"] == 20 and s["menu_entries_per_1000"] == 10.0 and len(s["timeline"]) == 20
