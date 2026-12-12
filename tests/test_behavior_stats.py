"""tools/behavior_stats.py: menus opened and closed again between two play frames (menu flashes)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import behavior_stats as bs  # noqa: E402


def _acts(*texts, dt=0.4):
    return [{"n": i + 1, "t": 100.0 + i * dt, "parsed": True,
             "text": f"<|action_start|>0 0 0 ; {t}<|action_end|>"} for i, t in enumerate(texts)]


def _play(acts, **other):
    return {a["n"]: other.get(f"f{a['n']}", "play") for a in acts} | {len(acts) + 1: "play", len(acts) + 2: "play"}


def test_pairs_within_steps():
    g = [{"E"}, set(), {"E"}, {"Esc"}, set(), {"Esc"}]
    assert bs.menu_pairs(g, set()) == [(0, 2, "inventory"), (3, 5, "pause")]
    assert bs.menu_pairs(g, {"E"}) == [(2, 3, "inventory")]  # E held from the last chunk: no edge at step 0
    assert bs.menu_pairs([{"Esc"}, {"E"}, set(), {"E"}, set(), set()], set()) == []  # E does nothing in pause


def test_flash_inside_one_chunk_between_play_frames():
    acts = _acts("E ; ; E ; ; ;", "; ; ; ; ; ;", "; ; ; ; ; ;")
    summary, fl = bs.menu_flashes(acts, _play(acts))
    assert [(f["n"], f["kind"], f["chunks"]) for f in fl] == [(1, "inventory", 1)]
    assert abs(fl[0]["open_s"] - 2 / 30) < 1e-3 and summary["flashes"] == 1


def test_flash_across_two_chunks_counts_once():
    acts = _acts("; ; ; ; ; E", "; E ; ; ; ;", "; ; ; ; ; ;", "; ; ; ; ; ;")
    _, fl = bs.menu_flashes(acts, _play(acts))
    assert [(f["n"], f["chunks"]) for f in fl] == [(1, 2)]
    assert abs(fl[0]["open_s"] - (0.4 - 4 / 30)) < 1e-3  # pressed at step 5, held to the next chunk, closed at its step 1


def test_no_flash_when_a_bounding_frame_shows_a_menu():
    acts = _acts("E ; ; E ; ; ;", "; ; ; ; ; ;", "; ; ; ; ; ;")
    _, fl = bs.menu_flashes(acts, _play(acts, f2="inventory"))  # the inventory was open before the chunk ran
    assert fl == []


def test_one_frame_inventory():
    acts = _acts(*["; ; ; ; ; ;"] * 5)
    summary, _ = bs.menu_flashes(acts, _play(acts, f3="inventory"))
    assert summary["one_frame_inventory"] == 1


def test_bursts_group_presses_and_name_patterns():
    acts = _acts("E ; ; E ; ; ;", "; ; ; ; ; ;", "; ; ; ; ; ;", "; ; ; ; ; ;", "Esc ; ; Esc ; ; Esc ;", "; ; ; ; ; ;",
                 "; ; ; ; ; ;", "; ; ; ; ; ;", "E ; ; ; ; ;")
    b = bs.menu_bursts(acts)
    assert dict(b["top_bursts"]) == {"E E": 1, "Esc Esc Esc": 1} and b["same_key_share"] == 1.0


def test_frame_class_tells_play_from_inventory_menus_and_death(tmp_path):
    import numpy as np
    from PIL import Image

    world = np.full((360, 640, 3), 40, np.uint8)
    world[305:315, 200:300] = (230, 30, 30)      # hearts
    world[340:350, 200:440] = 235                # bright hotbar
    pause = (world * 0.4).astype(np.uint8)       # the pause menu dims the world and the HUD
    inventory = world.copy()
    inventory[80:280, 200:440] = 198             # the inventory's light grey panel
    death = np.full((360, 640, 3), 40, np.uint8)
    death[..., 0] = 120                          # the red overlay, no HUD
    for name, img in (("w", world), ("p", pause), ("i", inventory), ("d", death)):
        Image.fromarray(img).save(tmp_path / f"{name}.png")
    assert [bs.frame_class(tmp_path / f"{n}.png") for n in "wpid"] == ["play", "menu", "inventory", "death"]

