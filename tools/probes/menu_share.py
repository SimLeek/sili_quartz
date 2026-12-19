"""How much of a run the agent spends in menus, and whether that falls as menus stop being new.

    python tools/probes/menu_share.py --run RUN [--every 1] --out menu.jsonl

Reads the replay frames only (CPU, no model). A frame is "in the world" when the HUD is drawn
at full brightness: red heart pixels in the health row AND a bright hotbar region. Every menu
(pause, inventory, chat, settings, advancements, mods, death screen) dims or hides the HUD.
Checked on B1c_n2: the two cues disagree on 2 of 3607 frames. The hotbar region alone is fooled
by menu buttons drawn where the hotbar would be (mods list, Open to LAN), and the crosshair
shows faintly behind the dimmed pause menu, so neither is used alone. Fixed for the 640x360
replay at the run's GUI scale; poison (green hearts) would read as a menu.

Reports: menu_share (all frames), menu_share_first / menu_share_last (first and last fifth:
habituation if it falls), menu_entries (world -> menu switches per 1000 frames), longest_menu
(frames), and a 20-bin timeline.

Some menu play may be wanted (curiosity about a new screen); the trend is the reading. Before
action-aware prediction (TODO_intrinsic_rl.md, 10b) an opened menu is unpredictable from the
frame alone, so menus keep paying the predictor's surprise; after it they should not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

HEARTS = (slice(300, 322), slice(195, 310))   # health row, 640x360 replay
HOTBAR = (slice(330, 358), slice(195, 445))


def in_world(path: Path | Image.Image) -> bool:
    """The HUD is drawn (hearts and hotbar), on a 640x360 frame: a replay path or an image in memory."""
    im = path if isinstance(path, Image.Image) else Image.open(path)
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    h = a[HEARTS]
    r, g, b = h[..., 0], h[..., 1], h[..., 2]
    hearts = int(((r > 150) & (r > 2.5 * g) & (r > 2.5 * b)).sum())
    grey = a[HOTBAR].mean(-1)
    return hearts > 10 and float(np.percentile(grey, 99)) > 150


def summarize(flags: list[bool]) -> dict:
    n = len(flags)
    menu = np.array([not f for f in flags], dtype=float)
    q = max(1, n // 5)
    entries = sum(1 for i in range(1, n) if flags[i - 1] and not flags[i])
    longest = run = 0
    for m in menu:
        run = run + 1 if m else 0
        longest = max(longest, run)
    bins = np.array_split(menu, 20) if n >= 20 else [menu]
    return {"frames": n, "menu_share": round(float(menu.mean()), 4),
            "menu_share_first": round(float(menu[:q].mean()), 4), "menu_share_last": round(float(menu[-q:].mean()), 4),
            "menu_entries_per_1000": round(1000 * entries / max(n, 1), 2), "longest_menu": int(longest),
            "timeline": [round(float(b.mean()), 3) for b in bins]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1, help="use every k-th frame (longest_menu is in used frames)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    frames = sorted((a.run / "replay").glob("0*.jpg"))[::a.every]
    if not frames:
        raise SystemExit(f"no replay frames in {a.run}")
    row = {"run": a.run.name, "every": a.every, **summarize([in_world(f) for f in frames])}
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
