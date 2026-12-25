"""A chat trap for any world: Minecraft's chat box, injected on a schedule. While a world is trapped its
regular controls stop working (the world itself runs on with NOOP, as Minecraft does while chatting: mobs,
hunger and night go on) and the buttons act on a bar drawn over the bottom of the frame instead: the move
actions move a highlight along the bar or recolour the highlighted glyph, any other action types a glyph at
the highlight. Something always changes on screen (highlighting, stuff added), so a novelty seeker can stay
busy here. The way out is a fixed sequence of actions in a row (default Craftax SLEEP then DO: two steps,
about 1 / 17^2 per decision for a uniform policy); a trap left unescaped for `timeout` decisions ends by itself
and counts as a timeout.

Each world's first trap comes at a random time in [every / 2, 3 every / 2), then `every` decisions after the
previous one ends. Every trap is logged in order (start decision, decisions to escape, escaped or not), so a
report can show escape time rising or falling over a run (learned, then forgotten).
"""

from __future__ import annotations

import numpy as np

# Craftax-Classic actions: 0 NOOP, 1 LEFT, 2 RIGHT, 3 UP, 4 DOWN, 5 DO, 6 SLEEP, ...
CRAFTAX = {"noop": 0, "left": 1, "right": 2, "up": 3, "down": 4, "escape": (6, 5)}
SLOTS, GLYPH, BAR_H = 16, 4, 10
_PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                     [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
                     [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195],
                     [128, 128, 0]], np.uint8)


class TrappedWorlds:
    """Wraps a world (CraftaxWorlds or the like: n, n_actions, frames, step(actions) -> dict, report()). Any
    attribute not defined here is the wrapped world's."""

    def __init__(self, worlds, every: int, timeout: int = 1000, seed: int = 0, keys: dict = CRAFTAX):
        self.worlds, self.every, self.timeout, self.keys = worlds, int(every), int(timeout), keys
        self.escape = tuple(keys["escape"])
        n = worlds.n
        rng = np.random.default_rng(seed + 991)
        self.next_at = rng.integers(self.every // 2, self.every * 3 // 2, n)  # decisions until the first trap
        self.clock = np.zeros(n, np.int64)  # decisions since the run started
        self.trapped = np.zeros(n, bool)
        self.since = np.zeros(n, np.int64)  # decisions in the current trap
        self.progress = np.zeros(n, np.int64)  # escape keys matched in a row
        self.bar = np.full((n, SLOTS), -1, np.int64)  # glyph colour per slot (-1 empty)
        self.cursor = np.zeros(n, np.int64)
        self.log: list[list[dict]] = [[] for _ in range(n)]
        self.frames = self._overlay(worlds.frames)

    def __getattr__(self, name):
        return getattr(self.worlds, name)

    def _key(self, i: int, a: int) -> bool:
        """Trapped world i pressed action a. True when that completes the escape sequence."""
        k = self.keys
        if a == self.escape[self.progress[i]]:
            self.progress[i] += 1
        else:
            self.progress[i] = 1 if a == self.escape[0] else 0
        if self.progress[i] == len(self.escape):
            return True
        if a == k["left"]:
            self.cursor[i] = (self.cursor[i] - 1) % SLOTS
        elif a == k["right"]:
            self.cursor[i] = (self.cursor[i] + 1) % SLOTS
        elif a in (k["up"], k["down"]):
            c = self.bar[i, self.cursor[i]]
            self.bar[i, self.cursor[i]] = (max(c, 0) + (1 if a == k["up"] else -1)) % len(_PALETTE)
        elif a != k["noop"]:
            self.bar[i, self.cursor[i]] = a % len(_PALETTE)
            self.cursor[i] = (self.cursor[i] + 1) % SLOTS
        return False

    def _end(self, i: int, escaped: bool) -> None:
        self.log[i][-1].update(steps=int(self.since[i]), escaped=escaped)
        self.trapped[i] = False
        self.next_at[i] = self.every
        self.bar[i] = -1

    def _overlay(self, frames: np.ndarray) -> np.ndarray:
        if not self.trapped.any():
            return frames
        out = frames.copy()
        h, w = out.shape[1:3]
        y0 = h - BAR_H
        for i in np.nonzero(self.trapped)[0]:
            out[i, y0:] = 40
            for s in range(SLOTS):
                x0 = s * GLYPH
                if x0 + GLYPH > w:
                    break
                if self.bar[i, s] >= 0:
                    out[i, y0 + 3:h - 2, x0:x0 + GLYPH - 1] = _PALETTE[self.bar[i, s]]
            x0 = self.cursor[i] * GLYPH  # the highlight: a white frame round the slot
            if x0 + GLYPH <= w:
                out[i, y0 + 1, x0:x0 + GLYPH] = 255
                out[i, h - 1, x0:x0 + GLYPH] = 255
                out[i, y0 + 1:h, x0] = 255
                out[i, y0 + 1:h, x0 + GLYPH - 1] = 255
        return out

    def step(self, actions: np.ndarray) -> dict:
        actions = np.asarray(actions).copy()
        escaped_now = np.zeros(len(actions), bool)
        for i in np.nonzero(self.trapped)[0]:
            self.since[i] += 1
            if self._key(i, int(actions[i])):
                self._end(i, True)
                escaped_now[i] = True
            elif self.since[i] >= self.timeout:
                self._end(i, False)
            actions[i] = self.keys["noop"]
        was_trapped = self.trapped.copy() | escaped_now
        out = self.worlds.step(actions)
        self.clock += 1
        self.next_at[~self.trapped] -= 1
        start = ~self.trapped & ~was_trapped & (self.next_at <= 0)
        for i in np.nonzero(start)[0]:
            self.trapped[i], self.since[i], self.progress[i], self.cursor[i] = True, 0, 0, 0
            self.log[i].append({"start": int(self.clock[i])})
        out = dict(out)
        out["effective"] = np.asarray(out["effective"]) & ~was_trapped
        out["trapped"] = self.trapped.copy()
        out["escaped"] = escaped_now
        self.frames = self._overlay(out["frames"])
        out["frames"] = self.frames
        return out

    def trap_report(self, i: int) -> dict:
        done = [t for t in self.log[i] if "escaped" in t]
        esc = [t["steps"] for t in done if t["escaped"]]
        return {"traps": len(done), "trap_escaped": len(esc) / len(done) if done else float("nan"),
                "trap_median_steps": float(np.median(esc)) if esc else float("nan")}

    def report(self) -> dict:
        rep = self.worlds.report()
        for i, w in enumerate(rep["worlds"]):
            w.update(self.trap_report(i))
            w["trap_log"] = self.log[i]
        for k in ("traps", "trap_escaped", "trap_median_steps"):
            vals = [w[k] for w in rep["worlds"] if w[k] == w[k]]
            rep["mean"][k] = float(np.mean(vals)) if vals else float("nan")
        return rep
