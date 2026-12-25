"""Pokémon Red / Blue (Game Boy, run by PyBoy) as persistent worlds for intrinsic RL, and how far each got.

A real video game with both kinds of screen: standing still mostly shows the same frame (an agent that
only seeks change gets bored), and some places keep changing whatever the agent does (animated water and
flowers, NPCs pacing at random, the Game Corner's slot reels): a noisy TV. A frame-novelty agent is known to
get stuck in Pallet Town watching the water and the NPCs (Whidden's Pokémon Red agent, 2023).

Nothing resets: a world boots from power-on (or --state, a PyBoy save state) and plays on; a blackout
(every party Pokémon fainted) sends the player back to the last Pokémon Center, as the game does. Worlds
differ by a seed-drawn number of idle frames at boot (the game's random numbers depend on timing).

The ROM is the user's own copy (Red and Blue share every address used here); it is never committed.

One decision = one button: press it for `press_frames` frames, then run to `frames_per_action` frames
(24 frames = 0.4 s at 60 fps, about one walking step). Buttons: ACTIONS (noop and the 8 Game Boy buttons).

Progress (`PokemonCoverage`, per world, read from RAM after every decision; addresses from the Data Crystal
RAM map of Red / Blue (US), datacrystal.tcrf.net/wiki/Pokémon_Red_and_Blue/RAM_map, except where marked
"pret", from the pret/pokered disassembly, to verify against the ROM):
- maps: distinct map numbers stood on (D35E);
- tiles: distinct (map, x, y) stood on (D362 x, D361 y);
- badges: gym badges held (D356, one bit each, 8);
- dex_seen / dex_owned: Pokédex flags set (D30A-D31C seen, D2F7-D309 owned, 151 Pokémon);
- party / level_sum: party size (D163) and the sum of its levels (D18C, stride 0x2C);
- events: story event flags set (pret wEventFlags, D747-D886: trainers beaten, items taken, key events);
- talked: distinct people, signs and objects talked to: a text box opened (pret wTileMap C3A0, its top
  border at row 12) right after A, from a screen with no box or menu on it (no box corner anywhere in the
  tile map: the start menu's own prompts do not count), outside a battle (D057 = 0), keyed by the map and
  the tile the player faces (pret facing direction C109: 0 down, 4 up, 8 left, 12 right);
- battles: battles started (D057 going from 0 to nonzero).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACTIONS = ("noop", "up", "down", "left", "right", "a", "b", "start", "select")

MAP, Y, X, BADGES, IN_BATTLE, PARTY_N, LEVEL1 = 0xD35E, 0xD361, 0xD362, 0xD356, 0xD057, 0xD163, 0xD18C
DEX_OWNED, DEX_SEEN, DEX_BYTES = 0xD2F7, 0xD30A, 19
EVENTS, EVENTS_END = 0xD747, 0xD886  # pret
TILEMAP, FACING = 0xC3A0, 0xC109  # pret
BOX_TOP = (0x79, 0x7A, 0x7B)  # pret charmap: the text box's top-left corner, edge, top-right corner
FACE = {0: (0, 1), 4: (0, -1), 8: (-1, 0), 12: (1, 0)}  # facing -> (dx, dy)


def _bits(mem, start: int, n_bytes: int, limit: int | None = None) -> int:
    v = sum(bin(mem[start + i]).count("1") for i in range(n_bytes))
    if limit is not None:  # the last Pokédex byte holds one unused bit (152)
        v = min(v, limit)
    return v


@dataclass
class PokemonCoverage:
    maps: set = field(default_factory=set)
    tiles: set = field(default_factory=set)
    talked: set = field(default_factory=set)
    badges: int = 0
    dex_seen: int = 0
    dex_owned: int = 0
    party: int = 0
    level_sum: int = 0
    events: int = 0
    battles: int = 0
    steps: int = 0

    def report(self) -> dict:
        return {"maps": len(self.maps), "tiles": len(self.tiles), "talked": len(self.talked),
                "badges": self.badges, "dex_seen": self.dex_seen, "dex_owned": self.dex_owned,
                "party": self.party, "level_sum": self.level_sum, "events": self.events,
                "battles": self.battles, "steps": self.steps}


def any_box(mem) -> bool:
    """A box or menu anywhere on screen: a top-left box corner in the 20 x 18 tile map."""
    return any(mem[TILEMAP + k] == BOX_TOP[0] for k in range(20 * 18))


def text_box_open(mem) -> bool:
    row = TILEMAP + 12 * 20
    return mem[row] == BOX_TOP[0] and mem[row + 1] == BOX_TOP[1] and mem[row + 19] == BOX_TOP[2]


class PokemonWorlds:
    def __init__(self, n: int, rom: str, seed: int = 0, state: str | None = None, frames_per_action: int = 24,
                 press_frames: int = 8, max_idle_boot: int = 600):
        from pyboy import PyBoy

        self.n, self.fpa, self.press = n, frames_per_action, press_frames
        self.n_actions = len(ACTIONS)
        rng = np.random.default_rng(seed)
        self.games = []
        for _ in range(n):
            g = PyBoy(rom, window="null", sound_emulated=False)
            g.set_emulation_speed(0)
            if state:
                with open(state, "rb") as f:
                    g.load_state(f)
            g.tick(int(rng.integers(1, max_idle_boot + 1)), False)
            self.games.append(g)
        self.coverage = [PokemonCoverage() for _ in range(n)]
        self.was_box = [False] * n
        self.was_clear = [False] * n  # no box or menu on screen at the last read
        self.was_battle = [False] * n
        for i in range(n):
            self._read(i, pressed_a=False)
        self.frames = self._render()

    def _render(self) -> np.ndarray:
        for g in self.games:
            g.tick(1, True)
        return np.stack([np.asarray(g.screen.ndarray)[..., :3] for g in self.games]).copy()

    def _read(self, i: int, pressed_a: bool) -> None:
        mem, c = self.games[i].memory, self.coverage[i]
        m, x, y = mem[MAP], mem[X], mem[Y]
        battle = mem[IN_BATTLE] != 0
        c.maps.add(m)
        if not battle:
            c.tiles.add((m, x, y))
        c.badges = bin(mem[BADGES]).count("1")
        c.dex_seen = _bits(mem, DEX_SEEN, DEX_BYTES, 151)
        c.dex_owned = _bits(mem, DEX_OWNED, DEX_BYTES, 151)
        c.party = min(mem[PARTY_N], 6)
        c.level_sum = sum(mem[LEVEL1 + 0x2C * k] for k in range(c.party))
        c.events = _bits(mem, EVENTS, EVENTS_END - EVENTS + 1)
        if battle and not self.was_battle[i]:
            c.battles += 1
        box = text_box_open(mem)
        if box and not self.was_box[i] and pressed_a and self.was_clear[i] and not battle:
            dx, dy = FACE.get(mem[FACING], (0, 0))
            c.talked.add((m, x + dx, y + dy))
        self.was_box[i], self.was_battle[i], self.was_clear[i] = box, battle, not any_box(mem)

    def step(self, actions: np.ndarray) -> dict:
        before = self.frames
        for i, (g, a) in enumerate(zip(self.games, actions)):
            name = ACTIONS[int(a)]
            if name != "noop":
                g.button(name, self.press)
            g.tick(self.fpa - 1, False)
            self.coverage[i].steps += 1
            self._read(i, pressed_a=name == "a")
        self.frames = self._render()
        changed = (self.frames != before).reshape(self.n, -1).any(1)
        return {"frames": self.frames, "changed": changed, "died": np.zeros(self.n, bool),
                "effective": changed, "dug": np.zeros(self.n, bool), "reward": np.zeros(self.n, np.float32)}

    def report(self) -> dict:
        worlds = [c.report() for c in self.coverage]
        mean = {k: float(np.mean([w[k] for w in worlds])) for k in worlds[0]}
        return {"mean": mean, "worlds": worlds}

    def close(self) -> None:
        for g in self.games:
            g.stop(save=False)
