import os

import numpy as np
import pytest

from sili_quartz.worlds import pokemon as P


class FakeMem(dict):
    def __getitem__(self, k):
        return self.get(k, 0)


class FakeGame:
    def __init__(self, mem):
        self.memory = mem


def _world(mem):
    w = P.PokemonWorlds.__new__(P.PokemonWorlds)
    w.games, w.coverage, w.was_box, w.was_battle = [FakeGame(mem)], [P.PokemonCoverage()], [False], [False]
    w.was_clear = [False]
    return w


def test_progress_read_from_ram():
    mem = FakeMem({P.MAP: 12, P.X: 5, P.Y: 7, P.BADGES: 0b101, P.PARTY_N: 2, P.LEVEL1: 6, P.LEVEL1 + 0x2C: 9,
                   P.DEX_SEEN: 0b111, P.DEX_OWNED: 0b1, P.EVENTS: 0b11, P.EVENTS_END: 0b1})
    w = _world(mem)
    w._read(0, pressed="noop")
    r = w.coverage[0].report()
    assert (r["maps"], r["tiles"], r["badges"], r["party"], r["level_sum"]) == (1, 1, 2, 2, 15)
    assert (r["dex_seen"], r["dex_owned"], r["events"], r["talked"], r["battles"]) == (3, 1, 3, 0, 0)


def test_talked_counts_a_new_box_after_a_outside_battle_once():
    mem = FakeMem({P.MAP: 3, P.X: 4, P.Y: 4, P.FACING: 4})  # facing up
    w = _world(mem)
    row = P.TILEMAP + 12 * 20
    w._read(0, pressed="a")  # no box: nothing
    mem[row], mem[row + 1], mem[row + 19] = P.BOX_TOP
    w._read(0, pressed="noop")  # a box, but not after A (e.g. a cutscene)
    assert w.coverage[0].talked == set()
    mem[row] = 0
    w._read(0, pressed="noop")  # a clear screen
    mem[row] = P.BOX_TOP[0]
    w._read(0, pressed="a")
    w._read(0, pressed="a")  # the same box still open: counted once
    assert w.coverage[0].talked == {(3, 4, 3)}
    mem[row] = 0
    w._read(0, pressed="noop")
    mem[P.IN_BATTLE], mem[row] = 1, P.BOX_TOP[0]
    w._read(0, pressed="a")  # battle text: not a conversation; a battle starts
    assert len(w.coverage[0].talked) == 1 and w.coverage[0].battles == 1
    mem[P.IN_BATTLE], mem[row] = 0, 0
    mem[P.TILEMAP + 30] = P.BOX_TOP[0]  # a menu on screen (e.g. the start menu)
    w._read(0, pressed="noop")
    mem[row] = P.BOX_TOP[0]
    w._read(0, pressed="a")  # its prompt opens after A: not a conversation
    assert len(w.coverage[0].talked) == 1


def test_menu_episodes_from_a_clear_screen():
    mem = FakeMem({P.MAP: 3})
    w = _world(mem)
    w._read(0, pressed="noop")  # clear
    mem[P.TILEMAP + 30] = P.BOX_TOP[0]  # the start menu opens
    w._read(0, pressed="start")
    w._read(0, pressed="down")
    w._read(0, pressed="a")  # a sub-menu: still in it
    mem[P.TILEMAP + 30] = 0
    w._read(0, pressed="b")  # back on a clear screen: one menu of 3 decisions
    r = w.coverage[0].report()
    assert (r["menu_opens"], r["start_opens"], r["menu_steps"], r["menu_median"], r["menu_longest"]) == (1, 1, 3, 3.0, 3)


@pytest.mark.skipif(not os.environ.get("POKEMON_ROM"), reason="needs the user's ROM (POKEMON_ROM=path)")
def test_real_game_boots_and_steps():
    w = P.PokemonWorlds(2, os.environ["POKEMON_ROM"], seed=0)
    assert w.frames.shape == (2, 144, 160, 3) and w.frames.dtype == np.uint8
    for _ in range(20):
        out = w.step(np.array([7, 5]))  # start, A: through the title screen
    r = w.report()["worlds"][0]
    assert r["badges"] == 0 and r["dex_owned"] == 0 and r["steps"] == 20
    assert out["changed"].shape == (2,)
    w.close()
