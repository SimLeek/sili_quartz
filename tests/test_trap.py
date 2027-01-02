import numpy as np

from sili_quartz.worlds.trap import BAR_H, TrappedWorlds


class Stub:
    """A world that records the actions it gets; frames all zero."""

    def __init__(self, n):
        self.n, self.n_actions, self.got = n, 17, []
        self.frames = np.zeros((n, 64, 64, 3), np.uint8)

    def step(self, actions):
        self.got.append(np.asarray(actions).copy())
        return {"frames": self.frames, "died": np.zeros(self.n, bool), "effective": np.ones(self.n, bool)}

    def report(self):
        return {"mean": {}, "worlds": [{} for _ in range(self.n)]}


def _trap_now(w, i):
    while not w.trapped[i]:
        w.step(np.zeros(w.n, np.int64))


def test_trap_blocks_controls_draws_and_escapes_on_the_sequence():
    w = TrappedWorlds(Stub(2), every=10, timeout=100, seed=0)
    _trap_now(w, 0)
    out = w.step(np.array([3, 3]))  # trapped world 0's UP goes to the bar, the world gets NOOP
    assert w.worlds.got[-1][0] == 0 and not out["effective"][0]
    w.step(np.array([7, 0]))  # a glyph typed at the highlight
    assert w.bar[0, 0] >= 0 and w.cursor[0] == 1
    assert (w.frames[0, -BAR_H:] != 0).any()  # the bar is on screen
    w.step(np.array([6, 0]))
    w.step(np.array([1, 0]))  # SLEEP then LEFT: no escape, the sequence restarts
    assert w.trapped[0]
    w.step(np.array([6, 0]))
    out = w.step(np.array([5, 0]))  # SLEEP then DO: out
    assert not w.trapped[0] and out["escaped"][0]
    assert w.log[0][0]["escaped"] and w.log[0][0]["steps"] == 6
    assert (w.frames[0] == 0).all()


def test_trap_times_out_and_comes_back():
    w = TrappedWorlds(Stub(1), every=5, timeout=4, seed=1)
    _trap_now(w, 0)
    for _ in range(4):
        w.step(np.array([0]))
    assert not w.trapped[0] and w.log[0][0] == {"start": w.log[0][0]["start"], "steps": 4, "escaped": False}
    for _ in range(6):
        w.step(np.array([0]))
    assert w.trapped[0] and len(w.log[0]) == 2
    rep = w.report()
    assert rep["mean"]["traps"] == 1 and rep["mean"]["trap_escaped"] == 0.0
