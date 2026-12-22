import numpy as np
import pytest

from sili_quartz.worlds.craftax import Coverage, reachable

craftax = pytest.importorskip("craftax")


def test_reachable_flood_fill():
    w = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 1]], bool)
    r = reachable(w, (0, 0))
    assert r.sum() == 3 and r[1, 1] and not r[2, 0]


def test_coverage_view_and_actions():
    c = Coverage((20, 20), (7, 9), n_actions=17, n_achievements=22)
    c.visit(np.array([10, 10]))
    assert c.seen.sum() == 7 * 9 and c.seen[7, 6] and c.seen[13, 14] and not c.seen[6, 10]
    c.performed[0] = 5  # NOOP never counts
    c.performed[3] = 1
    rep = c.report()
    assert rep["actions"] == 1 / 16 and rep["levels"] == 1.0


def test_worlds_step_respawn_and_effect():
    from sili_quartz.worlds.craftax import CraftaxWorlds

    w = CraftaxWorlds(3, seed=0)
    assert w.frames.shape == (3, 64, 64, 3) and w.frames.dtype == np.uint8
    out = w.step(np.zeros(3, np.int64))  # NOOP: never effective
    assert not out["effective"].any()
    out = w.step(np.array([1, 2, 3]))  # moves: the position changes unless blocked; facing changes anyway
    assert out["effective"].all()
    # kill world 1: it respawns at its spawn point with full health, the others untouched
    w.state = w.state.replace(player_health=w.state.player_health.at[1].set(0))
    out = w.step(np.zeros(3, np.int64))
    assert out["died"][1] and not out["died"][0]
    assert int(np.asarray(w.state.player_health)[1]) == 9
    assert (np.asarray(w.state.player_position)[1] == w.spawn[1]).all()
    rep = w.report()
    assert rep["worlds"][1]["deaths"] == 1 and 0 < rep["mean"]["seen"] < 1


def test_dig_up_a_sapling():
    import jax.numpy as jnp
    from craftax.craftax_classic.constants import Action, BlockType

    from sili_quartz.worlds.craftax import CraftaxWorlds

    w = CraftaxWorlds(1, seed=3)
    st = w.state
    y, x = (int(v) for v in np.asarray(st.player_position)[0])
    # face up (direction UP), put a planted sapling there, tracked as growing
    m = st.map.at[0, y - 1, x].set(BlockType.PLANT.value)
    st = st.replace(map=m, player_direction=st.player_direction.at[0].set(Action.UP.value),
                    growing_plants_positions=st.growing_plants_positions.at[0, 0].set(jnp.array([y - 1, x])),
                    growing_plants_mask=st.growing_plants_mask.at[0, 0].set(True))
    w.state = st
    sap0 = int(np.asarray(st.inventory.sapling)[0])
    out = w.step(np.array([Action.DO.value]))
    assert out["dug"][0] and out["effective"][0]
    assert int(np.asarray(w.state.map)[0, y - 1, x]) == BlockType.GRASS.value
    assert int(np.asarray(w.state.inventory.sapling)[0]) == min(9, sap0 + 1)
    assert not bool(np.asarray(w.state.growing_plants_mask)[0, 0])
