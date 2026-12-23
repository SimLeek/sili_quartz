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


def test_respawn_clears_hostile_mobs_only_in_the_dead_world():
    import jax.numpy as jnp

    from sili_quartz.worlds.craftax import CraftaxWorlds

    w = CraftaxWorlds(2, seed=4)
    st = w.state
    sp = jnp.asarray(w.spawn)
    z = st.zombies
    # a zombie right beside the spawn in both worlds, one far away in world 0
    pos = z.position.at[:, 0].set(sp + jnp.array([0, 1])).at[0, 1].set(sp[0] + jnp.array([20, 20]))
    mask = z.mask.at[:, 0].set(True).at[0, 1].set(True)
    mm = st.mob_map.at[jnp.arange(2), pos[:, 0, 0], pos[:, 0, 1]].set(True)
    w.state = st.replace(zombies=z.replace(position=pos, mask=mask, health=z.health.at[:, :2].set(5)),
                         mob_map=mm, player_health=st.player_health.at[0].set(0))
    w._respawn(np.array([True, False]))
    zm = np.asarray(w.state.zombies.mask)
    y, x = (int(v) for v in np.asarray(pos)[0, 0])
    assert not zm[0, 0] and not zm[0, 1] and zm[1, 0]  # every zombie gone in the dead world, none elsewhere
    assert not bool(np.asarray(w.state.mob_map)[0, y, x])


def test_reward_and_per_life_achievements():
    from sili_quartz.worlds.craftax import CraftaxWorlds

    w = CraftaxWorlds(2, seed=5)
    st = w.state
    # world 0 has 3 achievements this life, then dies: its flags clear, its life is recorded, its all-time
    # record keeps them
    w.state = st.replace(achievements=st.achievements.at[0, :3].set(True),
                         player_health=st.player_health.at[0].set(0))
    out = w.step(np.zeros(2, np.int64))
    assert out["reward"].dtype == np.float32 and out["reward"].shape == (2,)
    assert not np.asarray(w.state.achievements)[0].any()
    c = w.coverage[0]
    assert c.lives == [3] and c.achieved[:3].all() and c.report()["per_life"] == 3 / 22
