"""Craftax-Classic as persistent worlds for intrinsic RL, and how much of each world an agent got to know.

Craftax (Matthews et al. 2024, JAX) is Crafter (Hafner 2021) rewritten in JAX: a 64 x 64 tile 2D world
with trees, water, stone, coal, iron, diamonds, cows, zombies and skeletons, day and night, health, food,
drink and energy, and 17 actions (move 4 ways, do, sleep, place 4 things, make 6 tools). Pixel view:
7 x 9 tiles around the player plus 2 rows of inventory, 7 pixels a tile (63 x 63), padded here to the
column encoder's 64 x 64.

No extrinsic reward is used by the agent and nothing resets: the time limit is off, and a
death (health 0 or lava) respawns the player at the world's spawn point with fresh vitals, keeping the
world (map, mobs, plants) and the inventory. Every world steps once per decision.

A respawn also removes every zombie, skeleton and arrow in that world (and their tiles in mob_map); new
ones spawn afterwards by the game's usual random rules (user, 2026-12-22). In Craftax a death ends the
episode and the next starts in a fresh world, so nothing waits at the spawn. Keeping the world without this made a loop: the zombie that killed the player stayed at the
spawn and killed it again, median 16 steps between deaths for a uniform-random agent, nearly every death
with a zombie at distance 1 (2026-12-22).

One change to the game (dig_saplings, on by default): DO on an unripe plant (a placed sapling) digs it up,
back into the inventory, leaving grass, as breaking a sapling does in Minecraft. In Craftax a planted sapling
is solid and permanent (DO on a ripe plant eats it back to a sapling), so an agent that plants around itself
is walled in until it dies: a uniform-random agent had 1 of 8 worlds fully boxed in by 6,000 steps and 1-3
saplings beside the player in the rest (2026-12-22).

Coverage (how much of the world the agent learned about; `Coverage`, per world):
- levels: levels reached / levels in the world (Craftax-Classic has one);
- seen: map tiles ever in view / all map tiles;
- walked: tiles stood on / tiles reachable on foot from the spawn point at the start (flood fill over
  non-solid tiles; mining opens more, so this can exceed 1);
- actions: distinct actions performed / actions that can be performed (NOOP excluded). An action counts as
  performed when its outcome differs from NOOP's from the same state with the same random key (the world
  is stepped a second time with NOOP, without rendering): pressing "place table" without wood does
  nothing and does not count;
- achievements: Craftax's 22 achievements unlocked / 22, ever (evaluation only, never a reward to the agent);
- per_life: achievements unlocked per life / 22, mean over finished lives (the last, unfinished life counts
  once there is no finished one). Comparable to Craftax's published "reward %", which is per episode and
  also counts 0.1 x health change.

The game's own reward (`step()`'s "reward": an achievement's first unlock in this life, plus 0.1 x the
health change) is returned for baselines that train on it (examples/craftax_ppo_rnn.py). A respawn clears
the game's achievement flags (they only feed that reward), so each life earns them again, as each episode
does in Craftax; Coverage.achieved keeps its own all-time record.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSIC = "Craftax-Classic-Pixels-v1"
# the inventory's items (state.inventory's fields; the vitals are drawn always, an item's icon once it is held)
ITEMS = ("wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
         "wood_sword", "stone_sword", "iron_sword")
FRAME = 64


def _solid_values():
    from craftax.craftax_classic.constants import SOLID_BLOCKS, BlockType

    return set(int(v) for v in np.asarray(SOLID_BLOCKS)) | {BlockType.LAVA.value, BlockType.OUT_OF_BOUNDS.value}


def reachable(walkable: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Tiles reachable from start in 4-neighbour steps over walkable (H, W) bool."""
    h, w = walkable.shape
    seen = np.zeros_like(walkable)
    stack = [start]
    seen[start] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and walkable[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    return seen


@dataclass
class Coverage:
    """One world's coverage counters (see the module docstring)."""
    map_shape: tuple[int, int]
    view: tuple[int, int]
    n_actions: int
    n_achievements: int
    n_levels: int = 1
    seen: np.ndarray = field(init=False)
    walked: np.ndarray = field(init=False)
    reach0: int = 0
    performed: np.ndarray = field(init=False)
    achieved: np.ndarray = field(init=False)
    level: int = 0
    deaths: int = 0
    steps: int = 0
    lives: list = field(default_factory=list)  # achievements unlocked in each finished life
    life_now: int = 0  # ... in the current life
    held_steps: int = 0  # steps with any item in the inventory (its icons shown in the frame's bottom rows)
    held: np.ndarray = field(init=False)  # each item kind (ITEMS) ever held

    def __post_init__(self):
        self.seen = np.zeros(self.map_shape, bool)
        self.walked = np.zeros(self.map_shape, bool)
        self.performed = np.zeros(self.n_actions, np.int64)
        self.achieved = np.zeros(self.n_achievements, bool)
        self.held = np.zeros(len(ITEMS), bool)

    def start(self, block_map: np.ndarray, pos: np.ndarray, solid: set[int]) -> None:
        walkable = ~np.isin(block_map, list(solid))
        self.reach0 = int(reachable(walkable, (int(pos[0]), int(pos[1]))).sum())
        self.visit(pos)

    def visit(self, pos: np.ndarray) -> None:
        y, x = int(pos[0]), int(pos[1])
        self.walked[y, x] = True
        ry, rx = self.view[0] // 2, self.view[1] // 2
        self.seen[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = True

    def report(self) -> dict:
        return {"levels": (self.level + 1) / self.n_levels,
                "seen": float(self.seen.mean()),
                "walked": float(self.walked.sum()) / max(self.reach0, 1),
                "actions": float((self.performed[1:] > 0).sum()) / (self.n_actions - 1),
                "achievements": float(self.achieved.mean()),
                "per_life": float(np.mean(self.lives if self.lives else [self.life_now])) / self.n_achievements,
                "deaths": self.deaths, "steps": self.steps,
                "inv_share": self.held_steps / max(self.steps, 1), "inv_kinds": float(self.held.mean()),
                "inv_ever": float(self.held.any())}


class CraftaxWorlds:
    """n persistent Craftax-Classic worlds stepped together on the CPU (JAX). frames are uint8 (n, 64, 64, 3)."""

    def __init__(self, n: int, seed: int = 0, name: str = CLASSIC, dig_saplings: bool = True):
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic.constants import DIRECTIONS, OBS_DIM, Achievement, Action, BlockType
        from craftax.craftax_classic.game_logic import craftax_step
        from craftax.craftax_env import make_craftax_env_from_name

        assert name == CLASSIC, "only Craftax-Classic so far"
        self.jax, self.jnp = jax, jnp
        self.n = n
        self.env = make_craftax_env_from_name(name, auto_reset=False)
        self.params = self.env.default_params.replace(max_timesteps=2 ** 30)  # no time limit
        static = self.env.static_env_params
        self.n_actions = len(Action)
        self.noop = Action.NOOP.value
        self.solid = _solid_values()
        env, params = self.env, self.params

        def reset_one(key):
            obs, st = env.reset(key, params)
            return obs, st

        def dig(st, a):
            """DO facing an unripe plant: the sapling back into the inventory, grass in its place, its growth
            slot freed; the action then counts as NOOP for the game (no second effect)."""
            pos = st.player_position + DIRECTIONS[st.player_direction]
            h, w = st.map.shape
            inb = (pos[0] >= 0) & (pos[0] < h) & (pos[1] >= 0) & (pos[1] < w)
            p0, p1 = jnp.clip(pos[0], 0, h - 1), jnp.clip(pos[1], 0, w - 1)
            hit = (a == Action.DO.value) & inb & (st.map[p0, p1] == BlockType.PLANT.value)
            new_map = st.map.at[p0, p1].set(jnp.where(hit, BlockType.GRASS.value, st.map[p0, p1]))
            inv = st.inventory.replace(sapling=jnp.minimum(9, st.inventory.sapling + hit.astype(jnp.int32)))
            here = jnp.all(st.growing_plants_positions == jnp.stack([p0, p1]), axis=-1) & st.growing_plants_mask
            mask = jnp.where(hit & here, False, st.growing_plants_mask)
            st = st.replace(map=new_map, inventory=inv, growing_plants_mask=mask)
            return st, jnp.where(hit, Action.NOOP.value, a), hit

        def step_one(key, st0, a):
            st, a, dug = dig(st0, a) if dig_saplings else (st0, a, jnp.bool_(False))
            obs, st2, r, done, _info = env.step_env(key, st, a, params)
            st_noop, _ = craftax_step(key, st0, jnp.int32(self.noop), params, static)
            diff = jax.tree_util.tree_map(lambda x, y: jnp.any(x != y), st2, st_noop)
            effective = jnp.any(jnp.stack(jax.tree_util.tree_leaves(diff)))
            return obs, st2, done, effective, dug, r

        self._reset = jax.jit(jax.vmap(reset_one))
        self._step = jax.jit(jax.vmap(step_one))
        self.key = jax.random.PRNGKey(seed)
        self.key, k = jax.random.split(self.key)
        obs, self.state = self._reset(jax.random.split(k, n))
        self.spawn = np.asarray(self.state.player_position).copy()
        self._fresh = self.state  # vitals to respawn with

        def clear_hostile(st, dead):
            """One world: if dead, drop every zombie, skeleton and arrow (cows stay)."""
            mob_map = st.mob_map
            out = {}
            for name in ("zombies", "skeletons", "arrows"):
                m = getattr(st, name)
                gone = m.mask & dead
                h, w = mob_map.shape
                py, px = jnp.clip(m.position[:, 0], 0, h - 1), jnp.clip(m.position[:, 1], 0, w - 1)
                if name != "arrows":  # arrows are not in mob_map
                    mob_map = mob_map.at[py, px].set(jnp.where(gone, False, mob_map[py, px]))
                out[name] = m.replace(mask=m.mask & ~gone)
            return st.replace(mob_map=mob_map, **out)

        self._clear_hostile = jax.jit(jax.vmap(clear_hostile))

        def held_and_facing(st):
            """One world: (items held (len(ITEMS),) int, the block type in front of the player)."""
            inv = jnp.stack([getattr(st.inventory, k) for k in ITEMS])
            h, w = st.map.shape
            f = st.player_position + jnp.asarray(DIRECTIONS)[st.player_direction]
            return inv, st.map[jnp.clip(f[0], 0, h - 1), jnp.clip(f[1], 0, w - 1)]

        self._held_facing = jax.jit(jax.vmap(held_and_facing))
        maps, pos = np.asarray(self.state.map), np.asarray(self.state.player_position)
        self.coverage = [Coverage(maps.shape[1:], OBS_DIM, self.n_actions, len(Achievement)) for _ in range(n)]
        for c, m, p in zip(self.coverage, maps, pos):
            c.start(m, p, self.solid)
        self.frames = self._frames(obs)
        self.facing = np.asarray(self._held_facing(self.state)[1])  # the block in front, at the next decision

    @staticmethod
    def _frames(obs) -> np.ndarray:
        """(n, 63, 63, 3) float in [0, 1] -> (n, 64, 64, 3) uint8, padded at the bottom and right edge."""
        x = (np.asarray(obs) * 255.0 + 0.5).astype(np.uint8)
        out = np.zeros((x.shape[0], FRAME, FRAME, 3), np.uint8)
        out[:, :x.shape[1], :x.shape[2]] = x
        return out

    def _respawn(self, dead: np.ndarray) -> None:
        """Dead worlds: player back at its spawn with fresh vitals and no achievement flags (a new life); world
        and inventory kept."""
        jnp = self.jnp
        d = jnp.asarray(dead)
        st, fr = self.state, self._fresh

        def pick(new, old):
            m = d.reshape((-1,) + (1,) * (old.ndim - 1))
            return jnp.where(m, new, old)

        st = self._clear_hostile(st, d)
        self.state = st.replace(
            player_position=pick(jnp.asarray(self.spawn), st.player_position),
            player_health=pick(fr.player_health, st.player_health), player_food=pick(fr.player_food, st.player_food),
            player_drink=pick(fr.player_drink, st.player_drink), player_energy=pick(fr.player_energy, st.player_energy),
            is_sleeping=pick(fr.is_sleeping, st.is_sleeping), player_recover=pick(fr.player_recover, st.player_recover),
            player_hunger=pick(fr.player_hunger, st.player_hunger), player_thirst=pick(fr.player_thirst, st.player_thirst),
            player_fatigue=pick(fr.player_fatigue, st.player_fatigue),
            achievements=pick(jnp.zeros_like(st.achievements), st.achievements))

    def step(self, actions: np.ndarray) -> dict:
        """One step of every world. actions (n,) int. Returns {"frames": (n, 64, 64, 3) uint8, "died": (n,) bool,
        "effective": (n,) bool (the action's outcome differed from NOOP's), "dug": (n,) bool (a sapling dug up),
        "reward": (n,) float32 (the game's reward; never used by the intrinsic agent), "facing": (n,) int (the block
        type in front of the player after the step: evaluation only, e.g. p(DO) facing a tree)}."""
        jax = self.jax
        self.key, k = jax.random.split(self.key)
        obs, st, done, eff, dug, rew = self._step(jax.random.split(k, self.n), self.state, self.jnp.asarray(actions, self.jnp.int32))
        self.state = st
        died, eff, dug = np.asarray(done), np.asarray(eff), np.asarray(dug)
        pos, ach = np.asarray(st.player_position), np.asarray(st.achievements)
        inv, facing = (np.asarray(x) for x in self._held_facing(st))
        for i, c in enumerate(self.coverage):
            c.steps += 1
            c.held |= inv[i] > 0
            c.held_steps += int((inv[i] > 0).any())
            c.visit(pos[i])
            if eff[i]:
                c.performed[int(actions[i])] += 1
            c.achieved |= ach[i]
            c.life_now = int(ach[i].sum())
            c.deaths += int(died[i])
            if died[i]:
                c.lives.append(c.life_now)
                c.life_now = 0
        if died.any():
            self._respawn(died)
            obs = self._render()  # the respawned view
            facing = np.asarray(self._held_facing(self.state)[1])
        self.facing = facing
        frames = self._frames(obs)
        self.frames = frames
        return {"frames": frames, "died": died, "effective": eff, "dug": dug, "reward": np.asarray(rew, np.float32),
                "facing": facing}

    def _render(self):
        if not hasattr(self, "_render_fn"):
            self._render_fn = self.jax.jit(self.jax.vmap(self.env.get_obs))
        return self._render_fn(self.state)

    def state_dict(self) -> dict:
        """Everything a continued run needs: every world's game state, the step key, spawns, coverage, the
        current frames and facing blocks (numpy / plain Python, for torch.save)."""
        return {"state": [np.asarray(x) for x in self.jax.tree_util.tree_leaves(self.state)],
                "key": np.asarray(self.key), "spawn": self.spawn.copy(), "coverage": self.coverage,
                "frames": self.frames.copy(), "facing": np.asarray(self.facing).copy()}

    def load_state_dict(self, d: dict) -> None:
        """Back to a state_dict() of worlds made with the same count and seed."""
        jax, jnp = self.jax, self.jnp
        leaves, tree = jax.tree_util.tree_flatten(self.state)
        assert len(leaves) == len(d["state"]), "a state_dict of different worlds"
        self.state = jax.tree_util.tree_unflatten(tree, [jnp.asarray(x) for x in d["state"]])
        self.key = jnp.asarray(d["key"])
        self.spawn, self.coverage = np.array(d["spawn"]), d["coverage"]
        self.frames, self.facing = np.array(d["frames"]), np.array(d["facing"])  # writable copies

    def report(self) -> dict:
        """Coverage averaged over the worlds, and each world's."""
        per = [c.report() for c in self.coverage]
        mean = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        return {"mean": mean, "worlds": per}
