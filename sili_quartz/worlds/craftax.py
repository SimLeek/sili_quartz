"""Craftax-Classic as persistent worlds for intrinsic RL, and how much of each world an agent got to know.

Craftax (Matthews et al. 2024, JAX) is Crafter (Hafner 2021) rewritten in JAX: a 64 x 64 tile 2D world
with trees, water, stone, coal, iron, diamonds, cows, zombies and skeletons, day and night, health, food,
drink and energy, and 17 actions (move 4 ways, do, sleep, place 4 things, make 6 tools). Pixel view:
7 x 9 tiles around the player plus 2 rows of inventory, 7 pixels a tile (63 x 63), padded here to the
column encoder's 64 x 64.

No extrinsic reward is used (the env's reward is dropped) and nothing resets: the time limit is off, and a
death (health 0 or lava) respawns the player at the world's spawn point with fresh vitals, keeping the
world (map, mobs, plants) and the inventory. Every world steps once per decision.

Coverage (how much of the world the agent learned about; `Coverage`, per world):
- levels: levels reached / levels in the world (Craftax-Classic has one);
- seen: map tiles ever in view / all map tiles;
- walked: tiles stood on / tiles reachable on foot from the spawn point at the start (flood fill over
  non-solid tiles; mining opens more, so this can exceed 1);
- actions: distinct actions performed / actions that can be performed (NOOP excluded). An action counts as
  performed when its outcome differs from NOOP's from the same state with the same random key (the world
  is stepped a second time with NOOP, without rendering): pressing "place table" without wood does
  nothing and does not count;
- achievements: Craftax's 22 achievements unlocked / 22 (evaluation only, never a reward).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSIC = "Craftax-Classic-Pixels-v1"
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

    def __post_init__(self):
        self.seen = np.zeros(self.map_shape, bool)
        self.walked = np.zeros(self.map_shape, bool)
        self.performed = np.zeros(self.n_actions, np.int64)
        self.achieved = np.zeros(self.n_achievements, bool)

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
                "deaths": self.deaths, "steps": self.steps}


class CraftaxWorlds:
    """n persistent Craftax-Classic worlds stepped together on the CPU (JAX). frames are uint8 (n, 64, 64, 3)."""

    def __init__(self, n: int, seed: int = 0, name: str = CLASSIC):
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic.constants import OBS_DIM, Achievement, Action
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

        def step_one(key, st, a):
            obs, st2, _r, done, _info = env.step_env(key, st, a, params)
            st_noop, _ = craftax_step(key, st, jnp.int32(self.noop), params, static)
            diff = jax.tree_util.tree_map(lambda x, y: jnp.any(x != y), st2, st_noop)
            effective = jnp.any(jnp.stack(jax.tree_util.tree_leaves(diff)))
            return obs, st2, done, effective

        self._reset = jax.jit(jax.vmap(reset_one))
        self._step = jax.jit(jax.vmap(step_one))
        self.key = jax.random.PRNGKey(seed)
        self.key, k = jax.random.split(self.key)
        obs, self.state = self._reset(jax.random.split(k, n))
        self.spawn = np.asarray(self.state.player_position).copy()
        self._fresh = self.state  # vitals to respawn with
        maps, pos = np.asarray(self.state.map), np.asarray(self.state.player_position)
        self.coverage = [Coverage(maps.shape[1:], OBS_DIM, self.n_actions, len(Achievement)) for _ in range(n)]
        for c, m, p in zip(self.coverage, maps, pos):
            c.start(m, p, self.solid)
        self.frames = self._frames(obs)

    @staticmethod
    def _frames(obs) -> np.ndarray:
        """(n, 63, 63, 3) float in [0, 1] -> (n, 64, 64, 3) uint8, padded at the bottom and right edge."""
        x = (np.asarray(obs) * 255.0 + 0.5).astype(np.uint8)
        out = np.zeros((x.shape[0], FRAME, FRAME, 3), np.uint8)
        out[:, :x.shape[1], :x.shape[2]] = x
        return out

    def _respawn(self, dead: np.ndarray) -> None:
        """Dead worlds: player back at its spawn with fresh vitals; world and inventory kept."""
        jnp = self.jnp
        d = jnp.asarray(dead)
        st, fr = self.state, self._fresh

        def pick(new, old):
            m = d.reshape((-1,) + (1,) * (old.ndim - 1))
            return jnp.where(m, new, old)

        self.state = st.replace(
            player_position=pick(jnp.asarray(self.spawn), st.player_position),
            player_health=pick(fr.player_health, st.player_health), player_food=pick(fr.player_food, st.player_food),
            player_drink=pick(fr.player_drink, st.player_drink), player_energy=pick(fr.player_energy, st.player_energy),
            is_sleeping=pick(fr.is_sleeping, st.is_sleeping), player_recover=pick(fr.player_recover, st.player_recover),
            player_hunger=pick(fr.player_hunger, st.player_hunger), player_thirst=pick(fr.player_thirst, st.player_thirst),
            player_fatigue=pick(fr.player_fatigue, st.player_fatigue))

    def step(self, actions: np.ndarray) -> dict:
        """One step of every world. actions (n,) int. Returns {"frames": (n, 64, 64, 3) uint8, "died": (n,) bool,
        "effective": (n,) bool (the action's outcome differed from NOOP's)}."""
        jax = self.jax
        self.key, k = jax.random.split(self.key)
        obs, st, done, eff = self._step(jax.random.split(k, self.n), self.state, self.jnp.asarray(actions, self.jnp.int32))
        self.state = st
        died, eff = np.asarray(done), np.asarray(eff)
        pos, ach = np.asarray(st.player_position), np.asarray(st.achievements)
        for i, c in enumerate(self.coverage):
            c.steps += 1
            c.visit(pos[i])
            if eff[i]:
                c.performed[int(actions[i])] += 1
            c.achieved |= ach[i]
            c.deaths += int(died[i])
        if died.any():
            self._respawn(died)
            obs = self._render()  # the respawned view
        frames = self._frames(obs)
        self.frames = frames
        return {"frames": frames, "died": died, "effective": eff}

    def _render(self):
        if not hasattr(self, "_render_fn"):
            self._render_fn = self.jax.jit(self.jax.vmap(self.env.get_obs))
        return self._render_fn(self.state)

    def report(self) -> dict:
        """Coverage averaged over the worlds, and each world's."""
        per = [c.report() for c in self.coverage]
        mean = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        return {"mean": mean, "worlds": per}
