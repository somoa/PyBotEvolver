"""Batched world state.

A :class:`World` holds ``E`` independent simulation worlds side by side as
struct-of-arrays. Every robot/prey/nest attribute is an array whose first axis is the
world index, so one simulation step advances all worlds with a handful of NumPy
operations. This replaces the per-object Java model (``PhysicalObject`` subclasses).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .kernels import noise_source

FAR_AWAY = 1e6  # position used for objects that do not exist in a world


class World:
    def __init__(self, num_envs: int, seeds: Sequence[int], sample_index: Optional[Sequence[int]] = None,
                 rng: Optional[np.random.Generator] = None, dt: float = 0.1):
        E = int(num_envs)
        self.num_envs = E
        self.seeds = np.asarray(seeds, dtype=np.int64).reshape(E)
        self.sample_index = (np.zeros(E, dtype=np.int64) if sample_index is None
                             else np.asarray(sample_index, dtype=np.int64).reshape(E))
        self.rng = rng if rng is not None else np.random.default_rng(int(self.seeds[0]) & 0xFFFFFFFF)
        self.noise = noise_source(self.rng)       # for the kernels, and only for those of this simulator
        self.dt = dt
        self.time = 0
        self.steps = 100
        self.width = 4.0
        self.height = 4.0
        self.stopped = np.zeros(E, dtype=bool)
        # emulate JBotSim's approximate math (jafama sqrtQuick/expQuick) for Java-evolved controllers
        self.java_math = False
        # 2 for planar worlds; 3D environments set 3 and use the *_z arrays below
        self.dims = 2
        self.ceiling = 0.0   # 3D: height of the ceiling (0 = none)
        self.boundary = 0.0  # 3D: radius of the cylindrical boundary (0 = none)
        self.source_dir: Optional[str] = None  # folder of the experiment file (set by the Simulator)

        # robots (allocated by RobotSpec)
        self.num_robots = 0
        self.robot_pos = np.zeros((E, 0, 2))
        self.robot_ori = np.zeros((E, 0))
        self.robot_active = np.zeros((E, 0), dtype=bool)
        self.robot_working = np.zeros((E, 0), dtype=bool)  # False once a robot has broken down (--failures)
        self.robot_radius = 0.05
        self.wheel = np.zeros((E, 0, 2))
        self.stop_timestep = np.zeros((E, 0), dtype=np.int64)
        self.collided = np.zeros((E, 0), dtype=bool)
        self.body_color = np.zeros((E, 0, 3))
        self.carrying = np.zeros((E, 0), dtype=np.int64)
        self.robot_team = np.zeros((E, 0), dtype=np.int64)
        self.robot_z = np.zeros((E, 0))
        self.thrust = np.zeros((E, 0, 3))  # 3D robots: forward speed, yaw rate, climb rate

        # prey
        self.num_prey = 0
        self.prey_pos = np.zeros((E, 0, 2))
        self.prey_active = np.zeros((E, 0), dtype=bool)
        self.prey_carrier = np.zeros((E, 0), dtype=np.int64)
        self.prey_z = np.zeros((E, 0))
        self.prey_radius = 0.025
        self.prey_mass = 1.0

        # nests
        self.nest_pos = np.zeros((E, 0, 2))
        self.nest_radius = np.zeros((E, 0))
        self.nest_team = np.zeros((0,), dtype=np.int64)
        self.nest_z = np.zeros((E, 0))

        # 3D spherical obstacles [x, y, z, radius]
        self.obstacles = np.zeros((E, 0, 4))
        self.obstacle_active = np.zeros((E, 0), dtype=bool)

        # light poles
        self.light_pos = np.zeros((E, 0, 2))
        self.light_radius = np.zeros((E, 0))
        self.light_on = np.zeros((E, 0), dtype=bool)

        # axis-aligned walls [cx, cy, w, h]
        self.walls = np.zeros((E, 0, 4))
        self.wall_active = np.zeros((E, 0), dtype=bool)

        # free-form per-world statistics written by environments (arrays of shape (E,))
        self.stats: Dict[str, np.ndarray] = {}
        # the different seeds, and which of them each world has
        self._unique_seeds, self._seed_of = np.unique(self.seeds, return_inverse=True)
        self._seed_rngs: Optional[List[np.random.Generator]] = None

    def __getattr__(self, name: str):        # only called for names that do not exist
        new = {"E": "num_envs", "N": "num_robots", "P": "num_prey"}.get(name)
        raise AttributeError(f"world.{name} is now called world.{new}" if new else f"The world has no {name!r}")

    # ------------------------------------------------------------------ allocation helpers
    def allocate_robots(self, n: int, radius: float) -> None:
        E = self.num_envs
        self.num_robots = n
        self.robot_radius = radius
        self.robot_pos = np.zeros((E, n, 2))
        self.robot_ori = np.zeros((E, n))
        self.robot_active = np.ones((E, n), dtype=bool)
        self.robot_working = np.ones((E, n), dtype=bool)
        self.wheel = np.zeros((E, n, 2))
        self.stop_timestep = np.zeros((E, n), dtype=np.int64)
        self.collided = np.zeros((E, n), dtype=bool)
        self.body_color = np.zeros((E, n, 3))
        self.carrying = -np.ones((E, n), dtype=np.int64)
        self.robot_team = np.ones((E, n), dtype=np.int64)
        self.robot_z = np.full((E, n), radius)
        self.thrust = np.zeros((E, n, 3))

    def allocate_prey(self, n: int, radius: float, mass: float = 1.0) -> None:
        E = self.num_envs
        self.num_prey = n
        self.prey_radius = radius
        self.prey_mass = mass
        self.prey_pos = np.full((E, n, 2), FAR_AWAY)
        self.prey_active = np.zeros((E, n), dtype=bool)
        self.prey_carrier = -np.ones((E, n), dtype=np.int64)
        self.prey_z = np.zeros((E, n))

    def add_nests(self, positions: np.ndarray, radius, team: Optional[Sequence[int]] = None, z=0.0) -> None:
        positions = np.broadcast_to(np.asarray(positions, dtype=float), (self.num_envs,) + np.shape(positions)[-2:])
        k = positions.shape[1]
        radius = np.broadcast_to(np.asarray(radius, dtype=float), (self.num_envs, k))
        self.nest_pos = np.concatenate([self.nest_pos, positions], axis=1)
        self.nest_radius = np.concatenate([self.nest_radius, radius], axis=1)
        team = np.zeros(k, dtype=np.int64) if team is None else np.asarray(team, dtype=np.int64)
        self.nest_team = np.concatenate([self.nest_team, team])
        self.nest_z = np.concatenate([self.nest_z, np.broadcast_to(np.asarray(z, dtype=float), (self.num_envs, k))], axis=1)

    def add_obstacles(self, spheres: np.ndarray) -> None:
        """Add spherical obstacles given as (..., O, 4) arrays of [x, y, z, radius]."""
        spheres = np.broadcast_to(np.asarray(spheres, dtype=float), (self.num_envs,) + np.shape(spheres)[-2:])
        self.obstacles = np.concatenate([self.obstacles, spheres], axis=1)
        self.obstacle_active = np.concatenate([self.obstacle_active, np.ones(spheres.shape[:2], dtype=bool)], 1)

    @property
    def is3d(self) -> bool:
        return self.dims == 3

    def add_lights(self, positions: np.ndarray, radius) -> None:
        positions = np.broadcast_to(np.asarray(positions, dtype=float), (self.num_envs,) + np.shape(positions)[-2:])
        k = positions.shape[1]
        self.light_pos = np.concatenate([self.light_pos, positions], axis=1)
        self.light_radius = np.concatenate([self.light_radius, np.broadcast_to(np.asarray(radius, float), (self.num_envs, k))], 1)
        self.light_on = np.concatenate([self.light_on, np.ones((self.num_envs, k), dtype=bool)], axis=1)

    def add_walls(self, walls: np.ndarray) -> None:
        """Add walls given as (..., W, 4) arrays of [center x, center y, width, height]."""
        walls = np.broadcast_to(np.asarray(walls, dtype=float), (self.num_envs,) + np.shape(walls)[-2:])
        self.walls = np.concatenate([self.walls, walls], axis=1)
        self.wall_active = np.concatenate([self.wall_active, np.ones(walls.shape[:2], dtype=bool)], axis=1)

    # ------------------------------------------------------------------ queries
    @property
    def prey_enabled(self) -> np.ndarray:
        return self.prey_active & (self.prey_carrier < 0)

    def setup_rngs(self) -> List[np.random.Generator]:
        """Per-world generators seeded from the world seed (identical seeds -> identical setup)."""
        rngs = self._unique_rngs()
        return [rngs[k] for k in self._seed_of.tolist()]

    def _unique_rngs(self) -> List[np.random.Generator]:
        if self._seed_rngs is None:
            self._seed_rngs = [np.random.default_rng(s & 0xFFFFFFFFFFFFFFFF) for s in self._unique_seeds.tolist()]
        return self._seed_rngs

    def per_world_uniform(self, size=()) -> np.ndarray:
        """Draw uniform numbers from each world's own setup generator -> (E, *size).

        Worlds sharing a seed get identical draws, which keeps evaluation conditions equal
        across individuals (common random numbers, as JBotEvolver did per generation).
        """
        return np.stack([np.asarray(g.random(size)) for g in self._unique_rngs()])[self._seed_of]

    def sync_carried_prey(self) -> None:
        """Carried prey follow their carrier (Java ``Prey.getPosition`` returns the holder's)."""
        if self.num_prey:
            from .kernels import sync_carried
            sync_carried(self.prey_pos, self.prey_carrier, self.robot_pos)
            if self.dims == 3:
                from .kernels3d import sync_carried_z
                sync_carried_z(self.prey_z, self.prey_carrier, self.robot_z)

    def reset_stats(self) -> None:
        for k in self.stats:
            self.stats[k][:] = 0
