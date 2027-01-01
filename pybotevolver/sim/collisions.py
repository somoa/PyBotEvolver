"""Collision handling (port of ``SimpleCollisionManager``), vectorised.

Pairwise overlaps are resolved simultaneously (each object of an overlapping pair is
pushed back by half the overlap), whereas the Java version resolved them one after the
other. For the sparse contacts of typical swarm tasks the outcome is the same.
"""
from __future__ import annotations

import numpy as np

from .geometry import point_segment_distance
from .kernels import push_same, push_cross, wall_resolve_nb
from .world import World


def _wall_resolve(pos, radius, walls, wall_active, exists):
    """Apply each wall in turn to positions pos (E,M,2). Returns (new_pos, collided (E,M))."""
    collided = np.zeros(pos.shape[:2], dtype=bool)
    if wall_resolve_nb is not None:
        pos = pos.copy()
        wall_resolve_nb(pos, float(radius), walls, wall_active, exists, collided)
        return pos, collided
    W = walls.shape[1]
    for k in range(W):
        cx, cy, w, h = (walls[:, k, i][:, None] for i in range(4))
        tlx, tly = cx - w / 2, cy + h / 2
        x, y = pos[..., 0], pos[..., 1]
        tl = np.stack([tlx, tly], -1)
        tr = np.stack([tlx + w, tly], -1)
        bl = np.stack([tlx, tly - h], -1)
        br = np.stack([tlx + w, tly - h], -1)
        tl, tr, bl, br = (np.broadcast_to(q, pos.shape) for q in (tl, tr, bl, br))
        act = wall_active[:, k][:, None] & exists
        right = (point_segment_distance(pos, tr, br) <= radius) & act
        left = (point_segment_distance(pos, tl, bl) <= radius) & act & ~right
        top = (point_segment_distance(pos, tr, tl) <= radius) & act & ~right & ~left
        bottom = (point_segment_distance(pos, br, bl) <= radius) & act & ~right & ~left & ~top
        inside = ((x > tlx) & (x < tlx + w) & (y < tly) & (y > tly - h)) & act
        newx = np.where(right, tlx + w + radius, np.where(left, tlx - radius, x))
        newy = np.where(top, tly + radius, np.where(bottom, tly - h - radius, y))
        pos = np.stack([newx, newy], -1)
        collided |= right | left | top | bottom | inside
    return pos, collided


def handle_collisions(world: World, robot) -> None:
    w = world
    rng = w.rng
    w.collided[:] = False
    r = w.robot_radius
    active = w.robot_active

    # robot - robot
    if w.num_robots > 1:
        overlap = push_same(w.robot_pos, r, active, rng, w.java_math)
        if not robot.ignore_robot_collisions:
            w.collided |= overlap

    # robot - wall, prey - wall
    if w.walls.shape[1] > 0:
        w.robot_pos, coll = _wall_resolve(w.robot_pos, r, w.walls, w.wall_active, active)
        w.collided |= coll
        if robot.special_wall_collisions and np.any(coll):
            w.wheel[coll] *= 0.5
        if w.num_prey > 0:
            w.prey_pos, _ = _wall_resolve(w.prey_pos, w.prey_radius, w.walls, w.wall_active, w.prey_enabled)

    if w.num_prey > 0:
        enabled = w.prey_enabled
        # robot - prey
        push_cross(w.robot_pos, w.prey_pos, r, w.prey_radius, active, enabled, w.prey_mass, rng, w.java_math,
                   w.robot_working)
        # prey - prey
        push_same(w.prey_pos, w.prey_radius, enabled, rng, w.java_math)
