"""Vectorised geometry helpers (NumPy). All functions broadcast over leading axes."""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def wrap_pi(a: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % TWO_PI - np.pi


def unit_or_random(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normalise vectors (..., 2); zero vectors get a random gaussian direction (as in Java)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    zero = n[..., 0] == 0
    if np.any(zero):
        v = v.copy()
        v[zero] = rng.standard_normal((int(zero.sum()), 2))
        n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / n


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points p (...,2) to segments a-b (...,2)."""
    ab = b - a
    denom = np.sum(ab * ab, axis=-1)
    denom = np.where(denom == 0, 1e-300, denom)
    u = np.clip(np.sum((p - a) * ab, axis=-1) / denom, 0.0, 1.0)
    closest = a + u[..., None] * ab
    return np.linalg.norm(p - closest, axis=-1)


def segment_intersection(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray):
    """Intersection of segments p1-p2 and p3-p4 (broadcasting). Returns (hit, ua)."""
    x1, y1 = p1[..., 0], p1[..., 1]
    x2, y2 = p2[..., 0], p2[..., 1]
    x3, y3 = p3[..., 0], p3[..., 1]
    x4, y4 = p4[..., 0], p4[..., 1]
    d = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    parallel = d == 0
    d = np.where(parallel, 1.0, d)
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / d
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / d
    hit = (~parallel) & (ua >= 0) & (ua <= 1) & (ub >= 0) & (ub <= 1)
    return hit, ua


def wall_edges(walls: np.ndarray):
    """Edges of axis-aligned walls given as (...,4) [cx, cy, w, h].

    Returns (p1, p2, normals) each (..., 4, 2) in the Java edge order left, right, bottom,
    top, with outward normals.
    """
    cx, cy, w, h = walls[..., 0], walls[..., 1], walls[..., 2], walls[..., 3]
    tlx, tly = cx - w / 2, cy + h / 2
    tl = np.stack([tlx, tly], -1)
    tr = np.stack([tlx + w, tly], -1)
    bl = np.stack([tlx, tly - h], -1)
    br = np.stack([tlx + w, tly - h], -1)
    # left: bl->tl, right: tr->br, bottom: br->bl, top: tl->tr
    p1 = np.stack([bl, tr, br, tl], -2)
    p2 = np.stack([tl, br, bl, tr], -2)
    e = p2 - p1
    normals = np.stack([-e[..., 1], e[..., 0]], -1)
    return p1, p2, normals


_SQRT_MAGIC = np.uint64(4606859074900000000)


def sqrt_quick(v: np.ndarray) -> np.ndarray:
    """jafama ``FastMath.sqrtQuick`` (the approximate sqrt JBotSim used for distances)."""
    v = np.ascontiguousarray(v, dtype=np.float64)
    i = v.view(np.uint64)
    return ((i + _SQRT_MAGIC) >> np.uint64(1)).view(np.float64)


def pairwise_distances(a: np.ndarray, b: np.ndarray, java_math: bool = False) -> np.ndarray:
    """Distance from each of the points a (E, N, 2) to each of b (E, M, 2) of its world -> (E, N, M)."""
    dx = a[:, :, None, 0] - b[:, None, :, 0]
    dy = a[:, :, None, 1] - b[:, None, :, 1]
    dx *= dx
    dy *= dy
    dx += dy
    return sqrt_quick(dx) if java_math else np.sqrt(dx, out=dx)


def norm(v: np.ndarray, java_math: bool = False) -> np.ndarray:
    """Length of vectors (..., 2), optionally with JBotSim's approximate sqrt."""
    sq = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]
    return sqrt_quick(sq) if java_math else np.sqrt(sq)
