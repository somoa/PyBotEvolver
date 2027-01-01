"""Hot inner loops, compiled with Numba when available (pure NumPy fallback otherwise).

These are the pairwise computations (sensor cones vs. targets, overlapping bodies) whose
NumPy versions spend most of their time materialising (worlds x robots x targets)
temporaries. Kernels that need random numbers get the source of their simulator, ``World.noise``.
Set the environment variable ``PYBOTEVOLVER_NO_NUMBA=1`` to force the
NumPy fallback.
"""
from __future__ import annotations

import math
import os

import numpy as np

try:  # pragma: no cover - depends on the installation
    if os.environ.get("PYBOTEVOLVER_NO_NUMBA"):
        raise ImportError
    import numba
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    numba = None
    HAVE_NUMBA = False

TWO_PI = 2.0 * math.pi


def _jit(fn):
    if HAVE_NUMBA:
        return numba.njit(cache=True, fastmath=False)(fn)
    return None


def _maybe_jit(fn):
    """Return the compiled version of a loop kernel, or the plain Python one."""
    return _jit(fn) if HAVE_NUMBA else fn


# ------------------------------------------------------------------------------ random numbers
# Every simulator has its own source of noise for the kernels, World.noise. Compiled kernels take a few microseconds
# to accept a NumPy Generator, as long as a whole step of a small simulation, so theirs is the state of a SplitMix64
# generator (Steele, Lea and Flood 2014), an array with one number. Without Numba it is the Generator of the world.

def noise_source(rng):
    """The source of random numbers for the kernels of one simulator, which follows from ``rng``."""
    return rng.integers(0, 2 ** 64, size=1, dtype=np.uint64) if HAVE_NUMBA else rng


if HAVE_NUMBA:
    @numba.njit(cache=True)
    def random(noise):
        """A random number from 0 up to, but not including, 1."""
        noise[0] += np.uint64(0x9E3779B97F4A7C15)
        z = noise[0]
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)

    @numba.njit(cache=True)
    def normal_pair(noise):
        """Two independent random numbers from a normal distribution (Marsaglia's polar method)."""
        while True:
            x, y = 2.0 * random(noise) - 1.0, 2.0 * random(noise) - 1.0
            s = x * x + y * y
            if 0.0 < s < 1.0:
                f = math.sqrt(-2.0 * math.log(s) / s)
                return x * f, y * f

    @numba.njit(cache=True)
    def permutation(noise, n):
        """The numbers from 0 to n - 1 in random order."""
        order = np.arange(n)
        for i in range(n - 1, 0, -1):
            j = int(random(noise) * (i + 1))
            order[i], order[j] = order[j], order[i]
        return order
else:
    def random(noise):
        return noise.random()

    def normal_pair(noise):
        return noise.standard_normal(2)

    def permutation(noise, n):
        return noise.permutation(n)


_SQRT_MAGIC = 4606859074900000000


def _dist_py(dx, dy, java_math):
    """Euclidean length; with ``java_math`` it reproduces jafama ``FastMath.sqrtQuick``
    (bit trick, up to ~4% error), which JBotSim used for every distance."""
    v = dx * dx + dy * dy
    if java_math:
        b = np.zeros(1, dtype=np.float64)
        b[0] = v
        i = b.view(np.uint64)
        i[0] = (i[0] + np.uint64(_SQRT_MAGIC)) >> np.uint64(1)
        return b[0]
    return math.sqrt(v)


_dist = _jit(_dist_py) or _dist_py


# ------------------------------------------------------------------------------ sensors
#: how close to the edge of a cone the quick test gives way to the exact one
EDGE = 1e-9


def _light_max_py(rpos, rori, active, angles, rng_, cutoff, half_open, tpos, tvalid, out, java_math):
    """A target is inside a cone when the angle between them is below half the opening. Comparing cosines
    answers that without an arctangent and a modulo; only targets within ``EDGE`` of the edge of a cone
    need the angles themselves, so the readings are exactly those of the angle test."""
    E, N = rori.shape
    T = tpos.shape[1]
    S = angles.shape[0]
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    ax, ay = np.empty(S), np.empty(S)            # the direction of every cone
    for e in range(E):
        r = rng_[e]
        co = cutoff[e]
        ho = half_open[e]
        quick = 0.0 < ho < math.pi
        edge = math.cos(ho)
        for n in range(N):
            for s in range(S):
                out[e, n, s] = 0.0
            if not active[e, n]:
                continue
            px = rpos[e, n, 0]
            py = rpos[e, n, 1]
            o = rori[e, n]
            aimed = False
            for t in range(T):
                if not tvalid[e, n, t]:
                    continue
                dx = tpos[e, t, 0] - px
                dy = tpos[e, t, 1] - py
                dist = _dist(dx, dy, java_math)
                if dist >= co:
                    continue
                if not aimed:
                    c, s_ = math.cos(o), math.sin(o)
                    for s in range(S):
                        ax[s] = c * cos_a[s] - s_ * sin_a[s]
                        ay[s] = s_ * cos_a[s] + c * sin_a[s]
                    aimed = True
                val = (r - dist) / r
                length = math.sqrt(dx * dx + dy * dy) if java_math else dist
                near = EDGE * length
                for s in range(S):
                    if val <= out[e, n, s]:
                        continue
                    if quick:
                        side = ax[s] * dx + ay[s] * dy - edge * length
                        if side < -near:
                            continue
                        if side > near:
                            out[e, n, s] = val
                            continue
                    diff = (o + angles[s] - math.atan2(dy, dx) + math.pi) % TWO_PI - math.pi
                    if diff < ho and diff > -ho:
                        out[e, n, s] = val


_light_max_nb = _jit(_light_max_py)


def light_max(rpos, rori, active, angles, rng_, cutoff, half_open, tpos, tvalid, java_math=False):
    """Max light-type contribution per robot cone -> (E, N, S).

    ``tvalid`` is (E, T) or (E, N, T)."""
    E, N = rori.shape
    S = len(angles)
    if tvalid.ndim == 2:
        tvalid = np.broadcast_to(tvalid[:, None, :], (E, N, tvalid.shape[1]))
    out = np.zeros((E, N, S))
    if tpos.shape[1] == 0:
        return out
    if HAVE_NUMBA or java_math:
        fn = _light_max_nb if HAVE_NUMBA else _light_max_py
        fn(rpos, rori, active, np.ascontiguousarray(angles, dtype=np.float64), rng_, cutoff,
           half_open, tpos, tvalid, out, bool(java_math))
        return out
    # numpy fallback
    dx = tpos[:, None, :, 0] - rpos[:, :, None, 0]
    dy = tpos[:, None, :, 1] - rpos[:, :, None, 1]
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    so = rori[:, :, None] + angles[None, None, :]
    diff = (so[..., None] - ang[:, :, None, :] + np.pi) % TWO_PI - np.pi
    ho = half_open[:, None, None, None]
    ok = (dist < cutoff[:, None, None])[:, :, None, :] & (diff < ho) & (diff > -ho) & tvalid[:, :, None, :]
    val = (rng_[:, None, None] - dist) / rng_[:, None, None]
    out = np.where(ok, val[:, :, None, :], 0.0).max(-1)
    out[~active] = 0.0
    return out


# ------------------------------------------------------------------------------ collisions
def _push_same_py(pos, radius, valid, overlap_out, java_math, noise):
    """Resolve overlaps between bodies of the same set (Jacobi). Modifies pos in place."""
    E, M = valid.shape
    disp = np.zeros((M, 2))
    two_r = 2.0 * radius
    for e in range(E):
        any_overlap = False
        for i in range(M):
            disp[i, 0] = 0.0
            disp[i, 1] = 0.0
        for i in range(M):
            if not valid[e, i]:
                continue
            xi = pos[e, i, 0]
            yi = pos[e, i, 1]
            for j in range(i + 1, M):
                if not valid[e, j]:
                    continue
                dx = pos[e, j, 0] - xi
                dy = pos[e, j, 1] - yi
                if abs(dx) >= 1.1 * two_r or abs(dy) >= 1.1 * two_r:
                    continue
                d = _dist(dx, dy, java_math)
                length = d - two_r
                if length < 0:
                    if d == 0:  # same spot: random direction (as in Java)
                        dx, dy = normal_pair(noise)
                        d = math.sqrt(dx * dx + dy * dy) + 1e-300
                    k = length / 2.0 / d
                    disp[i, 0] += dx * k
                    disp[i, 1] += dy * k
                    disp[j, 0] -= dx * k
                    disp[j, 1] -= dy * k
                    overlap_out[e, i] = True
                    overlap_out[e, j] = True
                    any_overlap = True
        if any_overlap:
            for i in range(M):
                pos[e, i, 0] += disp[i, 0]
                pos[e, i, 1] += disp[i, 1]


_push_same_nb = _jit(_push_same_py)


def push_same(pos, radius, valid, noise, java_math=False):
    """Push apart overlapping bodies of one set; returns per-body overlap flags (E, M)."""
    E, M = valid.shape
    overlap = np.zeros((E, M), dtype=np.bool_)
    if M < 2:
        return overlap
    (_push_same_nb if HAVE_NUMBA else _push_same_py)(pos, float(radius), valid, overlap, bool(java_math), noise)
    return overlap


def _push_cross_py(apos, bpos, ra, rb, avalid, bvalid, mass, java_math, apushing, noise):
    """Robot (a) vs prey (b) overlaps: both pushed by half the overlap; prey heavier than the
    number of touching robots stays put (JBotSim 'heavy' prey). Only robots in ``apushing`` count."""
    E, A = avalid.shape
    B = bvalid.shape[1]
    rr = ra + rb
    for e in range(E):
        for j in range(B):
            if not bvalid[e, j]:
                continue
            heavy = False
            if mass > 1:
                count = 0
                for i in range(A):
                    if avalid[e, i] and apushing[e, i]:
                        dx = bpos[e, j, 0] - apos[e, i, 0]
                        dy = bpos[e, j, 1] - apos[e, i, 1]
                        if _dist(dx, dy, java_math) - rr < 0:
                            count += 1
                heavy = count < mass
            for i in range(A):
                if not avalid[e, i]:
                    continue
                dx = bpos[e, j, 0] - apos[e, i, 0]
                dy = bpos[e, j, 1] - apos[e, i, 1]
                if abs(dx) >= 1.1 * rr or abs(dy) >= 1.1 * rr:
                    continue
                d = _dist(dx, dy, java_math)
                length = d - rr
                if length < 0:
                    if d == 0:
                        dx, dy = normal_pair(noise)
                        d = math.sqrt(dx * dx + dy * dy) + 1e-300
                    k = length / 2.0 / d
                    apos[e, i, 0] += dx * k
                    apos[e, i, 1] += dy * k
                    if not heavy:
                        bpos[e, j, 0] -= dx * k
                        bpos[e, j, 1] -= dy * k


_push_cross_nb = _jit(_push_cross_py)


def push_cross(apos, bpos, ra, rb, avalid, bvalid, mass, noise, java_math=False, apushing=None):
    E, B = bvalid.shape
    if B == 0 or avalid.shape[1] == 0:
        return
    fn = _push_cross_nb if HAVE_NUMBA else _push_cross_py
    fn(apos, bpos, float(ra), float(rb), avalid, bvalid, float(mass), bool(java_math),
       avalid if apushing is None else apushing, noise)


# ------------------------------------------------------------------------------ robots
def _move_ddr_py(pos, ori, wheel, stop, active, dt, dist_wheels):
    E, N = ori.shape
    for e in range(E):
        for n in range(N):
            if active[e, n] and stop[e, n] <= 0:
                vl = wheel[e, n, 0]
                vr = wheel[e, n, 1]
                o = ori[e, n]
                s = dt * (vl + vr) / 2.0
                pos[e, n, 0] += s * math.cos(o)
                pos[e, n, 1] += s * math.sin(o)
                o += dt * (vr - vl) / dist_wheels
                ori[e, n] = (o + math.pi) % TWO_PI - math.pi
            stop[e, n] -= 1


move_ddr = _maybe_jit(_move_ddr_py)


def _two_wheel_apply_py(speed, wheel, max_speed, spread, active, noise):
    E, N = active.shape
    for e in range(E):
        for n in range(N):
            if not active[e, n]:
                continue
            z = normal_pair(noise) if spread > 0 else (0.0, 0.0)
            for k in range(2):
                v = speed[e, n, k] * (1.0 + z[k] * spread)
                if v < -max_speed:
                    v = -max_speed
                elif v > max_speed:
                    v = max_speed
                speed[e, n, k] = v
                wheel[e, n, k] = v


two_wheel_apply = _maybe_jit(_two_wheel_apply_py)


def _prey_picker_apply_py(status, carrying, prey_carrier, prey_pos, prey_active, robot_pos, robot_ori,
                          robot_active, wheel, robot_radius, prey_radius, max_pick, stop_robot, fail_p,
                          num_drops, java_math, noise):
    """PreyPickerActuator for every robot, robots visited in random order (as JBotSim)."""
    E, N = status.shape
    P = prey_carrier.shape[1]
    for e in range(E):
        order = permutation(noise, N)
        for k in range(N):
            n = order[k]
            if not robot_active[e, n]:
                continue
            st = status[e, n]
            if st == 1:  # PICK
                if carrying[e, n] < 0 and random(noise) > fail_p:
                    best = -1
                    best_len = max_pick
                    for p in range(P):
                        if prey_active[e, p] and prey_carrier[e, p] < 0:
                            dx = prey_pos[e, p, 0] - robot_pos[e, n, 0]
                            dy = prey_pos[e, p, 1] - robot_pos[e, n, 1]
                            length = _dist(dx, dy, java_math) - robot_radius
                            if length < best_len:
                                best_len = length
                                best = p
                    if best >= 0:
                        carrying[e, n] = best
                        prey_carrier[e, best] = n
                        prey_pos[e, best, 0] = robot_pos[e, n, 0]
                        prey_pos[e, best, 1] = robot_pos[e, n, 1]
                    else:
                        status[e, n] = 0
                    if stop_robot:
                        wheel[e, n, 0] = 0.0
                        wheel[e, n, 1] = 0.0
            elif st == 2:  # DROP
                p = carrying[e, n]
                if p >= 0:
                    off = robot_radius + prey_radius
                    o = robot_ori[e, n]
                    prey_pos[e, p, 0] = robot_pos[e, n, 0] + off * math.cos(o)
                    prey_pos[e, p, 1] = robot_pos[e, n, 1] + off * math.sin(o)
                    prey_carrier[e, p] = -1
                    carrying[e, n] = -1
                    num_drops[e] += 1
                    if stop_robot:
                        wheel[e, n, 0] = 0.0
                        wheel[e, n, 1] = 0.0


prey_picker_apply = _maybe_jit(_prey_picker_apply_py)


def _sync_carried_py(prey_pos, prey_carrier, robot_pos):
    E, P = prey_carrier.shape
    for e in range(E):
        for p in range(P):
            c = prey_carrier[e, p]
            if c >= 0:
                prey_pos[e, p, 0] = robot_pos[e, c, 0]
                prey_pos[e, p, 1] = robot_pos[e, c, 1]


sync_carried = _maybe_jit(_sync_carried_py)


# ------------------------------------------------------------------------------ environments
def _round_forage_update_py(prey_pos, prey_active, prey_carrier, cx, cy, nest_limit, inner, outer, counter,
                            java_math, noise):
    """Enabled prey inside the nest are counted and respawned in the ring [inner, outer]."""
    E, P = prey_active.shape
    for e in range(E):
        for p in range(P):
            if prey_active[e, p] and prey_carrier[e, p] < 0:
                dx = prey_pos[e, p, 0] - cx
                dy = prey_pos[e, p, 1] - cy
                if _dist(dx, dy, java_math) < nest_limit:
                    r = random(noise) * (outer - inner) + inner
                    a = random(noise) * TWO_PI
                    prey_pos[e, p, 0] = r * math.cos(a)
                    prey_pos[e, p, 1] = r * math.sin(a)
                    counter[e] += 1.0


round_forage_update = _maybe_jit(_round_forage_update_py)


# ------------------------------------------------------------------------------ networks
def _segment_distance_py(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    den = abx * abx + aby * aby
    if den == 0:
        den = 1e-300
    u = min(1.0, max(0.0, ((px - ax) * abx + (py - ay) * aby) / den))
    dx, dy = px - (ax + u * abx), py - (ay + u * aby)
    return math.sqrt(dx * dx + dy * dy)


_segment_distance = _jit(_segment_distance_py) or _segment_distance_py


def _wall_resolve_py(pos, radius, walls, wall_active, exists, collided):
    """Push bodies out of axis-aligned walls, one wall after the other. Modifies ``pos``."""
    E, M = exists.shape
    for e in range(E):
        for m in range(M):
            if not exists[e, m]:
                continue
            for k in range(walls.shape[1]):
                if not wall_active[e, k]:
                    continue
                cx, cy, w, h = walls[e, k, 0], walls[e, k, 1], walls[e, k, 2], walls[e, k, 3]
                x, y = pos[e, m, 0], pos[e, m, 1]
                x0, y1 = cx - w / 2, cy + h / 2
                x1, y0 = x0 + w, y1 - h
                if x < x0 - 2 * radius or x > x1 + 2 * radius or y < y0 - 2 * radius or y > y1 + 2 * radius:
                    continue
                if _segment_distance(x, y, x1, y1, x1, y0) <= radius:
                    pos[e, m, 0] = x1 + radius
                    collided[e, m] = True
                elif _segment_distance(x, y, x0, y1, x0, y0) <= radius:
                    pos[e, m, 0] = x0 - radius
                    collided[e, m] = True
                elif _segment_distance(x, y, x1, y1, x0, y1) <= radius:
                    pos[e, m, 1] = y1 + radius
                    collided[e, m] = True
                elif _segment_distance(x, y, x1, y0, x0, y0) <= radius:
                    pos[e, m, 1] = y0 - radius
                    collided[e, m] = True
                elif x > x0 and x < x1 and y < y1 and y > y0:
                    collided[e, m] = True


wall_resolve_nb = _jit(_wall_resolve_py)  # None without Numba (collisions.py has the NumPy version)


def _box_gap_py(x, y, cx, cy, w, h):
    """Distance from a point to an axis-aligned box: 0 inside it."""
    gx, gy = max(abs(x - cx) - w / 2, 0.0), max(abs(y - cy) - h / 2, 0.0)
    return math.sqrt(gx * gx + gy * gy)


_box_gap = _jit(_box_gap_py) or _box_gap_py


def _wall_rays_py(pos, ori, angles, radius, rng_, opening, rays, cutoff_angle, walls, wall_active, out):
    """WallRaySensor: mean over the rays of every cone of (range - d) / range. Walls further than the
    range cannot change a reading, so only the others are tested ray by ray."""
    E, N = ori.shape
    W = walls.shape[1]
    # the edges of each wall, in the order of geometry.wall_edges: start, end and outward normal
    p1, p2, normals = np.empty((W, 4, 2)), np.empty((W, 4, 2)), np.empty((W, 4, 2))
    close = np.empty(W, dtype=np.int64)
    for e in range(E):
        r, reach = rng_[e], rng_[e] * 5
        for k in range(W):
            x0, y1 = walls[e, k, 0] - walls[e, k, 2] / 2, walls[e, k, 1] + walls[e, k, 3] / 2
            x1, y0 = x0 + walls[e, k, 2], y1 - walls[e, k, 3]
            p1[k, 0, 0], p1[k, 0, 1], p2[k, 0, 0], p2[k, 0, 1] = x0, y0, x0, y1     # left
            p1[k, 1, 0], p1[k, 1, 1], p2[k, 1, 0], p2[k, 1, 1] = x1, y1, x1, y0     # right
            p1[k, 2, 0], p1[k, 2, 1], p2[k, 2, 0], p2[k, 2, 1] = x1, y0, x0, y0     # bottom
            p1[k, 3, 0], p1[k, 3, 1], p2[k, 3, 0], p2[k, 3, 1] = x0, y1, x1, y1     # top
            for g in range(4):
                normals[k, g, 0] = -(p2[k, g, 1] - p1[k, g, 1])
                normals[k, g, 1] = p2[k, g, 0] - p1[k, g, 0]
        for n in range(N):
            m = 0
            for k in range(W):
                if wall_active[e, k] and _box_gap(pos[e, n, 0], pos[e, n, 1], walls[e, k, 0], walls[e, k, 1],
                                                  walls[e, k, 2], walls[e, k, 3]) <= r + radius + EDGE:
                    close[m] = k
                    m += 1
            if m == 0:
                out[e, n, :] = 0.0
                continue
            for s in range(angles.shape[0]):
                o = ori[e, n] + angles[s]
                sx, sy = pos[e, n, 0] + radius * math.cos(o), pos[e, n, 1] + radius * math.sin(o)
                total = 0.0
                seen = False
                for i in range(m):
                    k = close[i]
                    if _box_gap(sx, sy, walls[e, k, 0], walls[e, k, 1], walls[e, k, 2], walls[e, k, 3]) <= r + EDGE:
                        seen = True
                        break
                if not seen:
                    out[e, n, s] = 0.0
                    continue
                for q in range(rays):
                    a = o - opening[e] / 2 + opening[e] / (rays - 1) * q
                    dx, dy = math.cos(a) * reach, math.sin(a) * reach
                    best = math.inf
                    for i in range(m):
                        k = close[i]
                        for g in range(4):
                            nx, ny = normals[k, g, 0], normals[k, g, 1]
                            dot = nx * dx + ny * dy
                            if dot >= 0:
                                continue
                            x3, y3 = p1[k, g, 0], p1[k, g, 1]
                            ex, ey = p2[k, g, 0] - x3, p2[k, g, 1] - y3
                            d = ey * dx - ex * dy
                            if d == 0:
                                continue
                            ua = (ex * (sy - y3) - ey * (sx - x3)) / d
                            if ua < 0 or ua > 1 or ua * reach >= best:
                                continue
                            ub = (dx * (sy - y3) - dy * (sx - x3)) / d
                            if ub < 0 or ub > 1:
                                continue
                            c = dot / (math.sqrt(nx * nx + ny * ny) * reach + 1e-300)
                            if math.pi - math.acos(min(1.0, max(-1.0, c))) < cutoff_angle:
                                best = ua * reach
                    if best < r:
                        total += (r - best) / r
                out[e, n, s] = total / rays


wall_rays_nb = _jit(_wall_rays_py)  # None without Numba (sensors.py has the NumPy version)


def _nearest_cells_py(cells, pos, active, radius, out):
    """Counts, for every robot, the cells within ``radius`` of it that no other robot is closer to."""
    E, N = active.shape
    for e in range(E):
        for c in range(cells.shape[0]):
            best, who = radius * radius, -1
            for n in range(N):
                if active[e, n]:
                    dx = pos[e, n, 0] - cells[c, 0]
                    dy = pos[e, n, 1] - cells[c, 1]
                    d = dx * dx + dy * dy
                    if d < best:
                        best, who = d, n
            if who >= 0:
                out[e, who] += 1.0


_nearest_cells_nb = _jit(_nearest_cells_py)


def nearest_cells(cells, pos, active, radius) -> np.ndarray:
    """Cells (C, 2) each robot covers alone or is the closest to -> (E, N). The sum over the
    robots is the number of cells covered by the swarm."""
    E, N = active.shape
    out = np.zeros((E, N))
    if N == 0 or len(cells) == 0:
        return out
    if HAVE_NUMBA:
        _nearest_cells_nb(cells, pos, active, float(radius), out)
        return out
    d = ((pos[:, None, :, :] - cells[None, :, None, :]) ** 2).sum(-1)      # (E, C, N)
    d = np.where(active[:, None, :], d, np.inf)
    who = d.argmin(-1)
    covered = d.min(-1) < radius * radius
    e, c = np.nonzero(covered)
    np.add.at(out, (e, who[e, c]), 1.0)
    return out


def _sigmoid_py(v, java_math, bi, bf):
    """Logistic function. With ``java_math`` it reproduces jafama's ``FastMath.expQuick``
    (Schraudolph's bit trick, ~3% error) used by JBotEvolver, so controllers evolved in
    Java behave exactly as they did there."""
    if java_math:
        t = 1512775.3952 * (-v) + 1.0726481222e9
        if t != t:
            i = 0
        elif t >= 2147483647.0:
            i = 2147483647
        elif t <= -2147483648.0:
            i = -2147483648
        else:
            i = int(t)
        bi[0] = np.int64(i) << 32
        return 1.0 / (bf[0] + 1.0)
    if v < -500.0:
        v = -500.0
    return 1.0 / (1.0 + math.exp(-v))


_sigmoid = _maybe_jit(_sigmoid_py)


def _ctrnn_step_py(x, w_ih, w_hh, b_h, tau, w_ho, b_o, h, z_all, out, time_step, accumulate_outputs, java_math):
    """``z_all`` holds sigmoid(h + b_h). The end of a step computes it, and the next one starts from it."""
    E, N, A = x.shape
    B = h.shape[2]
    C = out.shape[2]
    delta = np.empty(B)
    bi = np.zeros(1, dtype=np.int64)
    bf = bi.view(np.float64)
    for e in range(E):
        for n in range(N):
            z = z_all[e, n]
            for i in range(B):
                acc = -h[e, n, i]
                for j in range(A):
                    acc += w_ih[e, i, j] * x[e, n, j]
                for j in range(B):
                    acc += w_hh[e, i, j] * z[j]
                delta[i] = acc
            for i in range(B):
                h[e, n, i] += delta[i] * time_step / tau[e, i]
                z[i] = _sigmoid(h[e, n, i] + b_h[e, i], java_math, bi, bf)
            for c in range(C):
                acc = out[e, n, c] if accumulate_outputs else 0.0
                for j in range(B):
                    acc += w_ho[e, c, j] * z[j]
                out[e, n, c] = _sigmoid(acc + b_o[e, c], java_math, bi, bf)


ctrnn_step = _maybe_jit(_ctrnn_step_py)


def _ctrnn_start_py(h, b_h, z_all, java_math):
    E, N, B = h.shape
    bi = np.zeros(1, dtype=np.int64)
    bf = bi.view(np.float64)
    for e in range(E):
        for n in range(N):
            for i in range(B):
                z_all[e, n, i] = _sigmoid(h[e, n, i] + b_h[e, i], java_math, bi, bf)


ctrnn_start = _maybe_jit(_ctrnn_start_py)
"""Fill ``z_all`` for :data:`ctrnn_step` after ``h`` has been set."""


def _mlp_step_py(x, w_ih, b_h, w_ho, b_o, out, java_math):
    E, N, A = x.shape
    B = b_h.shape[1]
    C = b_o.shape[1]
    hid = np.empty(B)
    bi = np.zeros(1, dtype=np.int64)
    bf = bi.view(np.float64)
    for e in range(E):
        for n in range(N):
            for i in range(B):
                acc = b_h[e, i]
                for j in range(A):
                    acc += w_ih[e, i, j] * x[e, n, j]
                hid[i] = _sigmoid(acc, java_math, bi, bf)
            for c in range(C):
                acc = b_o[e, c]
                for j in range(B):
                    acc += w_ho[e, c, j] * hid[j]
                out[e, n, c] = _sigmoid(acc, java_math, bi, bf)


mlp_step = _maybe_jit(_mlp_step_py)


def _graph_step_py(v, weights, sources, counts, first, H):
    E, N, S = v.shape
    C = S - first - H
    out = np.empty(C)
    for e in range(E):
        for n in range(N):
            for r in range(H):
                acc = 0.0
                for k in range(counts[e, r]):
                    acc += weights[e, r, k] * v[e, n, sources[e, r, k]]
                v[e, n, first + r] = 1.0 / (1.0 + math.exp(min(-acc, 500.0)))
            for c in range(C):
                acc = 0.0
                for k in range(counts[e, H + c]):
                    acc += weights[e, H + c, k] * v[e, n, sources[e, H + c, k]]
                out[c] = 1.0 / (1.0 + math.exp(min(-acc, 500.0)))
            for c in range(C):                   # together, so that outputs see each other's previous value
                v[e, n, first + H + c] = out[c]


graph_step = _maybe_jit(_graph_step_py)
