"""Loop kernels of the 3D world (compiled with Numba when available).

Positions keep the 2D layout of the rest of the simulator: ``pos`` is (E, M, 2) for x, y
and a separate ``z`` array (E, M) holds the altitude, so 2D components keep working on
the horizontal projection of a 3D world.
"""
from __future__ import annotations

import math

import numpy as np

from .kernels import EDGE, _maybe_jit, normal_pair, permutation, random

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------------------ sensors
def _cone3d_max_py(rpos, rz, rori, active, az, el, rng_, cutoff, half_open, tpos, tz, trad, tvalid, out):
    """Every sensor cone (azimuth az[s] from the heading, elevation el[s]) reports
    (range - d) / range of its closest target, d being the distance to the target's
    surface. A target is inside a cone when the angle between the cone axis and the
    target centre is below half the opening (widened by the target's angular radius). As in 2D,
    cosines settle it except within ``EDGE`` of the edge of a cone."""
    E, N = rori.shape
    T = tpos.shape[1]
    S = az.shape[0]
    dirs = np.empty((S, 3))
    for e in range(E):
        r = rng_[e]
        co = cutoff[e]
        ho = half_open[e]
        cos_ho, sin_ho = math.cos(ho), math.sin(ho)
        for n in range(N):
            for s in range(S):
                out[e, n, s] = 0.0
            if not active[e, n]:
                continue
            px = rpos[e, n, 0]
            py = rpos[e, n, 1]
            pz = rz[e, n]
            o = rori[e, n]
            aimed = False
            for t in range(T):
                if not tvalid[e, n, t]:
                    continue
                dx = tpos[e, t, 0] - px
                dy = tpos[e, t, 1] - py
                dz = tz[e, t] - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                rad = trad[e, t]
                surf = dist - rad
                if surf < 0.0:
                    surf = 0.0
                if surf >= co:
                    continue
                if not aimed:
                    for s in range(S):
                        ce = math.cos(el[s])
                        dirs[s, 0] = ce * math.cos(o + az[s])
                        dirs[s, 1] = ce * math.sin(o + az[s])
                        dirs[s, 2] = math.sin(el[s])
                    aimed = True
                val = (r - surf) / r
                everywhere = dist <= 1e-12 or rad >= dist
                sin_w = rad / dist if rad > 0.0 and not everywhere else 0.0      # of the angular radius
                cos_w = math.sqrt(1.0 - sin_w * sin_w)
                quick = ho > 0.0 and sin_ho * cos_w + cos_ho * sin_w > EDGE and ho < math.pi  # below half a turn
                edge = cos_ho * cos_w - sin_ho * sin_w
                for s in range(S):
                    if val <= out[e, n, s]:
                        continue
                    if everywhere:
                        out[e, n, s] = val
                        continue
                    c = (dirs[s, 0] * dx + dirs[s, 1] * dy + dirs[s, 2] * dz) / dist
                    if quick:
                        if c < edge - EDGE:
                            continue
                        if c > edge + EDGE:
                            out[e, n, s] = val
                            continue
                    if c > 1.0:
                        c = 1.0
                    elif c < -1.0:
                        c = -1.0
                    if math.acos(c) < ho + math.asin(sin_w):
                        out[e, n, s] = val


_cone3d_max = _maybe_jit(_cone3d_max_py)


def cone3d_max(rpos, rz, rori, active, az, el, rng_, cutoff, half_open, tpos, tz, trad=None, tvalid=None):
    """-> (E, N, S). ``tvalid`` is (E, T) or (E, N, T); ``trad`` (E, T) target radii."""
    E, N = rori.shape
    T = tpos.shape[1]
    out = np.zeros((E, N, len(az)))
    if T == 0:
        return out
    if tvalid is None:
        tvalid = np.ones((E, T), dtype=np.bool_)
    if tvalid.ndim == 2:
        tvalid = np.broadcast_to(tvalid[:, None, :], (E, N, T))
    if trad is None:
        trad = np.zeros((E, T))
    _cone3d_max(rpos, rz, rori, active, np.ascontiguousarray(az, dtype=np.float64),
                np.ascontiguousarray(el, dtype=np.float64), rng_, cutoff, half_open, tpos,
                np.ascontiguousarray(tz, dtype=np.float64), np.ascontiguousarray(trad, dtype=np.float64),
                tvalid, out)
    return out


# ------------------------------------------------------------------------------ motion
def _move_multirotor_py(pos, z, ori, thrust, stop, active, dt):
    """thrust[..., 0] forward speed (m/s), [..., 1] yaw rate (rad/s), [..., 2] climb rate (m/s)."""
    E, N = ori.shape
    for e in range(E):
        for n in range(N):
            if active[e, n] and stop[e, n] <= 0:
                o = ori[e, n] + thrust[e, n, 1] * dt
                o = (o + math.pi) % TWO_PI - math.pi
                ori[e, n] = o
                v = thrust[e, n, 0] * dt
                pos[e, n, 0] += v * math.cos(o)
                pos[e, n, 1] += v * math.sin(o)
                z[e, n] += thrust[e, n, 2] * dt
            if stop[e, n] > 0:
                stop[e, n] -= 1


move_multirotor = _maybe_jit(_move_multirotor_py)


def _multirotor_apply_py(command, thrust, spread, active, noise):
    E, N = active.shape
    for e in range(E):
        for n in range(N):
            if not active[e, n]:
                continue
            for k in range(3):
                c = command[e, n, k]
                if spread > 0.0:
                    c = c * (1.0 + normal_pair(noise)[0] * spread)
                thrust[e, n, k] = c


multirotor_apply = _maybe_jit(_multirotor_apply_py)


# ------------------------------------------------------------------------------ collisions
def _collide3d_py(pos, z, active, radius, obstacles, obstacle_active, ceiling, boundary, collided,
                  skip_robot_pairs, noise):
    """Pushes robots out of each other (spheres), out of spherical obstacles and back
    inside the floor, ceiling and cylindrical boundary. Marks the robots that touched
    anything in ``collided``."""
    E, N = active.shape
    O = obstacles.shape[1]
    disp = np.zeros((N, 3))
    two_r = 2.0 * radius
    for e in range(E):
        # robot - robot (simultaneous resolution, each robot moves half the overlap)
        if N > 1:
            for i in range(N):
                disp[i, 0] = 0.0
                disp[i, 1] = 0.0
                disp[i, 2] = 0.0
            any_overlap = False
            for i in range(N):
                if not active[e, i]:
                    continue
                for j in range(i + 1, N):
                    if not active[e, j]:
                        continue
                    dx = pos[e, j, 0] - pos[e, i, 0]
                    dy = pos[e, j, 1] - pos[e, i, 1]
                    dz = z[e, j] - z[e, i]
                    if abs(dx) >= two_r or abs(dy) >= two_r or abs(dz) >= two_r:
                        continue
                    d = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d >= two_r:
                        continue
                    if d < 1e-12:
                        a = random(noise) * TWO_PI
                        dx, dy, dz, d = math.cos(a), math.sin(a), 0.0, 1.0
                        push = two_r / 2.0
                    else:
                        push = (two_r - d) / 2.0
                    ux, uy, uz = dx / d, dy / d, dz / d
                    disp[i, 0] -= ux * push
                    disp[i, 1] -= uy * push
                    disp[i, 2] -= uz * push
                    disp[j, 0] += ux * push
                    disp[j, 1] += uy * push
                    disp[j, 2] += uz * push
                    if not skip_robot_pairs:
                        collided[e, i] = True
                        collided[e, j] = True
                    any_overlap = True
            if any_overlap:
                for i in range(N):
                    pos[e, i, 0] += disp[i, 0]
                    pos[e, i, 1] += disp[i, 1]
                    z[e, i] += disp[i, 2]
        for n in range(N):
            if not active[e, n]:
                continue
            # spherical obstacles
            for k in range(O):
                if not obstacle_active[e, k]:
                    continue
                dx = pos[e, n, 0] - obstacles[e, k, 0]
                dy = pos[e, n, 1] - obstacles[e, k, 1]
                dz = z[e, n] - obstacles[e, k, 2]
                lim = radius + obstacles[e, k, 3]
                if abs(dx) >= lim or abs(dy) >= lim or abs(dz) >= lim:
                    continue
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d >= lim:
                    continue
                if d < 1e-12:
                    dx, dy, dz, d = 0.0, 0.0, 1.0, 1.0
                pos[e, n, 0] = obstacles[e, k, 0] + dx / d * lim
                pos[e, n, 1] = obstacles[e, k, 1] + dy / d * lim
                z[e, n] = obstacles[e, k, 2] + dz / d * lim
                collided[e, n] = True
            # floor and ceiling
            if z[e, n] < radius:
                z[e, n] = radius
                collided[e, n] = True
            if ceiling > 0.0 and z[e, n] > ceiling - radius:
                z[e, n] = ceiling - radius
                collided[e, n] = True
            # cylindrical boundary
            if boundary > 0.0:
                h = math.sqrt(pos[e, n, 0] ** 2 + pos[e, n, 1] ** 2)
                if h > boundary - radius:
                    s = (boundary - radius) / h
                    pos[e, n, 0] *= s
                    pos[e, n, 1] *= s
                    collided[e, n] = True


collide3d = _maybe_jit(_collide3d_py)


# ------------------------------------------------------------------------------ prey
def _prey_picker3d_py(status, carrying, prey_carrier, prey_pos, prey_z, prey_active, robot_pos, robot_z,
                      robot_active, thrust, robot_radius, max_pick, stop_robot, fail_p, num_drops, noise):
    """PreyPickerActuator in 3D: picks the closest free prey within ``max_pick`` of the
    robot's body (robots visited in random order); a dropped prey stays where it is."""
    E, N = status.shape
    P = prey_carrier.shape[1]
    for e in range(E):
        order = permutation(noise, N)
        for k in range(N):
            n = order[k]
            if not robot_active[e, n]:
                continue
            st = status[e, n]
            if st == 1:
                if carrying[e, n] < 0 and random(noise) > fail_p:
                    best = -1
                    best_len = max_pick
                    for p in range(P):
                        if prey_active[e, p] and prey_carrier[e, p] < 0:
                            dx = prey_pos[e, p, 0] - robot_pos[e, n, 0]
                            dy = prey_pos[e, p, 1] - robot_pos[e, n, 1]
                            dz = prey_z[e, p] - robot_z[e, n]
                            length = math.sqrt(dx * dx + dy * dy + dz * dz) - robot_radius
                            if length < best_len:
                                best_len = length
                                best = p
                    if best >= 0:
                        carrying[e, n] = best
                        prey_carrier[e, best] = n
                        prey_pos[e, best, 0] = robot_pos[e, n, 0]
                        prey_pos[e, best, 1] = robot_pos[e, n, 1]
                        prey_z[e, best] = robot_z[e, n]
                        if stop_robot:
                            thrust[e, n, 0] = 0.0
                            thrust[e, n, 1] = 0.0
                            thrust[e, n, 2] = 0.0
                    else:
                        status[e, n] = 0
            elif st == 2:
                p = carrying[e, n]
                if p >= 0:
                    prey_carrier[e, p] = -1
                    carrying[e, n] = -1
                    num_drops[e] += 1


prey_picker3d = _maybe_jit(_prey_picker3d_py)


def _sync_carried_z_py(prey_z, prey_carrier, robot_z):
    E, P = prey_carrier.shape
    for e in range(E):
        for p in range(P):
            c = prey_carrier[e, p]
            if c >= 0:
                prey_z[e, p] = robot_z[e, c]


sync_carried_z = _maybe_jit(_sync_carried_z_py)


def _forage3d_update_py(prey_pos, prey_z, prey_active, prey_carrier, cx, cy, cz, nest_radius, inner, outer,
                        zmin, zmax, obstacles, obstacle_active, margin, counter, noise):
    """Free prey inside the nest sphere are counted and respawned in the cylindrical
    shell [inner, outer] x [zmin, zmax], away from obstacles."""
    E, P = prey_active.shape
    for e in range(E):
        for p in range(P):
            if not prey_active[e, p] or prey_carrier[e, p] >= 0:
                continue
            dx = prey_pos[e, p, 0] - cx
            dy = prey_pos[e, p, 1] - cy
            dz = prey_z[e, p] - cz
            if math.sqrt(dx * dx + dy * dy + dz * dz) < nest_radius:
                counter[e] += 1.0
                x, y, zz = respawn_point(inner, outer, zmin, zmax, obstacles[e], obstacle_active[e], margin, noise)
                prey_pos[e, p, 0] = x
                prey_pos[e, p, 1] = y
                prey_z[e, p] = zz


def _respawn_point_py(inner, outer, zmin, zmax, obstacles, obstacle_active, margin, noise):
    x = y = zz = 0.0
    for _ in range(50):
        r = math.sqrt(random(noise) * (outer * outer - inner * inner) + inner * inner)
        a = random(noise) * TWO_PI
        x = r * math.cos(a)
        y = r * math.sin(a)
        zz = zmin + random(noise) * (zmax - zmin)
        ok = True
        for k in range(obstacles.shape[0]):
            if obstacle_active[k]:
                dx = x - obstacles[k, 0]
                dy = y - obstacles[k, 1]
                dz = zz - obstacles[k, 2]
                if math.sqrt(dx * dx + dy * dy + dz * dz) < obstacles[k, 3] + margin:
                    ok = False
                    break
        if ok:
            break
    return x, y, zz


respawn_point = _maybe_jit(_respawn_point_py)
forage3d_update = _maybe_jit(_forage3d_update_py)
