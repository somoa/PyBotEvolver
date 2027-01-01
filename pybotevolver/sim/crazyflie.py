"""Crazyflie 2.1, a palm-sized quadcopter, for 3D worlds.

* ``CrazyflieRobot``: a rigid body with four motors, gravity, drag and the flight controller of the
  real robot's firmware. It tilts to accelerate and needs time to speed up, brake and turn.
* ``CrazyflieRangerSensor``: distances measured by the Multi-ranger and Flow decks (6 directions).
* ``CrazyflieVelocitySensor``: the robot's own speed, forward, to its left and upward.

It is flown with ``MultirotorActuator``, whose three commands are what the real robot accepts too:
forward speed, yaw rate and climb rate.

Mass, arm length, thrust and controller gains are from the Crazyflie firmware
(https://github.com/bitcraze/crazyflie-firmware, ``platform_defaults_cf2.h``). Inertia and thrust per
rotor speed are from Luis and Le Ny, "Design of a Trajectory Tracking Controller for a Nanoquadcopter"
(arXiv:1608.05786), the motor lag from Eschmann et al., "Data-Driven System Identification of Quadrotors
Subject to Motor Delays" (arXiv:2404.07837) and the rotor drag from gym-pybullet-drones
(https://github.com/utiasDSL/gym-pybullet-drones).

The optional downwash (``downwash=1``) follows the air jet and the thrust losses that "Influence of Static
and Dynamic Downwash Interactions on Multi-Quadrotor Systems" (arXiv:2507.09463) measured with Crazyflies.
"""
from __future__ import annotations

import math

import numpy as np

from ..config import Args
from ..registry import register
from .kernels import _maybe_jit
from .sensors import Sensor
from .sim3d import MultirotorRobot
from .world import World

RADIUS = 0.07                # centre to propeller tips
MASS = 0.029
GRAVITY = 9.81
ARM = 0.046 * math.sqrt(0.5)  # distance of a motor to the roll and pitch axes
IXX, IYY, IZZ = 1.395e-5, 1.436e-5, 2.173e-5
MAX_THRUST = 0.12            # per motor, N
TORQUE_PER_THRUST = 0.0069928948992470565  # yaw torque of a rotor per newton of thrust, m
THRUST_PER_SPEED2 = 3.1582e-10 * (30.0 / math.pi) ** 2  # N / (rad/s)^2
MOTOR_LAG = 0.072            # time constant of the rotor speed, s
DRAG_XY, DRAG_Z = 9.1785e-7, 10.311e-7  # drag per (m/s) of airspeed and (rad/s) of all rotors together

TIME_STEP = 0.002            # the firmware's attitude loop runs at 500 Hz
VELOCITY_LOOP_EVERY = 5      # and its velocity loop at 100 Hz
UNITS = 65535.0              # the firmware's thrust unit: a motor gives MAX_THRUST at 65535
MAX_TILT = 20.0              # degrees
THRUST_BASE, THRUST_MIN = 36000.0, 20000.0
THRUST_CORRECTION = 32767.0

# Downwash. The jet below a robot slows down and widens with the distance s along it (all lengths in ARM):
# speed ~ JET_DECAY / (s + JET_ORIGIN), half-width JET_SPREAD * (s + JET_ORIGIN).
JET_DECAY, JET_SPREAD, JET_ORIGIN = 9.508, 0.0667, 6.0585
JET_CORE = 2.0               # half-width that the spacing of the rotors adds to the jet
JET_START = 2.5              # the jet builds up over this distance
WASH_LOSS = 0.73             # chosen to lose 35% of the thrust at s = 4, as measured

RANGE = 4.0                  # of the VL53L1x distance sensors, m


# ----------------------------------------------------------------------------- dynamics
def _clip_py(x, limit):
    return min(max(x, -limit), limit)


_clip = _maybe_jit(_clip_py)


def _fly_py(pos, z, ori, setpoint, active, mass, h, substeps, vel, quat, rates, spin_up, motors, integral, yaw_goal,
            wash):
    """Advance every robot by ``substeps`` steps of ``h`` seconds. ``setpoint`` holds forward speed (m/s), yaw rate (rad/s)
    and climb rate (m/s). ``quat`` (w, x, y, z) turns body axes (forward, left, up) into world axes,
    ``rates`` are the body's turning rates, ``spin_up`` how fast roll and pitch rate change and ``motors`` the rotor speeds (rad/s): front right, back
    right, back left, front left. ``integral`` keeps the controllers' integral terms: forward, left and
    vertical speed, then roll, pitch and yaw angle, then roll, pitch and yaw rate. ``wash`` is the
    downwash: force along world x, y, z and torque about the body's roll and pitch axes."""
    E, N = ori.shape
    lag = 1.0 - math.exp(-h / MOTOR_LAG)
    deg = 180.0 / math.pi
    for e in range(E):
        for n in range(N):
            if not active[e, n]:
                continue
            forward, turn, climb = setpoint[e, n, 0], setpoint[e, n, 1], setpoint[e, n, 2]
            x, y, alt = pos[e, n, 0], pos[e, n, 1], z[e, n]
            vx, vy, vz = vel[e, n, 0], vel[e, n, 1], vel[e, n, 2]
            qw, qx, qy, qz = quat[e, n, 0], quat[e, n, 1], quat[e, n, 2], quat[e, n, 3]
            p, q, r = rates[e, n, 0], rates[e, n, 1], rates[e, n, 2]
            m0, m1, m2, m3 = motors[e, n, 0], motors[e, n, 1], motors[e, n, 2], motors[e, n, 3]
            i = integral[e, n]
            goal = yaw_goal[e, n]
            dp, dq = spin_up[e, n, 0], spin_up[e, n, 1]
            wx, wy, wz, wp, wq = wash[e, n, 0], wash[e, n, 1], wash[e, n, 2], wash[e, n, 3], wash[e, n, 4]
            roll_goal = pitch_goal = thrust = 0.0
            yaw = 0.0
            for k in range(substeps):
                roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)) * deg
                pitch = math.asin(_clip(2 * (qw * qy - qz * qx), 1.0)) * deg  # positive = nose down
                yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

                # velocity controller: speeds -> tilt and thrust
                if k % VELOCITY_LOOP_EVERY == 0:
                    hv = h * min(VELOCITY_LOOP_EVERY, substeps - k)
                    c, s = math.cos(yaw), math.sin(yaw)
                    ef = forward - (c * vx + s * vy)
                    el = -(c * vy - s * vx)
                    ez = climb - vz
                    # the integrals are kept within what their output can reach, so they cannot wind up
                    i[0] = _clip(i[0] + ef * hv, MAX_TILT)
                    i[1] = _clip(i[1] + el * hv, MAX_TILT)
                    i[2] = _clip(i[2] + ez * hv, THRUST_CORRECTION / 15000.0)
                    pitch_goal = _clip(25.0 * ef + 1.0 * i[0], MAX_TILT)
                    roll_goal = -_clip(25.0 * el + 1.0 * i[1], MAX_TILT)
                    thrust = THRUST_BASE + _clip(25000.0 * ez + 15000.0 * i[2], THRUST_CORRECTION)
                    thrust = min(max(thrust, THRUST_MIN), UNITS)

                # attitude controller: angles -> turning rates (degrees)
                goal += turn * h
                er, ep = roll_goal - roll, pitch_goal - pitch
                ey = ((goal - yaw + math.pi) % (2 * math.pi) - math.pi) * deg
                i[3] = _clip(i[3] + er * h, 20.0)
                i[4] = _clip(i[4] + ep * h, 20.0)
                i[5] = _clip(i[5] + ey * h, 360.0)
                gp = 6.0 * er + 3.0 * i[3] - p * deg
                gq = 6.0 * ep + 3.0 * i[4] - q * deg
                gr = 6.0 * ey + 1.0 * i[5] + 0.35 * (turn - r) * deg - r * deg

                # rate controller: turning rates -> differences in thrust between the motors
                i[6] = _clip(i[6] + gp * h, 33.3)
                i[7] = _clip(i[7] + gq * h, 33.3)
                i[8] = _clip(i[8] + gr * h, 166.7)
                ur = _clip(250.0 * gp + 500.0 * i[6] - 2.5 * dp * deg, 32767.0) / 2
                up = _clip(250.0 * gq + 500.0 * i[7] - 2.5 * dq * deg, 32767.0) / 2
                uy = _clip(120.0 * gr + 16.7 * i[8], 32767.0)
                u0 = thrust - ur - up + uy
                u1 = thrust - ur + up - uy
                u2 = thrust + ur + up + uy
                u3 = thrust + ur - up - uy
                over = max(max(u0, u1), max(u2, u3)) - UNITS
                if over > 0:  # give up height rather than balance
                    u0, u1, u2, u3 = u0 - over, u1 - over, u2 - over, u3 - over

                # motors: the rotors take time to change speed
                full = MAX_THRUST / UNITS / THRUST_PER_SPEED2
                m0 += lag * (math.sqrt(max(u0, 0.0) * full) - m0)
                m1 += lag * (math.sqrt(max(u1, 0.0) * full) - m1)
                m2 += lag * (math.sqrt(max(u2, 0.0) * full) - m2)
                m3 += lag * (math.sqrt(max(u3, 0.0) * full) - m3)
                f0, f1 = THRUST_PER_SPEED2 * m0 * m0, THRUST_PER_SPEED2 * m1 * m1
                f2, f3 = THRUST_PER_SPEED2 * m2 * m2, THRUST_PER_SPEED2 * m3 * m3

                # rotation
                dp = (ARM * (f2 + f3 - f0 - f1) + wp + (IYY - IZZ) * q * r) / IXX
                dq = (ARM * (f1 + f2 - f0 - f3) + wq + (IZZ - IXX) * r * p) / IYY
                dr = (TORQUE_PER_THRUST * (f0 + f2 - f1 - f3) + (IXX - IYY) * p * q) / IZZ
                p += dp * h
                q += dq * h
                r += dr * h
                a, b, c2, hh = qw, qx, qy, 0.5 * h
                d = qz
                qw = a - hh * (b * p + c2 * q + d * r)
                qx = b + hh * (a * p + c2 * r - d * q)
                qy = c2 + hh * (a * q + d * p - b * r)
                qz = d + hh * (a * r + b * q - c2 * p)
                norm = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                qw, qx, qy, qz = qw * norm, qx * norm, qy * norm, qz * norm

                # translation: thrust along the body's up axis, rotor drag and gravity
                ux, uy_, uz = 2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)
                spin = m0 + m1 + m2 + m3
                along = vx * ux + vy * uy_ + vz * uz  # speed along the rotor axis
                kxy, extra = DRAG_XY * spin, (DRAG_Z - DRAG_XY) * spin * along
                f = f0 + f1 + f2 + f3 - extra
                vx += h * (f * ux - kxy * vx + wx) / mass
                vy += h * (f * uy_ - kxy * vy + wy) / mass
                vz += h * ((f * uz - kxy * vz + wz) / mass - GRAVITY)
                x += h * vx
                y += h * vy
                alt += h * vz

            pos[e, n, 0], pos[e, n, 1], z[e, n] = x, y, alt
            ori[e, n] = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            vel[e, n, 0], vel[e, n, 1], vel[e, n, 2] = vx, vy, vz
            quat[e, n, 0], quat[e, n, 1], quat[e, n, 2], quat[e, n, 3] = qw, qx, qy, qz
            rates[e, n, 0], rates[e, n, 1], rates[e, n, 2] = p, q, r
            spin_up[e, n, 0], spin_up[e, n, 1] = dp, dq
            motors[e, n, 0], motors[e, n, 1], motors[e, n, 2], motors[e, n, 3] = m0, m1, m2, m3
            yaw_goal[e, n] = (goal + math.pi) % (2 * math.pi) - math.pi


_fly = _maybe_jit(_fly_py)


def _downwash_py(pos, z, active, quat, motors, wash):
    """Force (world axes) and roll and pitch torque of the jets of the other robots on each robot. A jet
    leaves a robot against its thrust and pushes on each rotor it hits in proportion to its speed
    squared, and so to the thrust that makes it. The pushes of several jets add up."""
    E, N = active.shape
    for e in range(E):
        for n in range(N):
            for k in range(5):
                wash[e, n, k] = 0.0
            if not active[e, n]:
                continue
            w, a, b, c = quat[e, n, 0], quat[e, n, 1], quat[e, n, 2], quat[e, n, 3]
            fx, fy, fz = 1 - 2 * (b * b + c * c), 2 * (a * b + w * c), 2 * (a * c - w * b)  # forward
            lx, ly, lz = 2 * (a * b - w * c), 1 - 2 * (a * a + c * c), 2 * (b * c + w * a)  # left
            ux, uy, uz = 2 * (a * c + w * b), 2 * (b * c - w * a), 1 - 2 * (a * a + b * b)  # up
            for j in range(N):
                if j == n or not active[e, j]:
                    continue
                w, a, b, c = quat[e, j, 0], quat[e, j, 1], quat[e, j, 2], quat[e, j, 3]
                jx, jy, jz = -2 * (a * c + w * b), -2 * (b * c - w * a), 2 * (a * a + b * b) - 1  # along the jet
                dx, dy, dz = pos[e, n, 0] - pos[e, j, 0], pos[e, n, 1] - pos[e, j, 1], z[e, n] - z[e, j]
                if dx * jx + dy * jy + dz * jz <= -2 * ARM:
                    continue
                thrust = 0.0
                for m in range(4):
                    thrust += THRUST_PER_SPEED2 * motors[e, j, m] ** 2
                for m in range(4):  # rotors: front right, back right, back left, front left
                    front = ARM if m == 0 or m == 3 else -ARM
                    left = ARM if m >= 2 else -ARM
                    x, y, h = dx + front * fx + left * lx, dy + front * fy + left * ly, dz + front * fz + left * lz
                    s = x * jx + y * jy + h * jz
                    if s <= 0:
                        continue
                    off2 = max(x * x + y * y + h * h - s * s, 0.0) / (ARM * ARM)
                    s /= ARM
                    speed = JET_DECAY / (max(s, JET_START) + JET_ORIGIN)
                    wide = JET_SPREAD * (s + JET_ORIGIN)
                    push = (WASH_LOSS * thrust / 4 * speed * speed * min(s / JET_START, 1.0)
                            * math.exp(-2 * math.log(2.0) * off2 / (wide * wide + JET_CORE * JET_CORE)))
                    wash[e, n, 0] += push * jx
                    wash[e, n, 1] += push * jy
                    wash[e, n, 2] += push * jz
                    lift = push * (jx * ux + jy * uy + jz * uz)  # part along the rotor axis, usually negative
                    wash[e, n, 3] += left * lift
                    wash[e, n, 4] -= front * lift


_downwash = _maybe_jit(_downwash_py)


# ----------------------------------------------------------------------------- robot
@register("robot", "Crazyflie", "Crazyflie21Robot")
class CrazyflieRobot(MultirotorRobot):
    """Crazyflie 2.1. Starts hovering. The commands of its ``MultirotorActuator`` are goals for the
    flight controller, which tilts the body and drives the motors to reach them.

    ``downwash=1`` lets robots push down those below them with the air from their rotors (off by default)."""

    max_speed = 1.0  # the firmware's default speed limits, m/s
    max_climb = 1.0

    def __init__(self, world: World, args: Args):
        if world.dims != 3:
            raise ValueError("CrazyflieRobot needs a 3D environment (e.g. Navigation3DEnvironment)")
        if "radius" not in args and "diameter" not in args:
            args.set("radius", str(RADIUS))
        self.mass = args.float("mass", MASS)
        most = 4 * MAX_THRUST / GRAVITY
        if not 0 < self.mass < most:
            raise ValueError(f"CrazyflieRobot: mass must be above 0 and below {most:.3f} kg, the most it can lift")
        self.downwash = args.bool("downwash")
        self.substeps = max(1, int(round(world.dt / TIME_STEP)))
        super().__init__(world, args)

    def reset_positions(self) -> None:
        super().reset_positions()
        w = self.world
        shape = (w.num_envs, w.num_robots)
        self.velocity = np.zeros(shape + (3,))      # x, y, z in m/s
        self.attitude = np.zeros(shape + (4,))      # quaternion (w, x, y, z)
        self.attitude[..., 0] = np.cos(w.robot_ori / 2)
        self.attitude[..., 3] = np.sin(w.robot_ori / 2)
        self.rates = np.zeros(shape + (3,))         # turning rates about the body axes, rad/s
        self.spin_up = np.zeros(shape + (2,))       # how fast the roll and pitch rates change
        self.wash = np.zeros(shape + (5,))          # force and torque of the other robots' downwash
        self.motors = np.full(shape + (4,), math.sqrt(self.mass * GRAVITY / 4 / THRUST_PER_SPEED2))  # rad/s
        self.integral = np.zeros(shape + (9,))
        hover = self.mass * GRAVITY / 4 / MAX_THRUST * UNITS
        self.integral[..., 2] = (hover - THRUST_BASE) / 15000.0  # already trimmed to carry its weight
        self.yaw_goal = w.robot_ori.copy()
        self._remember_pose()

    def _remember_pose(self) -> None:
        w = self.world
        self._pose = np.concatenate([w.robot_pos, w.robot_z[..., None], w.robot_ori[..., None]], -1)

    def _follow_changes(self) -> None:
        """Collisions and environments change the pose between two moves. A push stops the motion
        against it, and a new heading turns the body."""
        w = self.world
        push = np.concatenate([w.robot_pos, w.robot_z[..., None]], -1) - self._pose[..., :3]
        size = np.linalg.norm(push, axis=-1, keepdims=True)
        away = np.divide(push, size, out=np.zeros_like(push), where=size > 1e-9)
        self.velocity -= np.minimum((self.velocity * away).sum(-1, keepdims=True), 0.0) * away
        turned = w.robot_ori - self._pose[..., 3]
        if np.any(turned):
            c, s = np.cos(turned / 2), np.sin(turned / 2)
            a, b, c2, d = np.moveaxis(self.attitude.copy(), -1, 0)
            self.attitude = np.stack([c * a - s * d, c * b - s * c2, c * c2 + s * b, c * d + s * a], -1)
            self.yaw_goal += turned

    def move(self) -> None:
        w = self.world
        self._follow_changes()
        braking = w.stop_timestep > 0  # it cannot stop dead in the air
        goals = np.where(braking[..., None], 0.0, w.thrust)
        w.stop_timestep[braking] -= 1
        # with downwash the robots act on each other, so they advance together in short blocks
        block = VELOCITY_LOOP_EVERY if self.downwash else self.substeps
        for k in range(0, self.substeps, block):
            if self.downwash:
                _downwash(w.robot_pos, w.robot_z, w.robot_active, self.attitude, self.motors, self.wash)
            _fly(w.robot_pos, w.robot_z, w.robot_ori, goals, w.robot_active, float(self.mass),
                 float(w.dt / self.substeps), min(block, self.substeps - k), self.velocity, self.attitude, self.rates,
                 self.spin_up, self.motors, self.integral, self.yaw_goal, self.wash)
        self._remember_pose()


# ----------------------------------------------------------------------------- sensors
def _need_crazyflie(sensor, robot) -> None:
    if not isinstance(robot, CrazyflieRobot):
        raise ValueError(f"{type(sensor).__name__} needs a CrazyflieRobot")


def _measure_py(pos, z, active, quat, reach, half_open, ceiling, boundary, ox, oz, orad, ovalid, dirs, out):
    """Closeness (reach - d) / reach of the closest surface along each of ``dirs`` (body axes), d being
    measured from the centre of the robot. Spheres count when they enter the sensor's cone; the floor,
    ceiling and boundary are measured along its axis."""
    E, N = z.shape
    O = oz.shape[1]
    S = dirs.shape[0]
    for e in range(E):
        for n in range(N):
            if not active[e, n]:
                continue
            w, a, b, c = quat[e, n, 0], quat[e, n, 1], quat[e, n, 2], quat[e, n, 3]
            px, py, pz = pos[e, n, 0], pos[e, n, 1], z[e, n]
            for s in range(S):
                u, v, t = dirs[s, 0], dirs[s, 1], dirs[s, 2]
                dx = (1 - 2 * (b * b + c * c)) * u + 2 * (a * b - w * c) * v + 2 * (a * c + w * b) * t
                dy = 2 * (a * b + w * c) * u + (1 - 2 * (a * a + c * c)) * v + 2 * (b * c - w * a) * t
                dz = 2 * (a * c - w * b) * u + 2 * (b * c + w * a) * v + (1 - 2 * (a * a + b * b)) * t
                best = reach
                if dz < -1e-9:
                    best = min(best, max(pz, 0.0) / -dz)
                elif dz > 1e-9 and ceiling > 0:
                    best = min(best, max(ceiling - pz, 0.0) / dz)
                flat = dx * dx + dy * dy
                if boundary > 0 and flat > 1e-12:
                    along = px * dx + py * dy
                    inside = boundary * boundary - px * px - py * py
                    root = along * along + flat * inside
                    if inside >= 0:
                        best = min(best, (math.sqrt(root) - along) / flat)
                    else:
                        best = 0.0 if along > 0 else best
                for o in range(O):
                    if not ovalid[e, o] or o == n:  # the first N spheres are the robots
                        continue
                    x, y, h = ox[e, o, 0] - px, ox[e, o, 1] - py, oz[e, o] - pz
                    dist = math.sqrt(x * x + y * y + h * h)
                    gap = max(dist - orad[e, o], 0.0)
                    if gap >= best:
                        continue
                    if gap > 0:
                        angle = math.acos(min(max((x * dx + y * dy + h * dz) / dist, -1.0), 1.0))
                        if angle >= half_open + math.asin(orad[e, o] / dist):
                            continue
                    best = gap
                out[e, n, s] = min(1.0, (reach - best) / reach)


_measure = _maybe_jit(_measure_py)


@register("sensor")
class CrazyflieRangerSensor(Sensor):
    """The laser distance sensors of the Multi-ranger deck (front, back, left, right, up) and of the
    Flow deck (down), in this order. They see the floor, the ceiling, the boundary, obstacles, other
    robots and free prey, and tilt with the robot. Each gives (range - d) / range, d being measured
    from the centre of the robot. ``range`` (4 m), ``angle`` (27 degrees, opening of each sensor)."""

    DIRECTIONS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], dtype=float)

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        _need_crazyflie(self, robot)
        self.range = args.float("range", RANGE)
        self.half_opening = math.radians(args.float("angle", 27.0)) / 2
        self.n_values = self.nn_values = len(self.DIRECTIONS)
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        xy = np.concatenate([w.robot_pos, w.obstacles[..., :2], w.prey_pos], 1)
        z = np.concatenate([w.robot_z, w.obstacles[..., 2], w.prey_z], 1)
        radius = np.concatenate([np.full((w.num_envs, w.num_robots), float(w.robot_radius)), w.obstacles[..., 3],
                                 np.full((w.num_envs, w.num_prey), float(w.prey_radius))], 1)
        valid = np.concatenate([w.robot_active, w.obstacle_active, w.prey_enabled], 1)
        self.readings = np.zeros((w.num_envs, w.num_robots, self.n_values))
        _measure(w.robot_pos, w.robot_z, w.robot_active, self.robot.attitude,
                 float(self.range), float(self.half_opening), float(w.ceiling), float(w.boundary), xy, z, radius,
                 valid, self.DIRECTIONS, self.readings)


@register("sensor")
class CrazyflieVelocitySensor(Sensor):
    """The robot's own speed forward, to its left and upward, divided by ``max_speed`` (1 m/s) and
    kept between -1 and 1. The real robot estimates it with the Flow deck or a positioning system."""

    limits = (-1.0, 1.0)

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        _need_crazyflie(self, robot)
        self.max_speed = args.float("max_speed", CrazyflieRobot.max_speed)
        self.n_values = self.nn_values = 3
        self.readings = np.zeros((world.num_envs, world.num_robots, 3))

    def update(self) -> None:
        w = self.world
        v = self.robot.velocity
        c, s = np.cos(w.robot_ori), np.sin(w.robot_ori)
        own = np.stack([c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0], v[..., 2]], -1)
        self.readings = np.clip(own / self.max_speed, -1.0, 1.0)
        self.readings[~w.robot_active] = 0.0
