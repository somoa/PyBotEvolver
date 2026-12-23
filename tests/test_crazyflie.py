import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string
from pybotevolver.evolution.evolution import genome_length
from pybotevolver.sim import crazyflie

BASE = """
--robots classname=CrazyflieRobot,numberofrobots={n},{extra}
  sensors=(CrazyflieRangerSensor_1=(classname=CrazyflieRangerSensor,id=1),
           CrazyflieVelocitySensor_2=(classname=CrazyflieVelocitySensor,id=2)),
  actuators=(MultirotorActuator_1=(classname=MultirotorActuator,noise=0,id=1))
--controllers classname=DummyController
--environment classname=AerialForageEnvironment,numberofpreys=0,numberofobstacles={o},steps=100,ceiling=4,boundary=6
--random-seed 1
"""


def sim_for(n=1, o=0, extra=""):
    sim = make_simulator(parse_conf_string(BASE.format(n=n, o=o, extra=extra)), seeds=[0])
    for k in range(n):
        put(sim, k, 0.0, 2.0 * k, 2.0)
    return sim


def put(sim, n, x, y, z, ori=0.0):
    w = sim.world
    w.robot_pos[0, n] = (x, y)
    w.robot_z[0, n] = z
    w.robot_ori[0, n] = ori


def fly(sim, forward, turn, climb, steps):
    """Commands between -1 and 1. Returns the largest tilt seen, in degrees."""
    one = np.ones((1, sim.world.N))
    sim.robot.actuators[0].set_values(*[one * (c + 1) / 2 for c in (forward, turn, climb)])
    most = 0.0
    for _ in range(steps):
        sim.step()
        q = sim.robot.attitude[0, 0]
        most = max(most, np.degrees(np.arccos(1 - 2 * (q[1] ** 2 + q[2] ** 2))))
    return most


@pytest.mark.parametrize("mass", ["", "mass=0.044,"])  # alone, and with the largest payload
def test_hovers_in_place(mass):
    sim = sim_for(extra=mass)
    fly(sim, 0, 0, 0, 100)
    w = sim.world
    assert w.robot_pos[0, 0] == pytest.approx([0, 0], abs=1e-6)
    assert w.robot_z[0, 0] == pytest.approx(2.0, abs=1e-3)


def test_tilts_to_speed_up_and_needs_room_to_brake():
    sim = sim_for()
    w = sim.world
    fly(sim, 1, 0, 0, 2)
    assert 0 < sim.robot.velocity[0, 0, 0] < 0.5  # not at full speed at once
    assert 15 < fly(sim, 1, 0, 0, 20) < 25
    assert sim.robot.velocity[0, 0] == pytest.approx([1, 0, 0], abs=0.06)
    x = w.robot_pos[0, 0, 0]
    fly(sim, 0, 0, 0, 30)
    assert 0.1 < w.robot_pos[0, 0, 0] - x < 0.5
    assert sim.robot.velocity[0, 0] == pytest.approx([0, 0, 0], abs=0.03)
    assert w.robot_z[0, 0] == pytest.approx(2.0, abs=0.05)


def test_climbs_and_turns():
    sim = sim_for()
    w = sim.world
    fly(sim, 0, 0, 1, 11)
    assert 0.6 < w.robot_z[0, 0] - 2.0 < 1.1
    assert sim.robot.velocity[0, 0, 2] == pytest.approx(1.0, abs=0.1)
    fly(sim, 0, 0, 0, 20)
    fly(sim, 0, 1, 0, 11)
    assert np.radians(60) < w.robot_ori[0, 0] < np.radians(95)  # positive = to the left
    fly(sim, 0, 0, 0, 10)
    heading = w.robot_ori[0, 0]
    x, y = w.robot_pos[0, 0]
    fly(sim, 0.5, 0, 0, 20)
    dx, dy = w.robot_pos[0, 0] - (x, y)
    assert np.arctan2(dy, dx) == pytest.approx(heading, abs=0.05)


def test_heading_set_from_outside_turns_the_body():
    sim = sim_for()
    put(sim, 0, 0.0, 0.0, 2.0, np.radians(120))
    fly(sim, 1, 0, 0, 15)
    w = sim.world
    assert w.robot_ori[0, 0] == pytest.approx(np.radians(120), abs=1e-3)
    assert np.arctan2(*w.robot_pos[0, 0, ::-1]) == pytest.approx(np.radians(120), abs=1e-3)


def test_collision_stops_the_motion():
    sim = sim_for(o=1)
    w = sim.world
    w.obstacles[0, 0] = (1.0, 0.0, 2.0, 0.3)
    fly(sim, 1, 0, 0, 30)
    gap = np.linalg.norm([*w.robot_pos[0, 0], w.robot_z[0, 0]] - w.obstacles[0, 0, :3])
    assert gap >= 0.37 - 1e-9
    w.obstacle_active[:] = False
    put(sim, 0, 0.0, 0.0, 0.3)
    sim.robot.velocity[:] = 0
    fly(sim, 0, 0, -1, 30)  # onto the floor
    assert w.robot_z[0, 0] == pytest.approx(0.07) and w.collided[0, 0]
    fly(sim, 0, 0, 1, 20)  # the controller takes about a second to recover from pushing down, as the firmware's
    assert w.robot_z[0, 0] > 0.3


def test_ranger_directions():
    sim = sim_for(n=2, o=1)
    w = sim.world
    put(sim, 0, 0.0, 0.0, 1.0)
    put(sim, 1, 0.0, 1.0, 1.0)          # to the left
    w.obstacles[0, 0] = (2.0, 0.0, 1.0, 0.5)  # in front
    sim.robot.update_sensors()
    front, back, left, right, up, down = 4 * (1 - sim.robot.sensors[0].readings[0, 0])
    assert (front, left, up, down) == pytest.approx((1.5, 0.93, 3.0, 1.0))
    assert (back, right) == pytest.approx((4.0, 4.0))  # nothing within range: the boundary is 6 m away
    put(sim, 0, 5.0, 0.0, 1.0)
    w.obstacle_active[:] = False
    sim.robot.update_sensors()
    assert 4 * (1 - sim.robot.sensors[0].readings[0, 0, 0]) == pytest.approx(1.0)  # the boundary


def test_ranger_tilts_with_the_robot():
    sim = sim_for()
    a = np.radians(20) / 2
    sim.robot.attitude[0, 0] = (np.cos(a), 0, np.sin(a), 0)  # nose down
    sim.robot.update_sensors()
    d = 4 * (1 - sim.robot.sensors[0].readings[0, 0])
    assert d[5] == pytest.approx(2.0 / np.cos(np.radians(20)))
    assert d[0] == pytest.approx(4.0)  # the floor is 5.8 m away along the front sensor


def test_velocity_sensor_uses_the_robots_own_axes():
    sim = sim_for()
    put(sim, 0, 0, 0, 2, np.radians(90))
    sim.robot.velocity[0, 0] = (0.0, 0.5, -2.0)
    sim.robot.update_sensors()
    assert sim.robot.sensors[1].readings[0, 0] == pytest.approx([0.5, 0, -1])


def test_defaults_and_errors():
    sim = sim_for()
    act = sim.robot.actuators[0]
    assert (act.max_speed, act.max_climb, sim.world.robot_radius) == (1.0, 1.0, 0.07)
    with pytest.raises(ValueError, match="mass"):
        sim_for(extra="mass=0.06,")
    text = BASE.format(n=1, o=0, extra="")
    with pytest.raises(ValueError, match="3D"):
        make_simulator(parse_conf_string(text.replace("AerialForageEnvironment", "EmptyEnvironment")), seeds=[0])
    with pytest.raises(ValueError, match="CrazyflieRobot"):
        make_simulator(parse_conf_string(text.replace("=CrazyflieRobot", "=MultirotorRobot")), seeds=[0])


def test_example_runs(example):
    cfg = load_config(example("crazyflie.conf"))
    genes = genome_length(cfg)
    sim = make_simulator(cfg, seeds=[1, 2], steps=30)
    sim.set_genomes(np.random.default_rng(0).normal(0, 2, (2, genes)))
    sim.run()
    w = sim.world
    assert np.isfinite(w.robot_pos).all() and np.isfinite(sim.robot.attitude).all()
    assert np.all(w.robot_z >= w.robot_radius - 1e-9) and np.all(w.robot_z <= w.ceiling - w.robot_radius + 1e-9)


def test_downwash_is_off_unless_asked_for():
    for extra, on in (("", False), ("downwash=0,", False), ("downwash=1,", True)):
        sim = sim_for(n=2, extra=extra)
        put(sim, 1, 0.0, 0.0, 1.5)  # half a metre below the other
        fly(sim, 0, 0, 0, 5)
        assert (sim.world.robot_z[0, 1] < 1.45) == on
        assert sim.world.robot_z[0, 0] == pytest.approx(2.0, abs=1e-3)  # the upper one feels nothing


def test_downwash_matches_the_measured_thrust_loss():
    sim = sim_for(n=2, extra="downwash=1,")
    w, weight = sim.world, 0.029 * 9.81

    def loss(aside, below):
        put(sim, 0, 0.0, 0.0, 3.0)
        put(sim, 1, aside, 0.0, 3.0 - below)
        crazyflie._downwash(w.robot_pos, w.robot_z, w.robot_active, sim.robot.attitude, sim.robot.motors,
                            sim.robot.wash)
        assert not sim.robot.wash[0, 0].any()
        return -sim.robot.wash[0, 1, 2] / weight

    # arXiv:2507.09463: 30-35% at 13 cm, 2-5% at 62 cm, next to nothing 10-12 cm to the side
    assert loss(0, 0.13) == pytest.approx(0.35, abs=0.02)
    assert 0.02 < loss(0, 0.62) < 0.08
    assert loss(0.12, 0.13) < 0.05
    assert loss(0.06, 0.13) > 0.1
    assert sim.robot.wash[0, 1, 4] < 0  # the rear rotors are deeper in the jet: nose up


def test_lower_robot_sinks_and_recovers():
    sim = sim_for(n=2, extra="downwash=1,")
    put(sim, 1, 0.0, 0.0, 1.7)
    lowest = 2.0
    for _ in range(60):
        fly(sim, 0, 0, 0, 1)
        lowest = min(lowest, sim.world.robot_z[0, 1])
    assert 1.4 < lowest < 1.6
    assert sim.robot.velocity[0, 1] == pytest.approx([0, 0, 0], abs=0.02)


def test_downwash_changes_nothing_for_robots_far_apart():
    paths = []
    for extra in ("", "downwash=1,"):
        sim = sim_for(n=2, extra=extra)
        fly(sim, 1, 0.5, 0.3, 15)
        paths.append(np.concatenate([sim.world.robot_pos[0], sim.world.robot_z[0][:, None]], 1))
    np.testing.assert_allclose(paths[0], paths[1], atol=1e-6)
