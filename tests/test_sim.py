import numpy as np
import pytest

from pybotevolver import parse_conf_string, make_simulator
from pybotevolver.sim import kernels
from pybotevolver.sim.geometry import sqrt_quick

BASE = """
--robots classname=DifferentialDriveRobot,x={x},y={y},numberofrobots={n},
  sensors=(NestSensor_1=(classname=NestSensor,range=2,numbersensors=4,id=1),
           PreySensor_2=(classname=PreySensor,range=1,numbersensors=4,id=2),
           PreyCarriedSensor_3=(classname=PreyCarriedSensor,id=3)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator,id=1,noise=0),
             PreyPickerActuator_2=(classname=PreyPickerActuator,id=2))
--controllers classname=DummyController
--environment classname=RoundForageEnvironment,numberofpreys={p},steps=100
--random-seed 1
"""


def sim_for(x=1.0, y=0.0, n=1, p=0, worlds=1):
    cfg = parse_conf_string(BASE.format(x=x, y=y, n=n, p=p))
    return make_simulator(cfg, seeds=list(range(worlds)))


def test_straight_line_and_turn():
    sim = sim_for()
    w = sim.world
    wheels = sim.robot.actuators[0]
    wheels.set_wheel_values(np.ones((1, 1)), np.ones((1, 1)))  # full speed ahead
    sim.step()  # wheel speeds are applied on the next step (as in JBotSim)
    sim.step()
    assert w.robot_pos[0, 0, 0] == pytest.approx(1.0 + 0.1 * 0.1)
    assert w.robot_pos[0, 0, 1] == pytest.approx(0.0)
    wheels.set_wheel_values(np.zeros((1, 1)), np.ones((1, 1)))  # spin in place
    sim.step()
    sim.step()
    assert w.robot_ori[0, 0] == pytest.approx(0.1 * (0.1 - (-0.1)) / 0.1)


def test_nest_sensor_reading():
    sim = sim_for(x=1.0, y=0.0)
    w = sim.world
    w.robot_ori[:] = 0.0
    sim.robot.update_sensors()
    r = sim.robot.sensors[0].readings[0, 0]
    # nest at the origin is behind the robot: sensor 2 (180 deg) sees it at distance 1
    assert r[2] == pytest.approx((2 - 1) / 2)
    assert r[0] == r[1] == r[3] == 0


def test_light_kernel_matches_numpy():
    rng = np.random.default_rng(0)
    E, N, T = 7, 3, 11
    pos = rng.uniform(-2, 2, (E, N, 2))
    ori = rng.uniform(-np.pi, np.pi, (E, N))
    act = rng.random((E, N)) > 0.2
    ang = np.arange(4) * np.pi / 2
    rr = np.full(E, 1.5)
    tpos = rng.uniform(-2, 2, (E, T, 2))
    tval = rng.random((E, T)) > 0.3
    a = kernels.light_max(pos, ori, act, ang, rr, rr, rr * 0 + np.pi / 4, tpos, tval)
    saved = kernels.HAVE_NUMBA
    kernels.HAVE_NUMBA = False
    try:
        b = kernels.light_max(pos, ori, act, ang, rr, rr, rr * 0 + np.pi / 4, tpos, tval)
    finally:
        kernels.HAVE_NUMBA = saved
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_collision_pushes_robots_apart():
    sim = sim_for(n=2)
    w = sim.world
    w.robot_pos[0, 0] = (0.0, 0.0)
    w.robot_pos[0, 1] = (0.06, 0.0)
    sim.step()
    d = np.linalg.norm(w.robot_pos[0, 0] - w.robot_pos[0, 1])
    assert d == pytest.approx(0.1, abs=1e-9)
    assert w.collided[0].all()


def test_pick_carry_and_deliver():
    sim = sim_for(x=1.0, y=0.0, p=1)
    w = sim.world
    w.prey_pos[0, 0] = (1.08, 0.0)
    picker = sim.robot.actuators[1]
    for _ in range(50):  # picking fails 5% of the time
        picker.status[:] = 1
        sim.step()
        if w.carrying[0, 0] == 0:
            break
    assert w.carrying[0, 0] == 0
    sim.robot.update_sensors()
    assert sim.robot.sensors[2].readings[0, 0, 0] == 1.0
    # teleport the robot into the nest and drop the prey there
    w.robot_pos[0, 0] = (0.1, 0.0)
    w.robot_ori[0, 0] = np.pi
    picker.status[:] = 2
    sim.step()
    assert w.carrying[0, 0] == -1
    assert w.stats["foraged"][0] == 1
    assert np.linalg.norm(w.prey_pos[0, 0]) >= 0.5  # respawned outside the nest


def test_same_seed_same_world():
    sim = sim_for(p=20, worlds=4)
    w = sim.world
    sim2 = make_simulator(sim.config, seeds=[0, 1, 2, 3])
    np.testing.assert_array_equal(w.prey_pos, sim2.world.prey_pos)
    sim3 = make_simulator(sim.config, seeds=[2, 2])
    np.testing.assert_array_equal(sim3.world.prey_pos[0], sim3.world.prey_pos[1])
    np.testing.assert_array_equal(sim3.world.prey_pos[0], w.prey_pos[2])


def test_java_quick_math_values():
    # reference values printed by jafama 1.x (the library JBotSim used)
    assert sqrt_quick(np.array([1.40787 ** 2]))[0] == pytest.approx(1.4551505841828578, rel=1e-6)
    bi = np.zeros(1, dtype=np.int64)
    bf = bi.view(np.float64)
    # sigmoid(-v) = 1 / (expQuick(v) + 1)  -> recover expQuick
    for x, ref in ((-3.0, 0.050902485847473145), (0.7, 1.9668502807617188), (2.5, 12.509613037109375)):
        s = kernels._sigmoid_py(-x, True, bi, bf)
        assert 1.0 / s - 1.0 == pytest.approx(ref, rel=1e-12)
