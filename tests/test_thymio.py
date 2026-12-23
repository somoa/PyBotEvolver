import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string

BASE = """
--robots classname={robot},numberofrobots={n},
  sensors=(ThymioProximitySensor_1=(classname=ThymioProximitySensor,id=1{extra}),
           ThymioGroundSensor_2=(classname=ThymioGroundSensor,id=2)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator,id=1,noise=0))
--controllers classname=DummyController
--environment classname=RoundForageEnvironment,numberofpreys={p},nestlimit=0.3,steps=100{env}
--random-seed 1
"""


def sim_for(n=1, p=0, env="", extra="", robot="Thymio2Robot", at=(1.0, 0.0)):
    sim = make_simulator(parse_conf_string(BASE.format(n=n, p=p, env=env, extra=extra, robot=robot)), seeds=[0])
    sim.world.robot_pos[0, 0] = at
    return sim


def readings(sim, k=0):
    sim.robot.update_sensors()
    return sim.robot.sensors[k].readings[0, 0]


def drive(sim, left, right, steps):
    sim.robot.actuators[0].set_wheel_values(np.full((1, 1), left), np.full((1, 1), right))
    sim.robot.actuators[0].apply()
    for _ in range(steps):
        sim.robot.move()


@pytest.mark.parametrize("name", ["Thymio2Robot", "Thymio2", "Thymio", "ThymioRobot"])
def test_names_and_dimensions(name):
    sim = sim_for(robot=name)
    assert sim.world.robot_radius == pytest.approx(0.055)
    assert sim.robot.distance_wheels == pytest.approx(0.094)


def test_top_speed():
    sim = sim_for()
    drive(sim, 1.0, 1.0, 10)
    np.testing.assert_allclose(sim.world.robot_pos[0, 0], (1.166, 0.0), atol=1e-12)


def test_other_robots_keep_their_top_speed():
    assert sim_for(robot="DifferentialDriveRobot").robot.actuators[0].max_speed == pytest.approx(0.1)


def test_spins_about_the_axle():
    sim = sim_for()
    w = sim.world
    drive(sim, 0.0, 1.0, 7)
    o = w.robot_ori[0, 0]
    assert o == pytest.approx(7 * 0.1 * 2 * 0.166 / 0.094)
    axle = w.robot_pos[0, 0] - 0.025 * np.array([np.cos(o), np.sin(o)])
    np.testing.assert_allclose(axle, (0.975, 0.0), atol=1e-12)


def test_proximity_sees_a_wall_ahead():
    # the front sensor is 0.0545 ahead of the centre; the wall's face is 0.07 further
    sim = sim_for(env=",walls=(1.1745,0,0.1,2)")
    r = readings(sim)
    assert r[2] == pytest.approx((0.14 - 0.07) / 0.14)
    assert r[1] == pytest.approx(r[3])
    assert 0 < r[1] < r[2]
    assert r[5] == r[6] == 0


def test_proximity_order_is_left_to_right():
    left = readings(sim_for(env=",walls=(1.05,0.15,0.5,0.1)"))
    right = readings(sim_for(env=",walls=(1.05,-0.15,0.5,0.1)"))
    assert left[0] > left[1] > 0 and left[3] == left[4] == 0
    np.testing.assert_allclose(right[:5], left[:5][::-1])


def test_proximity_turns_with_the_robot():
    sim = sim_for(env=",walls=(1,0.1745,2,0.1)")
    sim.world.robot_ori[:] = np.pi / 2
    assert readings(sim)[2] == pytest.approx((0.14 - 0.07) / 0.14)


def test_proximity_back_sensors_see_a_robot():
    sim = sim_for(n=2)
    sim.world.robot_pos[0, 1] = (1 - 0.055 - 0.055 - 0.05, 0.0)
    r = readings(sim)
    assert r[5] == pytest.approx(r[6])
    assert r[5] > 0
    assert (r[:5] == 0).all()
    sim.world.robot_active[0, 1] = False
    assert (readings(sim) == 0).all()


def test_proximity_sees_free_prey_only():
    sim = sim_for(p=1)
    sim.world.prey_pos[0, 0] = (1 + 0.0545 + 0.07 + 0.025, 0.0)
    assert readings(sim)[2] == pytest.approx(0.5)
    sim.world.prey_carrier[0, 0] = 0
    assert (readings(sim) == 0).all()


def test_proximity_saturates_when_touching():
    sim = sim_for(env=",walls=(1.1,0,0.1,2)")  # the wall covers the front sensor
    assert readings(sim)[2] == 1.0


def test_proximity_evolvable_range():
    sim = sim_for(env=",walls=(1.1745,0,0.1,2)", extra=",evolvablerange=1")
    sensor = sim.robot.sensors[0]
    assert sensor.number_extra_parameters() == 1
    sensor.set_extra_parameters(np.array([[0.0]]))  # half the range: the wall is just out of reach
    assert readings(sim)[2] == pytest.approx(0.0)


def test_ground_sensors_straddle_the_nest_edge():
    sim = sim_for(at=(0.0, 0.0))
    np.testing.assert_array_equal(readings(sim, 1), (1, 1))
    sim.world.robot_pos[0, 0] = (1.0, 0.0)
    np.testing.assert_array_equal(readings(sim, 1), (0, 0))
    sim.world.robot_pos[0, 0] = (-0.047, 0.3)  # driving along the edge, nest on the right
    np.testing.assert_array_equal(readings(sim, 1), (0, 1))


def test_needs_a_2d_world():
    with pytest.raises(ValueError, match="2D"):
        make_simulator(parse_conf_string("--robots classname=Thymio2Robot\n--controllers classname=DummyController\n"
                                         "--environment classname=AerialForageEnvironment"), seeds=[0])


def test_example_runs(example):
    sim = make_simulator(load_config(example("thymio.conf")), seeds=[0, 1])
    sim.set_genomes(np.random.default_rng(0).normal(size=(2, sim.genome_length)))
    sim.run(50)
    assert np.isfinite(sim.world.robot_pos).all()
