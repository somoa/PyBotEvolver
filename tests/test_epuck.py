import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string

BASE = """
--robots classname={robot},numberofrobots={n},
  sensors=(EPuckProximitySensor_1=(classname=EPuckProximitySensor,id=1),
           EPuckDistanceSensor_2=(classname=EPuckDistanceSensor,id=2)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator,id=1,noise=0))
--controllers classname=DummyController
--environment classname=EmptyEnvironment,steps=100{env}
"""


def sim_for(n=1, env="", robot="EPuck2Robot"):
    return make_simulator(parse_conf_string(BASE.format(n=n, env=env, robot=robot)), seeds=[0])


def readings(sim, k=0):
    sim.robot.update_sensors()
    return sim.robot.sensors[k].readings[0, 0]


def drive(sim, left, right, steps):
    sim.robot.actuators[0].set_wheel_values(np.full((1, 1), left), np.full((1, 1), right))
    sim.robot.actuators[0].apply()
    for _ in range(steps):
        sim.robot.move()


@pytest.mark.parametrize("name", ["EPuck2Robot", "EPuck2", "EPuckRobot", "EPuck"])
def test_names_and_dimensions(name):
    sim = sim_for(robot=name)
    assert sim.world.robot_radius == pytest.approx(0.035)
    assert sim.robot.distance_wheels == pytest.approx(0.053)


def test_top_speed_and_turning_in_place():
    sim = sim_for()
    drive(sim, 1.0, 1.0, 10)
    np.testing.assert_allclose(sim.world.robot_pos[0, 0], (0.154, 0.0), atol=1e-12)
    drive(sim, 0.0, 1.0, 2)
    assert sim.world.robot_ori[0, 0] == pytest.approx(2 * 0.1 * 2 * 0.154 / 0.053)
    np.testing.assert_allclose(sim.world.robot_pos[0, 0], (0.154, 0.0), atol=1e-12)


def test_proximity_order_is_clockwise_from_the_front_right():
    # another robot next to each side
    seen = {}
    for side, at in dict(right=(0, -0.08), left=(0, 0.08), front=(0.08, 0)).items():
        sim = sim_for(n=2)
        sim.world.robot_pos[0] = [(0, 0), at]
        r = readings(sim)
        assert r.shape == (8,)
        seen[side] = r
    assert seen["right"].argmax() == 2 and seen["left"].argmax() == 5
    assert set(np.argsort(seen["front"])[-2:]) == {0, 7}
    np.testing.assert_allclose(seen["left"], seen["right"][::-1], atol=1e-12)


def test_two_proximity_sensors_look_back():
    r = readings(sim_for(env=",walls=(-0.1,0,0.1,2)"))
    assert r[3] == pytest.approx(r[4]) and r[3] > 0
    assert (r[[0, 1, 2, 5, 6, 7]] == 0).all()


def test_proximity_reading_and_range():
    # the right sensor is 0.033 from the centre; the wall's face is 0.03 further
    assert readings(sim_for(env=",walls=(0,-0.113,2,0.1)"))[2] == pytest.approx(0.5)
    assert (readings(sim_for(env=",walls=(0,-0.15,2,0.1)")) == 0).all()


def test_distance_sensor_sees_far_ahead_only():
    ahead = sim_for(env=",walls=(1.085,0,0.1,2)")  # 1 m in front of the body
    assert readings(ahead, 1) == pytest.approx([0.5])
    assert (readings(ahead) == 0).all()
    assert readings(sim_for(env=",walls=(-0.5,0,0.1,2)"), 1) == pytest.approx([0])


def test_needs_a_2d_world():
    with pytest.raises(ValueError, match="2D"):
        make_simulator(parse_conf_string("--robots classname=EPuck2Robot\n--controllers classname=DummyController\n"
                                         "--environment classname=AerialForageEnvironment"), seeds=[0])


def test_example_runs(example):
    sim = make_simulator(load_config(example("epuck2.conf")), seeds=[0, 1])
    sim.set_genomes(np.random.default_rng(0).normal(size=(2, sim.genome_length)))
    sim.run(50)
    assert np.isfinite(sim.world.robot_pos).all()
