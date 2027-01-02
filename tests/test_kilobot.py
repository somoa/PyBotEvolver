import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string
from pybotevolver.sim import kilobot
from pybotevolver.sim.kernels import noise_source

BASE = """
--robots classname={robot},num_robots={n},
  sensors=(KilobotLightSensor_1=(classname=KilobotLightSensor,id=1),
           KilobotNeighborSensor_2=(classname=KilobotNeighborSensor,id=2,noise=0{extra})),
  actuators=(KilobotMotorActuator_1=(classname=KilobotMotorActuator,id=1,noise=0){radio})
--controllers classname=DummyController
--environment classname={env}
"""
RADIO = ",KilobotMessageActuator_2=(classname=KilobotMessageActuator,id=2,values=2)"


def sim_for(n=1, extra="", radio="", env="EmptyEnvironment", robot="KilobotRobot", worlds=1):
    cfg = parse_conf_string(BASE.format(n=n, extra=extra, radio=radio, env=env, robot=robot))
    return make_simulator(cfg, seed=list(range(worlds)))


def readings(sim, k):
    sim.robot.update_sensors()
    return sim.robot.sensors[k].readings[0]


def walk(sim, left, right, seconds):
    sim.robot.actuators[0].set_values(np.full((1, 1), left), np.full((1, 1), right))
    sim.robot.actuators[0].apply()
    for _ in range(int(round(seconds / sim.world.dt))):
        sim.robot.move()


@pytest.mark.parametrize("name", ["KilobotRobot", "Kilobot"])
def test_names_and_size(name):
    assert sim_for(robot=name).world.robot_radius == pytest.approx(0.0165)


def test_both_motors_walk_forward_one_cm_per_second():
    sim = sim_for()
    walk(sim, 1, 1, 10)
    np.testing.assert_allclose(sim.world.robot_pos[0, 0], (0.1, 0), atol=1e-12)
    walk(sim, 0, 0, 10)
    np.testing.assert_allclose(sim.world.robot_pos[0, 0], (0.1, 0), atol=1e-12)


@pytest.mark.parametrize("motors,side", [((1, 0), 1), ((0, 1), -1)])
def test_one_motor_turns_about_the_rear_leg_of_its_side(motors, side):
    sim = sim_for()
    walk(sim, *motors, 1)
    o = sim.world.robot_ori[0, 0]
    assert o == pytest.approx(side * np.pi / 4)  # left motor: counter-clockwise
    leg = np.array([-0.0092, side * 0.0125])
    turned = sim.world.robot_pos[0, 0] + [np.cos(o) * leg[0] - np.sin(o) * leg[1],
                                          np.sin(o) * leg[0] + np.cos(o) * leg[1]]
    np.testing.assert_allclose(turned, leg, atol=5e-4)  # stays put, up to the error of 0.1 s steps


def test_light_has_no_direction_but_the_sensor_is_off_centre():
    sim = sim_for(env="DoubleLightPoleEnvironment,width_pole=0,height_pole=0.5,light_pole_distance=5")
    left = readings(sim, 0)[0, 0]            # light on the left, where the sensor is
    assert left == pytest.approx(1 - np.hypot(0.5 - 0.01428, 0.00252), abs=1e-4)
    sim.world.robot_ori[:] = np.pi
    right = readings(sim, 0)[0, 0]
    assert 0 < right < left
    sim.world.light_on[:] = False
    assert readings(sim, 0)[0, 0] == 0


def test_light_change_is_one_when_walking_to_the_light():
    env = "DoubleLightPoleEnvironment,width_pole=0.5,height_pole=0,light_pole_distance=5"
    cfg = BASE.replace("KilobotLightSensor,id=1", "KilobotLightSensor,id=1,change=1")
    sim = make_simulator(parse_conf_string(cfg.format(n=1, extra="", radio="", env=env, robot="Kilobot")), seed=0)
    seen = []
    for direction in (0.0, np.pi):
        sim.world.robot_ori[:] = direction
        sim.robot.actuators[0].set_values(np.ones((1, 1)), np.ones((1, 1)))
        for _ in range(15):
            sim.step()
        sim.robot.update_sensors()
        seen.append(sim.robot.sensors[0].readings[0, 0, 1])
    np.testing.assert_allclose(seen, (1, -1), atol=0.01)


def test_no_lights_reads_zero():
    assert readings(sim_for(), 0)[0, 0] == 0


def test_neighbours_distance_and_crowd():
    sim = sim_for(n=4)
    sim.world.robot_pos[0] = [(0, 0), (0.05, 0), (0, 0.08), (0.12, 0)]
    r = readings(sim, 1)
    np.testing.assert_allclose(r[0], (0.5, 0.2))       # the robot 12 cm away is out of range
    sim.world.robot_active[0, 1] = False
    np.testing.assert_allclose(readings(sim, 1)[0], (0.2, 0.1))
    assert (readings(sim, 1)[1] == 0).all()


def test_messages_come_from_the_closest_robot_one_step_later():
    sim = sim_for(n=3, extra=",message_values=2", radio=RADIO)
    w = sim.world
    w.robot_pos[0] = [(0, 0), (0.05, 0), (-0.09, 0)]
    radio = sim.robot.actuators[1]
    radio.outgoing[0] = [(0, 0), (0.2, 1.7), (0.9, 0.9)]
    assert (readings(sim, 1)[0, 2:] == 0).all()        # nothing sent yet
    radio.apply()
    np.testing.assert_allclose(readings(sim, 1)[0, 2:], (0.2, 1.0), atol=1 / 510)  # one byte per number


def test_messages_get_lost():
    sim = sim_for(n=2, extra=",loss=0.25", worlds=4000)
    sim.world.robot_pos[:] = [(0, 0), (0.05, 0)]
    sim.robot.update_sensors()
    heard = sim.robot.sensors[1].readings[..., 1] > 0
    assert heard.mean() == pytest.approx(0.75, abs=0.03)


def test_reading_messages_needs_a_radio():
    with pytest.raises(ValueError, match="KilobotMessageActuator"):
        readings(sim_for(extra=",message_values=1"), 1)
    with pytest.raises(ValueError, match="values"):
        readings(sim_for(extra=",message_values=3", radio=RADIO), 1)


def test_message_size_limit():
    with pytest.raises(ValueError, match="between 1 and 9"):
        sim_for(radio=RADIO.replace("values=2", "values=10"))


def test_needs_a_2d_world():
    with pytest.raises(ValueError, match="2D"):
        sim_for(env="AerialForageEnvironment")


def test_compiled_kernel_matches_python():
    rng = np.random.default_rng(1)
    pos, active = rng.uniform(0, 0.3, (5, 12, 2)), rng.random((5, 12)) > 0.2
    sent = rng.random((5, 12, 2))
    a, b = np.zeros((5, 12, 4)), np.zeros((5, 12, 4))
    kilobot._hear_neighbors(pos, active, 0.1, 0.003, 0.1, 10.0, sent, 2, a, noise_source(np.random.default_rng(2)))
    kilobot._hear_neighbors_py(pos, active, 0.1, 0.003, 0.1, 10.0, sent, 2, b, noise_source(np.random.default_rng(2)))
    np.testing.assert_allclose(a, b)
    assert a.any()


def test_example_runs(example):
    sim = make_simulator(load_config(example("kilobot.conf")), seed=[0, 1])
    assert sum(i.n for i in sim.controller.inputs) == 5 and sum(o.n for o in sim.controller.outputs) == 3
    sim.set_genomes(np.random.default_rng(0).normal(size=(2, sim.genome_length)))
    sim.run(50)
    assert np.isfinite(sim.world.robot_pos).all()
