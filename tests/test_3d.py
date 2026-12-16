import numpy as np
import pytest

from pybotevolver import parse_conf_string, make_simulator, load_config
from pybotevolver.evolution.evolution import genome_length
from pybotevolver.sim.kernels3d import cone3d_max

BASE = """
--robots classname=MultirotorRobot,numberofrobots={n},radius=0.1,
  sensors=(PreyCarriedSensor_1=(classname=PreyCarriedSensor,id=1),
           NestSensor_2=(classname=NestSensor,range=5,numbersensors=4,angle=90,elevations=(-60,0,60),id=2),
           AltitudeSensor_3=(classname=AltitudeSensor,range=0.5,id=3),
           ObstacleSensor_4=(classname=ObstacleSensor,range=1,numbersensors=4,angle=90,id=4)),
  actuators=(MultirotorActuator_1=(classname=MultirotorActuator,noise=0,id=1),
             PreyPickerActuator_2=(classname=PreyPickerActuator,id=2))
--controllers classname=DummyController
--environment classname=AerialForageEnvironment,numberofpreys={p},numberofobstacles={o},steps=100,ceiling=3
--random-seed 1
"""


def sim_for(n=1, p=0, o=0, seeds=(0,)):
    return make_simulator(parse_conf_string(BASE.format(n=n, p=p, o=o)), seeds=list(seeds))


def put(w, n, x, y, z, ori=0.0):
    w.robot_pos[0, n] = (x, y)
    w.robot_z[0, n] = z
    w.robot_ori[0, n] = ori


def test_flight_kinematics():
    sim = sim_for()
    w = sim.world
    put(w, 0, 1.0, 0.0, 1.0)
    act = sim.robot.actuators[0]
    one = np.ones((1, 1))
    act.set_values(one, one * 0.5, one)  # full forward and full climb, no turn
    for _ in range(11):  # commands reach the motors one step later
        sim.step()
    assert w.robot_pos[0, 0, 0] == pytest.approx(1.0 + 10 * 0.2 * 0.1)
    assert w.robot_z[0, 0] == pytest.approx(1.0 + 10 * 0.1 * 0.1)
    act.set_values(one * 0.5, one, one * 0.5)  # turn left in place
    for _ in range(2):
        sim.step()
    assert w.robot_ori[0, 0] == pytest.approx(np.radians(90) * 0.1)


def test_floor_ceiling_and_obstacles_collide():
    sim = sim_for(o=1)
    w = sim.world
    put(w, 0, 0.0, 0.0, -1.0)
    sim.step()
    assert w.robot_z[0, 0] == pytest.approx(0.1) and w.collided[0, 0]
    put(w, 0, 0.0, 0.0, 5.0)
    sim.step()
    assert w.robot_z[0, 0] == pytest.approx(2.9) and w.collided[0, 0]
    w.obstacles[0, 0] = (1.0, 1.0, 1.0, 0.3)
    put(w, 0, 1.1, 1.0, 1.0)
    sim.step()
    d = np.linalg.norm([w.robot_pos[0, 0, 0] - 1, w.robot_pos[0, 0, 1] - 1, w.robot_z[0, 0] - 1])
    assert d == pytest.approx(0.4) and w.collided[0, 0]
    put(w, 0, 1.0, 1.0, 1.7)  # clear of everything
    sim.step()
    assert not w.collided[0, 0]


def test_robots_collide_in_3d_only_when_spheres_overlap():
    sim = sim_for(n=2)
    w = sim.world
    put(w, 0, 0.0, 0.0, 1.0)
    put(w, 1, 0.0, 0.0, 1.25)  # stacked above, not touching
    sim.step()
    assert not w.collided[0].any()
    put(w, 1, 0.0, 0.0, 1.1)
    sim.step()
    assert w.robot_z[0, 1] - w.robot_z[0, 0] == pytest.approx(0.2)
    assert w.collided[0].all()


def test_cone_elevations_see_up_and_down():
    sim = sim_for()
    w = sim.world
    nest = sim.robot.sensors[1]
    assert nest.n_values == 12
    put(w, 0, 0.0, 0.0, w.nest_z[0, 0] + 2.0)  # nest straight below
    sim.robot.update_sensors()
    r = nest.readings[0, 0].reshape(4, 3)  # azimuth x elevation (-60, 0, 60)
    assert (r[:, 0] == pytest.approx(0.6)) and np.all(r[:, 1:] == 0)
    put(w, 0, 0.0, 0.0, w.nest_z[0, 0] - 1.0)  # below the nest: only upward cones
    sim.robot.update_sensors()
    r = nest.readings[0, 0].reshape(4, 3)
    assert np.all(r[:, 2] == pytest.approx(0.8)) and np.all(r[:, :2] == 0)


def test_obstacle_sensor_measures_surface_distance():
    rpos = np.zeros((1, 1, 2))
    out = cone3d_max(rpos, np.ones((1, 1)), np.zeros((1, 1)), np.ones((1, 1), bool), np.zeros(1), np.zeros(1),
                     np.ones(1), np.ones(1), np.full(1, np.radians(5)), np.array([[[0.8, 0.3]]]),
                     np.ones((1, 1)), np.array([[0.4]]))
    # centre is 20.6 degrees off-axis but the sphere's edge is inside the cone
    d = np.hypot(0.8, 0.3) - 0.4
    assert out[0, 0, 0] == pytest.approx(1 - d)


def test_altitude_sensor():
    sim = sim_for()
    w = sim.world
    put(w, 0, 0, 0, 0.3)
    sim.robot.update_sensors()
    assert sim.robot.sensors[2].readings[0, 0] == pytest.approx([(0.5 - 0.2) / 0.5, 0.0])


def test_pick_carry_and_deliver_in_3d():
    sim = sim_for(p=1)
    w = sim.world
    put(w, 0, 1.5, 0.0, 2.0)
    w.prey_pos[0, 0] = (1.55, 0.0)
    w.prey_z[0, 0] = 2.1
    picker = sim.robot.actuators[1]
    for _ in range(50):  # a pick fails 5% of the time
        picker.status[:] = 1
        sim.step()
        if w.carrying[0, 0] == 0:
            break
    assert w.carrying[0, 0] == 0
    put(w, 0, 0.1, 0.0, w.nest_z[0, 0])
    sim.step()
    assert w.prey_z[0, 0] == pytest.approx(w.robot_z[0, 0])
    picker.status[:] = 2
    sim.step()
    assert w.stats["foraged"][0] == 1
    assert w.carrying[0, 0] == -1
    assert np.hypot(*w.prey_pos[0, 0]) > 0.5


def test_same_seed_same_3d_world():
    sim = sim_for(p=10, o=3, seeds=(4, 4, 5))
    w = sim.world
    np.testing.assert_array_equal(w.obstacles[0], w.obstacles[1])
    np.testing.assert_array_equal(w.prey_z[0], w.prey_z[1])
    assert not np.array_equal(w.obstacles[0], w.obstacles[2])
    # prey never start inside an obstacle
    for e in range(3):
        o = w.obstacles[e]
        p = np.concatenate([w.prey_pos[e], w.prey_z[e][:, None]], 1)
        d = np.linalg.norm(p[:, None, :] - o[None, :, :3], axis=-1)
        assert np.all(d > o[None, :, 3])


@pytest.mark.parametrize("conf,genes", [("aerial_forage.conf", 262), ("navigation3d.conf", 285)])
def test_examples_run(example, conf, genes):
    cfg = load_config(example(conf))
    assert genome_length(cfg) == genes
    sim = make_simulator(cfg, seeds=[1, 2], steps=20)
    sim.set_genomes(np.random.default_rng(0).normal(0, 2, (2, genes)))
    sim.run()
    w = sim.world
    assert np.all(w.robot_z[w.robot_active] >= w.robot_radius - 1e-9)
    assert np.all(w.robot_z[w.robot_active] <= w.ceiling - w.robot_radius + 1e-9)


def test_navigation_fitness_rewards_reaching_the_target(example):
    from pybotevolver.evolution.evaluation import create_evaluation
    cfg = load_config(example("navigation3d.conf"))
    sim = make_simulator(cfg, seeds=[1], steps=10)
    sim.controller = type("Still", (), {"control_step": lambda self: None})()
    ev = create_evaluation(sim, cfg["--evaluation"])
    sim.add_callback(ev)
    w = sim.world
    t = sim.environment.target[0]
    for n in range(w.N):  # park the robots inside the target, apart from each other
        put(w, n, t[0] + 0.25 * (n - 1), t[1], t[2])
    sim.run()
    assert ev.get_fitness()[0] > 1.5


def test_multirotor_needs_3d():
    cfg = parse_conf_string(BASE.format(n=1, p=0, o=0).replace("AerialForageEnvironment", "EmptyEnvironment"))
    with pytest.raises(ValueError):
        make_simulator(cfg, seeds=[0])
