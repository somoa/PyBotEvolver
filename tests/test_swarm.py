"""Swarm tasks: flocking, dispersion, collective transport and predator-prey."""
import glob
import json
import os

import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string
from pybotevolver.evolution.evaluation import create_evaluation
from pybotevolver.evolution.swarm import largest_group

EXAMPLES = ["flocking", "dispersion", "collective_transport", "predator_prey"]


def world(robots, environment, evaluation="EmptyEvaluationFunction", sensors="", seeds=(1,), controller="DummyController"):
    cfg = parse_conf_string(f"""--robots classname=DifferentialDriveRobot, numberofrobots={robots}, sensors=({sensors}),
            actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1, noise=0))
        --controllers classname={controller}
        --environment classname={environment}
        --evaluation classname={evaluation}""")
    sim = make_simulator(cfg, seeds=list(seeds))
    ev = create_evaluation(sim, cfg["--evaluation"])
    sim.add_callback(ev)
    return sim, ev


def drive(sim, left, right):
    """Fixed wheel speeds, as shares of the top speed, for every robot (they start on the next step)."""
    a = sim.robot.actuators[0]
    a.speed[..., 0], a.speed[..., 1] = np.asarray(left) * a.max_speed, np.asarray(right) * a.max_speed
    sim.world.wheel[:] = a.speed


# ------------------------------------------------------------------------------- flocking
def test_heading_sensor_reports_neighbours_in_the_robots_frame():
    sim, _ = world(4, "EmptyEnvironment", sensors="H_1=(classname=RobotHeadingSensor, id=1, range=1)")
    w = sim.world
    w.robot_pos[0] = [[0, 0], [0.5, 0], [0, 5], [0, 5.5]]
    w.robot_ori[0] = [0, np.pi / 2, 1, 1]
    sim.sense()
    assert np.allclose(sim.robot.sensors[0].readings[0], [[0, 1], [0, -1], [1, 0], [1, 0]], atol=1e-12)
    w.robot_pos[0, 1] = [2, 0]
    sim.sense()
    assert np.allclose(sim.robot.sensors[0].readings[0, :2], 0)


@pytest.mark.parametrize("headings,wheels,gap,low,high", [
    ([0, 0], (1, 1), 0.5, 0.93, 1.0),            # side by side at top speed
    ([0, np.pi], (1, 1), 0.5, 0, 0.01),          # opposite ways
    ([0, 0], (1, 1), 3.0, 0, 0),                 # together but too far apart
    ([0, 0], (-1, 1), 0.5, 0, 0.01),             # spinning in step
    ([0, 0], (0, 0), 0.5, 0, 0),                 # standing still
])
def test_flocking_rewards_travelling_together(headings, wheels, gap, low, high):
    sim, ev = world(2, "EmptyEnvironment, steps=500", "FlockingEvaluationFunction, distance=1")
    sim.world.robot_pos[0] = [[0, 0], [0, gap]]
    sim.world.robot_ori[0] = headings
    ev.trail = [sim.world.robot_pos.copy()]
    drive(sim, *wheels)
    sim.run()
    f = ev.get_fitness()[0]
    assert low - 1e-9 <= f <= high + 1e-9 and np.allclose(ev.get_robot_fitness().mean(-1), f)


# ------------------------------------------------------------------------------- dispersion
def test_dispersion_scores_the_closest_neighbour():
    sim, ev = world(3, "EmptyEnvironment, steps=1", "DispersionEvaluationFunction, distance=1.1")
    sim.world.robot_pos[0] = [[0, 0], [0.6, 0], [5, 0]]
    ev.update(sim)
    assert ev.get_robot_fitness()[0] == pytest.approx([0.5, 0.5, 1])


def test_dispersion_with_link_needs_one_connected_swarm():
    sim, ev = world(4, "EmptyEnvironment, steps=1", "DispersionEvaluationFunction, distance=1, link=1.3")
    sim.world.robot_pos[0] = [[0, 0], [1.2, 0], [2.4, 0], [9, 0]]
    ev.update(sim)
    assert ev.get_robot_fitness()[0] == pytest.approx([1, 1, 1, 0])


def test_largest_group_follows_chains():
    n = 9
    chain = np.zeros((2, n, n), dtype=bool)
    i = np.arange(n - 1)
    chain[0, i, i + 1] = chain[0, i + 1, i] = True             # one long chain
    chain[1, [7, 8], [8, 7]] = True                            # one pair, everybody else alone
    assert largest_group(chain).tolist() == [[True] * n, [False] * 7 + [True] * 2]


# ------------------------------------------------------------------------------- transport
TRANSPORT = "CollectiveTransportEnvironment, arena=1, width=4, height=4, robotsneeded=3, steps=600"


def test_transport_layouts_leave_room():
    sim, _ = world(6, TRANSPORT, seeds=range(200))
    w, env = sim.world, sim.environment
    assert (env.start_distance >= 1.2).mean() > 0.99
    assert np.abs(w.prey_pos).max() <= 2 - 0.3 - 0.2 - 0.1 + 1e-9
    assert (np.linalg.norm(w.robot_pos - w.prey_pos[:, :1], axis=-1) > 0.3 - 1e-9).all()
    assert not env.delivered.any()


@pytest.mark.parametrize("pushers,moves", [(1, False), (2, False), (3, True), (5, True)])
def test_the_object_needs_enough_robots(pushers, moves):
    sim, ev = world(5, TRANSPORT, "CollectiveTransportEvaluationFunction, contact=0")
    w, env = sim.world, sim.environment
    w.prey_pos[0, 0], w.nest_pos[0, 0] = [0, 0], [1.5, 0]
    env.start_distance = env.distance()
    w.robot_ori[0] = 0
    w.robot_pos[0] = [[-1.5, -1.2 + 0.2 * n] for n in range(5)]
    side = np.radians([180, 150, 210, 125, 235])[:pushers]
    w.robot_pos[0, :pushers] = 0.26 * np.stack([np.cos(side), np.sin(side)], -1)
    drive(sim, np.arange(5) < pushers, np.arange(5) < pushers)
    sim.run(300)
    assert (w.prey_pos[0, 0, 0] > 0.3) == moves
    assert (ev.get_fitness()[0] > 0.01) == moves
    if not moves:
        assert np.allclose(w.prey_pos[0, 0], 0)


def test_transport_fitness_and_delivery():
    sim, ev = world(2, TRANSPORT.replace("600", "1"), "CollectiveTransportEvaluationFunction, contact=0.1")
    w, env = sim.world, sim.environment
    w.nest_pos[0, 0], w.prey_pos[0, 0] = [0, 0], [1.4, 0]
    env.start_distance = env.distance()
    w.robot_pos[0] = [[1.4, 0.25], [-1, -1]]
    w.prey_pos[0, 0] = [0.9, 0]                                 # half of the 1 m to the edge of the target
    w.robot_pos[0, 0] = [0.9, 0.25]
    ev.update(sim)
    assert ev.get_fitness()[0] == pytest.approx(0.5 + 0.1 * 0.5)
    env.update()
    assert env.delivered[0] == 0
    w.prey_pos[0, 0] = [0.3, 0]
    env.update()
    w.prey_pos[0, 0] = [0.9, 0]
    env.update()
    assert env.delivered[0] == 1


# ------------------------------------------------------------------------------- predator-prey
HUNT = "PredatorPreyEnvironment, predators=2, arena=1, width=4, height=4, steps=100"


def test_teams_colours_and_team_sensors():
    sim, _ = world(4, HUNT + ", preybehaviour=controller", seeds=range(50),
                   sensors="A_1=(classname=TeamRobotSensor, team=own, range=2, id=1, angle=360),"
                           "B_2=(classname=TeamRobotSensor, team=other, range=2, id=2, angle=360)")
    w = sim.world
    assert w.robot_team[0].tolist() == [1, 1, 2, 2]
    assert (w.body_color[0, 0] != w.body_color[0, 3]).any()
    gaps = np.linalg.norm(w.robot_pos[:, :2, None] - w.robot_pos[:, None, 2:], axis=-1)
    assert (gaps >= 1).mean() > 0.99
    w.robot_pos[0] = [[0, 0], [1, 0], [0, 0.5], [0, 2.5]]
    sim.sense()
    own, other = (s.readings[0, :, 0] for s in sim.robot.sensors)
    assert np.allclose(own, [0.5, 0.5, 0, 0]) and np.allclose(other, [0.75, 1 - np.hypot(1, .5) / 2, 0.75, 0])


@pytest.mark.parametrize("respawn", [0, 1])
@pytest.mark.parametrize("catchers,at,caught", [(1, [0.11, 1.5], [1, 0]), (2, [0.11, 1.5], [0, 0]), (2, [0.11, -0.11], [.5, .5])])
def test_catching(catchers, at, caught, respawn):
    sim, ev = world(4, f"{HUNT}, preybehaviour=controller, catchers={catchers}, respawn={respawn}",
                    "HuntingEvaluationFunction, approach=0")
    w, env = sim.world, sim.environment
    evade = create_evaluation(sim, load_args("classname=EvasionEvaluationFunction"))
    w.robot_pos[0] = [[at[0], 0], [at[1], 0], [0, 0], [-1.5, -1.5]]
    env.update()
    n = sum(caught)
    assert env.catches[0].tolist() == caught + [n, 0] and env.caught[0] == n and ev.get_fitness()[0] == n
    if n and respawn:
        assert w.robot_active.all() and np.linalg.norm(w.robot_pos[0, 2] - w.robot_pos[0, :2], axis=-1).min() >= 1
    elif n:
        assert w.robot_active[0].tolist() == [True, True, False, True]
    evade.update(sim)
    steps_lived = np.array([1 if w.robot_active[0, 2] else 0, 1]) / w.steps
    assert evade.get_robot_fitness()[0] == pytest.approx([0, 0, steps_lived[0] - n, steps_lived[1]])


def load_args(text):
    from pybotevolver.config import Args
    return Args(text)


def test_prey_run_away_and_stay_inside():
    sim, _ = world(3, HUNT.replace("predators=2", "predators=1").replace("steps=100", "steps=300"), seeds=range(20))
    w = sim.world
    w.robot_pos[:] = [[0, 0], [0.5, 0], [0, -0.5]]
    sim.run()
    d = np.linalg.norm(w.robot_pos[:, 1:] - w.robot_pos[:, :1], axis=-1)
    assert d.min() > 0.95 and not sim.environment.caught.any() and np.abs(w.robot_pos).max() < 2


def test_prey_speed():
    sim, _ = world(2, HUNT.replace("predators=2", "predators=1") + ", preybehaviour=controller, preyspeed=0.5")
    w = sim.world
    w.robot_pos[0], w.robot_ori[0] = [[-1, 1], [-1, -1]], 0
    drive(sim, 1, 1)
    sim.step()
    w.robot_pos[0] = [[-1, 1], [-1, -1]]
    sim.run(50)
    assert w.robot_pos[0, :, 0] == pytest.approx([-0.5, -0.75], abs=1e-6)


@pytest.mark.parametrize("bad", ["predators=0", "predators=4", "catchers=3", "preybehaviour=hide"])
def test_impossible_hunts_are_refused(bad):
    with pytest.raises(ValueError):
        world(4, HUNT.replace("predators=2", bad if bad.startswith("predators") else "predators=2, " + bad))


def test_both_sides_learn_with_reinforcement_learning(example, tmp_path):
    pytest.importorskip("torch")
    from pybotevolver.rl import train_rl
    cfg = load_config(example("predator_prey_rl.conf"), f"--output {tmp_path / 'run'} --environment +steps=40 "
                      "--rl +timesteps=4000,worlds=4,ppo=(n_steps=20,batch_size=100)")
    train_rl(cfg)
    make_simulator(load_config(str(tmp_path / "run" / "_policy.conf"))).run()


# ------------------------------------------------------------------------------- the whole task
@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_evolve(name, example, tmp_path):
    from pybotevolver import evolve
    cfg = load_config(example(f"{name}.conf"), f"--output {tmp_path / 'run'} --environment +steps=60 "
                      "--population +size=10,generations=2,samples=2 --executor classname=SequentialTaskExecutor")
    assert np.isfinite(evolve(cfg, quiet=True).best_fitness)


@pytest.mark.parametrize("name", EXAMPLES)
def test_equal_seeds_give_equal_layouts(name, example):
    cfg = load_config(example(f"{name}.conf"))
    a, b = make_simulator(cfg, seeds=[5, 6, 5]).world, make_simulator(cfg, seeds=[5]).world
    assert np.array_equal(a.robot_pos[0], a.robot_pos[2]) and np.array_equal(a.robot_pos[0], b.robot_pos[0])
    assert np.array_equal(a.prey_pos[0], b.prey_pos[0]) and not np.allclose(a.robot_pos[0], a.robot_pos[1])


def notebook_experiments():
    root = os.path.join(os.path.dirname(__file__), "..", "notebooks")
    for path in sorted(glob.glob(os.path.join(root, "*_colab.ipynb"))):
        with open(path) as f:
            for cell in json.load(f)["cells"]:
                first, _, rest = "".join(cell["source"]).partition("\n")
                if cell["cell_type"] == "code" and first.startswith("%%writefile") and first.endswith(".conf"):
                    yield pytest.param(first.split()[1], rest, id=first.split()[1])


@pytest.mark.parametrize("name,text", list(notebook_experiments()))
def test_notebooks_use_the_example_experiments(name, text, example):
    assert parse_conf_string(text).to_conf() == load_config(example(name)).to_conf()


@pytest.mark.parametrize("follow", [0, 1.5])
def test_viewer_draws_big_objects_and_follows(follow, tmp_path):
    pytest.importorskip("matplotlib")
    from pybotevolver.viewer import view
    sim, ev = world(3, TRANSPORT.replace("600", "4"), "CollectiveTransportEvaluationFunction")
    view(sim, ev, save=str(tmp_path / "a.gif"), steps_per_frame=2, follow=follow)
    assert (tmp_path / "a.gif").stat().st_size > 1000
