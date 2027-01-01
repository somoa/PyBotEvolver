import numpy as np
import pytest

from pybotevolver import failure_test, load_config, make_simulator, parse_conf_string, with_failures
from pybotevolver.cli import main

BASE = """
--robots num_robots=5,
  sensors=(R=(classname=RobotSensor,id=1,range=9,angle=360), C=(classname=CompassSensor,id=2)),
  actuators=(W=(classname=TwoWheelActuator,id=1,noise=0))
--controllers classname=NeuralNetworkController,network=(classname=CTRNNMultilayer,inputs=auto,outputs=auto)
--environment classname=ScatteredEnvironment,arena=1,width=4,height=4,steps=40
--evaluation classname=AggregationEvaluationFunction
--random-seed 1
"""


def build(failures="", seeds=(1, 2, 1), base=BASE):
    sim = make_simulator(parse_conf_string(base + (f"--failures {failures}" if failures else "")), seed=seeds)
    if sim.controller.evolvable:
        sim.set_genomes(np.tile(np.random.default_rng(0).normal(0, 3, sim.genome_length), (len(seeds), 1)))
    return sim


def test_no_failures_change_nothing():
    a, b = build(), build("robots=0,sensors=0")
    a.run(), b.run()
    np.testing.assert_array_equal(a.world.robot_pos, b.world.robot_pos)


def test_robots_stop_halfway_and_the_others_go_on():
    sim = build("robots=2")
    sim.run(20)
    assert not sim.failures.broken.any()
    at = sim.world.robot_pos.copy()
    sim.run(1)
    broken = sim.failures.broken
    assert (broken.sum(-1) == 2).all() and (sim.world.robot_working == ~broken).all()
    moved = np.linalg.norm(sim.world.robot_pos - at, axis=-1)
    assert moved[broken].max() < 1e-12 and moved[~broken].min() > 0
    sim.run(19)
    assert (sim.world.wheel[broken] == 0).all()


def test_who_fails_depends_only_on_the_seed_and_more_failures_add_robots():
    few, many = build("robots=1,sensors=1").failures, build("robots=3,sensors=2").failures
    np.testing.assert_array_equal(few.break_time[0], few.break_time[2])
    never = np.iinfo(np.int64).max
    for name in ("break_time", "blind_time"):
        assert ((getattr(few, name) == never) | (getattr(many, name) != never)).all()
    assert not ((many.break_time != never) & (many.blind_time != never)).any()   # 3 + 2 of 5: nobody twice
    who = build("robots=1", seeds=range(200)).failures.break_time != never
    assert (who.sum(0) > 20).all()


def test_failures_do_not_move_the_start():
    np.testing.assert_array_equal(build().world.robot_pos, build("robots=5,sensors=5").world.robot_pos)


def test_start_end_shares_and_chosen_robots():
    f = build("robots=40%,start=0.25,end=0.75", seeds=range(200)).failures
    t = f.break_time[f.break_time <= 40]
    assert len(t) == 400 and t.min() == 10 and t.max() == 30
    f = build("robots=9,among=0-1").failures
    assert ((f.break_time <= 40) == [True, True, False, False, False]).all()


def test_blind_robots_read_zero_and_keep_moving():
    sim = build("sensors=2,sensor_ids=1,start=0")
    sim.run(3)
    blind, (seen, compass) = sim.failures.blind, sim.robot.sensors
    assert (blind.sum(-1) == 2).all() and not sim.failures.broken.any()
    assert (seen.readings[blind] == 0).all() and (seen.readings[~blind].max(-1) > 0).all()
    assert (compass.readings[blind] > 0).all()
    assert np.abs(sim.world.wheel[blind]).max() > 0


def test_missing_robots_do_not_count():
    sim = build("robots=100%", seeds=range(20), base=BASE.replace("num_robots=5", "num_robots=5,variable_number=1"))
    sim.run(21)
    np.testing.assert_array_equal(sim.failures.broken, sim.world.robot_active)


def test_a_broken_robot_drops_its_prey(example):
    cfg = load_config(example("forage.conf"), "--failures robots=1,start=0.5 --environment +steps=20")
    sim = make_simulator(cfg, seed=range(4))
    sim.set_genomes(np.zeros((4, sim.genome_length)))
    sim.run(9)
    w = sim.world
    w.carrying[:] = -1
    w.prey_carrier[:] = -1
    w.carrying[:, :], w.prey_carrier[:, :w.num_robots] = np.arange(w.num_robots), np.arange(w.num_robots)
    w.time = 10
    sim.sense()
    broken = sim.failures.broken
    assert (w.carrying[broken] == -1).all() and (w.carrying[~broken] >= 0).all()
    assert ((w.prey_carrier[:, :w.num_robots] < 0) == broken).all()
    for a in sim.robot.actuators:
        if hasattr(a, "status"):
            a.status[:] = 1
    w.prey_pos[:] = w.robot_pos[:, :1]
    sim.act()
    assert (w.carrying[broken] == -1).all()


def test_broken_robots_do_not_push(example):
    for failures, moves in (("robots=0", True), ("robots=1,among=0", False)):
        cfg = load_config(example("collective_transport.conf"), f"--failures {failures},start=0")
        sim = make_simulator(cfg, seed=1)
        sim.set_genomes(np.zeros(sim.genome_length))
        w = sim.world
        w.robot_pos[0, :, 0] = np.linspace(-1.8, 1.8, w.num_robots)      # all out of the way
        w.robot_pos[0, :, 1] = -1.8
        w.prey_pos[0, 0] = 0
        reach = w.prey_radius + w.robot_radius - 0.01
        w.robot_pos[0, :3] = [(-reach * np.cos(a), reach * np.sin(a)) for a in (-0.6, 0, 0.6)]
        sim.step()
        assert (np.linalg.norm(w.prey_pos[0, 0]) > 1e-4) == moves


def test_broken_predators_catch_nothing(example):
    for failures, caught in (("robots=0", 1), ("robots=1,among=0", 0)):
        cfg = load_config(example("predator_prey.conf"), f"--failures {failures},start=0 --environment +catchers=1")
        sim = make_simulator(cfg, seed=1)
        sim.set_genomes(np.zeros(sim.genome_length))
        w, k = sim.world, sim.environment.n_predators
        w.robot_pos[0, :k] = np.stack([np.linspace(-1.5, 1.5, k), np.full(k, 1.5)], -1)
        w.robot_pos[0, k:] = np.stack([np.linspace(-1.5, 1.5, w.num_robots - k), np.full(w.num_robots - k, -1.5)], -1)
        w.robot_pos[0, k] = w.robot_pos[0, 0] + (0, -2 * w.robot_radius - 0.01)
        sim.step()
        assert sim.environment.caught[0] == caught


def test_a_broken_kilobot_is_silent(example):
    sim = make_simulator(load_config(example("kilobot.conf"), "--failures robots=100%,among=1,start=0"), seed=1)
    w = sim.world
    if sim.controller.evolvable:
        sim.set_genomes(np.zeros(sim.genome_length))
    w.robot_pos[0] = np.stack([np.arange(w.num_robots) * 1.0, np.zeros(w.num_robots)], -1)
    w.robot_pos[0, 1] = (0.05, 0)
    from pybotevolver.sim.kilobot import KilobotNeighborSensor
    heard = sim.robot.sensor_by_type(KilobotNeighborSensor)
    sim.sense()
    assert heard.readings[0, 0, 0] > 0
    sim.sense()
    assert (heard.readings[0, 0] == 0).all()


@pytest.mark.parametrize("name", ["navigation3d.conf", "crazyflie.conf"])
def test_flying_robots_land(example, name):
    sim = make_simulator(load_config(example(name), "--failures robots=1,start=0 --environment +num_obstacles=0"), seed=[1, 2])
    sim.set_genomes(np.zeros((2, sim.genome_length)))
    sim.run(200)
    w, broken = sim.world, sim.failures.broken
    floor = w.robot_z[broken] - w.robot_radius
    assert broken.sum() == 2 and (floor < 0.06).all() and (floor > 0).all()
    assert not w.collided[broken].any()


@pytest.mark.parametrize("bad", ["robot=1", "robots=-1", "robots=1.5", "robots=140%", "start=2", "start=0.5,end=0.2"])
def test_bad_settings(bad):
    with pytest.raises(ValueError, match="failures"):
        build(bad)


def test_failure_test_and_command(tmp_path, capsys):
    cfg = with_failures(parse_conf_string(BASE), start=0)
    g = np.random.default_rng(0).normal(0, 3, make_simulator(cfg).genome_length)
    r = failure_test(cfg, g, episodes=6, workers=1)
    assert list(r["robots"]) == list(r["sensors"]) == [0, 1, 2, 3, 4, 5]
    np.testing.assert_array_equal(r["robots"][0], r["sensors"][0])
    assert not np.array_equal(r["robots"][0], r["robots"][2])
    assert "--failures" not in parse_conf_string(BASE)

    path = tmp_path / "x.conf"
    path.write_text(BASE.replace("NeuralNetworkController,", f"NeuralNetworkController,weights=({','.join(map(str, g))}),"))
    main(["failures", str(path), "--robots", "2", "--samples", "4", "--workers", "1", "--save", str(tmp_path / "f.png")])
    out = capsys.readouterr().out
    assert "they lose sensors" in out and (tmp_path / "f.png").exists()
    with pytest.raises(SystemExit, match="--robots"):
        main(["failures", str(path), "--robots", "two"])


def test_replay_marks_failed_robots(tmp_path):
    from pybotevolver.viewer import view
    sim = build("robots=1,sensors=1", seeds=[1])
    view(sim, save=str(tmp_path / "x.gif"), steps_per_frame=20)
    assert (tmp_path / "x.gif").stat().st_size > 0


def test_reinforcement_learning_sees_failures():
    from pybotevolver.rl.core import RobotSimulation
    sim = RobotSimulation(parse_conf_string(BASE.replace("NeuralNetworkController,network=(classname=CTRNNMultilayer,", "PolicyController,network=(")
                                            + "--failures sensors=5,start=0"), num_envs=2, seed=1)
    obs, _ = sim.reset()
    assert all((np.asarray(o) == 0).all() for o in obs.values())
