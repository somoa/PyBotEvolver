import numpy as np
import pytest

from pybotevolver import make_simulator, parse_conf_string

BASE = """
--robots classname=Thymio2Robot,numberofrobots=3,
  sensors=(P=(classname=ThymioProximitySensor,id=1), G=(classname=ThymioGroundSensor,id=2)),
  actuators=(W=(classname=TwoWheelActuator,id=1,noise=0))
--controllers classname=NeuralNetworkController,network=(classname=CTRNNMultilayer,inputs=auto,outputs=auto)
--environment classname=ScatteredEnvironment,arena=1,width=1,height=1,margin=0.1,steps=60
--random-seed 1
"""


def run(variation="", seeds=(1, 2, 1), steps=60, base=BASE):
    sim = make_simulator(parse_conf_string(base + (f"--variation {variation}" if variation else "")), seeds=seeds)
    sim.set_genomes(np.tile(np.random.default_rng(0).normal(0, 3, sim.genome_length), (len(seeds), 1)))
    start = sim.world.robot_pos.copy()
    sim.run(steps)
    return sim, start


def test_level_zero_changes_nothing():
    a, b = run(), run("level=0")
    np.testing.assert_allclose(a[0].world.robot_pos, b[0].world.robot_pos, atol=1e-12)


def test_robots_differ_but_start_in_the_same_places():
    plain, start = run()
    varied, start_varied = run("level=1")
    np.testing.assert_array_equal(start, start_varied)
    assert np.abs(plain.world.robot_pos - varied.world.robot_pos).max() > 0.01


def test_flaws_depend_only_on_the_seed():
    v = run("level=1", steps=1)[0].variation
    for a in (v.motor, v.turn, v.delay, *v._flaws[0]):
        np.testing.assert_array_equal(a[0], a[2])
    assert not np.array_equal(v.motor[0], v.motor[1])
    assert not np.array_equal(v.motor[0, 0], v.motor[0, 1])


def test_sizes_of_the_flaws():
    v = run("level=1", seeds=range(300), steps=1)[0].variation
    gain, offset, works = v._flaws[0]
    assert 0.8 <= gain.min() < 0.82 and 1.18 < gain.max() <= 1.2
    assert np.abs(offset).max() <= 0.03
    assert works.all()
    assert 0.9 <= v.motor.min() < 0.91 and 1.09 < v.motor.max() <= 1.1
    assert set(np.unique(v.delay)) == {0, 1}


def test_one_setting_can_be_changed_or_used_alone():
    v = run("sensorgain=0.5", steps=1)[0].variation
    assert v.gain == 0.5 and v.noise == 0.03
    v = run("level=0,sensorgain=0.5", steps=1)[0].variation
    assert v.gain == 0.5 and v.noise == 0 and (v.motor == 1).all()


def test_failed_sensors_read_zero():
    sim, _ = run("level=0,sensorfailure=0.5", seeds=range(100))
    works = sim.variation._flaws[0][2]
    assert 0.4 < works.mean() < 0.6
    assert (sim.robot.sensors[0].readings[~works] == 0).all()


def test_delay_gives_old_readings():
    sim, _ = run("level=0,delay=3", seeds=range(20), steps=0)
    sim.variation.sensors = sim.variation.sensors[:1]
    sensor, seen = sim.robot.sensors[0], []
    for t in range(6):
        sensor.readings = np.full_like(sensor.readings, t / 10)
        sim.variation.after_sensing()
        seen.append(sensor.readings[..., 0])
    np.testing.assert_allclose(seen[5], (5 - sim.variation.delay) / 10)
    np.testing.assert_allclose(seen[0], 0)


def test_yes_or_no_sensors_stay_so():
    sim, _ = run("level=1", steps=5)
    assert set(np.unique(sim.robot.sensors[1].readings)) <= {0.0, 1.0}
    assert sim.robot.sensors[0].readings.min() >= 0 and sim.robot.sensors[0].readings.max() <= 1


def test_wheels():
    sim, _ = run("level=0,motorgain=0.1,wheelbase=0.05", steps=0)
    v, w = sim.variation, sim.world
    w.wheel[:] = (0.1, 0.1)
    v.after_acting()
    np.testing.assert_allclose(w.wheel.mean(-1), 0.1 * v.motor.mean(-1))
    w.wheel[:] = (-0.1, 0.1)
    v.motor[:] = 1
    v.after_acting()
    np.testing.assert_allclose(w.wheel[..., 1], 0.1 * v.turn)


@pytest.mark.parametrize("bad", ["sensorgian=0.1", "motorgain=1.5", "sensornoise=-1"])
def test_bad_settings(bad):
    with pytest.raises(ValueError, match="variation"):
        run(bad)


def test_flying_robots_have_no_wheels(example):
    from pybotevolver import load_config
    cfg = load_config(example("navigation3d.conf"), "--variation level=1")
    make_simulator(cfg, seeds=[0], steps=3).sense()
    with pytest.raises(ValueError, match="wheels"):
        make_simulator(load_config(example("navigation3d.conf"), "--variation motorgain=0.1"), seeds=[0])
