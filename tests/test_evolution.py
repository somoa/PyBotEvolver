import os

import numpy as np

from pybotevolver import parse_conf_string, train, best_genome, evaluate, load_config
from pybotevolver.evolution.evolution import genome_length
from pybotevolver.evolution.executor import SequentialTaskExecutor, ParallelTaskExecutor
from pybotevolver.config import Args

CONF = """
--robots classname=DifferentialDriveRobot,x=1,y=1,
  sensors=(NestSensor_1=(classname=NestSensor,range=2,num_sensors=4,id=1)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator,id=1))
--controllers classname=NeuralNetworkController,network=(classname=CTRNNMultilayer,inputs=auto,outputs=auto)
--environment classname=RoundForageEnvironment,num_prey=0,steps=60
--evaluation classname=StayAtDistanceToNestEvaluationFunction,distance=0.5
--population classname=MuLambdaPopulation,size=12,episodes=2,generations=4
--executor classname=SequentialTaskExecutor
--random-seed 5
"""


def test_genome_length_of_java_experiments(data):
    assert genome_length(load_config(data("java_forage_arguments.conf"))) == 103
    assert genome_length(load_config(data("java_gotonest_arguments.conf"))) == 67


def test_evolution_runs_saves_and_resumes(tmp_path):
    out = str(tmp_path / "run")
    cfg = parse_conf_string(CONF + f"\n--output {out}")
    pop = train(cfg, quiet=True).population
    assert pop.generation == 4
    assert os.path.exists(os.path.join(out, "populations", "population3.npz"))
    log = open(os.path.join(out, "_fitness.log")).read().strip().splitlines()
    assert len(log) == 2 + 4
    # resume for two more generations
    restart = load_config(os.path.join(out, "_restartevolution.conf"), "--population +generations=6")
    pop2 = train(restart, quiet=True).population
    assert pop2.generation == 6
    g = best_genome(load_config(os.path.join(out, "_showbest_current.conf")))
    assert g is not None and len(g) == 67


def test_evolution_is_deterministic(tmp_path):
    f = []
    for k in range(2):
        cfg = parse_conf_string(CONF)
        f.append(train(cfg, quiet=True).population.fitness.copy())
    np.testing.assert_array_equal(f[0], f[1])


def test_parallel_equals_sequential():
    cfg = parse_conf_string(CONF)
    G = genome_length(cfg)
    g = np.random.default_rng(0).normal(0, 2, (6, G))
    seeds = [11, 12, 13]
    a = SequentialTaskExecutor(Args("max_batch=4")).evaluate(cfg, g, seeds, noise_seed=3)
    ex = ParallelTaskExecutor(Args("workers=2,max_batch=4"))
    try:
        b = ex.evaluate(cfg, g, seeds, noise_seed=3)
    finally:
        ex.close()
    np.testing.assert_allclose(a, b)


def test_java_evolved_controller_performs_as_in_java(data):
    """A go-to-nest controller evolved by JBotEvolver (best of generation 99) scores
    712.9 +- 4.3 (mean over 100 samples) in the Java simulator."""
    cfg = load_config(data("java_gotonest_arguments.conf"), "--simulator java_math=1")
    w = np.array([float(x) for x in open(data("java_gotonest_best_weights.txt")).read().split(",") if x.strip()])
    f = evaluate(cfg, w, episodes=100, workers=2)
    assert abs(f.mean() - 712.9) < 25


def test_plugins_and_default_controller(example, tmp_path):
    cfg = load_config(example("custom_task.conf"), "--population +size=8,episodes=1,generations=2")
    cfg["--output"] = str(tmp_path / "run")
    cfg.sections.pop("--controllers", None)  # no --controllers: a CTRNN wired to everything
    pop = train(cfg, quiet=True).population
    assert pop.genomes.shape[1] == genome_length(cfg) > 0
    saved = load_config(str(tmp_path / "run" / "_showbest_current.conf"))
    assert os.path.isabs(saved["--plugins"].raw)
