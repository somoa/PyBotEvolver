"""Comparing methods: the statistics against SciPy, and small comparisons from start to report."""
import json
import os

import numpy as np
import pytest

from pybotevolver import compare, load_comparison, load_config, parse_conf_string
from pybotevolver.cli import main
from pybotevolver.comparison import stats, study, worker

EVO = """--robots classname=DifferentialDriveRobot,
    sensors=(LightTypeSensor_1=(classname=LightTypeSensor, range=5, num_sensors=4, angle=90, id=1)),
    actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))
--controllers classname=NeuralNetworkController, network=(classname=Perceptron, inputs=auto, outputs=auto)
--environment classname=PhototaxisEnvironment, arena=1, width=4, height=4, steps=20
--evaluation classname=PhototaxisEvaluationFunction
--population classname=MuLambdaPopulation, size=10, episodes=2, generations=4
--random-seed 1"""


def evo(extra=""):
    return parse_conf_string(EVO + "\n" + extra)


# ------------------------------------------------------------------------------- statistics
def test_intervals_and_tests_match_scipy():
    S = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for df in (1, 2, 3, 4, 9, 30):
        assert stats.t_quantile(0.95, df) == pytest.approx(S.t.ppf(0.975, df))
    for _ in range(20):
        a, b = rng.normal(size=rng.integers(2, 12)), rng.normal(0.7, size=rng.integers(2, 12))
        assert stats.mann_whitney(a, b) == pytest.approx(S.mannwhitneyu(a, b, method="exact").pvalue)
        assert stats.mean_interval(a) == pytest.approx(S.t.interval(0.95, len(a) - 1, a.mean(), S.sem(a)))


def test_mann_whitney_with_ties_counts_every_split():
    from itertools import combinations
    a, b = [0, 1, 1, 3], [1, 2, 3, 3, 4]
    both, n = np.array(a + b, float), len(a)
    ranks = np.array([(both < v).sum() + ((both == v).sum() + 1) / 2 for v in both])
    sums = np.array([ranks[list(c)].sum() for c in combinations(range(9), n)])
    far = np.abs(sums - ranks.mean() * n) >= abs(ranks[:n].sum() - ranks.mean() * n) - 1e-9
    assert stats.mann_whitney(a, b) == pytest.approx(far.mean())
    assert stats.mann_whitney([1, 1], [1, 1]) == 1


def test_effect_size_correction_and_runs_needed():
    assert stats.chance_of_winning([1, 2], [0, 1]) == 0.875
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert (stats.runs_needed(1), stats.runs_needed(3)) == (4, 5)
    assert stats.mann_whitney([1, 2, 3, 4], [5, 6, 7, 8]) == pytest.approx(stats.smallest_p(4, 4))
    assert np.isnan(stats.mean_interval([1])).all()


# ------------------------------------------------------------------------------- preparing
@pytest.mark.parametrize("text,parts", [
    ("a/light.conf", ("light", "a/light.conf", "")),
    ("Deep RL=a/light.conf", ("Deep RL", "a/light.conf", "")),
    ("CMA-ES=my files/a.conf --population classname=X,size=2 --rl a=1", ("CMA-ES", "my files/a.conf", "--population classname=X,size=2 --rl a=1")),
    ("a.conf --population size=2", ("a", "a.conf", "--population size=2"))])
def test_split_method(text, parts):
    assert study.split_method(text) == parts


def test_same_experience_and_common_world():
    other = evo("--population +size=10,episodes=1\n--environment +steps=40\n--evaluation classname=PhotophobiaEvaluationFunction")
    (a, b), notes = study._prepare({"A": evo(), "B": other}, "same")
    assert a["planned"] == 10 * 2 * 20 * 4 == b["planned"]
    assert parse_conf_string(b["conf"])["--population"].int("generations") == 4        # 10 x 1 x 40 steps each
    test = parse_conf_string(b["test_conf"])
    assert test["--environment"].int("steps") == 20 and test["--evaluation"].classname() == "PhototaxisEvaluationFunction"
    assert test["--population"].int("episodes") == 1
    assert len(notes) == 1 and "another environment" in notes[0]


def test_nothing_to_train_is_said_at_once():
    policy = "--controllers classname=PolicyController, network=(inputs=auto, outputs=auto)"
    with pytest.raises(ValueError, match="A: this experiment has nothing to evolve"):
        study._prepare({"A": evo(policy)}, None)


def test_growing_samples_count_as_experience():
    (m,), _ = study._prepare({"A": evo("--population +increase_episodes_per_individual=1,start_episodes=1,end_episodes=3,episodes_per_generation=1")}, None)
    assert m["planned"] == 10 * 20 * (1 + 2 + 3 + 3)


def test_picking_moments_to_test():
    assert worker.pick([10, 20, 30, 40], 2) == [0, 1, 3]
    assert worker.pick([7], 10) == [0]


# ------------------------------------------------------------------------------- whole comparisons
def test_compare_continue_and_report(tmp_path, capsys):
    out = str(tmp_path / "with space" / "cmp")
    methods = {"Plain": evo(), "CMA & <ES>": evo("--population classname=CMAESPopulation, size=5, episodes=2, generations=8")}
    res = compare(methods, out, runs=2, episodes=6, points=2, jobs=2, quiet=True)
    assert [m.trials.shape for m in res.methods] == [(2, 6)] * 2
    assert res["Plain"].experience.tolist() == [1600, 1600]
    assert any("at least 4 runs" in w for w in res.warnings())
    before = res["Plain"].scores.copy()

    # one more run of each keeps the old ones; the same seeds give the same scores
    mark = os.path.join(res["Plain"].folders[0], "result.json")
    os.utime(mark, (1, 1))
    res = compare(methods, out, runs=3, episodes=6, points=2, jobs=2, quiet=True)
    assert os.path.getmtime(mark) == 1 and len(res["Plain"].scores) == 3
    assert np.array_equal(res["Plain"].scores[:2], before)
    again = compare({"Plain": evo()}, str(tmp_path / "again"), runs=1, episodes=6, points=2, quiet=True)
    assert again["Plain"].scores[0] == before[0] and again.pairs() == []

    # the reported score is the one of the saved controller on the same layouts
    from pybotevolver import best_genome
    from pybotevolver.evolution.executor import SequentialTaskExecutor
    cfg = load_config(os.path.join(again["Plain"].folders[0], "_showbest_current.conf"))
    scores = SequentialTaskExecutor().evaluate(cfg, best_genome(cfg)[None], worker.layouts(1, 6), noise_seed=1)
    assert np.allclose(scores[0], again["Plain"].trials[0])

    page = open(os.path.join(out, "report.html"), encoding="utf-8").read()
    assert "CMA &amp; &lt;ES&gt;" in page and "<ES>" not in page and page.count("data:image/png") == 2
    assert r"CMA \& <ES>" in open(os.path.join(out, "summary.tex"), encoding="utf-8").read()
    names = {os.path.basename(p) for p in load_comparison(out).files()}
    assert {"report.html", "final_scores.pdf", "learning_curves.png", "runs.csv", "layouts.csv", "pairs.csv", "summary.tex"} <= names

    with pytest.raises(ValueError, match="other settings"):
        compare(dict(methods, Plain=evo("--population +size=12")), out, runs=3, episodes=6, points=2, quiet=True)
    main(["compare", out])
    assert "3 runs" in capsys.readouterr().out


def test_failed_run_says_why(tmp_path):
    plugin = tmp_path / "broken.py"
    plugin.write_text("import os\nif 'NUMBA_NUM_THREADS' in os.environ: raise RuntimeError('broken on purpose')\n")
    with pytest.raises(RuntimeError, match="broken on purpose"):
        compare({"A": evo(f"--plugins {plugin}")}, str(tmp_path / "out"), runs=1, quiet=True)


def test_stopping_early_reports_what_is_done(tmp_path):
    done = []
    res = compare({"A": evo(), "B": evo()}, str(tmp_path), runs=3, episodes=3, jobs=1, quiet=True,
                  on_run=lambda k, total: done.append(k), should_stop=lambda: len(done) == 3)
    assert sum(len(m.scores) for m in res.methods) == 3 and any("Not all runs" in w for w in res.warnings())


@pytest.mark.parametrize("kind", ["sb3", "multigroup", "alternating"])
def test_evolution_against_deep_rl(tmp_path, kind):
    pytest.importorskip("stable_baselines3")
    from test_rl import TWO_GROUPS, cfg
    if kind == "sb3":
        rl = evo("--rl trainer=sb3, num_envs=2, hidden=8, timesteps=400, sb3=(n_steps=20, batch_size=40, n_epochs=1)")
        plain = evo()
    else:
        plain = cfg(n=4, steps=20, controllers="classname=NeuralNetworkController, network=(classname=Perceptron, inputs=auto, outputs=auto)")
        rl = cfg(n=4, steps=20, controllers=TWO_GROUPS)
        plain["--population"] = "size=10, episodes=1, generations=2"
        rl["--rl"] = (f"trainer={kind}, rounds=2, num_envs=2, hidden=8, timesteps=1600, "
                      "sb3=(n_steps=20, batch_size=40, n_epochs=1), ppo=(n_steps=20, batch_size=80, n_epochs=1)")
    res = compare({"Evolution": plain, "Deep RL": rl}, str(tmp_path), runs=1, episodes=4, points=4, quiet=True)
    m = res["Deep RL"]
    assert m.kind == "rl" and m.trials.shape == (1, 4)
    xs = m.results[0]["experience"]
    assert len(xs) >= 3 and xs == sorted(set(xs))
    assert xs[-1] == pytest.approx(400 if kind == "sb3" else 1600, rel=0.1)
    # the saved policy, tested again on the same layouts, gives the reported scores
    from pybotevolver.evolution.executor import SequentialTaskExecutor
    policy = load_config(os.path.join(m.folders[0], "_policy.conf"))
    f = SequentialTaskExecutor().evaluate(policy, np.zeros((1, 0)), worker.layouts(1, 4), noise_seed=1)
    assert np.allclose(f[0], m.trials[0])
    json.dumps(res.pairs())
