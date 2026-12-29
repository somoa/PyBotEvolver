"""Command line interface.

    pybotevolver evolve   experiment.conf [--set "--population +generations=200" ...]
    pybotevolver view     experiment.conf | output_folder [--generation N] [--save run.gif]
    pybotevolver posteval experiment.conf | output_folder [--samples 100]
    pybotevolver failures experiment.conf | output_folder [--save failures.png]
    pybotevolver map      output_folder [--save map.png]
    pybotevolver network  output_folder [--save network.png]
    pybotevolver info     experiment.conf
    pybotevolver bench    experiment.conf [--worlds 200]
    pybotevolver convert  experiment.conf experiment.yaml
    pybotevolver train-rl experiment.conf [--timesteps 500000] [--worlds 32] [--trainer sb3]
    pybotevolver export   output_folder [--format aseba|python|c] [--output FILE]
    pybotevolver compare  "Evolution=a.conf" "Deep RL=b.conf" --runs 10 --output FOLDER
    pybotevolver web      [--host 0.0.0.0] [--port 8000]
    pybotevolver studio   [folder] [--port 8001]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from .config import load_config


def _resolve(path: str, extra=None):
    if os.path.isdir(path):
        for name in ("_showbest_current.conf", "_policy.conf", "_arguments.conf"):
            p = os.path.join(path, name)
            if os.path.exists(p):
                path = p
                break
        else:
            raise SystemExit(f"No configuration found in folder {path}")
    return load_config(path, " ".join(extra) if extra else None)


def cmd_evolve(a):
    from .experiment import evolve
    cfg = _resolve(a.config, a.extra)
    if a.output:
        cfg["--output"] = a.output
    if a.workers:
        ex = cfg.get("--executor")
        if ex is None:
            cfg["--executor"] = f"classname=ParallelTaskExecutor,workers={a.workers}"
        else:
            ex.set("workers", a.workers)
    t = time.time()
    pop = evolve(cfg, quiet=a.quiet)
    print(f"Done in {time.time() - t:.1f}s. Best fitness {pop.best_fitness:.4f}")


def _genome(cfg, generation, cell=None):
    from .experiment import best_genome, behaviour_map
    if cell is not None:
        from .evolution.diversity import split_list
        try:
            return behaviour_map(cfg, generation).genome([int(x) for x in split_list(cell)])
        except (LookupError, ValueError, FileNotFoundError) as e:
            raise SystemExit(str(e))
    g = best_genome(cfg, generation)
    if g is None:
        fixed = cfg.get("--controllers").floats("weights") if cfg.get("--controllers") is not None else None
        if fixed is None:
            print("No evolved population found; running with a random genome.", file=sys.stderr)
        return None if fixed is None else np.asarray(fixed)
    return g


def cmd_view(a):
    from .experiment import make_simulator
    from .evolution.evaluation import create_evaluation
    from .viewer import view
    cfg = _resolve(a.config, a.extra)
    sim = make_simulator(cfg, seeds=[a.seed if a.seed is not None else cfg.random_seed], steps=a.steps)
    if sim.controller.evolvable:
        genome = _genome(cfg, a.generation, a.cell)
        if genome is None:
            genome = np.random.default_rng(0).standard_normal(sim.genome_length) * 2
        sim.set_genomes(genome[None, :])
    ev = create_evaluation(sim, cfg["--evaluation"]) if "--evaluation" in cfg else None
    if ev is not None:
        sim.add_callback(ev)
    view(sim, ev, interval_ms=a.interval, save=a.save, steps_per_frame=a.speed,
         title=os.path.basename(cfg.source or ""))
    if a.save:
        print(f"Saved {a.save}")


def _controller_to_test(cfg, a):
    """(genome, worker processes) for the commands that score one controller."""
    from .experiment import make_simulator
    workers = a.workers
    if make_simulator(cfg, steps=1).controller.evolvable:
        genome = _genome(cfg, a.generation, a.cell)
        if genome is None:
            raise SystemExit("No genome to post-evaluate")
    else:  # a controller with nothing to evolve, e.g. trained policies: run it as it is
        genome = np.zeros(0)
        workers = workers or 1
    return genome, workers


def cmd_posteval(a):
    from .experiment import post_evaluate
    cfg = _resolve(a.config, a.extra)
    genome, workers = _controller_to_test(cfg, a)
    f = post_evaluate(cfg, genome, samples=a.samples, seed=a.seed, workers=workers)
    print(f"Post-evaluation over {a.samples} samples: mean {f.mean():.4f}  std {f.std():.4f}  "
          f"min {f.min():.4f}  max {f.max():.4f}")


def cmd_failures(a):
    from .experiment import failure_test, plot_failures
    cfg = _resolve(a.config, a.extra)
    genome, workers = _controller_to_test(cfg, a)
    counts = None
    if a.robots:
        try:
            counts = sorted({0, *(int(x) for x in a.robots.replace(",", ";").split(";") if x.strip())})
        except ValueError:
            raise SystemExit('--robots needs numbers of robots, such as "0;1;3"')
        if counts[0] < 0:
            raise SystemExit("--robots cannot be negative")
    results = failure_test(cfg, genome, counts, samples=a.samples, seed=a.seed, workers=workers)
    whole = results["robots"][0].mean()
    print(f"Average fitness over the same {a.samples} trials, and how much of the undamaged swarm's is left:")
    print(f"{'robots that fail':>16}  {'they stop':>17}  {'they lose sensors':>17}")
    for k in results["robots"]:
        cells = []
        for r in results.values():
            m = r[k].mean()
            cells.append(f"{m:.4f}" + (f" ({m / whole:4.0%})" if whole > 0 else ""))
        print(f"{k:>16}  {cells[0]:>17}  {cells[1]:>17}")
    if a.no_plot:
        return
    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = plot_failures(results)
    if a.save:
        ax.figure.savefig(a.save, dpi=150, bbox_inches="tight")
        print(f"Saved {a.save}")
    else:
        plt.show()


def cmd_map(a):
    from .experiment import behaviour_map
    cfg = _resolve(a.config, a.extra)
    try:
        m = behaviour_map(cfg, a.generation, a.bins)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    cells = m.solutions(a.solutions)
    print(f"{int(m.filled.sum())} of {m.fitness.size} cells filled ({m.coverage:.0%}). "
          f"Best fitness {m.fitness[m.cells()[0]]:.4f}, sum over the map {m.qd_score:.4f}")
    print("Good solutions that behave differently:")
    for k, c in enumerate(cells):
        how = "  ".join(f"{n} {v:.2f}" for n, v in zip(m.names, m.behaviours[c]))
        print(f'  {k + 1}. --cell "{";".join(map(str, c))}"  fitness {m.fitness[c]:.4f}  {how}')
    if a.no_plot:
        return
    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = m.plot(mark=cells)
    ax.set_title("Best fitness for each behaviour")
    if a.save:
        ax.figure.savefig(a.save, dpi=150, bbox_inches="tight")
        print(f"Saved {a.save}")
    else:
        plt.show()


def cmd_network(a):
    from .experiment import evolved_networks
    cfg = _resolve(a.config, a.extra)
    genome = _genome(cfg, a.generation, a.cell)
    if genome is None:
        raise SystemExit("No evolved population found")
    try:
        graphs = evolved_networks(cfg, genome)
    except ValueError as e:
        raise SystemExit(str(e))
    for g in graphs:
        print(f"{'Network' if len(graphs) == 1 else 'Network of group ' + g.name}: {g.hidden} hidden neurons, {len(g.links)} connections")
        for s, t, w, remembers in g.links:
            print(f"  {g.neurons[s][1]} -> {g.neurons[t][1]}  {w:.2f}{'  (previous step)' if remembers else ''}")
    if a.no_plot:
        return
    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    inputs = sum(n[2] == 0 for n in graphs[0].neurons)
    fig, axes = plt.subplots(1, len(graphs), figsize=(7 * len(graphs), 0.8 + 0.42 * max(6, inputs)), squeeze=False)
    for ax, g in zip(axes[0], graphs):
        g.plot(ax)
        if len(graphs) > 1:
            ax.set_title(g.name)
    if a.save:
        fig.savefig(a.save, dpi=150, bbox_inches="tight")
        print(f"Saved {a.save}")
    else:
        plt.show()


def cmd_info(a):
    from .experiment import make_simulator
    cfg = _resolve(a.config, a.extra)
    sim = make_simulator(cfg, steps=1)
    r = sim.robot
    print(f"Environment : {type(sim.environment).__name__} ({cfg['--environment'].int('steps', 100)} steps)")
    print(f"Robots      : {type(r).__name__} x {sim.world.N}")
    for s in r.sensors:
        print(f"  sensor    : {type(s).__name__} id={s.id} values={s.n_values}")
    for ac in r.actuators:
        print(f"  actuator  : {type(ac).__name__} id={ac.id}")
    c = sim.controller
    print(f"Controller  : {type(c).__name__}")
    if hasattr(c, "network"):
        n = c.network
        print(f"  network   : {type(n).__name__} inputs={n.n_inputs} outputs={n.n_outputs}")
    for g in getattr(c, "groups", []):
        print(f"  group     : {g.name} robots={g.index.tolist()} policy={type(g.policy).__name__}"
              f"{'' if g.policy.ready else ' (to train)'}")
    print(f"Genome      : {sim.genome_length} genes")


def cmd_bench(a):
    from .evolution.executor import evaluate_worlds
    from .evolution.evolution import genome_length
    cfg = _resolve(a.config, a.extra)
    G = genome_length(cfg)
    g = np.random.default_rng(0).standard_normal((a.worlds, G)) * 2
    evaluate_worlds(cfg, g[:1], [0], [0], 0, steps=2)
    t = time.time()
    evaluate_worlds(cfg, g, np.arange(a.worlds), np.zeros(a.worlds, int), 0)
    dt = time.time() - t
    steps = cfg["--environment"].int("steps", 100)
    print(f"{a.worlds} worlds x {steps} steps in {dt:.2f}s on one core "
          f"({dt / a.worlds * 1000:.2f} ms per world, {a.worlds * steps / dt:,.0f} world-steps/s)")


def cmd_convert(a):
    cfg = _resolve(a.config, a.extra)
    data = cfg.to_dict()
    if a.out.endswith(".json"):
        import json
        text = json.dumps(data, indent=2)
    elif a.out.endswith((".yaml", ".yml")):
        import yaml
        text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None)
    else:
        text = cfg.to_conf()
    with open(a.out, "w") as f:
        f.write(text)
    print(f"Wrote {a.out}")


def cmd_train_rl(a):
    try:
        from .rl.train import train_rl
    except ImportError as e:
        raise SystemExit(f"{e}. Install the reinforcement learning extras: pip install 'pybotevolver[rl]'")
    cfg = _resolve(a.config, a.extra)
    t = time.time()
    res = train_rl(cfg, output=a.output, timesteps=a.timesteps, worlds=a.worlds, trainer=a.trainer, seed=a.seed,
                   quiet=a.quiet)
    print(f"Done in {time.time() - t:.1f}s.", f"Replay with: pybotevolver view {os.path.dirname(res['config'])}"
          if res.get("config") else "")


def cmd_export(a):
    import warnings
    from .deploy import ExportError, export_controller
    from .experiment import best_genome
    cfg = _resolve(a.config, a.extra)
    genome = None
    if a.generation is not None:
        genome = best_genome(cfg, a.generation)
        if genome is None:
            raise SystemExit(f"No generation {a.generation} found")
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always", UserWarning)
        try:
            files = export_controller(cfg, genome, format=a.format, output=a.output, group=a.group)
        except ExportError as e:
            raise SystemExit(str(e))
    for n in notes:
        print(f"Note: {n.message}", file=sys.stderr)
    for f in files:
        print(f"Wrote {f}")


def cmd_compare(a):
    from .comparison import compare, load_comparison
    from .comparison.study import split_method
    if len(a.methods) == 1 and os.path.isdir(a.methods[0]):
        try:
            res = load_comparison(a.methods[0])
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(str(e))
        res.save()
    else:
        if not a.output:
            raise SystemExit("Choose a folder for the results with --output")
        methods = {}
        for text in a.methods:
            name, path, extra = split_method(text)
            if name in methods:
                raise SystemExit(f"Two methods are called {name}. Name them: \"NAME={text}\"")
            try:
                methods[name] = load_config(path, " ".join([extra] + a.extra).strip() or None)
            except OSError as e:
                raise SystemExit(f"Cannot read {path}: {e.strerror}")
        try:
            res = compare(methods, a.output, runs=a.runs, experience=a.experience, samples=a.samples, points=a.points,
                          seed=a.seed, jobs=a.jobs, title=a.title, score_name=a.score_name)
        except (ValueError, RuntimeError, ImportError) as e:
            raise SystemExit(str(e))
        except KeyboardInterrupt:
            raise SystemExit("\nStopped. Run the same command again to continue.")
    print()
    for s in res.summary():
        print(f"{s['method']}: mean {res.number(s['mean'])} (95% interval {res.number(s['low'])} to {res.number(s['high'])}), {s['runs']} runs")
    for line in res.findings():
        print(line)
    for line in res.warnings():
        print(f"Note: {line}")
    print(f"Report: {os.path.join(res.folder, 'report.html')}")


def cmd_studio(a):
    from .studio.server import serve
    try:
        serve(a.folder, a.host, a.port, open_browser=not a.no_browser)
    except OSError as e:
        raise SystemExit(f"Cannot start the Swarm Studio: {e}")


def cmd_web(a):
    from .web.server import serve
    try:
        serve(a.host, a.port, open_browser=not a.no_browser, data=a.data, max_runs=a.max_runs, workers=a.workers,
              max_minutes=a.max_minutes)
    except OSError as e:
        raise SystemExit(f"Cannot use {a.host}:{a.port} ({e.strerror}). Choose another port with --port.")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # legacy usage: pybotevolver experiment.conf  ==  pybotevolver evolve experiment.conf
    if argv and argv[0] not in ("evolve", "view", "posteval", "failures", "map", "network", "info", "bench", "convert", "train-rl", "export",
                                 "compare", "web", "studio", "-h", "--help"):
        argv = ["evolve"] + argv
    p = argparse.ArgumentParser(prog="pybotevolver", description="Evolve controllers for swarm robots.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("config", help=".conf/.yaml file or experiment output folder")
        sp.add_argument("--set", dest="extra", action="append", default=[], metavar="ARGS",
                        help="extra legacy arguments, e.g. --set \"--population +generations=50\"")

    e = sub.add_parser("evolve", help="run an evolution")
    common(e)
    e.add_argument("--output", help="output folder (overrides --output)")
    e.add_argument("--workers", type=int, default=0, help="worker processes (default: all cores)")
    e.add_argument("--quiet", action="store_true")
    e.set_defaults(fn=cmd_evolve)

    v = sub.add_parser("view", help="replay the best individual")
    common(v)
    v.add_argument("--generation", type=int)
    v.add_argument("--cell", help='a cell of the behaviour map instead of the best, e.g. "3;7"')
    v.add_argument("--seed", type=int)
    v.add_argument("--steps", type=int)
    v.add_argument("--interval", type=int, default=30, help="ms per frame")
    v.add_argument("--speed", type=int, default=1, help="simulation steps per frame")
    v.add_argument("--save", help="save the animation (.gif or .mp4) instead of showing it")
    v.set_defaults(fn=cmd_view)

    pe = sub.add_parser("posteval", help="evaluate the best individual on many samples")
    common(pe)
    pe.add_argument("--generation", type=int)
    pe.add_argument("--cell", help='a cell of the behaviour map instead of the best, e.g. "3;7"')
    pe.add_argument("--samples", type=int, default=100)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--workers", type=int, default=0)
    pe.set_defaults(fn=cmd_posteval)

    fl = sub.add_parser("failures", help="test how well a swarm copes when robots or their sensors stop working")
    common(fl)
    fl.add_argument("--generation", type=int)
    fl.add_argument("--cell", help='a cell of the behaviour map instead of the best, e.g. "3;7"')
    fl.add_argument("--robots", help='numbers of failing robots to try, e.g. "0;1;3" (default: from none to all)')
    fl.add_argument("--samples", type=int, default=100)
    fl.add_argument("--seed", type=int, default=0)
    fl.add_argument("--workers", type=int, default=0)
    fl.add_argument("--save", help="save the picture (.png, .pdf...) instead of showing it")
    fl.add_argument("--no-plot", action="store_true", help="only print")
    fl.set_defaults(fn=cmd_failures)

    m = sub.add_parser("map", help="show the best controller found for each kind of behaviour")
    common(m)
    m.add_argument("--generation", type=int)
    m.add_argument("--bins", help='parts per behaviour value, e.g. "10;5" (not for MAP-Elites runs, which fix them)')
    m.add_argument("--solutions", type=int, default=4, help="how many different solutions to list")
    m.add_argument("--save", help="save the picture (.png, .pdf...) instead of showing it")
    m.add_argument("--no-plot", action="store_true", help="only print")
    m.set_defaults(fn=cmd_map)

    n = sub.add_parser("network", help="show the neurons and connections of a network evolved with NEAT")
    common(n)
    n.add_argument("--generation", type=int)
    n.add_argument("--cell", help='a cell of the behaviour map instead of the best, e.g. "3;7"')
    n.add_argument("--save", help="save the picture (.png, .pdf...) instead of showing it")
    n.add_argument("--no-plot", action="store_true", help="only print")
    n.set_defaults(fn=cmd_network)

    i = sub.add_parser("info", help="show sensors, actuators and genome length")
    common(i)
    i.set_defaults(fn=cmd_info)

    b = sub.add_parser("bench", help="single-core simulation throughput")
    common(b)
    b.add_argument("--worlds", type=int, default=200)
    b.set_defaults(fn=cmd_bench)

    c = sub.add_parser("convert", help="write an experiment as .yaml, .json or .conf")
    common(c)
    c.add_argument("out", help="output file; the extension picks the format")
    c.set_defaults(fn=cmd_convert)

    r = sub.add_parser("train-rl", help="train controllers with deep reinforcement learning")
    common(r)
    r.add_argument("--output", help="output folder (overrides --output)")
    r.add_argument("--timesteps", type=int, help="robot-steps to train for (overrides --rl timesteps)")
    r.add_argument("--worlds", type=int, help="worlds simulated in parallel (overrides --rl worlds)")
    r.add_argument("--trainer", choices=["auto", "sb3", "multigroup", "alternating"])
    r.add_argument("--seed", type=int)
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(fn=cmd_train_rl)

    x = sub.add_parser("export", help="write a trained controller as a program for a real Thymio II or e-puck2")
    common(x)
    x.add_argument("--format", choices=["aseba", "python", "c"],
                   help="aseba: runs on the Thymio itself; c: runs on the e-puck2 itself; python: runs on a computer "
                        "that drives the robot (default: aseba for a Thymio if it fits, otherwise python)")
    x.add_argument("--output", help="file to write, or folder for --format c")
    x.add_argument("--generation", type=int, help="export the best controller of this generation")
    x.add_argument("--group", help="which controller, when groups of robots have different ones")
    x.set_defaults(fn=cmd_export)

    q = sub.add_parser("compare", help="train several methods many times each, and report which is better")
    q.add_argument("methods", nargs="+", metavar="NAME=FILE",
                   help='experiment to compare, with optional extra settings: "CMA-ES=a.conf --population '
                        'classname=CMAESPopulation". Or the folder of a comparison, to write its report again')
    q.add_argument("--output", help="folder for the results. If the comparison is already there, it is continued")
    q.add_argument("--runs", type=int, default=10, help="runs of each method (default: 10)")
    q.add_argument("--experience", type=lambda v: v if v == "same" else int(float(v)),
                   help="robot-steps of training per run, or 'same' to give every method as many as the longest one "
                        "(default: what each experiment says)")
    q.add_argument("--samples", type=int, default=100, help="layouts each controller is tested on (default: 100)")
    q.add_argument("--points", type=int, default=10, help="tests during each training, for the learning curves (default: 10)")
    q.add_argument("--seed", type=int, default=1, help="random seed of the first run (default: 1)")
    q.add_argument("--jobs", type=int, default=0, help="runs at the same time (default: one per core)")
    q.add_argument("--title", default="", help="title of the report")
    q.add_argument("--score-name", default="", help="what the fitness is called in the report, e.g. \"Items delivered\"")
    q.add_argument("--set", dest="extra", action="append", default=[], metavar="ARGS", help="extra settings for every method")
    q.set_defaults(fn=cmd_compare)

    w = sub.add_parser("web", help="open the web app to train and watch swarms in the browser")
    w.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other computers in (default: only this one)")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--data", default=os.path.join("runs", "web"), help="folder for the runs (default: runs/web)")
    w.add_argument("--max-runs", type=int, default=2, help="runs that train at the same time; the others wait")
    w.add_argument("--workers", type=int, default=0, help="processes per evolution (default: cores / max-runs)")
    w.add_argument("--max-minutes", type=float, default=30, help="longest training time per run, 0 for no limit")
    w.add_argument("--no-browser", action="store_true", help="do not open the browser")
    w.set_defaults(fn=cmd_web)

    t = sub.add_parser("studio", help="open notebooks for programming swarms in the browser")
    t.add_argument("folder", nargs="?", default="studio", help="where the notebooks are (default: studio)")
    t.add_argument("--host", default="127.0.0.1", help="address to listen on. With any other than the default, whoever gets "
                                                       "the printed address can run programs on this computer")
    t.add_argument("--port", type=int, default=8001)
    t.add_argument("--no-browser", action="store_true", help="do not open the browser")
    t.set_defaults(fn=cmd_studio)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
