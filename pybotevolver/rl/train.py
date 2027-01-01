"""Train robot controllers with deep reinforcement learning from an experiment file.

The experiment's ``--rl`` section picks the trainer and its settings::

    --rl trainer=auto, algorithm=PPO, timesteps=500000, num_envs=32, hidden=64;64,
         sb3=(n_steps=200, batch_size=1600)

Trainers:

* ``sb3``: one learning group, trained with a Stable-Baselines3 algorithm
  (``algorithm=PPO|A2C|SAC|TD3|DDPG``, or ``RecurrentPPO|TQC|TRPO|...`` from sb3-contrib).
* ``multigroup``: every learning group at the same time, each with its own PPO policy
  (:class:`~pybotevolver.rl.ppo.MultiGroupPPO`).
* ``alternating``: every learning group with Stable-Baselines3, one group at a time for
  ``rounds`` rounds, while the others act with their current policies.
* ``auto`` (default): ``sb3`` for one learning group, ``multigroup`` for more.

The output folder gets ``_arguments.conf`` (the experiment), ``policies/`` (one file per
trained group, plus checkpoints), ``_rl.log`` (fitness and returns per episode) and
``_policy.conf``, the experiment with every trained group pointing at its policy file:
``pybotevolver view`` and ``posteval`` use it.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import numpy as np

from ..config import Args, Config
from .core import RobotSimulation, rl_config


def _value(v: str):
    s = v.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def extra_kwargs(args: Optional[Args]) -> dict:
    """``sb3=(n_steps=200, gae_lambda=0.9)`` -> {"n_steps": 200, "gae_lambda": 0.9}."""
    if args is None:
        return {}
    return {k: _value(args.str(k)) for k in args}


def _hidden(rl: Args):
    h = rl.str("hidden", "64;64")
    return [int(x) for x in h.replace(",", ";").split(";") if x.strip()]


class _Log:
    """Writes ``_rl.log`` and prints progress."""

    def __init__(self, folder: Optional[str], groups, quiet: bool, on_episode=None):
        self.path = os.path.join(folder, "_rl.log") if folder else None
        self.groups = list(groups)
        self.quiet = quiet
        self.start = time.time()
        self.episodes = 0
        self.on_episode = on_episode
        self.stopped = False
        if self.path:
            with open(self.path, "w") as f:
                f.write("# timesteps episode fitness_mean fitness_max " + " ".join(f"return_{g}" for g in self.groups)
                        + "\n")

    def episode(self, timesteps: int, fitness: Optional[np.ndarray], returns: Dict[str, np.ndarray],
                group: Optional[str] = None) -> None:
        self.episodes += 1
        fm = float(np.mean(fitness)) if fitness is not None else float("nan")
        fx = float(np.max(fitness)) if fitness is not None else float("nan")
        rets = [float(np.mean(returns[g])) if g in returns else float("nan") for g in self.groups]
        if self.path:
            with open(self.path, "a") as f:
                f.write(f"{timesteps} {self.episodes} {fm:.6f} {fx:.6f} " + " ".join(f"{r:.6f}" for r in rets) + "\n")
        if not self.quiet:
            who = f" [{group}]" if group else ""
            rs = "  ".join(f"{g}={r:.3f}" for g, r in zip(self.groups, rets))
            print(f"episode {self.episodes:>5}{who}  steps {timesteps:>10,}  fitness mean {fm:.4f} max {fx:.4f}  "
                  f"return {rs}  ({time.time() - self.start:.0f}s)", flush=True)
        if self.on_episode is not None:
            scores = fitness if fitness is not None else np.concatenate([np.ravel(v) for v in returns.values()])
            if self.on_episode(timesteps, scores) is False:
                self.stopped = True


def set_group_policy(config: Config, group: str, policy: Args) -> None:
    """Point ``group`` of the PolicyController in ``config`` at ``policy``."""
    ctrl = config["--controllers"]
    groups = ctrl.sub("groups")
    if groups is None or len(groups) == 0:
        ctrl.set("policy", policy)
    else:
        groups.sub(group).set("policy", policy)
        ctrl.set("groups", groups)


def _saved_in(config: Config, folder: str) -> Config:
    """A copy of ``config`` that still finds its plugins and policy files when it is saved in ``folder``."""
    from ..controllers.policies import move_policy_files
    from ..registry import absolute_plugins
    config = config.copy()
    plugins = absolute_plugins(config)
    if plugins:
        config["--plugins"] = ",".join(plugins)
    move_policy_files(config, folder)
    return config


def _sb3_model(rl: Args, env, seed: int, folder: Optional[str]):
    from ..controllers.policies import sb3_algorithm
    from torch import nn
    name = rl.str("algorithm", "PPO")
    cls = sb3_algorithm(name)
    policy = rl.str("policy") or ("MlpLstmPolicy" if "recurrent" in name.lower() else "MlpPolicy")
    activation = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}[(rl.str("activation", "tanh") or "tanh").lower()]
    kwargs = dict(policy_kwargs=dict(net_arch=_hidden(rl), activation_fn=activation), seed=seed, verbose=0,
                  device=rl.str("device", "cpu"))
    if rl.float("learning_rate") is not None:
        kwargs["learning_rate"] = rl.float("learning_rate")
    if rl.float("gamma") is not None:
        kwargs["gamma"] = rl.float("gamma")
    if rl.str("tensorboard") and folder:
        kwargs["tensorboard_log"] = os.path.join(folder, rl.str("tensorboard"))
    extra = extra_kwargs(rl.sub("sb3"))
    if "policy_kwargs" in extra:
        raise ValueError("Set the network with hidden= and activation= in --rl")
    if name.lower() in ("ppo", "recurrentppo", "trpo"):
        # SB3's defaults (2048 steps per environment, batches of 64) suit a handful of
        # environments; here there are worlds x robots of them
        steps = env.get_attr("simulation")[0].steps
        extra.setdefault("n_steps", int(min(steps, 512)))
        extra.setdefault("batch_size", int(max(64, extra["n_steps"] * env.num_envs // 4)))
    kwargs.update(extra)
    return cls(policy, env, **kwargs)


def _sb3_callback(log: _Log, group: str, folder: Optional[str], checkpoint: int, offset=lambda: 0):
    from stable_baselines3.common.callbacks import BaseCallback

    class Callback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_checkpoint = checkpoint

        def _on_training_start(self) -> None:
            if checkpoint:      # alternating trains the same model again in every round
                self.next_checkpoint = (self.num_timesteps // checkpoint + 1) * checkpoint

        def _on_step(self) -> bool:
            dones = self.locals.get("dones")
            if dones is not None and np.all(dones):
                sim = self.training_env.simulation if hasattr(self.training_env, "simulation") else \
                    self.training_env.venv.simulation
                log.episode(self.num_timesteps + offset(), sim.last_fitness, sim.last_returns, group)
            if checkpoint and folder and self.num_timesteps >= self.next_checkpoint:
                self.model.save(os.path.join(folder, "policies", "checkpoints", f"{group}_{self.num_timesteps}.zip"))
                self.next_checkpoint = (self.num_timesteps // checkpoint + 1) * checkpoint
            return not log.stopped

    return Callback()


def train_rl(config: Config, output: Optional[str] = None, timesteps: Optional[int] = None,
             num_envs: Optional[int] = None, trainer: Optional[str] = None, seed: Optional[int] = None,
             quiet: bool = False, on_episode=None) -> dict:
    """Train the learning groups of ``config`` (see the module documentation). This is the part of
    :func:`pybotevolver.train` that does reinforcement learning.

    ``on_episode(timesteps, scores)`` is called with the fitness of every world when an episode ends, or the
    summed rewards without an evaluation function. Training stops, and is saved, when it returns False.

    Returns a dict with ``policies`` (the saved file of every trained group), ``config``
    (the path of ``_policy.conf``; both need an output folder) and ``trainer`` (the trained
    Stable-Baselines3 model, the dict of models of ``alternating``, or the MultiGroupPPO).
    """
    rl = (config.get("--rl") or Args()).copy()
    folder = output or config.value("--output")
    timesteps = int(timesteps or rl.float("timesteps", 100000))
    num_envs = int(num_envs or rl.int("num_envs", 16))
    seed = int(seed if seed is not None else rl.int("seed", config.random_seed))
    checkpoint = rl.int("checkpoint", 0)
    learn = rl.str("learn")
    learn = [x for x in learn.split(";") if x] if learn else None
    if folder:
        os.makedirs(os.path.join(folder, "policies", "checkpoints" if checkpoint else ""), exist_ok=True)
        config = _saved_in(config, folder)
        config.save(os.path.join(folder, "_arguments.conf"))
        config.source = os.path.join(folder, "_arguments.conf")

    probe = RobotSimulation(config, num_envs=1, learn=learn)
    groups = probe.learn
    if not groups:
        raise ValueError("No robot group to train: every group already has a trained policy (use learn=...)")
    trainer = (trainer or rl.str("trainer", "auto") or "auto").lower()
    if trainer == "auto":
        trainer = "sb3" if len(groups) == 1 else "multigroup"
    if trainer in ("sb3", "alternating"):       # multigroup only needs PyTorch
        from stable_baselines3.common.vec_env import VecMonitor
        from ..controllers.policies import SB3Policy
        from .vec_env import RobotVecEnv
    log = _Log(folder, [g.name for g in probe.controller.groups], quiet, on_episode)
    if not quiet:
        print(f"Training {', '.join(groups)} with {trainer} for {timesteps:,} steps on {num_envs} worlds")
    out_cfg = rl_config(config)
    saved: Dict[str, str] = {}
    result: dict = {"policies": saved, "config": None, "trainer": None}

    def policy_path(g, ext):
        return os.path.join(folder, "policies", f"{g}{ext}") if folder else None

    if trainer == "sb3":
        if len(groups) != 1:
            raise ValueError(f"trainer=sb3 trains one group, but {groups} can learn: use multigroup or alternating")
        g = groups[0]
        env = VecMonitor(RobotVecEnv(config, num_worlds=num_envs, group=g, seed=seed))
        model = _sb3_model(rl, env, seed, folder)
        model.learn(timesteps, callback=_sb3_callback(log, g, folder, checkpoint))
        if folder:
            model.save(policy_path(g, ".zip"))
            saved[g] = policy_path(g, ".zip")
            set_group_policy(out_cfg, g, Args(f"classname=SB3Policy,algorithm={rl.str('algorithm', 'PPO')},"
                                              f"file=policies/{g}.zip"))
        result["trainer"] = model

    elif trainer == "alternating":
        rounds = rl.int("rounds", 10)
        sims = {g: RobotSimulation(config, num_envs=num_envs, learn=[g], seed=seed + k) for k, g in enumerate(groups)}
        envs = {g: VecMonitor(RobotVecEnv(config, group=g, simulation=sims[g])) for g in groups}
        models = {g: _sb3_model(rl, envs[g], seed + k, folder) for k, g in enumerate(groups)}
        for g in groups:  # the other learning groups act with the models being trained
            for h in groups:
                if h != g:
                    sims[g].set_policy(h, SB3Policy.from_model(models[h], sims[g].n_inputs, sims[g].n_outputs,
                                                               num_envs, sims[g].group_size(h)))
        per_round = max(1, timesteps // (rounds * len(groups)))
        done = {"steps": 0}
        for r in range(rounds):
            for g in groups:
                if log.stopped:
                    break
                before = models[g].num_timesteps
                models[g].learn(per_round, reset_num_timesteps=False,
                                callback=_sb3_callback(log, g, folder, checkpoint,
                                                       offset=lambda b=before: done["steps"] - b))
                done["steps"] += models[g].num_timesteps - before
        for g in groups:
            if folder:
                models[g].save(policy_path(g, ".zip"))
                saved[g] = policy_path(g, ".zip")
                set_group_policy(out_cfg, g, Args(f"classname=SB3Policy,algorithm={rl.str('algorithm', 'PPO')},"
                                                  f"file=policies/{g}.zip"))
        result["trainer"] = models

    elif trainer in ("multigroup", "ppo"):
        from .ppo import MultiGroupPPO
        sim = RobotSimulation(config, num_envs=num_envs, learn=groups, seed=seed)
        kwargs = dict(hidden=_hidden(rl), activation=rl.str("activation", "tanh"), seed=seed, verbose=0)
        if rl.float("learning_rate") is not None:
            kwargs["learning_rate"] = rl.float("learning_rate")
        if rl.float("gamma") is not None:
            kwargs["gamma"] = rl.float("gamma")
        kwargs.update(extra_kwargs(rl.sub("ppo")))
        trainer_obj = MultiGroupPPO(sim, **kwargs)
        next_cp = [checkpoint]

        def cb(t, episodes):
            for e in episodes:
                log.episode(t.num_timesteps, e.get("fitness"), e.get("returns", {}))
            if checkpoint and folder and t.num_timesteps >= next_cp[0]:
                for g in groups:
                    t.save(g, os.path.join(folder, "policies", "checkpoints", f"{g}_{t.num_timesteps}.pt"))
                next_cp[0] = (t.num_timesteps // checkpoint + 1) * checkpoint
            return not log.stopped

        trainer_obj.learn(timesteps, callback=cb)
        for g in groups:
            if folder:
                trainer_obj.save(g, policy_path(g, ".pt"))
                saved[g] = policy_path(g, ".pt")
                set_group_policy(out_cfg, g, Args(f"classname=TorchPolicy,file=policies/{g}.pt"))
        result["trainer"] = trainer_obj
    else:
        raise ValueError(f"Unknown trainer {trainer!r} (sb3, multigroup, alternating or auto)")

    if folder:
        out_cfg.source = os.path.join(folder, "_policy.conf")
        out_cfg.save(out_cfg.source)
        result["config"] = out_cfg.source
        if not quiet:
            print(f"Saved the trained policies and {out_cfg.source}")
    return result
