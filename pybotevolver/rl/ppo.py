"""PyBotEvolver's own PPO trainer, for training several groups of robots at the same time.

Stable-Baselines3 trains one policy per environment. :class:`MultiGroupPPO` trains one
policy per *learning group* in the same simulation, all at once: every group collects
experience in the same worlds, alongside the others, and is updated with its own PPO
step. That is what heterogeneous swarms need when the groups must adapt to each other
(independent PPO, with parameter sharing inside each group).

The policies are small PyTorch modules (:class:`ActorCritic`) saved as ``.pt`` files that
:class:`~pybotevolver.controllers.policies.TorchPolicy` loads.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn

from .core import RobotSimulation

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "sigmoid": nn.Sigmoid}


def _mlp(n_in: int, hidden: Sequence[int], n_out: int, activation: str) -> nn.Sequential:
    layers, last = [], n_in
    for h in hidden:
        layers += [nn.Linear(last, h), ACTIVATIONS[activation]()]
        last = h
    layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy and value function, each a multilayer perceptron, with running
    normalisation of the observations stored in the module (so a saved file is all a
    robot needs)."""

    def __init__(self, n_inputs: int, n_outputs: int, hidden: Sequence[int] = (64, 64), activation: str = "tanh",
                 log_std: float = -0.5, normalize: bool = True):
        super().__init__()
        self.config = dict(n_inputs=n_inputs, n_outputs=n_outputs, hidden=list(hidden), activation=activation,
                           log_std=log_std, normalize=normalize)
        self.actor = _mlp(n_inputs, hidden, n_outputs, activation)
        self.critic = _mlp(n_inputs, hidden, 1, activation)
        self.log_std = nn.Parameter(torch.full((n_outputs,), float(log_std)))
        self.normalize = normalize
        self.register_buffer("obs_mean", torch.zeros(n_inputs))
        self.register_buffer("obs_var", torch.ones(n_inputs))
        self.register_buffer("obs_count", torch.tensor(1e-4))
        with torch.no_grad():  # small last layer: start close to "do nothing"
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def update_normalization(self, x: torch.Tensor) -> None:
        if not self.normalize or len(x) == 0:
            return
        m, v, n = x.mean(0), x.var(0, unbiased=False), float(len(x))
        delta, total = m - self.obs_mean, self.obs_count + n
        self.obs_mean += delta * n / total
        self.obs_var.copy_((self.obs_var * self.obs_count + v * n + delta ** 2 * self.obs_count * n / total) / total)
        self.obs_count.fill_(total)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if not self.normalize:
            return x
        return torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)

    def distribution(self, x: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(self._norm(x)), self.log_std.exp())

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._norm(x)).squeeze(-1)

    def action(self, x: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """Action in [-1, 1] for observations ``x`` (batch, inputs)."""
        d = self.distribution(x)
        a = d.mean if deterministic else d.sample()
        return a.clamp(-1.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.action(x)


def save_actor_critic(module: ActorCritic, path: str) -> None:
    torch.save({"format": "pybotevolver-actor-critic-1", "config": module.config,
                "state_dict": module.state_dict()}, path)


def load_actor_critic(path: str) -> ActorCritic:
    data = torch.load(path, map_location="cpu", weights_only=True)
    m = ActorCritic(**data["config"])
    m.load_state_dict(data["state_dict"])
    m.eval()
    return m


class _Group:
    """Training state of one learning group."""

    def __init__(self, name, n_agents, n_inputs, n_outputs, kw):
        self.name = name
        self.n_agents = n_agents
        self.model = ActorCritic(n_inputs, n_outputs, kw["hidden"], kw["activation"], kw["log_std"], kw["normalize"])
        self.opt = torch.optim.Adam(self.model.parameters(), lr=kw["learning_rate"], eps=1e-5)


class MultiGroupPPO:
    """Proximal Policy Optimisation for every learning group of a
    :class:`~pybotevolver.rl.core.RobotSimulation` at once.

    Each group has its own :class:`ActorCritic`, shared by all its robots in all worlds.
    Rollouts of ``n_steps`` steps are collected from all worlds together, then every group
    runs ``n_epochs`` passes of minibatch PPO updates over its own experience. Episodes
    that end at the time limit bootstrap from the value of their last state.

    ``timesteps`` passed to :meth:`learn` count robot-steps of all learning groups (as
    Stable-Baselines3 counts sub-environment steps).
    """

    def __init__(self, simulation: RobotSimulation, n_steps: int = 200, n_epochs: int = 10,
                 batch_size: int = 4096, learning_rate: float = 3e-4, gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_range: float = 0.2, ent_coef: float = 0.0, vf_coef: float = 0.5, max_grad_norm: float = 0.5,
                 hidden: Sequence[int] = (64, 64), activation: str = "tanh", log_std: float = -0.5,
                 normalize: bool = True, seed: int = 0, verbose: int = 1):
        torch.manual_seed(seed)
        self.sim = simulation
        self.n_steps = int(n_steps)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.gamma, self.lam = float(gamma), float(gae_lambda)
        self.clip, self.ent_coef, self.vf_coef = float(clip_range), float(ent_coef), float(vf_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.verbose = verbose
        kw = dict(hidden=list(hidden), activation=activation, log_std=log_std, normalize=normalize,
                  learning_rate=learning_rate)
        E = simulation.num_envs
        self.groups: Dict[str, _Group] = {
            name: _Group(name, E * simulation.group_size(name), simulation.n_inputs, simulation.n_outputs, kw)
            for name in simulation.learn}
        self.num_timesteps = 0
        self._obs = None

    def policy(self, group: str) -> ActorCritic:
        return self.groups[group].model

    def save(self, group: str, path: str) -> None:
        save_actor_critic(self.groups[group].model, path)

    # ------------------------------------------------------------------------------ training
    def _collect(self):
        sim, T = self.sim, self.n_steps
        if self._obs is None:
            self._obs, _ = sim.reset()
        buf = {}
        for name, g in self.groups.items():
            n_in, n_out = sim.n_inputs, sim.n_outputs
            buf[name] = dict(obs=np.zeros((T, g.n_agents, n_in), np.float32),
                             act=np.zeros((T, g.n_agents, n_out), np.float32),
                             logp=np.zeros((T, g.n_agents), np.float32), val=np.zeros((T, g.n_agents), np.float32),
                             rew=np.zeros((T, g.n_agents), np.float32), mask=np.zeros((T, g.n_agents), bool),
                             end=np.zeros((T, g.n_agents), bool))
        episodes = []
        for t in range(T):
            actions = {}
            for name, g in self.groups.items():
                o = self._obs[name].reshape(g.n_agents, -1)
                with torch.no_grad():
                    x = torch.as_tensor(o)
                    d = g.model.distribution(x)
                    a = d.sample()
                    buf[name]["logp"][t] = d.log_prob(a).sum(-1).numpy()
                    buf[name]["val"][t] = g.model.value(x).numpy()
                buf[name]["obs"][t] = o
                buf[name]["act"][t] = a.numpy()
                buf[name]["mask"][t] = sim.active(name).reshape(-1)
                actions[name] = np.clip(a.numpy(), -1, 1).reshape(sim.num_envs, -1, sim.n_outputs)
            obs, rew, _, truncations, info = sim.step(actions)
            done = bool(truncations.all())
            for name, g in self.groups.items():
                r = rew[name].reshape(-1)
                alive = sim.active(name).reshape(-1)
                buf[name]["end"][t] = done | ~alive
                if done:  # time limit: bootstrap from the value of the final state
                    with torch.no_grad():
                        v = g.model.value(torch.as_tensor(obs[name].reshape(g.n_agents, -1))).numpy()
                    r = r + self.gamma * np.where(alive, v, 0.0)
                buf[name]["rew"][t] = r
            self.num_timesteps += sum(g.n_agents for g in self.groups.values())
            if done:
                episodes.append(info)
                obs, _ = sim.reset()
            self._obs = obs
        return buf, episodes

    def _update(self, g: _Group, b) -> Dict[str, float]:
        T = self.n_steps
        with torch.no_grad():
            last_v = g.model.value(torch.as_tensor(self._obs[g.name].reshape(g.n_agents, -1))).numpy()
        adv = np.zeros_like(b["rew"])
        gae = np.zeros(g.n_agents, np.float32)
        for t in reversed(range(T)):
            next_v = last_v if t == T - 1 else b["val"][t + 1]
            nonterminal = 1.0 - b["end"][t].astype(np.float32)      # over for everybody, or for robots taken out of the trial
            delta = b["rew"][t] + self.gamma * next_v * nonterminal - b["val"][t]
            gae = delta + self.gamma * self.lam * nonterminal * gae
            adv[t] = gae
        ret = adv + b["val"]
        m = b["mask"].reshape(-1)
        obs = torch.as_tensor(b["obs"].reshape(T * g.n_agents, -1)[m])
        act = torch.as_tensor(b["act"].reshape(T * g.n_agents, -1)[m])
        old_logp = torch.as_tensor(b["logp"].reshape(-1)[m])
        adv_t = torch.as_tensor(adv.reshape(-1)[m])
        ret_t = torch.as_tensor(ret.reshape(-1)[m])
        n = len(obs)
        stats = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, clip_fraction=0.0)
        if n == 0:
            return stats
        updates = 0
        for _ in range(self.n_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                a_b = adv_t[idx]
                a_b = (a_b - a_b.mean()) / (a_b.std() + 1e-8) if len(idx) > 1 else a_b
                d = g.model.distribution(obs[idx])
                logp = d.log_prob(act[idx]).sum(-1)
                ratio = torch.exp(logp - old_logp[idx])
                pl = -torch.min(ratio * a_b, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a_b).mean()
                vl = ((g.model.value(obs[idx]) - ret_t[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + self.vf_coef * vl - self.ent_coef * ent
                g.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(g.model.parameters(), self.max_grad_norm)
                g.opt.step()
                stats["policy_loss"] += pl.item()
                stats["value_loss"] += vl.item()
                stats["entropy"] += ent.item()
                stats["clip_fraction"] += ((ratio - 1).abs() > self.clip).float().mean().item()
                updates += 1
        g.model.update_normalization(obs)  # used from the next rollout on
        return {k: v / max(updates, 1) for k, v in stats.items()}

    def learn(self, total_timesteps: int, callback: Optional[Callable[["MultiGroupPPO", list], bool]] = None):
        """Train until ``total_timesteps`` robot-steps have been collected. ``callback`` is
        called after every rollout with the episodes that ended in it (their ``info``
        dicts); returning False stops training."""
        start = time.time()
        while self.num_timesteps < total_timesteps:
            buf, episodes = self._collect()
            for name, g in self.groups.items():
                g.model.train()
                self._update(g, buf[name])
            if self.verbose and episodes:
                fit = np.mean([e["fitness"].mean() for e in episodes if "fitness" in e]) if any(
                    "fitness" in e for e in episodes) else float("nan")
                rets = "  ".join(f"{k}={np.mean([e['returns'][k].mean() for e in episodes]):.3f}"
                                 for k in self.groups)
                print(f"steps {self.num_timesteps:>10,}  episodes {self.sim.episode:>5}  fitness {fit:.4f}  "
                      f"return {rets}  ({time.time() - start:.0f}s)", flush=True)
            if callback is not None and callback(self, episodes) is False:
                break
        return self
