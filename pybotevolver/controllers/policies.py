"""Policies and the :class:`PolicyController`, which gives different groups of robots
different controllers (heterogeneous swarms).

A *policy* maps the network inputs of some robots to their network outputs::

    act(obs)  # obs (worlds, robots, inputs) -> outputs (worlds, robots, outputs) in [0, 1]

It can be an evolved neural network (:class:`NetworkPolicy`), a policy trained with
reinforcement learning (:class:`SB3Policy`, :class:`TorchPolicy`), or something simple
(:class:`RandomPolicy`, :class:`ConstantPolicy`). New policies register under the kind
``"policy"``.

The controller reads the sensors once through the usual network inputs, hands each group
of robots to its own policy and sends the outputs through the usual network outputs, so
every sensor and actuator works as with :class:`NeuralNetworkController`::

    --controllers classname=PolicyController,
        network=(inputs=auto, outputs=auto),
        groups=(
            leaders=(robots=0-1, color=red, policy=(classname=SB3Policy, file=policies/leaders.zip)),
            followers=(robots=rest, policy=(classname=NetworkPolicy, network=(classname=CTRNNMultilayer)))
        )

Torch and Stable-Baselines3 are only imported when a policy that needs them is used.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np

from ..config import Args
from ..registry import register, lookup
from .controllers import Controller
from .nn_io import build_inputs, build_outputs


# ----------------------------------------------------------------------------- robot groups
def parse_robot_selection(spec: Optional[str], n_robots: int, taken: np.ndarray) -> np.ndarray:
    """Turn a ``robots=`` value into a boolean mask over the robots of a world.

    Accepted values: ``all``; ``rest`` (robots no earlier group took); an index ``3``; a
    range ``0-2``; ``even``/``odd``; or a ``;`` separated list of those, e.g. ``0-1;4``.
    Indices past the last robot are ignored, so the same file works with fewer robots.
    """
    spec = (spec or "all").strip().lower()
    mask = np.zeros(n_robots, dtype=bool)
    for part in spec.replace("+", ";").replace(" ", "").split(";"):
        if not part:
            continue
        if part == "all":
            mask[:] = True
        elif part == "rest":
            mask |= ~taken
        elif part == "even":
            mask[0::2] = True
        elif part == "odd":
            mask[1::2] = True
        elif "-" in part:
            a, b = part.split("-", 1)
            mask[int(a):int(b) + 1] = True
        else:
            i = int(part)
            if i < n_robots:
                mask[i] = True
    return mask


class RobotGroup:
    """A named set of robots (the same robot indices in every world) and its arguments."""

    def __init__(self, name: str, mask: np.ndarray, args: Args):
        self.name = name
        self.mask = mask
        self.index = np.flatnonzero(mask)
        self.args = args
        self.policy: Optional["Policy"] = None

    @property
    def size(self) -> int:
        return len(self.index)

    def __repr__(self) -> str:
        return f"RobotGroup({self.name!r}, robots={self.index.tolist()})"


def parse_groups(args: Args, n_robots: int) -> List[RobotGroup]:
    """Read the ``groups=(name=(robots=..., ...), ...)`` argument of a controller.

    Without ``groups`` there is a single group called ``all`` whose arguments are the
    controller's own (so ``policy=`` can be given at the top level). Robots may belong to
    one group only; robots left out of every group get no outputs (they stand still).
    """
    spec = args.sub("groups") if args is not None else None
    if spec is None or len(spec) == 0:
        return [RobotGroup("all", np.ones(n_robots, dtype=bool), args if args is not None else Args())]
    taken = np.zeros(n_robots, dtype=bool)
    groups = []
    for name in spec:
        g_args = spec.sub(name)
        mask = parse_robot_selection(g_args.str("robots"), n_robots, taken)
        overlap = mask & taken
        if overlap.any():
            raise ValueError(f"Robots {np.flatnonzero(overlap).tolist()} are in more than one group "
                             f"(group {name!r})")
        taken |= mask
        groups.append(RobotGroup(name, mask, g_args))
    return groups


def move_policy_files(config, folder: str) -> None:
    """Rewrite the policy files that ``config`` names relative to its own folder, so that a copy of it
    saved in ``folder`` finds them too. ``config.source`` stays as it is."""
    ctrl = config.get("--controllers")
    if ctrl is None:
        return
    base = os.path.dirname(os.path.abspath(config.source)) if config.source else os.getcwd()

    def move(args: Args) -> bool:
        policy = args.sub("policy")
        file = policy.str("file") if policy is not None else None
        if not file or os.path.isabs(file):
            return False
        path = os.path.join(base, file)
        try:                                    # relative, so that both folders can be moved together
            path = os.path.relpath(path, folder)
        except ValueError:                      # on another drive
            pass
        policy.set("file", path.replace(os.sep, "/"))
        args.set("policy", policy)
        return True

    groups = ctrl.sub("groups")
    if move(ctrl) | any([move(groups.sub(name)) for name in groups or []]):
        if groups is not None:
            ctrl.set("groups", groups)


# ----------------------------------------------------------------------------- policies
class Policy:
    """Maps network inputs to network outputs for the robots of one group.

    ``num_envs`` and ``n_robots`` are the batch shape the policy will see. ``base_dir`` is the
    experiment file's folder, used to find files named relative to it.
    """

    evolvable = False   # True when its parameters come from an evolved genome
    trainable = False   # True when reinforcement learning can train it

    def __init__(self, n_inputs: int, n_outputs: int, num_envs: int, n_robots: int, args: Args,
                 base_dir: Optional[str] = None):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.num_envs = num_envs
        self.n_robots = n_robots
        self.args = args if args is not None else Args()
        self.base_dir = base_dir or os.getcwd()

    def path(self, key: str = "file") -> Optional[str]:
        p = self.args.str(key)
        if not p:
            return None
        return p if os.path.isabs(p) else os.path.join(self.base_dir, p)

    @property
    def ready(self) -> bool:
        """False for a learning policy that has no trained parameters yet."""
        return True

    @property
    def genome_length(self) -> int:
        return 0

    def set_genomes(self, genomes: np.ndarray) -> None:
        pass

    def reset(self) -> None:
        """Called at the start of every episode (clears memory of recurrent policies)."""

    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs (worlds, robots, inputs) -> outputs (worlds, robots, outputs) in [0, 1]."""
        raise NotImplementedError

    def spec(self) -> dict:
        """The policy as plain numbers, for ``pybotevolver export``."""
        raise NotImplementedError(f"{type(self).__name__} policies cannot be exported yet")


@register("policy")
class ConstantPolicy(Policy):
    """Always outputs ``value`` (0.5 by default: a robot with two wheels stands still)."""

    def act(self, obs):
        return np.full(obs.shape[:2] + (self.n_outputs,), self.args.float("value", 0.5))


@register("policy")
class RandomPolicy(Policy):
    """Uniform random outputs every step."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rng = np.random.default_rng(self.args.int("seed", 0))

    def act(self, obs):
        return self.rng.random(obs.shape[:2] + (self.n_outputs,))


@register("policy")
class NetworkPolicy(Policy):
    """One of PyBotEvolver's neural networks (CTRNNMultilayer, MultilayerPerceptron,
    Perceptron...). Its weights come from ``weights=w1;w2;...``, from the best genome of an
    evolution (``file=runs/x/populations/population40.npz``), or, with neither, from
    evolution itself: a PolicyController with such a group is evolvable, and its genome is
    the genomes of all such groups one after the other.
    """

    def __init__(self, n_inputs, n_outputs, num_envs, n_robots, args, base_dir=None):
        super().__init__(n_inputs, n_outputs, num_envs, n_robots, args, base_dir)
        net_args = self.args.sub("network") or Args("classname=CTRNNMultilayer")
        self.network = lookup("network", net_args.classname() or "CTRNNMultilayer")(n_inputs, n_outputs, net_args)
        fixed = None
        w = self.args.str("weights")
        if w:
            fixed = np.array([float(x) for x in w.replace(";", ",").split(",") if x.strip()])
        elif self.path():
            from ..evolution.population import Population
            pop = Population.load(self.path())
            fixed = pop.best_genome if pop.best_genome is not None else pop.genomes[0]
        self.evolvable = fixed is None
        self._weights_set = False
        if fixed is not None:
            self.set_genomes(np.asarray(fixed)[None, :self.network.genome_length])

    @property
    def ready(self):
        return self._weights_set

    @property
    def genome_length(self):
        return self.network.genome_length if self.evolvable else 0

    def set_genomes(self, genomes):
        genomes = np.asarray(genomes, dtype=float)
        if genomes.shape[0] != self.num_envs:
            genomes = np.broadcast_to(genomes[:1], (self.num_envs, genomes.shape[1]))
        self.network.set_weights(np.ascontiguousarray(genomes), self.n_robots)
        self._weights_set = True

    def reset(self):
        if self._weights_set:
            self.network.reset()

    def act(self, obs):
        return self.network.propagate(np.ascontiguousarray(obs, dtype=float))

    def spec(self):
        return self.network.spec()


def _to_unit(actions: np.ndarray) -> np.ndarray:
    """Reinforcement learning actions in [-1, 1] -> network outputs in [0, 1]."""
    return np.clip((np.asarray(actions, dtype=float) + 1.0) * 0.5, 0.0, 1.0)


def _torch_layers(*modules) -> list:
    """The layers of a chain of ``Linear`` and activation modules, as plain numbers."""
    from torch import nn
    names = {nn.Tanh: "tanh", nn.ReLU: "relu", nn.ELU: "elu", nn.Sigmoid: "sigmoid"}
    layers = []
    for m in (x for module in modules for x in (module if isinstance(module, nn.Sequential) else [module])):
        if isinstance(m, nn.Linear):
            layers.append(dict(w=m.weight.tolist(), b=m.bias.tolist(), activation="linear"))
        elif type(m) in names and layers and layers[-1]["activation"] == "linear":
            layers[-1]["activation"] = names[type(m)]
        else:
            raise NotImplementedError(f"Policies with {type(m).__name__} layers cannot be exported yet")
    return layers


SB3_ALGORITHMS = ("PPO", "A2C", "SAC", "TD3", "DDPG")
SB3_CONTRIB_ALGORITHMS = ("RecurrentPPO", "TQC", "TRPO", "ARS", "CrossQ")


def sb3_algorithm(name: str):
    """The Stable-Baselines3 (or sb3-contrib) class called ``name``."""
    for module in ("stable_baselines3", "sb3_contrib"):
        try:
            mod = __import__(module, fromlist=[name])
        except ImportError:
            continue
        for attr in dir(mod):
            if attr.lower() == name.lower():
                return getattr(mod, attr)
    raise ImportError(f"Unknown Stable-Baselines3 algorithm {name!r}. Install the extras with "
                      f"pip install 'pybotevolver[rl]' (and sb3-contrib for RecurrentPPO, TQC...).")


@register("policy", "StableBaselinesPolicy")
class SB3Policy(Policy):
    """A Stable-Baselines3 model (``file=policies/robots.zip``, ``algorithm=PPO``). Every
    robot of the group is one agent and they all share the model. Recurrent models
    (RecurrentPPO) keep one memory per robot. ``deterministic=0`` samples actions instead of
    taking the most likely one. Without a file it is a policy waiting to be trained."""

    trainable = True

    def __init__(self, n_inputs, n_outputs, num_envs, n_robots, args, base_dir=None):
        super().__init__(n_inputs, n_outputs, num_envs, n_robots, args, base_dir)
        self.model = None
        self.deterministic = not self.args.flag_is_false("deterministic")
        self._state = None
        self._start = None
        if self.path():
            cls = sb3_algorithm(self.args.str("algorithm", "PPO"))
            self.model = cls.load(self.path(), device=self.args.str("device", "cpu"))

    @classmethod
    def from_model(cls, model, n_inputs, n_outputs, num_envs, n_robots, deterministic=False) -> "SB3Policy":
        p = cls(n_inputs, n_outputs, num_envs, n_robots, Args(f"deterministic={int(deterministic)}"))
        p.model = model
        return p

    @property
    def ready(self):
        return self.model is not None

    def reset(self):
        self._state = None
        self._start = np.ones(self.num_envs * self.n_robots, dtype=bool)

    def act(self, obs):
        E, N = obs.shape[:2]
        flat = np.asarray(obs, dtype=np.float32).reshape(E * N, -1)
        if self._start is None or len(self._start) != E * N:
            self._start = np.ones(E * N, dtype=bool)
        a, self._state = self.model.predict(flat, state=self._state, episode_start=self._start,
                                            deterministic=self.deterministic)
        self._start = np.zeros(E * N, dtype=bool)
        return _to_unit(a).reshape(E, N, -1)

    def spec(self):
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.common.torch_layers import FlattenExtractor
        p = self.model.policy
        if type(p) is not ActorCriticPolicy or not isinstance(p.features_extractor, FlattenExtractor) or p.squash_output:
            raise NotImplementedError("Only PPO and A2C models with an MlpPolicy can be exported")
        return dict(kind="layers", layers=_torch_layers(p.mlp_extractor.policy_net, p.action_net), signed=True)


@register("policy")
class TorchPolicy(Policy):
    """A policy trained with PyBotEvolver's own PPO trainer (``file=policies/robots.pt``),
    or any ``torch.nn.Module`` given in Python with :meth:`from_module` that maps
    observations to actions in [-1, 1]."""

    trainable = True

    def __init__(self, n_inputs, n_outputs, num_envs, n_robots, args, base_dir=None):
        super().__init__(n_inputs, n_outputs, num_envs, n_robots, args, base_dir)
        self.module = None
        self.deterministic = not self.args.flag_is_false("deterministic")
        if self.path():
            from ..rl.ppo import load_actor_critic
            self.module = load_actor_critic(self.path())

    @classmethod
    def from_module(cls, module, n_inputs, n_outputs, num_envs, n_robots, deterministic=True) -> "TorchPolicy":
        p = cls(n_inputs, n_outputs, num_envs, n_robots, Args(f"deterministic={int(deterministic)}"))
        p.module = module
        return p

    @property
    def ready(self):
        return self.module is not None

    def act(self, obs):
        import torch
        E, N = obs.shape[:2]
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(E * N, -1))
        with torch.no_grad():
            if hasattr(self.module, "action"):
                a = self.module.action(x, deterministic=self.deterministic)
            else:
                a = self.module(x)
        return _to_unit(a.cpu().numpy()).reshape(E, N, -1)

    def spec(self):
        m = self.module
        if not hasattr(m, "actor"):
            return dict(kind="layers", layers=_torch_layers(m), signed=True)
        out = dict(kind="layers", layers=_torch_layers(m.actor), signed=True)
        if m.normalize:
            out.update(mean=m.obs_mean.tolist(), scale=(1 / (m.obs_var + 1e-8).sqrt()).tolist(), clip=10.0)
        return out


def create_policy(args: Optional[Args], n_inputs: int, n_outputs: int, num_envs: int, n_robots: int,
                  base_dir: Optional[str] = None) -> Policy:
    args = args if args is not None else Args("classname=SB3Policy")
    cls = lookup("policy", args.classname() or "SB3Policy")
    return cls(n_inputs, n_outputs, num_envs, n_robots, args, base_dir)


# ----------------------------------------------------------------------------- controller
@register("controller")
class PolicyController(Controller):
    """Drives each group of robots with its own policy (see the module documentation).

    Group arguments: ``robots`` (which robots, see :func:`parse_robot_selection`),
    ``policy=(classname=..., ...)``, ``color`` (body colour in the viewer) and, for
    reinforcement learning, ``reward=(...)``, ``rewardsharing`` and ``learn``. Without a
    ``policy`` a group gets an SB3Policy waiting to be trained.

    Reinforcement learning environments override a group's outputs with
    :meth:`set_actions`; every other group keeps following its policy.
    """

    def __init__(self, world, robot, args):
        super().__init__(world, robot, args)
        net_args = args.sub("network") or Args("inputs=auto,outputs=auto")
        self.inputs = build_inputs(robot, net_args)
        self.outputs = build_outputs(robot, net_args)
        self.n_inputs = sum(i.n for i in self.inputs)
        self.n_outputs = sum(o.n for o in self.outputs)
        self.groups = parse_groups(args, world.num_robots)
        base_dir = getattr(world, "source_dir", None)
        for g in self.groups:
            g.policy = create_policy(g.args.sub("policy"), self.n_inputs, self.n_outputs, world.num_envs, g.size, base_dir)
            color = g.args.str("color")
            if color:
                from ..sim.robots import COLORS
                world.body_color[:, g.index] = COLORS.get(color.lower(), (0, 0, 0))
        #: robots of no group: nobody drives them
        self.idle = ~np.any([g.mask for g in self.groups], axis=0)
        self._external: Dict[str, np.ndarray] = {}
        self.last_obs: Optional[np.ndarray] = None
        self.reset()

    # -- groups and policies -------------------------------------------------------------
    def group(self, name: str) -> RobotGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"No robot group {name!r} (groups: {[g.name for g in self.groups]})")

    def set_policy(self, name: str, policy: Policy) -> None:
        self.group(name).policy = policy
        policy.reset()

    def set_actions(self, name: str, outputs: Optional[np.ndarray]) -> None:
        """Use ``outputs`` (worlds, group robots, outputs) in [0, 1] for this group on the next
        control step instead of its policy. ``None`` hands the group back to its policy."""
        if outputs is None:
            self._external.pop(name, None)
        else:
            self._external[name] = np.asarray(outputs, dtype=float)

    # -- evolution -----------------------------------------------------------------------
    @property
    def evolvable(self) -> bool:  # type: ignore[override]
        return any(g.policy.evolvable for g in self.groups)

    @property
    def genome_length(self) -> int:
        return sum(g.policy.genome_length for g in self.groups)

    def set_genomes(self, genomes: np.ndarray) -> None:
        genomes = np.asarray(genomes, dtype=float)
        if genomes.ndim == 1:
            genomes = np.tile(genomes, (self.world.num_envs, 1))
        if genomes.shape[1] != self.genome_length:
            raise ValueError(f"Found {genomes.shape[1]} weights, but the evolvable groups need {self.genome_length}")
        k = 0
        for g in self.groups:
            n = g.policy.genome_length
            if n:
                g.policy.set_genomes(genomes[:, k:k + n])
                k += n

    # -- simulation ----------------------------------------------------------------------
    def reset(self) -> None:
        for g in self.groups:
            g.policy.reset()

    def observe(self) -> np.ndarray:
        """Network inputs of every robot, (worlds, robots, inputs), from the last sensor update."""
        if not self.inputs:
            return np.zeros((self.world.num_envs, self.world.num_robots, 0))
        return np.concatenate([i.values() for i in self.inputs], axis=-1)

    def control_step(self) -> None:
        obs = self.observe()
        self.last_obs = obs
        y = np.full((self.world.num_envs, self.world.num_robots, self.n_outputs), 0.5)
        for g in self.groups:
            if g.size == 0:
                continue
            ext = self._external.get(g.name)
            if ext is not None:
                y[:, g.index] = ext
            else:
                if not g.policy.ready:
                    raise RuntimeError(f"Robot group {g.name!r} has a {type(g.policy).__name__} with no trained "
                                       f"parameters: train it (pybotevolver train-rl) or give it a file")
                y[:, g.index] = g.policy.act(obs[:, g.index])
        k = 0
        for o in self.outputs:
            o.apply(y[..., k:k + o.n])
            k += o.n
        if self.idle.any():
            idle = np.broadcast_to(self.idle, (self.world.num_envs, self.world.num_robots))
            for a in self.robot.actuators:
                a.switch_off(idle)
