"""NEAT: evolution of the shape of a network as well as its weights.

Networks start with the inputs connected straight to the outputs. Mutations add connections and
neurons, so complexity appears only when it pays. The simulator sees an ordinary genome, the table of
a :class:`~pybotevolver.controllers.graph.GraphNetwork`; this module keeps the lists of connections
that NEAT needs to compare and cross networks of different shapes.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ..registry import register
from .population import GENE_MAX, GENE_MIN, Population

FIRST_WEIGHT = 5.0        # into a new neuron: enough for its output to follow its input


class Link(NamedTuple):
    source: int
    target: int
    remembers: bool       # carries the value of the step before


class History:
    """Numbers every connection and neuron that ever appears. The same change in two genomes gets the
    same number (its "innovation number"), which tells which connections of two networks match.

    ``shapes`` comes from :func:`~pybotevolver.controllers.graph.network_shapes`. A swarm with several
    evolved controllers has several networks in each genome, and connections stay within one."""

    def __init__(self, shapes: list):
        self.nets = [tuple(s) for s in shapes if not isinstance(s, int)]
        self.n_plain = sum(s for s in shapes if isinstance(s, int))
        self.net_of: List[int] = []             # network of each neuron
        self.fixed: List[List[int]] = []        # of each network: its bias, inputs and outputs
        for k, (inputs, outputs, _) in enumerate(self.nets):
            self.fixed.append(list(range(len(self.net_of), len(self.net_of) + 1 + inputs + outputs)))
            self.net_of += [k] * (1 + inputs + outputs)
        self.n_fixed = len(self.net_of)
        self.links: List[Link] = []
        self.number: Dict[Link, int] = {}
        self.splits: Dict[int, List[int]] = {}  # connection -> neurons that have split it

    def link(self, source: int, target: int, remembers: bool = False) -> int:
        key = Link(source, target, remembers)
        if key not in self.number:
            self.number[key] = len(self.links)
            self.links.append(key)
        return self.number[key]

    def neuron(self, link: int, present: set) -> int:
        """The neuron that splits ``link``, for a genome that already has the neurons ``present``."""
        known = self.splits.setdefault(link, [])
        for n in known:
            if n not in present:
                return n
        known.append(len(self.net_of))
        self.net_of.append(self.net_of[self.links[link].source])
        return known[-1]

    def sources(self, k: int) -> List[int]:
        return self.fixed[k][:1 + self.nets[k][0]]

    def outputs(self, k: int) -> List[int]:
        return self.fixed[k][1 + self.nets[k][0]:]


class NeatGenome:
    """``links`` maps connection numbers to [weight, enabled]. ``plain`` holds the genes that are not
    network weights, such as the range of a sensor."""

    def __init__(self, links: Dict[int, list], plain: np.ndarray):
        self.links, self.plain = links, plain

    def copy(self) -> "NeatGenome":
        return NeatGenome({k: list(v) for k, v in self.links.items()}, self.plain.copy())

    def hidden(self, h: History) -> List[int]:
        """The hidden neurons, in the order in which they must be computed."""
        after: Dict[int, List[int]] = {}
        waiting: Dict[int, int] = {}
        for i in self.links:                    # disabled ones too: they keep the order valid
            for n in h.links[i][:2]:
                if n >= h.n_fixed:
                    waiting.setdefault(n, 0)
        for i in self.links:
            a, b, remembers = h.links[i]
            if not remembers and a in waiting and b in waiting:
                after.setdefault(a, []).append(b)
                waiting[b] += 1
        ready, out = sorted(n for n, c in waiting.items() if c == 0), []
        while ready:
            n = ready.pop(0)
            out.append(n)
            for b in after.get(n, []):
                waiting[b] -= 1
                if waiting[b] == 0:
                    ready.append(b)
        return out

    def reaches(self, h: History, start: int, goal: int) -> bool:
        """Whether the value of ``start`` reaches ``goal`` within one step."""
        seen, todo = {start}, [start]
        while todo:
            n = todo.pop()
            if n == goal:
                return True
            for i in self.links:
                a, b, remembers = h.links[i]
                if a == n and not remembers and b not in seen:
                    seen.add(b)
                    todo.append(b)
        return False

    def encode(self, h: History) -> np.ndarray:
        """The genome that the simulator runs."""
        hidden, parts, place = self.hidden(h), [], {}
        for k, (inputs, outputs, room) in enumerate(h.nets):
            mine = [n for n in hidden if h.net_of[n] == k]
            for c, n in enumerate(h.sources(k)):
                place[n] = (None, c)
            for r, n in enumerate(mine):
                place[n] = (r, 1 + inputs + r)
            for r, n in enumerate(h.outputs(k)):
                place[n] = (room + r, 1 + inputs + room + r)
            parts.append(np.zeros((room + outputs, 1 + inputs + room + outputs)))
        for i, (weight, enabled) in self.links.items():
            if enabled:
                a, b, _ = h.links[i]
                parts[h.net_of[b]][place[b][0], place[a][1]] = weight
        return np.concatenate([p.ravel() for p in parts] + [self.plain])


class Species:
    def __init__(self, number: int, example: NeatGenome, best: float = -np.inf, improved: int = 0):
        self.number, self.example, self.best, self.improved = number, example, best, improved
        self.members: List[int] = []


@register("population", "NEAT")
class NEATPopulation(Population):
    """NeuroEvolution of Augmenting Topologies (Stanley and Miikkulainen, 2002), for controllers whose
    network is a GraphNetwork.

    Genomes with similar networks form a species. Species share out the next generation by their average
    fitness, so a new shape competes with its own kind first and has time to tune its weights. The
    ``threshold`` of similarity changes by itself to keep about ``species`` of them."""

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        self.sigma = args.float("mutation_sigma", 1.0)
        self.add_neuron = args.float("add_neuron", 0.1)
        self.add_link = args.float("add_connection", 0.2)
        self.enable = args.float("enable_connection", 0.02)
        self.crossover = args.float("crossover_rate", 0.75)
        self.survival = args.float("survival", 0.2)
        self.target = args.int("species", 8)
        self.stagnation = args.int("stagnation", 15)
        self.weight_difference = args.float("weight_difference", 0.4)
        self.recurrent = not args.flag_is_false("recurrent")
        if self.size < 2 or self.target < 1:
            raise ValueError("NEAT needs at least 2 genomes and 1 species")
        self.threshold_distance = 3.0
        self.history: Optional[History] = None
        self.shapes: list = []
        self.members: List[NeatGenome] = []
        self.species: List[Species] = []
        self.next_species = 0

    def prepare(self, controller):
        from ..controllers.graph import network_shapes
        shapes = network_shapes(controller)
        if not any(isinstance(s, tuple) for s in shapes):
            raise ValueError("NEAT changes the shape of the network, so it needs one of any shape. In --controllers, use "
                             "network=(classname=GraphNetwork, ...)")
        if len(shapes) > 1 and any(isinstance(s, int) for s in shapes[:-1]):
            raise ValueError("NEAT cannot evolve networks of fixed shape in other robot groups: use GraphNetwork in all of them")
        if self.shapes and self.shapes != shapes:
            raise ValueError("The controller is not the one this NEAT population was evolved for")
        self._set_shapes(shapes)

    def _set_shapes(self, shapes: list) -> None:
        if self.history is None:
            self.shapes, self.history = shapes, History(shapes)

    # ------------------------------------------------------------------ variation
    def create_random_population(self):
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        h = self.history
        start = [h.link(a, b) for k in range(len(h.nets)) for b in h.outputs(k) for a in h.sources(k)]
        self.members = [NeatGenome({i: [float(w), True] for i, w in zip(start, 2 * rng.standard_normal(len(start)))},
                                   2 * rng.standard_normal(h.n_plain)) for _ in range(self.size)]
        self._encode()
        self.fitness = np.full(self.size, np.nan)
        self.generation_seed = int(rng.integers(0, 2 ** 31))

    def _encode(self) -> np.ndarray:
        self.genomes = np.stack([g.encode(self.history) for g in self.members])
        return self.genomes

    def _split(self, g: NeatGenome, rng) -> None:
        """Put a neuron in the middle of a connection."""
        h, hidden = self.history, g.hidden(self.history)
        room = [net[2] - sum(h.net_of[n] == k for n in hidden) for k, net in enumerate(h.nets)]
        can = [i for i, (_, on) in g.links.items() if on and room[h.net_of[h.links[i].target]] > 0
               and h.links[i].source not in [f[0] for f in h.fixed]]        # splitting a bias gives nothing new
        if can:
            i = can[rng.integers(len(can))]
            a, b, remembers = h.links[i]
            n = h.neuron(i, set(hidden))
            g.links[i][1] = False
            g.links[h.link(a, n, remembers)] = [FIRST_WEIGHT, True]
            g.links[h.link(n, b)] = [g.links[i][0], True]

    def _connect(self, g: NeatGenome, rng) -> None:
        """Join two neurons that are not joined yet."""
        h, k = self.history, int(rng.integers(len(self.history.nets)))
        hidden = [n for n in g.hidden(h) if h.net_of[n] == k]
        outputs = h.outputs(k)
        sources, targets = h.sources(k) + hidden + (outputs if self.recurrent else []), hidden + outputs
        joined = {h.links[i][:2] for i in g.links}
        for _ in range(20):
            a, b = sources[rng.integers(len(sources))], targets[rng.integers(len(targets))]
            if (a, b) in joined:
                continue
            back = a in outputs or (b in hidden and a in hidden and g.reaches(h, b, a))
            if back and not self.recurrent:
                continue
            g.links[h.link(a, b, back)] = [float(2 * rng.standard_normal()), True]
            return

    def _mutate(self, g: NeatGenome, rng) -> None:
        genes = list(g.links.values())
        change = (rng.random(len(genes)) < self.mutation_rate) * rng.standard_normal(len(genes)) * self.sigma
        weights = np.clip(np.array([gene[0] for gene in genes]) + change, GENE_MIN, GENE_MAX)
        for gene, w in zip(genes, weights.tolist()):
            gene[0] = w
        p = g.plain
        g.plain = np.clip(p + (rng.random(len(p)) < self.mutation_rate) * rng.standard_normal(len(p)) * self.sigma, GENE_MIN, GENE_MAX)
        if rng.random() < self.enable:
            off = [gene for gene in genes if not gene[1]]
            if off:
                off[rng.integers(len(off))][1] = True
        if rng.random() < self.add_neuron:
            self._split(g, rng)
        if rng.random() < self.add_link:
            self._connect(g, rng)

    @staticmethod
    def _cross(better: NeatGenome, other: NeatGenome, rng) -> NeatGenome:
        """A child with the shape of the better parent, and the weights of either where both have the
        connection."""
        child = better.copy()
        for i, gene in child.links.items():
            match = other.links.get(i)
            if match is not None:
                if rng.random() < 0.5:
                    gene[0] = match[0]
                if not (gene[1] and match[1]):
                    gene[1] = bool(rng.random() < 0.25)
        child.plain = np.where(rng.random(len(child.plain)) < 0.5, other.plain, child.plain)
        return child

    # ------------------------------------------------------------------ species
    def distance(self, a: NeatGenome, b: NeatGenome) -> float:
        """Connections that only one has, plus a share of the average difference in weight of the others."""
        both = a.links.keys() & b.links.keys()
        gap = sum(abs(a.links[i][0] - b.links[i][0]) for i in both) / len(both) if both else 0.0
        return len(a.links) + len(b.links) - 2 * len(both) + self.weight_difference * gap

    def _speciate(self, rng) -> None:
        for s in self.species:
            s.members = []
        for i, g in enumerate(self.members):
            for s in self.species:
                if self.distance(g, s.example) < self.threshold_distance:
                    break
            else:
                s = Species(self.next_species, g, improved=self.generation)
                self.next_species += 1
                self.species.append(s)
            s.members.append(i)
        self.species = [s for s in self.species if s.members]
        for s in self.species:
            s.example = self.members[s.members[rng.integers(len(s.members))]]
            best = float(self.fitness[s.members].max())
            if best > s.best:
                s.best, s.improved = best, self.generation
        if len(self.species) != self.target:
            self.threshold_distance = max(0.3, self.threshold_distance + (0.3 if len(self.species) > self.target else -0.3))

    def _shares(self) -> List[Tuple[Species, int]]:
        """How many genomes of the next generation each species gets."""
        champion = int(np.argmax(self.fitness))
        alive = [s for s in self.species if self.generation - s.improved < self.stagnation or champion in s.members]
        low = self.fitness.min()
        worth = np.array([(self.fitness[s.members] - low).mean() for s in alive])
        if worth.sum() <= 0:
            worth = np.ones(len(alive))
        exact = worth / worth.sum() * self.size
        n = np.floor(exact).astype(int)
        n[np.argsort(n - exact, kind="stable")[:self.size - n.sum()]] += 1
        home = next(k for k, s in enumerate(alive) if champion in s.members)
        if n[home] == 0:                        # the best genome is never lost
            n[np.argmax(n)] -= 1
            n[home] = 1
        return [(s, int(c)) for s, c in zip(alive, n)]

    def create_next_generation(self):
        if not self.evaluated:
            raise RuntimeError("Trying to create a new generation before all individuals have been evaluated")
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        self._speciate(rng)
        champion, new = int(np.argmax(self.fitness)), []
        for s, count in self._shares():
            if not count:
                continue
            order = [s.members[k] for k in np.argsort(-self.fitness[s.members], kind="stable")]
            parents = order[:max(1, int(np.ceil(self.survival * len(order))))]
            if len(order) > 5 or order[0] == champion:
                new.append(self.members[order[0]].copy())
                count -= 1
            for _ in range(count):
                a, b = (parents[rng.integers(len(parents))] for _ in range(2))
                if a != b and rng.random() < self.crossover:
                    if self.fitness[b] > self.fitness[a]:
                        a, b = b, a
                    child = self._cross(self.members[a], self.members[b], rng)
                else:
                    child = self.members[a].copy()
                self._mutate(child, rng)
                new.append(child)
        self.species = [s for s in self.species if s.members]
        self.members = new
        self._next(self._encode(), rng)

    def describe(self):
        g = self.members[int(np.argmax(self.fitness))]
        return (f"Species: {len(self.species) or 1}\tBest has {len(g.hidden(self.history))} hidden neurons, "
                f"{sum(on for _, on in g.links.values())} connections")

    # ------------------------------------------------------------------ persistence
    def extra_state(self):
        return dict(shapes=self.shapes, threshold=self.threshold_distance, next_species=self.next_species,
                    net_of=self.history.net_of, splits=list(self.history.splits.items()),
                    species=[(s.number, s.best, s.improved) for s in self.species])

    def load_extra_state(self, extra):
        self._set_shapes([s if isinstance(s, int) else tuple(s) for s in extra["shapes"]])
        self.threshold_distance, self.next_species = extra["threshold"], extra["next_species"]
        self.history.net_of = extra["net_of"]
        self.history.splits = {k: v for k, v in extra["splits"]}
        self.species = [Species(n, None, best, improved) for n, best, improved in extra["species"]]

    @staticmethod
    def _table(genomes: List[NeatGenome]) -> np.ndarray:
        rows = [(k, i, w, on) for k, g in enumerate(genomes) for i, (w, on) in g.links.items()]
        return np.array(rows, dtype=float).reshape(-1, 4)

    def extra_arrays(self):
        examples = [s.example for s in self.species]
        plain = [g.plain for g in self.members + examples]
        return dict(neat_history=np.array(self.history.links, dtype=int).reshape(-1, 3), neat_links=self._table(self.members),
                    neat_examples=self._table(examples), neat_plain=np.stack(plain))

    def load_extra_arrays(self, d):
        for a, b, remembers in d["neat_history"]:
            self.history.link(int(a), int(b), bool(remembers))
        plain, size = d["neat_plain"], len(d["genomes"])

        def genomes(table, plain):
            out = [NeatGenome({}, p) for p in plain]
            for k, i, w, on in table:
                out[int(k)].links[int(i)] = [float(w), bool(on)]
            return out
        self.members = genomes(d["neat_links"], plain[:size])
        for s, g in zip(self.species, genomes(d["neat_examples"], plain[size:])):
            s.example = g
