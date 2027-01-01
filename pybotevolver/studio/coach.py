"""Helps someone who programs a robot, without writing the program for them.

After a cell with a program has run, :func:`review` puts its robot in a few situations ("the light is on its left") and
tells what it did. Where that does not serve the goal, the page offers help in steps: a question to think about, then a
hint, then a pattern of code whose blanks ``___`` have to be filled in. No step gives the solution.
"""
from __future__ import annotations

import contextlib
import io
import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import lab, links

TICKS = 10                       # steps of a situation


def pattern(text: str) -> str:
    return text.strip("\n")


class Robot:
    """The real robot of an experiment, with made-up readings."""

    def __init__(self, experiment):
        from ..experiment import make_simulator
        self.sim = make_simulator(experiment, seed=1)
        self.c = self.sim.controller
        self.senses = [lab.FRIENDLY.get(type(i.sensor).__name__, type(i.sensor).__name__) for i in self.c.inputs]
        self.read = set()
        find = self.c.find

        def noted(name):
            k = find(name)
            self.read.add(self.senses[k])
            return k
        self.c.find = noted

    def readings(self, seen: Dict[str, Any]) -> List[np.ndarray]:
        """``seen`` maps a sensor to a list of values, to (angle in degrees, strength),
        or to a list of those."""
        w, out = self.sim.world, []
        for name, i, angles in zip(self.senses, self.c.inputs, self.c.angles):
            v = np.zeros((w.num_envs, w.num_robots, i.values().shape[-1]))
            x = seen.get(name)
            several = [x] if isinstance(x, tuple) else x if isinstance(x, list) and x and isinstance(x[0], tuple) else None
            if several and angles:
                v[:] = [max(round(max(0.0, math.cos(math.radians(a - at))) ** 2 * much, 6) for at, much in several) for a in angles]
            elif isinstance(x, list):
                v[:] = (x + [0] * v.shape[-1])[:v.shape[-1]]
            out.append(v)
        return out

    def drive(self, *moments: Dict[str, Any], ticks: int = TICKS) -> List[Dict[str, float]]:
        """What the program does in one situation after another, and at the end of each."""
        w, memory, out = self.sim.world, {}, []
        w.time = 0
        for seen in moments:
            self.c.values = self.readings(seen)
            for _ in range(ticks):
                w.time += 1
                told = self.c.still.copy()
                self.c.program(lab.Me(self.c, 0, 0, told, memory))
                out.append(self._move(told))
        return out

    def _move(self, told) -> Dict[str, float]:
        at = {lab.ACTUATORS.get(k, k): told[a:b] for k, (a, b) in self.c.slots.items()}
        m = dict(ahead=0.0, turn=0.0, pick=float(at["pick"][0]) if "pick" in at else 0.0, raw=tuple(told.tolist()))
        if "wheels" in at:
            left, right = 2 * at["wheels"] - 1
            m.update(ahead=(left + right) / 2, turn=(right - left) / 2)
        elif "motors" in at:                          # the left motor of a Kilobot turns it right
            left, right = at["motors"]
            m.update(ahead=(left + right) / 2, turn=(right - left) / 2)
        elif "fly" in at:
            m.update(ahead=2 * at["fly"][0] - 1, turn=2 * at["fly"][1] - 1, climb=2 * at["fly"][2] - 1)
        return m


def said(m: Dict[str, float]) -> str:
    """A movement in words."""
    ahead, turn = m["ahead"], m["turn"]
    if abs(turn) > 0.05:
        side = "left" if turn > 0 else "right"
        if ahead > 1.5 * abs(turn):
            return f"drives on in a curve to the {side}"
        return f"turns {side}"
    if abs(m.get("climb", 0)) > 0.05 and abs(ahead) <= 0.05:
        return "climbs" if m["climb"] > 0 else "sinks"
    return "drives straight on" if ahead > 0.05 else "drives backwards" if ahead < -0.05 else "stands still"


moves = lambda m: abs(m["ahead"]) > 0.05 or abs(m["turn"]) > 0.05 or abs(m.get("climb", 0)) > 0.05
goes_on = lambda m: m["ahead"] > 0.1 and abs(m["turn"]) < 0.5 * m["ahead"]
to_left = lambda m: m["turn"] > 0.05
to_right = lambda m: m["turn"] < -0.05
stops_or_turns = lambda m: m["ahead"] < 0.1 or abs(m["turn"]) > 0.1


def check(id, title, situation, want, seen, test, ask, hint, code, reads=None, wanted="turn") -> Dict[str, Any]:
    """``seen`` is a list of moments. ``test`` gets the movement at the end, or all of them if it is a function of a list."""
    return dict(id=id, title=title, situation=situation, want=want, seen=seen, test=test, ask=ask, hint=hint, pattern=pattern(code),
                reads=reads, wanted=wanted)


def reading(sensor: str, noun: str, var: Optional[str] = None) -> Dict[str, Any]:
    return check("read-" + sensor, f"Ask where {noun} is", "", f"reads the sensor “{sensor}”", [], None,
                 f"How could the robot know where {noun} is?",
                 f"me.sense gives what a sensor reads. The robot has one called “{sensor}”. Keep the answer in a variable, at the "
                 "start of your function.", f'{var or sensor} = me.sense("{sensor}")', reads=sensor)


def steering(sensor: str, noun: str, go: str, also: Optional[Dict[str, Any]] = None, var: Optional[str] = None, tag: str = "",
             when: str = "") -> List[Dict[str, Any]]:
    """Checks for going towards something. ``also`` is what the other sensors read."""
    var, also = var or sensor, also or {}
    see = lambda angle, much=0.6: [{**also, sensor: (angle, much)}]
    wheels = go == "wheels"
    how = ("Think of each wheel. When the right wheel is faster than the left one, the robot turns left."
           if wheels else "The second number of me.fly turns the robot: above 0 it turns left, below 0 right.")
    blank = "me.wheels(___, ___)" if wheels else "me.fly(___, ___, 0)"
    return [
        check(tag + "ahead", f"Go when {noun} is in front{when}", f"{noun} is straight ahead", "drives on", see(0), goes_on,
              f"{noun[0].upper() + noun[1:]} is right in front of the robot. What should it do?",
              f"{var}.strongest is the largest of all directions. When does {var}.front equal it?",
              f"if {var}.front == {var}.strongest:\n    {blank}"),
        check(tag + "left", f"Turn left when {noun} is on the left{when}", f"{noun} is on its left", "turns left", see(90), to_left,
              f"{noun[0].upper() + noun[1:]} is on the left of the robot. Which way should it turn, and what makes it turn?", how,
              f"if {var}.front == {var}.strongest:\n    {blank}\nelif {var}.left > {var}.right:\n    {blank}"),
        check(tag + "right", f"Turn right when {noun} is on the right{when}", f"{noun} is on its right", "turns right", see(-90), to_right,
              "What is different from the other side?", how + " An elif goes right under the if or elif before it.", f"elif {var}.right > ___:\n    {blank}"),
        check(tag + "behind", f"Turn round when {noun} is behind{when}", f"{noun} is behind it", "turns round", see(180),
              lambda m: to_left(m) or to_right(m), f"{noun[0].upper() + noun[1:]} is behind the robot. Does it matter which way it turns?",
              f"When {noun} is exactly behind, {var}.left and {var}.right are both 0. Look at {var}.back.",
              f"elif {var}.back == {var}.strongest:\n    {blank}"),
    ]


def two(sensor: str, noun: str, var: str, go: str, also: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    blank = "me.wheels(___, ___)" if go == "wheels" else "me.fly(___, ___, 0)"
    return check("two", f"Stay with the closest {noun}", f"the closest {noun} is straight ahead and another is further away on its left", "drives on",
                 [{**(also or {}), sensor: [(0, 0.7), (90, 0.3)]}], goes_on, "The robot sees two at once. Does it make up its mind?",
                 "Several ifs in a row can each change the wheels, and the last one wins. After an if, an elif is only looked at when the if "
                 "was not true.", f"if {var}.front == {var}.strongest:\n    {blank}\nelif {var}.left > {var}.right:\n    {blank}\nelse:\n    {blank}")


def searching(noun: str, var: str, go: str) -> Dict[str, Any]:
    return check("search", f"Look around when {noun} is out of sight", f"it cannot see {noun}", "moves", [{}], moves,
                 f"The robot sees no sign of {noun}. If it stands still, will it ever find it?",
                 f"{var}.strongest is 0 when nothing is in sight. A wide curve or a random walk covers a lot of ground.",
                 f"if {var}.strongest == 0:\n    " + ("me.wheels(___, ___)" if go == "wheels" else "me.fly(___, ___, 0)"))


def _light(has, go):
    return [reading("light", "the light"), searching("the light", "light", go), *steering("light", "the light", go)]


def _target(has, go):
    return [reading("nest", "the target", "target"), searching("the target", "target", go), *steering("nest", "the target", go, var="target")]


def _gather(has, go):
    return [reading("robots", "another robot", "others"), searching("another robot", "others", go),
            *steering("robots", "another robot", go, var="others")[:3], two("robots", "robot", "others", go)]


def _spread(has, go):
    left, right = ({"robots": (a, 0.6)} for a in (90, -90))
    blank = "me.wheels(___, ___)" if go == "wheels" else "me.fly(___, ___, 0)"
    return [reading("robots", "another robot", "others"),
            check("front", "Do not drive into others", "another robot is straight ahead", "turns or stops", [{"robots": (0, 0.8)}], stops_or_turns,
                  "The robots should share out the floor. What if one of them is right in front?",
                  "others.front is large when a robot is close in front.", f"if others.front > ___:\n    {blank}"),
            check("left", "Turn away from a robot on the left", "another robot is on its left", "turns right", [left], to_right,
                  "Another robot is on the left. Which way leads to empty floor?",
                  "It is like driving towards something, with the sides swapped.", f"if others.left > others.right:\n    {blank}"),
            check("right", "Turn away from a robot on the right", "another robot is on its right", "turns left", [right], to_left,
                  "What is different from the other side?", "Use others.right as you used others.left.", f"if others.right > ___:\n    {blank}"),
            check("away", "Drive off once the others are behind", "another robot is behind it", "drives on", [{"robots": (180, 0.6)}], lambda m: m["ahead"] > 0.1,
                  "The robot has turned away. What now, if it wants more room?",
                  "others.back is large when a robot is close behind.", f"if others.back > max(others.front, others.left, others.right):\n    {blank}")]


def _avoid(has, go):
    s = "infrared" if "infrared" in has else "walls"
    blank = "me.wheels(___, ___)" if go == "wheels" else "me.fly(___, ___, 0)"
    return [reading(s, "a wall", "near"),
            check("free", "Drive on when the way is free", "nothing is near", "drives on", [{}], lambda m: m["ahead"] > 0.1,
                  "Nothing is in the way. How does the robot get to see new places?", "Give it a speed at the start of the function. "
                  "What comes later in the function can change it.", blank),
            check("front", "Do not drive into things", "a wall is straight ahead", "turns or stops", [{s: (0, 0.8)}], stops_or_turns,
                  "A wall is right in front. How does the robot notice, and what should it do?",
                  "near.front goes from 0, nothing there, to 1, very close. Choose from which number on it is too close.",
                  f"if near.front > ___:\n    {blank}"),
            check("left", "Keep away from a wall on the left", "a wall is on its left", "does not turn left", [{s: (90, 0.8)}],
                  lambda m: not to_left(m), "The wall is on the left. Which way must the robot not turn?",
                  "Compare near.left with near.right before you choose a side.", f"if near.left > near.right:\n    {blank}"),
            check("right", "Keep away from a wall on the right", "a wall is on its right", "does not turn right", [{s: (-90, 0.8)}],
                  lambda m: not to_right(m), "What is different from the other side?", "Compare near.left with near.right.",
                  f"if near.right > ___:\n    {blank}")]


def _forage(has, go):
    empty, full = {"carrying": [0]}, {"carrying": [1]}
    choose = check("choose", "Decide where to go", "", "reads whether it carries food", [], None,
                   "The robot wants to go to the food, and then to the nest. How does it know which of the two it wants now?",
                   "me.sense(\"carrying\")[0] is 1 while the robot holds food. Choose the target first, and then steer towards it.",
                   'carrying = me.sense("carrying")[0]\ntarget = nest if carrying else ___', reads="carrying")
    food = steering("food", "the food", go, also=empty, var="target")
    home = steering("nest", "the nest", go, also=full, var="target", tag="home-", when=", with food")
    if go == "wheels":
        for c in home:
            c["hint"] = "If you choose a target before you steer, the same lines work for the food and for the nest. " + c["hint"]
    return [reading("food", "the food"), reading("nest", "the nest"), choose,
            check("search", "Look around when no food is in sight", "it sees no food", "moves", [{**empty, "nest": (0, 0.6)}, empty], moves,
                  "No food is in sight. If the robot stands still, will it ever find some?",
                  "target.strongest is 0 when nothing is in sight.",
                  "if target.strongest == 0:\n    " + ("me.wheels(___, ___)" if go == "wheels" else "me.fly(___, ___, 0)")), *food, two("food", "food", "target", go, empty),
            check("pick", "Pick up food", "food is within reach", "picks it up", [{**empty, "food": (0, 0.97)}], lambda m: m["pick"] > 0.5,
                  "The robot reaches a piece of food. What must it do to take it along?",
                  "me.pick(True) picks up food within reach. It does nothing when there is none.", "me.pick(___)", wanted="pick"),
            *home[:3],
            check("hold", "Hold on to it", "it carries food and is far from the nest", "holds on", [{**full, "nest": (0, 0.4)}],
                  lambda m: m["pick"] > 0.5, "The nest is still far away. What happens if the robot lets go now?",
                  "me.pick has to stay True in every step, or the food falls.", "me.pick(___)", wanted="pick"),
            check("drop", "Let go in the nest", "it carries food and is in the nest", "lets go", [{**full, "nest": (0, 0.99)}],
                  lambda m: m["pick"] < 0.5, "The robot is in the nest. How does it know, and what now?",
                  "nest.strongest gets close to 1 when the robot is in the middle of the nest.",
                  "if carrying and nest.strongest > ___:\n    me.pick(___)", wanted="pick")]


def _kilobot(has, go):
    bright, dark = {"KilobotLightSensor": [0.5, 0.1]}, {"KilobotLightSensor": [0.4, -0.1]}
    return [check("read", "Ask how bright it is", "", "reads the light sensor", [], None, "How could the robot know that it goes the right way?",
                  "Its light sensor gives two numbers: how bright it is, and how much brighter it got since a moment ago.",
                  'brightness, brighter = me.sense("KilobotLightSensor")', reads="KilobotLightSensor"),
            check("go", "Keep moving when it gets brighter", "it gets brighter", "moves", [bright], moves, "Things go well. What should the robot do?",
                  "me.motors(left, right) takes numbers from 0 to 1. With only one of them on, it swings to one side.", "me.motors(___, ___)"),
            check("change", "Do something else when it gets darker", "it gets darker", "changes its movement", [bright] * 5 + [dark] * 5,
                  lambda ms: any(m["raw"] != ms[len(ms) // 2 - 1]["raw"] for m in ms[len(ms) // 2:]),
                  "It gets darker. Is the robot still going the right way?",
                  "It cannot tell directions, so it has to try the other side. me.memory keeps which side it is on, and when it changed, "
                  "because a new side needs some seconds to show whether it is better.",
                  'if brighter < 0 and me.time - me.memory.get("changed", 0) > ___:\n    me.memory["side"] = 1 - me.memory.get("side", 0)\n'
                  '    me.memory["changed"] = me.time\nif me.memory.get("side", 0):\n    me.motors(___, ___)')]


# id, name, what the robots must have (see lab.abilities), the checks
GOALS: List[Any] = [
    ("forage", "Bring food to the nest", ["food", "nest", "carrying", "pick", "wheels"], _forage),
    ("light", "Drive to the light", ["light"], _light),
    ("target", "Fly to the target", ["nest", "fly", "!food"], _target),
    ("climb", "Find the light without directions", ["KilobotLightSensor", "motors"], _kilobot),
    ("gather", "Gather with the others", ["robots"], _gather),
    ("spread", "Spread out", ["robots"], _spread),
    ("avoid", "Drive around, avoid walls", ["infrared|walls"], _avoid),
]


def goals(has: List[str]) -> List[Dict[str, str]]:
    from .tools import fits
    can = [g for g in GOALS if fits(g[2], has) and (g[0] == "climb" or "wheels" in has or "fly" in has)]
    return [dict(id=i, name=name) for i, name, *_ in can]


def usual(experiment, can: List[Dict[str, str]], read=()) -> Optional[str]:
    """The goal to start with: what the experiment gives points for, or what the program looks at."""
    ids = [g["id"] for g in can]
    score = experiment.get("--evaluation")
    by_score = {"AggregationEvaluationFunction": "gather", "CoverageEvaluationFunction": "spread"}.get(score.classname() if score is not None else "")
    if by_score in ids:
        return by_score
    if "avoid" in ids and read and set(read) <= {"infrared", "walls"}:
        return "avoid"
    return ids[0] if ids else None


def review(function: str, experiment, goal: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """What the page shows under the cell of a program. ``experiment`` is what ``by_hand`` returned."""
    robot = Robot(experiment)
    has = lab.abilities(experiment)
    can = goals(has)
    quiet = contextlib.redirect_stdout(io.StringIO())
    if goal not in [g["id"] for g in can]:
        with quiet, contextlib.suppress(Exception):
            robot.drive({}, {}, ticks=2)
        goal = usual(experiment, can, robot.read)
    if goal is None:
        return None
    go = "fly" if "fly" in has else "wheels"
    make: Callable = next(g[3] for g in GOALS if g[0] == goal)
    checks, out = make(has, go), []
    results = []
    for c in checks:
        got, ok, wrong = "", False, False
        if c["seen"]:
            try:
                with quiet:
                    all_moves = robot.drive(*c["seen"])
                last = all_moves[-1]
                ok = bool(c["test"](all_moves if c["id"] == "change" else last))
                got = said(last) if c["wanted"] == "turn" else "holds on" if last["pick"] > 0.5 else "lets go"
                if c["id"] == "change" and not ok:
                    got = "goes on as before"
            except Exception as e:                   # the cell itself has run, but not every situation comes up in a trial
                got, wrong = f"{type(e).__name__}: {e}"[:200], True
        results.append((c, ok, got, wrong))
    for c, ok, got, wrong in results:
        if c["reads"]:
            ok = c["reads"] in robot.read
        out.append(dict({k: c[k] for k in ("id", "title", "situation", "want", "ask", "hint", "pattern")}, ok=ok, got=got, wrong=wrong))
    return dict(function=function, goal=goal, goals=can, checks=out)


def of_cell(space: Dict[str, Any], code: str, goal: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The review of the last program that a cell has made, if it has made one."""
    import ast
    from ..config import Config
    from .kernel import shell_lines
    names = {p["name"] for p in links.programs(ast.parse(shell_lines(code))) if p["kind"] == "robot"}
    for name, value in reversed(list(space.items())):
        if names and isinstance(value, Config) and not name.startswith("_"):
            ctrl = value.get("--controllers")
            if ctrl is not None and ctrl.classname() == "ProgramController":
                program = lab.PROGRAMS[ctrl.int("program")]
                f = getattr(program, "__name__", "")
                if f in names and space.get(f) is program:
                    return review(f, value, goal)
    return None


def idea(kind, title, ask, code, needs=()) -> Dict[str, Any]:
    return dict(kind=kind, title=title, ask=ask, pattern=pattern(code), needs=list(needs))


# For someone who has a working function and wants to go on. The page shows those that fit the experiment
IDEAS = [
    idea("robot", "Keep out of each other's way", "What happens when many robots arrive at the same place? Watch them, and decide how close is too close.",
         'others = me.sense("robots")\nif others.front > ___:\n    me.wheels(___, ___)', ["robots", "wheels"]),
    idea("robot", "Drive smoothly", "Does the robot stop to turn? Let the difference between the wheels depend on how far to the side its target is.",
         "turn = light.left - light.right\nme.wheels(1 - ___, 1 + ___)", ["light", "wheels"]),
    idea("robot", "Remember something", "What does the robot forget the moment it stops seeing it? me.memory keeps it.",
         'if light.strongest > 0:\n    me.memory["side"] = ___\nelse:\n    side = me.memory.get("side", 0)', ["light", "wheels"]),
    idea("robot", "Give robots different jobs", "Must every robot do the same? me.number tells them apart.",
         "if me.number == 0:\n    ___\nelse:\n    ___"),
    idea("score", "Points for being near the light", "Should a robot get points only at the light, or already on the way? What does evolution learn from each?",
         "distance = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)\npoints += ___ * (1 - distance / world.width)", ["a light"]),
    idea("score", "Points for staying together", "What is the easiest way to cheat? Would robots that never move get these points?",
         "middle = world.robot_pos.mean(axis=1, keepdims=True)\nfrom_middle = np.linalg.norm(world.robot_pos - middle, axis=-1)\npoints += ___ * (1 - from_middle / world.width)"),
    idea("score", "Lose points for touching", "How many points is a bump worth? Too many, and the robots learn to stand still.", "points -= ___ * world.collided"),
    idea("score", "Points for moving", "Is a robot that spins on the spot moving? What should count?",
         "speed = world.wheel.mean(axis=-1)       # of both wheels together\npoints += ___ * speed", ["wheels"]),
    idea("score", "Points for carrying food", "Is carrying food good, or only bringing it home? What would the robots do with it?",
         "points += ___ * (world.carrying >= 0)", ["some food"]),
]
