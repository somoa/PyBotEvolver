"""The fast paths of the kernels skip work, so they must give what the full calculation gives."""
import numpy as np
import pytest

from pybotevolver import load_config, make_simulator
from pybotevolver.config import Args
from pybotevolver.controllers.networks import CTRNNMultilayer
from pybotevolver.sim import kernels, sensors, thymio
from pybotevolver.sim.geometry import norm, pairwise_distances, wrap_pi
from pybotevolver.sim.world import World


def angle_test(rpos, rori, angles, reach, half, tpos):
    """Cone readings straight from the definition, with angles."""
    d = tpos[:, None, :, :] - rpos[:, :, None, :]
    dist = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)[:, :, None]
    diff = wrap_pi(rori[..., None, None] + angles[:, None] - np.arctan2(d[..., 1], d[..., 0])[:, :, None])
    return np.where((dist < reach) & (diff < half) & (diff > -half), (reach - dist) / reach, 0.0).max(-1)


@pytest.mark.parametrize("half", [0.0, 1e-9, np.pi / 4, np.pi / 2, 3.0, np.pi, 4.0])
def test_cones_match_the_angles_even_on_their_edges(half):
    rng = np.random.default_rng(0)
    E, N, T = 40, 4, 6
    angles = np.arange(4) * (np.pi / 2)
    rpos = rng.integers(-2, 3, (E, N, 2)).astype(float)         # many targets exactly at 0, 45, 90... degrees
    tpos = rng.integers(-2, 3, (E, T, 2)).astype(float)
    rori = rng.integers(-4, 4, (E, N)) * (np.pi / 4)
    rori[E // 2:] = rng.uniform(-np.pi, np.pi, (E - E // 2, N))
    full = np.full(E, 2.5)
    got = kernels.light_max(rpos, rori, np.ones((E, N), bool), angles, full, full, np.full(E, half), tpos,
                            np.ones((E, T), bool))
    assert np.array_equal(got, angle_test(rpos, rori, angles, 2.5, half, tpos))


@pytest.mark.skipif(sensors.wall_rays_nb is None, reason="compares the compiled kernel with NumPy")
def test_wall_rays_match_numpy(monkeypatch):
    sim = make_simulator(load_config("examples/walls.conf"), seed=range(20))
    w = sim.world
    rng = np.random.default_rng(1)
    w.robot_pos[:] = rng.uniform(-0.6, 0.6, w.robot_pos.shape) * (w.width, w.height)
    w.robot_ori[:] = rng.uniform(-np.pi, np.pi, w.robot_ori.shape)
    s = next(s for s in sim.robot.sensors if isinstance(s, sensors.WallRaySensor))
    s.update()
    fast = s.readings
    monkeypatch.setattr(sensors, "wall_rays_nb", None)
    s.update()
    assert fast.any() and not fast.all()
    assert np.allclose(fast, s.readings, atol=1e-12)


def test_proximity_sees_everything_within_reach():
    """Against the same rays cast at every body."""
    sim = make_simulator(load_config("examples/thymio.conf", "--robots +num_robots=6"), seed=range(30))
    w = sim.world
    rng = np.random.default_rng(2)
    w.robot_pos[:] = rng.uniform(-0.3, 0.3, w.robot_pos.shape)
    w.robot_ori[:] = rng.uniform(-np.pi, np.pi, w.robot_ori.shape)
    s = next(s for s in sim.robot.sensors if isinstance(s, thymio.ThymioProximitySensor))
    s.update()
    assert s.readings.any() and not s.readings.all()
    for e, n, k in np.ndindex(5, w.num_robots, len(s.angles)):
        o = w.robot_ori[e, n]
        x = w.robot_pos[e, n, 0] + np.cos(o) * s.PLACES[k, 0] - np.sin(o) * s.PLACES[k, 1]
        y = w.robot_pos[e, n, 1] + np.sin(o) * s.PLACES[k, 0] + np.cos(o) * s.PLACES[k, 1]
        best = s.range[e]
        for q in range(s.rays):
            a = o + s.angles[k] + s.opening[e] * (q / (s.rays - 1) - 0.5)
            ray = (x, y, np.cos(a), np.sin(a))
            for j in range(w.num_robots):
                if j != n:
                    best = min(best, thymio._ray_disc(*ray, *w.robot_pos[e, j], w.robot_radius))
            for p in np.flatnonzero(w.prey_enabled[e]):
                best = min(best, thymio._ray_disc(*ray, *w.prey_pos[e, p], w.prey_radius))
            for cx, cy, a_, b_ in w.walls[e]:
                best = min(best, thymio._ray_box(*ray, cx - a_ / 2, cx + a_ / 2, cy - b_ / 2, cy + b_ / 2))
        assert s.readings[e, n, k] == pytest.approx((s.range[e] - best) / s.range[e], abs=1e-12)


def test_ctrnn_starts_again_after_a_reset_and_new_weights():
    net = CTRNNMultilayer(3, 2, Args())
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((2, 4, net.genome_length))
    x = rng.random((4, 2, 3))

    def run(weights):
        net.set_weights(weights, 2)
        return np.stack([net.propagate(x).copy() for _ in range(5)])
    first = run(a)
    assert not np.allclose(run(b), first)
    assert np.array_equal(run(a), first)
    net.reset()
    assert np.array_equal(net.propagate(x), first[0])


def test_worlds_with_the_same_seed_draw_the_same_numbers():
    w = World(5, [7, 3, 7, 2 ** 62, 3])
    first, second = w.per_world_uniform((2, 3)), w.per_world_uniform(())
    for e, seed in enumerate([7, 3, 7, 2 ** 62, 3]):
        rng = np.random.default_rng(seed)
        assert np.array_equal(first[e], rng.random((2, 3))) and second[e] == rng.random()
    assert w.setup_rngs()[0] is w.setup_rngs()[2]


def test_3d_obstacles_keep_apart():
    w = make_simulator(load_config("examples/navigation3d.conf"), seed=[1, 2, 1, 4]).world
    o = w.obstacles
    real = o[..., 0] < 100
    d = np.linalg.norm(o[:, :, None, :3] - o[:, None, :, :3], axis=-1)
    gap = d - o[:, :, None, 3] - o[:, None, :, 3]
    pairs = real[:, :, None] & real[:, None] & ~np.eye(o.shape[1], dtype=bool)
    assert pairs.any() and (gap[pairs] > 0).all()
    assert np.array_equal(o[0], o[2]) and not np.array_equal(o[0], o[1])


@pytest.mark.parametrize("java", [False, True])
def test_pairwise_distances(java):
    a, b = np.random.default_rng(4).random((2, 3, 5, 2))
    assert np.array_equal(pairwise_distances(a, b[:, :4], java), norm(a[:, :, None] - b[:, None, :4], java))
