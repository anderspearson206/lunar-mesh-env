"""Learned terminal value (lunar_mesh_env/value_fn.py) and its MPPIPlanner hook."""

import numpy as np

from lunar_mesh_env.mpc_planner import MPPIPlanner
from lunar_mesh_env.value_fn import NUM_FEATURES, ValueFunction, build_features, throughput_mbps


def _features(n=4, others=2):
    pos = np.array([[10.0 * i, 20.0] for i in range(n)])
    other = [np.array([50.0, 50.0]), np.array([200.0, 10.0])][:others]
    rss_peers = np.full((n, others), -70.0) if others else None
    return build_features(pos, np.array([100.0, 100.0]), np.array([0.0, 0.0]), other,
                          np.full(n, -60.0), rss_peers, buffer_fill=0.5, t_frac=0.2,
                          goals_done_frac=0.4, env_width=256.0, env_height=256.0)


def test_features_shape_and_ranges():
    f = _features()
    assert f.shape == (4, NUM_FEATURES)
    assert np.all(f >= 0.0) and np.all(f <= 1.0 + 1e-6)
    assert np.allclose(f[:, 2], 1.0)          # -60 dBm -> 54 Mbps -> 1.0
    assert np.allclose(f[:, 5], 1.0)          # both peers at -70 dBm are in range
    assert np.allclose(f[:, 6:], [0.5, 0.2, 0.4])


def test_features_without_peers():
    f = _features(others=0)
    assert np.all(f[:, 3] == 0.0) and np.all(f[:, 4] == 1.0) and np.all(f[:, 5] == 0.0)


def test_throughput_matches_planner_table():
    rss = np.linspace(-100, -50, 101)
    planner = MPPIPlanner.__new__(MPPIPlanner)
    assert np.array_equal(throughput_mbps(rss), MPPIPlanner._throughput_vectorized(planner, rss))


def test_value_function_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    vf = ValueFunction([rng.normal(size=(NUM_FEATURES, 8)), rng.normal(size=(8, 1))],
                       [rng.normal(size=8), rng.normal(size=1)],
                       np.zeros(NUM_FEATURES), np.ones(NUM_FEATURES))
    path = str(tmp_path / "vf.npz")
    vf.save(path)
    f = _features()
    assert np.allclose(ValueFunction.load(path)(f), vf(f))


class _ConstRadio:
    """Every link at -60 dBm; enough for _batch_radio_lookup/_lookup_signal."""
    def generate_map_batch(self, positions, *a, **k):
        return [np.full((256, 256), -60.0) for _ in positions]


def _plan_costs(value_fn, w_value):
    planner = MPPIPlanner(_ConstRadio(), np.zeros((256, 256)), horizon=3, num_samples=16,
                          w_energy=0.0, seed=0, value_fn=value_fn, w_value=w_value)
    planner.plan((50.0, 50.0), (150.0, 150.0), [(60.0, 60.0)], (0.0, 0.0),
                 self_buffer_fill=0.3, t_frac=0.1, goals_done_frac=0.0)
    return planner.last_rollout["costs"]


def test_planner_value_term_off_by_default_and_applied_when_on():
    base = _plan_costs(None, 0.0)
    vf_zero_weight = ValueFunction([np.ones((NUM_FEATURES, 1))], [np.zeros(1)],
                                   np.zeros(NUM_FEATURES), np.ones(NUM_FEATURES))
    assert np.array_equal(base, _plan_costs(vf_zero_weight, 0.0))
    # V = sum of features; the dist_goal feature differs across samples, so the
    # added term isn't a constant shift.
    on = _plan_costs(vf_zero_weight, 10.0)
    assert not np.allclose(on - base, (on - base)[0])
