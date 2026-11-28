import pytest

from lunar_mesh_env.algorithms import make_astar_action_fn, make_mpc_action_fn
from lunar_mesh_env.benchmark import TIMING_COLUMNS, run_episode


def _row(make_env, map_name, seed, action_fn):
    m = run_episode(make_env(map_name, seed), action_fn, 30, seed)
    return {k: v for k, v in m.items() if k not in TIMING_COLUMNS}


def _same(a, b):
    return repr(a) == repr(b)   # NaN-safe equality


@pytest.mark.parametrize("map_idx", [0, 1])
def test_astar_deterministic(make_env, test_maps, astar_cfg, map_idx):
    m = test_maps[map_idx]
    a = _row(make_env, m, 211, make_astar_action_fn(astar_cfg))
    b = _row(make_env, m, 211, make_astar_action_fn(astar_cfg))
    assert _same(a, b)


def test_mpc_deterministic(make_env, test_maps, config):
    m = test_maps[0]
    a = _row(make_env, m, 211, make_mpc_action_fn(config["mpc"]))
    b = _row(make_env, m, 211, make_mpc_action_fn(config["mpc"]))
    assert _same(a, b)


def test_seed_or_map_changes_result(make_env, test_maps, astar_cfg):
    base = _row(make_env, test_maps[0], 211, make_astar_action_fn(astar_cfg))
    other_seed = _row(make_env, test_maps[0], 199, make_astar_action_fn(astar_cfg))
    other_map = _row(make_env, test_maps[1], 211, make_astar_action_fn(astar_cfg))
    assert not _same(base, other_seed)
    assert not _same(base, other_map)
