import os

import numpy as np

from lunar_mesh_env.algorithms import hm_path, lookup_maps_path
from lunar_mesh_env.benchmark import resolve_scenario


def test_seed_sets_disjoint(config):
    assert not set(config["seeds"]["train"]) & set(config["seeds"]["eval"])


def test_map_sets(config):
    m = config["benchmark"]["maps"]
    assert not set(m["train"]) & set(m["test"])
    assert len(m["test"]) == 9 and len(m["train"]) == 26


def test_every_benchmark_map_has_data(config):
    for split in ("train", "test"):
        for name in config["benchmark"]["maps"][split]:
            assert os.path.exists(hm_path(name)), f"missing heightmap {name}"
            assert lookup_maps_path(name) is not None, f"missing lookup radio map {name}"


def test_scenario_resolution(config):
    sc = resolve_scenario(config, "test")
    assert len(sc["maps"]) == 9 and len(sc["seeds"]) == config["benchmark"]["seeds_per_map"]
    assert set(sc["seeds"]) <= set(config["seeds"]["eval"])
    smoke = resolve_scenario(config, "test", smoke=True)
    assert len(smoke["maps"]) == 2 and len(smoke["seeds"]) == 1 and smoke["steps"] == 30
    train = resolve_scenario(config, "train")
    assert set(train["seeds"]) <= set(config["seeds"]["train"])


def test_reset_seed_changes_layout(make_env, test_maps):
    env = make_env(test_maps[0], seed=211)

    def layout(seed):
        env.reset(seed=seed)
        a = env.agent_map["rover_0"]
        return (env.base_station.x, env.base_station.y, a.x, a.y, a.goal_x, a.goal_y)

    assert layout(211) == layout(211)
    assert layout(211) != layout(199)


def test_different_maps_differ(make_env, test_maps):
    a, b = make_env(test_maps[0], 211), make_env(test_maps[1], 211)
    assert not np.array_equal(a.heightmap, b.heightmap)
