import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from lunar_mesh_env.algorithms import (  # noqa: E402
    build_env, build_radio_model, hm_path, load_config, lookup_maps_path, DEFAULT_ASTAR_CFG,
)
from lunar_mesh_env import LunarRoverMeshEnv  # noqa: E402

STEPS = 30


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def test_maps(config):
    return config["benchmark"]["maps"]["test"]


@pytest.fixture(scope="session")
def radio_models(test_maps):
    """Lazy per-map radio models (mmapped lookup files are opened on first use)."""
    cache = {}

    def get(map_name):
        if lookup_maps_path(map_name) is None:
            pytest.skip(f"no precomputed radio map for {map_name}")
        if map_name not in cache:
            cache[map_name] = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        return cache[map_name]

    return get


@pytest.fixture
def make_env(radio_models, config):
    def make(map_name, seed, steps=STEPS):
        return build_env(map_name, radio_models(map_name), LunarRoverMeshEnv, 2, seed=seed,
                         routing="epidemic", ttl=100, steps=steps)
    return make


@pytest.fixture(scope="session")
def astar_cfg(config):
    return {**DEFAULT_ASTAR_CFG, **config.get("astar", {})}
