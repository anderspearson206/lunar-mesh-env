import numpy as np

from lunar_mesh_env.algorithms import make_mpc_action_fn
from lunar_mesh_env.mpc_planner import MPPIPlanner


def test_mpc_action_valid(make_env, test_maps, config):
    env = make_env(test_maps[0], 211)
    env.reset(seed=211)
    fn = make_mpc_action_fn(config["mpc"])
    for aid in env.agents:
        act = fn(env, aid)
        assert 0 <= act[0] <= 8
        assert len(act) == len(env.possible_agents) + 1 + 1


def test_lookup_radio_maps_nonempty(make_env, test_maps, config):
    """Regression: the planner once read radio_model.cache, which the lookup model
    never fills, so it silently got zero radio maps."""
    env = make_env(test_maps[0], 211)
    env.reset(seed=211)
    kwargs = {k: v for k, v in config["mpc"].items()
             if k not in ("use_agent_energy", "comm_info_checkpoint", "use_lozano_routing")}
    planner = MPPIPlanner(radio_model=env.radio_model, heightmap=env.heightmap, env_width=env.width,
                          env_height=env.height, max_dist_per_step=env.MAX_DIST_PER_STEP,
                          max_incline=env.MAX_INCLINE_PER_STEP, min_dbm=env.MIN_DBM_THRESHOLD,
                          seed=0, **kwargs)
    a = env.agent_map["rover_0"]
    start = np.array([a.x, a.y])
    positions = np.stack([np.stack([start + k * np.array([3.0, 0.0]) for k in range(6)])] * 4)
    maps = planner._batch_radio_lookup(positions)
    assert len(maps) > 0
    for rm in maps.values():
        assert rm.shape == (256, 256) and np.isfinite(rm).all() and rm.max() > rm.min()


def test_get_debug_returns_and_clears(make_env, test_maps, config):
    env = make_env(test_maps[0], 211)
    env.reset(seed=211)
    fn = make_mpc_action_fn(config["mpc"])
    for aid in env.agents:
        fn(env, aid)
    first = fn.get_debug()
    assert set(first) == set(env.agents)
    assert fn.get_debug() == {}
