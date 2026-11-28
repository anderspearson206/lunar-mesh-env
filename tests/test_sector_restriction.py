"""
CADRE-style sector restriction (LunarRoverMeshEnv's sector_restricted): each rover's
start position and every goal it's ever assigned stays within its own vertical map
strip, instead of the full map — see marl_env.py's _sector_bounds/agent_sectors.
"""

from lunar_mesh_env import LunarRoverMeshEnv
from lunar_mesh_env.algorithms import build_env


def test_sectors_partition_the_map_width(radio_models, test_maps):
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 3,
                    seed=19, routing="epidemic", ttl=100, steps=30, sector_restricted=True)
    bounds = [env._sector_bounds(aid) for aid in env.possible_agents]
    xs = [b[0] for b in bounds] + [bounds[-1][1]]
    assert xs == sorted(xs), "sectors must be laid out left-to-right with no gaps/overlaps"
    assert xs[0] == 0.0 and xs[-1] == env.width
    for x0, x1, y0, y1 in bounds:
        assert y0 == 0.0 and y1 == env.height, "sectors span the full height"


def test_sector_restricted_off_gives_full_map_bounds(radio_models, test_maps):
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 3,
                    seed=19, routing="epidemic", ttl=100, steps=30, sector_restricted=False)
    for aid in env.possible_agents:
        assert env._sector_bounds(aid) == (0.0, env.width, 0.0, env.height)


def test_sector_restriction_confines_start_and_goals_over_an_episode(radio_models, test_maps):
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 3,
                    seed=19, routing="epidemic", ttl=100, steps=60, sector_restricted=True)
    env.reset(seed=19)
    for aid in env.agents:
        a = env.agent_map[aid]
        x0, x1, _, _ = env._sector_bounds(aid)
        assert x0 <= a.x <= x1 and x0 <= a.goal_x <= x1

    from lunar_mesh_env.algorithms import make_astar_action_fn
    action_fn = make_astar_action_fn({"algorithm": "8dir", "radio_weight": 0.0})
    for _ in range(60):
        actions = {aid: action_fn(env, aid) for aid in env.agents}
        env.step(actions)
        for aid in env.agents:
            a = env.agent_map[aid]
            x0, x1, _, _ = env._sector_bounds(aid)
            assert x0 - 1e-6 <= a.x <= x1 + 1e-6, f"{aid} left its sector"
            assert x0 - 1e-6 <= a.goal_x <= x1 + 1e-6, f"{aid} assigned a goal outside its sector"


def test_agent_sectors_override_bypasses_auto_strips(radio_models, test_maps):
    """An explicit agent_sectors dict (e.g. 'confine rover_0 to a named crater
    region') must be used as-is, not the equal-vertical-strip auto-computation."""
    custom = {"rover_0": (0.0, 50.0, 0.0, 50.0), "rover_1": (200.0, 256.0, 200.0, 256.0)}
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 2,
                    seed=19, routing="epidemic", ttl=100, steps=30, agent_sectors=custom)
    assert env._sector_bounds("rover_0") == custom["rover_0"]
    assert env._sector_bounds("rover_1") == custom["rover_1"]
    env.reset(seed=19)
    a0 = env.agent_map["rover_0"]
    assert 0.0 <= a0.x <= 50.0 and 0.0 <= a0.goal_x <= 50.0


def test_bs_pos_override(radio_models, test_maps):
    env = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 2,
                    seed=19, routing="epidemic", ttl=100, steps=30, bs_pos=(12.0, 34.0))
    env.reset(seed=19)
    assert (env.base_station.x, env.base_station.y) == (12.0, 34.0)


def test_burst_probability_override(radio_models, test_maps):
    env_off = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 2,
                        seed=19, routing="epidemic", ttl=100, steps=30, burst_probability=0.0)
    env_on = build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 2,
                       seed=19, routing="epidemic", ttl=100, steps=30, burst_probability=1.0)
    assert env_off.BURST_PROBABILITY == 0.0
    assert env_on.BURST_PROBABILITY == 1.0
