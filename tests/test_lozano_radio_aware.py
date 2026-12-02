"""
Golden-trace regression test for the Lozano env restructure (see
lunar_mesh_env/marl_env_lozano_common.py once it exists), plus shape/content
checks for the paper-faithful (`radio_aware=False`) observation.

The golden trace is captured once, against the pre-restructure code (the
LunarRoverMeshLozanoEnv/LunarRoverMeshLozanoRLNavEnv implementations with the
duplicated `_handle_communication_step`/`_get_non_self_nodes`, before they're
collapsed onto `_LozanoSingleEdgeCommMixin`), and saved under
tests/fixtures/. Every run thereafter compares fresh output against that
saved trace — an exact match proves the restructure didn't change observed
behavior for `radio_aware=True` (the only mode that existed before this
change, and the one all of this session's trained checkpoints depend on).
"""

import json
import os
import random

import numpy as np
import pytest

from lunar_mesh_env.algorithms import build_radio_model, hm_path, lookup_maps_path
from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv
from lunar_mesh_env.marl_env_lozano_rl_nav import LunarRoverMeshLozanoRLNavEnv

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
NUM_AGENTS = 3
STEPS = 15
ENV_SEED = 19
ACTION_SEED = 1234


def _make_lozano_env(map_name):
    radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
    return LunarRoverMeshLozanoEnv(
        hm_path=hm_path(map_name), radio_model=radio_model, num_agents=NUM_AGENTS,
        packet_mode="rate", action_type="discrete", routing_protocol="none", seed=ENV_SEED,
    )


def _make_lozano_rl_nav_env(map_name):
    radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
    return LunarRoverMeshLozanoRLNavEnv(
        hm_path=hm_path(map_name), radio_model=radio_model, num_agents=NUM_AGENTS,
        packet_mode="rate", routing_protocol="none", seed=ENV_SEED,
    )


def _trace(env, map_name, discrete_action):
    """Run STEPS deterministic steps (action values from a local, env-independent
    random.Random — NOT env.action_space(aid).sample(), whose RNG seeding isn't
    guaranteed reproducible across runs), returning a JSON-able trace: per step,
    every agent's observation (arrays -> lists) and reward."""
    env.reset(seed=ENV_SEED)
    rng = random.Random(ACTION_SEED)
    max_nodes = NUM_AGENTS + 1
    trace = []
    for _ in range(STEPS):
        actions = {}
        for aid in env.agents:
            if discrete_action:
                actions[aid] = rng.randrange(max_nodes)
            else:
                actions[aid] = [rng.randrange(9), rng.randrange(max_nodes)]
        obs_before = {aid: env._get_obs(aid) for aid in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        step_entry = {"reward": {aid: float(rewards[aid]) for aid in rewards}, "obs": {}}
        for aid, obs in obs_before.items():
            step_entry["obs"][aid] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in obs.items()
            }
        trace.append(step_entry)
    return trace


def _fixture_path(name):
    return os.path.join(FIXTURE_DIR, f"{name}.json")


def _load_or_capture(name, build_fn, map_name, discrete_action):
    path = _fixture_path(name)
    env = build_fn(map_name)
    fresh = _trace(env, map_name, discrete_action)
    if not os.path.exists(path):
        os.makedirs(FIXTURE_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(fresh, f)
        pytest.skip(f"captured new golden fixture at {path} — re-run to compare against it")
    with open(path) as f:
        golden = json.load(f)
    return golden, fresh


def test_lozano_dqn_radio_aware_matches_golden_trace(test_maps):
    golden, fresh = _load_or_capture(
        "lozano_dqn_radio_aware_golden", _make_lozano_env, test_maps[0], discrete_action=True
    )
    assert golden == fresh


def test_lozano_rl_nav_radio_aware_matches_golden_trace(test_maps):
    golden, fresh = _load_or_capture(
        "lozano_rl_nav_radio_aware_golden", _make_lozano_rl_nav_env, test_maps[0], discrete_action=False
    )
    assert golden == fresh


# ---------------------------------------------------------------------------
# radio_aware=False (paper-faithful observation)
# ---------------------------------------------------------------------------

def _make_noradio_env(map_name, sector_restricted=False):
    radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
    return LunarRoverMeshLozanoEnv(
        hm_path=hm_path(map_name), radio_model=radio_model, num_agents=NUM_AGENTS,
        packet_mode="rate", action_type="discrete", routing_protocol="none", seed=ENV_SEED,
        radio_aware=False, sector_restricted=sector_restricted,
    )


def test_radio_aware_false_shape_and_shared_columns(test_maps):
    aware_env = _make_lozano_env(test_maps[0])
    aware_env.reset(seed=ENV_SEED)
    noradio_env = _make_noradio_env(test_maps[0])
    noradio_env.reset(seed=ENV_SEED)

    aid = aware_env.possible_agents[0]
    aware_feats = aware_env._get_obs(aid)["graph_node_features"]
    noradio_feats = noradio_env._get_obs(aid)["graph_node_features"]

    max_nodes = NUM_AGENTS + 1
    assert noradio_feats.shape == (max_nodes, 7)
    # Shared columns: aware [is_self, is_lander, bs_connected, buffer_fill,
    # dist_to_lander_norm] at [0,1,2,3,4] == noradio [is_self, is_lander,
    # bs_connected, buffer_fill, dist_to_lander_norm] at [0,1,2,4,6].
    np.testing.assert_allclose(aware_feats[:, [0, 1, 2, 3, 4]], noradio_feats[:, [0, 1, 2, 4, 6]])
    # TTL_n (col 3) and d(M_n,L) (col 5) are in [0,1].
    assert np.all(noradio_feats[:, 3] >= 0.0) and np.all(noradio_feats[:, 3] <= 1.0)
    assert np.all(noradio_feats[:, 5] >= 0.0) and np.all(noradio_feats[:, 5] <= 1.0)


def test_radio_aware_false_has_no_terrain_or_radio_map(test_maps):
    env = _make_noradio_env(test_maps[0])
    env.reset(seed=ENV_SEED)
    obs = env._get_obs(env.possible_agents[0])
    assert "terrain" not in obs and "radio_map" not in obs


def test_ttl_norm_zero_when_connected(test_maps):
    env = _make_noradio_env(test_maps[0])
    env.reset(seed=ENV_SEED)
    assert env._ttl_norm(0.0, 0.0, is_connected=True) == 0.0


def test_ttl_norm_positive_and_distance_ordered_when_disconnected(test_maps):
    env = _make_noradio_env(test_maps[0])
    env.reset(seed=ENV_SEED)
    bs_x, bs_y = env.base_station.x, env.base_station.y
    near = env._ttl_norm(np.clip(bs_x + 5, 0, env.width - 1), np.clip(bs_y + 5, 0, env.height - 1),
                         is_connected=False)
    far = env._ttl_norm(0.0 if bs_x > 128 else 255.0, 0.0 if bs_y > 128 else 255.0,
                        is_connected=False)
    assert near >= 0.0 and far <= 1.0
    assert far >= near  # farther from BS coverage should never have a smaller TTL estimate


def test_ttl_norm_all_disconnected_map_does_not_raise(test_maps):
    env = _make_noradio_env(test_maps[0])
    env.reset(seed=ENV_SEED)
    env.MIN_DBM_THRESHOLD = 1000.0  # impossibly high -- no cell reaches it
    env._bs_ttl_field = None  # force recompute under the new threshold
    val = env._ttl_norm(10.0, 10.0, is_connected=False)
    assert 0.0 <= val <= 1.0


def test_region_dist_to_lander_varies_with_sector_and_collapses_without(test_maps):
    # sector_restricted=True: two agents with different sectors should (in
    # general) get different region-to-lander distances.
    env = _make_noradio_env(test_maps[0], sector_restricted=True)
    env.reset(seed=ENV_SEED)
    agent_ids = env.possible_agents
    dists = [env._region_dist_to_lander_norm(aid) for aid in agent_ids]
    assert len(set(dists)) > 1, "sector-restricted agents should not all collapse to one distance"

    # sector_restricted=False (default): every agent's sector is the whole
    # map, so this must collapse to the same constant for every agent --
    # documented degenerate case, not a bug.
    env2 = _make_noradio_env(test_maps[0], sector_restricted=False)
    env2.reset(seed=ENV_SEED)
    dists2 = [env2._region_dist_to_lander_norm(aid) for aid in env2.possible_agents]
    assert len(set(dists2)) == 1


# ---------------------------------------------------------------------------
# credit_touched_relay (isolated unit test, no full env needed)
# ---------------------------------------------------------------------------

class _FakePacket:
    def __init__(self, packet_id, touched):
        self.packet_id = packet_id
        self.touched = touched


class _FakeBuffer:
    def __init__(self, packets):
        self.buffer = packets


class _FakeAgent:
    def __init__(self, packets):
        self.payload_manager = _FakeBuffer(packets)


class _FakeEnv:
    REWARD_RELAY = 10.0

    def __init__(self, agent_map):
        self.agent_map = agent_map


def test_credit_touched_relay_credits_every_touched_agent():
    from lunar_mesh_env.reward_utils import credit_touched_relay

    packet = _FakePacket(packet_id="p1", touched={"rover_0", "rover_1"})
    env = _FakeEnv({
        "rover_0": _FakeAgent([packet]),
        "rover_1": _FakeAgent([]),
        "rover_2": _FakeAgent([]),
    })
    rewards = {"rover_0": 0.0, "rover_1": 0.0, "rover_2": 0.0}
    credit_touched_relay(env, rewards, new_ids={"p1"})
    assert rewards["rover_0"] == 10.0
    assert rewards["rover_1"] == 10.0
    assert rewards["rover_2"] == 0.0


def test_credit_touched_relay_noop_on_empty_new_ids():
    from lunar_mesh_env.reward_utils import credit_touched_relay

    env = _FakeEnv({"rover_0": _FakeAgent([])})
    rewards = {"rover_0": 0.0}
    credit_touched_relay(env, rewards, new_ids=set())
    assert rewards["rover_0"] == 0.0


# ---------------------------------------------------------------------------
# obs_extra="linkaware" / "lookahead" (only meaningful when radio_aware=True)
# ---------------------------------------------------------------------------

def _make_obs_extra_env(map_name, obs_extra):
    radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
    return LunarRoverMeshLozanoEnv(
        hm_path=hm_path(map_name), radio_model=radio_model, num_agents=NUM_AGENTS,
        packet_mode="rate", action_type="discrete", routing_protocol="none", seed=ENV_SEED,
        radio_aware=True, obs_extra=obs_extra,
    )


def test_obs_extra_none_matches_golden_trace_still(test_maps):
    """Confirms the obs_extra plumbing is purely additive: default (None)
    behavior is untouched, still matches the same golden trace the base
    radio_aware=True mode always has."""
    golden, fresh = _load_or_capture(
        "lozano_dqn_radio_aware_golden", _make_lozano_env, test_maps[0], discrete_action=True
    )
    assert golden == fresh


def test_linkaware_shape_and_fields(test_maps):
    aware_env = _make_lozano_env(test_maps[0])
    aware_env.reset(seed=ENV_SEED)
    link_env = _make_obs_extra_env(test_maps[0], "linkaware")
    link_env.reset(seed=ENV_SEED)

    aid = aware_env.possible_agents[0]
    aware_feats = aware_env._get_obs(aid)["graph_node_features"]
    link_feats = link_env._get_obs(aid)["graph_node_features"]

    max_nodes = NUM_AGENTS + 1
    assert link_feats.shape == (max_nodes, 7)
    # Shared columns (is_self, is_lander, bs_connected, buffer_fill, dist_to_lander_norm)
    # are untouched; only the last two (x_norm/y_norm -> datarate_bs/datarate_peer) differ.
    np.testing.assert_allclose(aware_feats[:, :5], link_feats[:, :5])
    assert not np.allclose(aware_feats[:, 5:], link_feats[:, 5:])
    assert np.all(link_feats[:, 5] >= 0.0) and np.all(link_feats[:, 5] <= 1.0)
    assert np.all(link_feats[:, 6] >= 0.0) and np.all(link_feats[:, 6] <= 1.0)

    # A node with no current neighbors gets datarate_peer_norm == 0.0.
    link_env2 = _make_obs_extra_env(test_maps[0], "linkaware")
    link_env2.reset(seed=ENV_SEED)
    agent = link_env2.agent_map[link_env2.possible_agents[0]]
    agent.neighbors = set()
    assert link_env2._best_peer_datarate_norm(agent, agent.neighbors) == 0.0


def test_lookahead_shape_and_self_only_future(test_maps):
    link_env = _make_obs_extra_env(test_maps[0], "linkaware")
    link_env.reset(seed=ENV_SEED)
    look_env = _make_obs_extra_env(test_maps[0], "lookahead")
    look_env.reset(seed=ENV_SEED)

    aid = look_env.possible_agents[0]
    link_feats = link_env._get_obs(aid)["graph_node_features"]
    look_feats = look_env._get_obs(aid)["graph_node_features"]

    max_nodes = NUM_AGENTS + 1
    assert look_feats.shape == (max_nodes, 7)
    # Column 5 (current datarate to BS) matches linkaware's own column 5 exactly
    # -- same computation, shared across both modes.
    np.testing.assert_allclose(link_feats[:, 5], look_feats[:, 5])
    # Column 6 (future-best datarate): only row 0 (self) may be nonzero;
    # every other row must be exactly 0.0 -- the actual "only its own" test.
    assert np.all(look_feats[1:, 6] == 0.0)
    assert 0.0 <= look_feats[0, 6] <= 1.0


def test_peerlookahead_fills_every_rover_row(test_maps):
    look_env = _make_obs_extra_env(test_maps[0], "lookahead")
    look_env.reset(seed=ENV_SEED)
    peer_env = _make_obs_extra_env(test_maps[0], "peerlookahead")
    peer_env.reset(seed=ENV_SEED)

    aid = peer_env.possible_agents[0]
    look_feats = look_env._get_obs(aid)["graph_node_features"]
    peer_feats = peer_env._get_obs(aid)["graph_node_features"]

    assert peer_feats.shape == (NUM_AGENTS + 1, 7)
    # Columns 0-5 and the self row's future value match "lookahead" exactly.
    np.testing.assert_allclose(look_feats[:, :6], peer_feats[:, :6])
    assert look_feats[0, 6] == peer_feats[0, 6]
    # Every other rover row carries that rover's own future-best value; BS row stays 0.0.
    others = sorted([peer_env.agent_map[a] for a in peer_env.possible_agents if a != aid],
                    key=lambda a: a.ue_id)
    for i, other in enumerate(others):
        assert peer_feats[i + 1, 6] == pytest.approx(peer_env._future_bs_datarate_norm(other))
    assert peer_feats[-1, 6] == 0.0


def test_future_bs_datarate_norm_handles_mpc_stub_and_empty_path(test_maps):
    env = _make_obs_extra_env(test_maps[0], "lookahead")
    env.reset(seed=ENV_SEED)
    agent = env.agent_map[env.possible_agents[0]]

    agent.nav_path = [True]  # LunarRoverMeshLozanoMPCEnv's MPPI-movement stub
    val = env._future_bs_datarate_norm(agent)
    assert 0.0 <= val <= 1.0

    agent.nav_path = []
    val = env._future_bs_datarate_norm(agent)
    assert 0.0 <= val <= 1.0
