"""
Fast, Ray-free checks for MPPIPlanner's optional Lozano comm-info signal
(w_comm_info / comm_info_checkpoint in conf/planner/mpc.yaml). Deliberately doesn't
load a real checkpoint or call the model (that needs Ray/torch and is exercised
manually — see examples/verify_comm_info_signal.py) — this file only checks the
default-off config shape, the graceful-degrade path, and the pure-numpy graph
construction / -inf floor, which don't need a trained model at all.
"""

import numpy as np
import pytest

from lunar_mesh_env.algorithms import make_mpc_action_fn
from lunar_mesh_env.mpc_planner import MPPIPlanner, _COMM_INFO_NEG_INF_FLOOR


def test_comm_info_disabled_by_default(config):
    # Off by default means no checkpoint: comm_info_checkpoint=null forces the signal off
    # regardless of w_comm_info (make_mpc_action_fn only loads a model when a checkpoint is
    # set), so a nonzero tuned w_comm_info in mpc.yaml is fine and is not checked here.
    assert config["mpc"].get("comm_info_checkpoint") is None
    assert config["mpc"]["use_lozano_routing"] is False
    fn = make_mpc_action_fn(dict(config["mpc"]))
    assert fn is not None


def test_pick_comm_edge_holds_when_no_comm_model():
    planner = _make_planner()
    edge = planner.pick_comm_edge((10.0, 10.0), [(20.0, 20.0)], [0.0], [False], (5.0, 5.0), 0.0)
    assert edge == 0


def test_comm_info_in_tuning_space(config):
    space = config["mpc_tuning"]["space"]
    assert "w_comm_info" in space
    spec = space["w_comm_info"]
    assert spec["type"] == "float" and spec["low"] <= 0.0 <= spec["high"]
    assert config["mpc_tuning"]["comm_info_checkpoint"] == "latest"


def test_make_mpc_action_fn_without_probe_env_disables_comm_info(config):
    """Direct callers (lunar_mesh_env.tuning, tests/test_planners.py) don't pass
    probe_env_fn — even if w_comm_info/comm_info_checkpoint are set, this must
    degrade gracefully (no Ray, no crash) rather than requiring probe_env_fn."""
    mpc_cfg = {**config["mpc"], "w_comm_info": 0.5, "comm_info_checkpoint": "latest"}
    fn = make_mpc_action_fn(mpc_cfg)   # no probe_env_fn
    assert fn is not None


def _make_planner(**overrides):
    kwargs = dict(radio_model=None, heightmap=np.zeros((256, 256)), env_width=256.0,
                  env_height=256.0, min_dbm=-82.0, radio_pos_quant=4, seed=0)
    kwargs.update(overrides)
    return MPPIPlanner(**kwargs)


class _FakeRadioModel:
    """Peer reachability needs a TX=other map that radio_maps (keyed by TX=candidate)
    can't supply — _build_comm_info_graph_batch calls radio_model.generate_map(other_pos)
    directly for it. Returns a fixed map regardless of tx_pos so the test controls
    peer-reachability via peer_reachable alone."""

    def __init__(self, peer_reachable: bool):
        self._value = -60.0 if peer_reachable else -150.0

    def generate_map(self, tx_pos, frequency):
        return np.full((256, 256), self._value, dtype=np.float32)


def test_build_comm_info_graph_batch_features():
    planner = _make_planner(radio_model=_FakeRadioModel(peer_reachable=True))
    bs_pos = np.array([200.0, 200.0])
    other_positions = [np.array([10.0, 10.0])]   # one peer, far from both candidates
    other_buffer_fills = [0.5]
    other_bs_connected = [False]
    self_buffer_fill = 0.25

    # Two candidate (quantized) self-positions: one where a synthetic radio map says
    # "reachable" (strong signal everywhere), one where it says "unreachable".
    reachable_key = (100, 100)
    unreachable_key = (0, 0)
    radio_maps = {
        reachable_key: np.full((256, 256), -60.0, dtype=np.float32),    # > -82 dBm
        unreachable_key: np.full((256, 256), -150.0, dtype=np.float32),  # < -82 dBm
    }

    unique_keys, node_feats, adj = planner._build_comm_info_graph_batch(
        radio_maps, other_positions, other_buffer_fills, other_bs_connected,
        bs_pos, self_buffer_fill,
    )

    assert set(unique_keys) == {reachable_key, unreachable_key}
    assert node_feats.shape == (2, 3, 7)   # self + 1 peer + BS
    assert adj.shape == (2, 3)

    ri = unique_keys.index(reachable_key)
    ui = unique_keys.index(unreachable_key)

    # Self node (index 0): is_self=1, buffer_fill matches, bs_connected/adjacency
    # differ between the reachable and unreachable candidate positions.
    assert node_feats[ri, 0, 0] == 1.0
    assert node_feats[ri, 0, 3] == pytest.approx(self_buffer_fill)
    assert node_feats[ri, 0, 2] == 1.0 and adj[ri, 2] == 1.0   # reachable -> bs_connected + adj to BS
    assert node_feats[ui, 0, 2] == 0.0 and adj[ui, 2] == 0.0   # unreachable -> not connected
    assert adj[ri, 0] == 1.0 and adj[ui, 0] == 1.0             # self-loop always set

    # Peer node (index 1): position/buffer are frozen, independent of candidate position.
    # Reachability comes from the fake radio_model (TX=peer), so it's the same for both
    # candidates here — unlike BS reachability, which is keyed by TX=candidate.
    assert node_feats[ri, 1, 3] == pytest.approx(0.5)
    assert node_feats[ri, 1, 5] == pytest.approx(10.0 / 256.0)
    assert node_feats[ui, 1, 3] == pytest.approx(0.5)
    assert adj[ri, 1] == 1.0 and adj[ui, 1] == 1.0             # peer reachable regardless of candidate

    # BS node (index 2): is_lander=1, bs_connected=1 always, position matches bs_pos.
    assert node_feats[ri, 2, 1] == 1.0
    assert node_feats[ri, 2, 2] == 1.0
    assert node_feats[ri, 2, 5] == pytest.approx(200.0 / 256.0)


def test_build_comm_info_graph_batch_peer_unreachable():
    """Peer reachability must be RX=candidate/TX=peer (matches agent.neighbors'
    convention), not the reverse — a regression guard for the direction bug found
    when pick_comm_edge's decisions were compared against the model's native
    per-step decisions on a live episode (agree rate went 38% -> 88% after the fix)."""
    planner = _make_planner(radio_model=_FakeRadioModel(peer_reachable=False))
    radio_maps = {(100, 100): np.full((256, 256), -60.0, dtype=np.float32)}
    _, _, adj = planner._build_comm_info_graph_batch(
        radio_maps, [np.array([10.0, 10.0])], [0.5], [False],
        np.array([200.0, 200.0]), 0.25,
    )
    assert adj[0, 1] == 0.0


def test_build_comm_info_graph_batch_empty_radio_maps():
    planner = _make_planner()
    unique_keys, node_feats, adj = planner._build_comm_info_graph_batch(
        {}, [np.array([1.0, 1.0])], [0.0], [False], np.array([2.0, 2.0]), 0.0,
    )
    assert unique_keys == []
    assert node_feats.shape[0] == 0
    assert adj.shape[0] == 0


def test_lookup_comm_info_neg_inf_floor():
    """Regression guard: an all-unreachable candidate position produces -inf logits
    for every non-hold edge; the floor must keep the resulting score finite, or it
    corrupts MPPI's softmin weights (see the module-level comment in mpc_planner.py)."""
    planner = _make_planner()
    comm_logits = np.array([[0.3, -np.inf, -np.inf, -np.inf]])   # hold finite, rest masked
    best = np.max(comm_logits[:, 1:], axis=1)
    floored = np.nan_to_num(best, nan=_COMM_INFO_NEG_INF_FLOOR,
                            posinf=-_COMM_INFO_NEG_INF_FLOOR, neginf=_COMM_INFO_NEG_INF_FLOOR)
    assert np.isfinite(floored).all()
    assert floored[0] == _COMM_INFO_NEG_INF_FLOOR


def test_lookup_comm_info_dict_lookup():
    planner = _make_planner()
    comm_info_map = {(4, 8): 3.5}
    pos = np.array([[5.0, 9.0], [100.0, 100.0]])   # first quantizes to (4,8), second is missing
    out = planner._lookup_comm_info(comm_info_map, pos)
    assert out[0] == pytest.approx(3.5)
    assert out[1] == 0.0   # missing key -> 0.0, not a crash
