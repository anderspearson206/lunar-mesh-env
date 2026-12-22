import math

import numpy as np
import pytest

from lunar_mesh_env import LunarRoverMeshEnv
from lunar_mesh_env.algorithms import build_env, make_astar_action_fn
from lunar_mesh_env.flow_oracle import (
    Capacities, TraceRecorder, link_capacities, link_rssi, lp_flow, max_flow_nottl, run_oracle,
)


def caps(gen, peer, bs):
    return Capacities(peer=np.asarray(peer, dtype=np.int64), bs=np.asarray(bs, dtype=np.int64),
                      gen=np.asarray(gen, dtype=np.int64))


def all_bounds(c, ttl):
    return (max_flow_nottl(c)["value"], lp_flow(c, ttl)["value"], lp_flow(c, ttl, airtime=True)["value"])


# ---------------------------------------------------------------------------
# Hand-built graphs with known answers
# ---------------------------------------------------------------------------

def test_chain_is_min_of_capacities():
    # rover 0 has 10 packets and no uplink; 0-1 link carries 4; rover 1 uplinks 6.
    c = caps(gen=[[10, 0]], peer=[[[0, 4], [4, 0]]], bs=[[0, 6]])
    nottl, fd, air = all_bounds(c, ttl=5)
    assert nottl == 4 and fd == pytest.approx(4) and air == pytest.approx(4)
    assert max_flow_nottl(c)["cut"]["peer"] == 4          # the relay link is the binding cut


def test_store_and_forward_across_layers():
    # Packets wait at rover 0 for step 2, when the uplink appears.
    gen = [[10], [0], [0]]
    bs = [[0], [0], [7]]
    c = caps(gen=gen, peer=np.zeros((3, 1, 1)), bs=bs)
    assert max_flow_nottl(c)["value"] == 7
    assert lp_flow(c, ttl=2)["value"] == pytest.approx(7)     # deadline g + 2 = step 2: ok
    assert lp_flow(c, ttl=1)["value"] == pytest.approx(0)     # expired before the uplink


def test_airtime_splits_one_radio():
    # Rover 0: 20 packets, direct uplink 10 and a 10-packet link to rover 1 (uplink 10).
    # Full duplex uses both (20); one radio time-shares them (10).
    c = caps(gen=[[20, 0]], peer=[[[0, 10], [10, 0]]], bs=[[10, 10]])
    nottl, fd, air = all_bounds(c, ttl=5)
    assert nottl == 20 and fd == pytest.approx(20) and air == pytest.approx(10)


def test_min_delay_stage_keeps_throughput():
    gen = [[5], [5], [0]]
    bs = [[0], [5], [5]]
    c = caps(gen=gen, peer=np.zeros((3, 1, 1)), bs=bs)
    r = lp_flow(c, ttl=2, min_delay=True)
    assert r["value"] == pytest.approx(10)
    assert r["mean_delay"] == pytest.approx(1.0, rel=1e-4)              # both batches wait exactly one step


@pytest.mark.parametrize("seed", range(5))
def test_random_ordering_and_ttl_limit(seed):
    rng = np.random.default_rng(seed)
    T, N = 12, 4
    gen = rng.integers(0, 6, (T, N))
    p = rng.integers(0, 8, (T, N, N)) * (rng.random((T, N, N)) < 0.4)
    p = np.maximum(p, p.transpose(0, 2, 1))
    p[:, range(N), range(N)] = 0
    bs = rng.integers(0, 10, (T, N)) * (rng.random((T, N)) < 0.3)
    c = caps(gen, p, bs)
    nottl, fd, air = all_bounds(c, ttl=2)
    assert air <= fd + 1e-6 <= nottl + 2e-6 <= gen.sum() + 3e-6
    # With a TTL covering the whole episode the LP is the plain max-flow.
    assert lp_flow(c, ttl=T)["value"] == pytest.approx(nottl)


# ---------------------------------------------------------------------------
# Real map: offline links must reproduce the env's own connectivity and rates
# ---------------------------------------------------------------------------

@pytest.fixture
def env5(radio_models, test_maps):
    def make(routing="epidemic", ttl=5, steps=40):
        return build_env(test_maps[0], radio_models(test_maps[0]), LunarRoverMeshEnv, 5, seed=99,
                         routing=routing, ttl=ttl, steps=steps)
    return make


def test_link_capacities_match_env(env5, astar_cfg, test_maps):
    env = env5()
    env.reset(seed=99)
    fn = make_astar_action_fn(astar_cfg)
    rec = TraceRecorder()
    rec.on_reset(env)
    live = []
    for _ in range(20):
        agents = [env.agent_map[a] for a in env.possible_agents]
        rm, bs = env.radio_model, env.base_station
        live.append({
            "nbr": [[b in a.neighbors for b in agents] for a in agents],      # nbr[i][j]: j in i.neighbors
            "bs": [a.bs_connected for a in agents],
            "rate": [[rm.get_throughput_pos(a.x, a.y, b.x, b.y) for b in agents] for a in agents],
            "bs_rate": [rm.get_throughput_pos(a.x, a.y, bs.x, bs.y) for a in agents],
        })
        env.step({aid: fn(env, aid) for aid in env.agents})
        rec.on_step(env)

    tr = rec.trace(test_maps[0], 99)
    assert tr.gen.sum() == env.packets_generated
    rss, bs_rss = link_rssi(env.radio_model, tr.positions, tr.bs_pos)
    c = link_capacities(env.radio_model, tr)
    per_pkt = 1e6 * tr.step_length / tr.packet_bits
    for t, s in enumerate(live):
        nbr = np.array(s["nbr"])
        # j in i.neighbors  <=>  RSSI at i from TX j clears the threshold  <=>  rss[t, j, i] > thr
        assert np.array_equal(nbr, (rss[t].T > tr.min_dbm) & ~np.eye(tr.N, dtype=bool))
        assert np.array_equal(np.array(s["bs"]), bs_rss[t] > tr.min_dbm)
        rate = np.array(s["rate"])
        pair = (nbr | nbr.T)
        expect = np.where(pair, np.floor(np.maximum(rate, rate.T) * per_pkt + 1e-9), 0)
        assert np.array_equal(c.peer[t], expect.astype(np.int64))
        expect_bs = np.where(np.array(s["bs"]), np.floor(np.array(s["bs_rate"]) * per_pkt + 1e-9), 0)
        assert np.array_equal(c.bs[t], expect_bs.astype(np.int64))


def test_oracle_bounds_epidemic_episode(env5, astar_cfg):
    env = env5(ttl=5, steps=40)
    env.reset(seed=99)
    fn = make_astar_action_fn(astar_cfg)
    rec = TraceRecorder()
    rec.on_reset(env)
    for _ in range(40):
        env.step({aid: fn(env, aid) for aid in env.agents})
        rec.on_step(env)
    out = run_oracle(rec.trace(), env.radio_model, modes=("nottl", "fd", "airtime", "delay"))
    unique = env.unique_packets_rcvd
    # TTL is enforced everywhere in the buffer, so no packet arrives after gen + TTL.
    assert max(m["delay_steps"] for m in env.base_station.delivered_metrics) <= env.PACKET_TTL
    assert out["oracle_generated"] == env.packets_generated
    assert unique <= out["oracle_ub_fd"] + 1e-6 <= out["oracle_ub_nottl"] + 2e-6
    assert out["oracle_ub_airtime"] <= out["oracle_ub_fd"] + 1e-6
    assert not math.isnan(out["oracle_cut_bs_frac"])


def test_expiry_drops_old_packets_behind_newer_ones():
    """Regression: relayed copies sit behind newer local packets, so expiry must not
    stop at the first unexpired head."""
    from lunar_mesh_env.payload_manager import Packet, PayloadManager
    pm = PayloadManager("r0", buffer_size=10**9)
    pm.generate_packet(10, 5, "BS_0", 10, 0, 0)                 # fresh, at the head
    old = Packet("r1", "BS_0", 10, 5, gen_step=1, origin_x=0, origin_y=0)
    pm.receive_packet(old)                                       # relayed, already stale
    pm.drop_expired_packets(10)
    assert [p.gen_step for p in pm.buffer] == [10]
    assert old.packet_id not in pm._ids and pm.num_expired == 1 and pm.payload_size == 10
