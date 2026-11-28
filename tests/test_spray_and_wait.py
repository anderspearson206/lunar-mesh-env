from lunar_mesh_env.algorithms import build_env, make_astar_action_fn
from lunar_mesh_env import LunarRoverMeshEnv
from lunar_mesh_env.payload_manager import PayloadManager


def _pm_with_packets(n, copies, size=100):
    pm = PayloadManager("A", buffer_size=10**9)
    for _ in range(n):
        pm.generate_packet(size, 100, "BS_0", 0, 0.0, 0.0, spray_copies=copies)
    return pm


def test_spray_rate_aware_splits_copies():
    a, b = _pm_with_packets(1, 4), PayloadManager("B", buffer_size=10**9)
    sent = a.spray_forward_rate_aware(b, data_rate_mbps=1.0, step_duration=1.0)
    assert len(sent) == 1
    assert a.buffer[0].copies == 2 and b.buffer[0].copies == 2
    assert a.buffer[0] is not b.buffer[0]


def test_spray_rate_aware_skips_wait_mode_and_known():
    a, b = _pm_with_packets(2, 1), PayloadManager("B", buffer_size=10**9)
    assert a.spray_forward_rate_aware(b, 1.0, 1.0) == []
    a2 = _pm_with_packets(1, 4)
    b.receive_packet(a2.buffer[0])
    assert a2.spray_forward_rate_aware(b, 1.0, 1.0) == []


def test_spray_rate_aware_respects_bit_budget():
    a, b = _pm_with_packets(10, 4, size=100), PayloadManager("B", buffer_size=10**9)
    sent = a.spray_forward_rate_aware(b, data_rate_mbps=350e-6, step_duration=1.0)  # 350 bits
    assert len(sent) == 3


def test_spray_env_generates_packets_with_spray_copies(radio_models, test_maps, astar_cfg):
    map_name = test_maps[0]
    env = build_env(map_name, radio_models(map_name), LunarRoverMeshEnv, 5, seed=1,
                    routing="spray_and_wait", ttl=5, steps=10)
    env.reset(seed=1)
    fn = make_astar_action_fn(astar_cfg)
    env.step({aid: fn(env, aid) for aid in env.agents})
    copies = [p.copies for a in env.agent_map.values() for p in a.payload_manager.buffer]
    assert copies and max(copies) == env.spray_copies
