"""
PayloadManager.num_evicted_overflow (payload_manager.py): counts packets evicted
(oldest-first) to make room in a full buffer -- distinct from TTL expiry
(num_expired). Added so a shrunk-buffer/bursty-traffic scenario has a direct,
legible "how much data did this method actually lose to overflow" metric.
"""

from lunar_mesh_env.payload_manager import PayloadManager


def test_overflow_eviction_increments_counter():
    pm = PayloadManager(id="rover_0", buffer_size=1000)
    pm.generate_packet(size=600, time_to_live=100, destination="BS_0", current_step=0,
                       origin_x=0, origin_y=0)
    assert pm.num_evicted_overflow == 0
    # This packet alone exceeds remaining space (1000-600=400 left, needs 700) --
    # must evict the first packet to make room.
    pm.generate_packet(size=700, time_to_live=100, destination="BS_0", current_step=1,
                       origin_x=0, origin_y=0)
    assert pm.num_evicted_overflow == 1
    assert pm.payload_size <= pm.buffer_size


def test_overflow_counter_exposed_and_reset():
    pm = PayloadManager(id="rover_0", buffer_size=500)
    pm.generate_packet(size=400, time_to_live=100, destination="BS_0", current_step=0,
                       origin_x=0, origin_y=0)
    pm.generate_packet(size=400, time_to_live=100, destination="BS_0", current_step=1,
                       origin_x=0, origin_y=0)
    assert pm.get_state()["num_evicted_overflow"] >= 1
    pm.reset()
    assert pm.num_evicted_overflow == 0
    assert pm.get_state()["num_evicted_overflow"] == 0


def test_env_sums_overflow_across_agents(make_env, test_maps):
    env = make_env(test_maps[0], seed=211)
    assert env.packets_evicted_overflow == 0
    for a in env.agent_map.values():
        a.payload_manager.num_evicted_overflow = 3
    assert env.packets_evicted_overflow == 3 * len(env.agent_map)
