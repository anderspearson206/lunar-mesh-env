from lunar_mesh_env.algorithms import make_astar_action_fn


def test_packet_invariants(make_env, test_maps, astar_cfg):
    env = make_env(test_maps[0], 211, steps=40)
    env.reset(seed=211)
    fn = make_astar_action_fn(astar_cfg)
    for _ in range(40):
        _, _, terms, truncs, _ = env.step({aid: fn(env, aid) for aid in env.agents})
        if not env.agents or all(terms.values()) or all(truncs.values()):
            break
    generated, unique = env.packets_generated, env.unique_packets_rcvd
    assert generated > 0
    assert 0 <= unique <= generated
    assert env.total_packets_rcvd >= unique
    assert env.base_station.num_duplicates_received == env.total_packets_rcvd - unique
