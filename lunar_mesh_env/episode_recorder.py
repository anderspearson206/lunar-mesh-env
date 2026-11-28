"""
Lightweight per-step episode capture for the interactive debug visualizer.

Pure data capture — no plotting. Each snapshot is cheap to build (reuses
agent._cached_radio_map instead of recomputing) so a full 250-step, 3-agent
episode fits comfortably in memory.
"""

import numpy as np


def capture_snapshot(env) -> dict:
    """Lightweight per-step state, cheap to build (reuses agent._cached_radio_map)."""
    agents = {}
    bs = env.base_station
    for aid, agent in env.agent_map.items():
        connections = []
        if agent.bs_connected:
            connections.append({
                "target": "BS_0",
                "rssi": env.radio_model.get_signal_strength(agent.x, agent.y, bs.x, bs.y),
                "datarate_mbps": env.radio_model.get_throughput_pos(agent.x, agent.y, bs.x, bs.y),
            })
        for n in sorted(agent.neighbors, key=lambda a: a.id):
            connections.append({
                "target": n.id,
                "rssi": env.radio_model.get_signal_strength(agent.x, agent.y, n.x, n.y),
                "datarate_mbps": env.radio_model.get_throughput_pos(agent.x, agent.y, n.x, n.y),
            })

        others = [a for oid, a in env.agent_map.items() if oid != aid]
        other_rssi = [env.radio_model.get_signal_strength(agent.x, agent.y, o.x, o.y) for o in others]
        bs_rssi = env.radio_model.get_signal_strength(agent.x, agent.y, bs.x, bs.y)
        network_rssi = max(other_rssi) if other_rssi else float("-inf")

        agents[aid] = {
            "pos": (agent.x, agent.y), "goal": (agent.goal_x, agent.goal_y),
            "energy": agent.energy, "nav_path": list(agent.nav_path),
            "radio_map": agent._cached_radio_map,
            "bs_connected": agent.bs_connected,
            # All three computed regardless of connection state, so the travelled
            # trajectory can be colored continuously (not just while connected).
            "bs_rssi": bs_rssi,
            "network_rssi": network_rssi,
            "all_rssi": max(bs_rssi, network_rssi),
            "connections": connections,
            "dtn": agent.payload_manager.get_state(),
        }
    bs_connections = [
        {"target": aid, "rssi": c["rssi"], "datarate_mbps": c["datarate_mbps"]}
        for aid, adata in agents.items()
        for c in adata["connections"] if c["target"] == "BS_0"
    ]
    return {
        "step": env.sim_time,
        "agents": agents,
        "bs": {
            "pos": (bs.x, bs.y),
            "num_packets_received": bs.num_packets_received,
            "num_duplicates_received": bs.num_duplicates_received,
            "connections": bs_connections,
        },
        "custom_links": {(u.id, v.id): c for (u, v), c in env.custom_links.items()},
        "all_visible_links": [(u.id, v.id) for u, v in env.all_visible_links],
        "bs_pos": (env.base_station.x, env.base_station.y),
        # Packets actually transmitted this step: [{"sender", "target", "packet_id",
        # "duplicate"(optional)}, ...]. Empty for steps/envs with no comm activity.
        "tx_log": list(getattr(env, "packet_tx_log", [])),
    }


def record_episode(env, action_fn, max_steps) -> list:
    """action_fn(env, agent_id) -> action. Runs reset() + step() loop, snapshotting each step."""
    obs, _ = env.reset()
    snapshots = [capture_snapshot(env)]  # initial state after reset
    for _ in range(max_steps):
        actions = {aid: np.zeros(len(env.action_space(aid).nvec), dtype=np.int64)
                   if aid in getattr(env, "scripted_agents", ()) else action_fn(env, aid)
                   for aid in env.agents}
        # Optional: an action_fn exposing get_debug() (returning and clearing what
        # it produced this iteration) has it attached to the snapshot of the state
        # it planned FROM, i.e. the one just before env.step().
        get_debug = getattr(action_fn, "get_debug", None)
        if get_debug is not None:
            snapshots[-1]["debug"] = get_debug()
        obs, rewards, terms, truncs, _ = env.step(actions)
        snapshots.append(capture_snapshot(env))
        if all(terms.values()) or all(truncs.values()):
            break
    return snapshots
