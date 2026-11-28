# reward_utils.py
"""
Shared reward-credit helpers used across the Lozano single-edge comm classes
(marl_env_touched_reward.py, marl_env_lozano.py, marl_env_lozano_rl_nav.py) —
previously copy-pasted independently in all three because the latter two fully
replace _handle_communication_step (their single-edge action semantics are
incompatible with the base per-target binary-flag semantics, so they can't just
call super() and get this for free).
"""


def credit_touched_relay(env, rewards, new_ids):
    """Credit REWARD_RELAY to every agent in packet.touched (originator + every
    relay hop) for each packet_id in new_ids newly delivered to the BS this step.

    Packets are shared references and stay in sender buffers until next step's
    cleanup_acked_packets, so this searches all agent buffers for the new packet
    IDs rather than reading them off the BS (which doesn't store Packet objects).
    """
    if not new_ids:
        return
    found = {}
    for agent in env.agent_map.values():
        for p in agent.payload_manager.buffer:
            if p.packet_id in new_ids and p.packet_id not in found:
                found[p.packet_id] = p
        if len(found) == len(new_ids):
            break

    for packet in found.values():
        for agent_id in packet.touched:
            if agent_id in rewards:
                rewards[agent_id] += env.REWARD_RELAY
