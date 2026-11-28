"""
Experiment D — Touched-based relay credit.

When a packet is uniquely delivered to the BS, every agent in
packet.touched (originator + all relay hops) receives REWARD_RELAY.
This gives relay agents a proper gradient tied to actual delivery
outcomes, fixing the credit assignment gap in the base reward scheme.

The BS does not store Packet objects; packets remain in the sending
agent's buffer until the next step's cleanup_acked_packets, so we
search all agent buffers immediately after delivery.
"""

from .marl_env_mlp_gat import LunarRoverMeshMLPGATEnv
from .reward_utils import credit_touched_relay


class LunarRoverMeshTouchedRewardEnv(LunarRoverMeshMLPGATEnv):
    # REWARD_RELAY (per unique packet delivered, to every agent in touched) is set from
    # config in LunarRoverMeshEnv.__init__ (rewards.reward_relay, default 10.0) — no
    # class-level override here, so it goes through the same config/--reward-overrides
    # path as every other reward weight.

    def _handle_communication_step(self, actions, rewards, infos):
        prev_received = set(self.base_station.packets_received)
        result = super()._handle_communication_step(actions, rewards, infos)
        new_ids = self.base_station.packets_received - prev_received
        credit_touched_relay(self, rewards, new_ids)
        return result
