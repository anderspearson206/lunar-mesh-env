"""
Lozano-style comm env: single-edge selection + rate-fill forwarding.

Two action_type modes:
  'multidiscrete' (default, for PPO):
      MultiDiscrete([1, MAX_NODES])
      action[0] = movement idle slot (A* overrides), action[1] = edge index
  'discrete' (for DQN — RLlib DQN only supports Discrete):
      Discrete(MAX_NODES)
      action = edge index directly (0=hold, 1..N-2=peers, N-1=BS)

Transmission uses send_packets_to_target (rate-fill, sender keeps copies).
Navigation is A* (inherited from LunarRoverMeshAStarCommEnv).
"""

import functools
import numpy as np
from gymnasium import spaces

from .marl_env_astar_comm import LunarRoverMeshAStarCommEnv
from .marl_env_lozano_common import _LozanoSingleEdgeCommMixin


class LunarRoverMeshLozanoEnv(_LozanoSingleEdgeCommMixin, LunarRoverMeshAStarCommEnv):

    def __init__(self, *args, action_type='multidiscrete', radio_aware=True, obs_extra=None, **kwargs):
        self._action_type = action_type   # must be set before super().__init__ calls observation_space()
        self.radio_aware = radio_aware
        self.obs_extra = obs_extra
        super().__init__(*args, **kwargs)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        max_nodes = len(self.possible_agents) + 1
        if self._action_type == 'discrete':
            return spaces.Discrete(max_nodes)
        # multidiscrete: movement slot (idle only) + edge slot
        return spaces.MultiDiscrete([1, max_nodes])

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        base = super().observation_space(agent)
        spaces_dict = dict(base.spaces)
        max_nodes = len(self.possible_agents) + 1
        if self._action_type == 'discrete':
            # Discrete mode: mask covers only comm edges (no movement slot)
            mask_dim = max_nodes
        else:
            # MultiDiscrete mode: 1 (idle always valid) + MAX_NODES edge options
            mask_dim = 1 + max_nodes
        spaces_dict["action_mask"] = spaces.Box(0, 1, shape=(mask_dim,), dtype=np.int8)
        return spaces.Dict(spaces_dict)

    def _get_obs(self, agent_id):
        obs   = super()._get_obs(agent_id)
        agent = self.agent_map[agent_id]

        non_self  = self._get_non_self_nodes(agent_id)
        comm_mask = self._lozano_comm_mask(agent, non_self)

        if self._action_type == 'discrete':
            obs["action_mask"] = comm_mask
        else:
            move_mask = np.ones(1, dtype=np.int8)
            obs["action_mask"] = np.concatenate([move_mask, comm_mask]).astype(np.int8)
        return obs

    # ------------------------------------------------------------------
    # Comm step: single-edge selection replaces binary per-target flags
    # ------------------------------------------------------------------

    def step(self, actions):
        if self._action_type != 'discrete':
            return super().step(actions)
        # Discrete mode: action is a scalar comm edge index; A* still controls movement.
        # Wrap to [move, edge] so the base env's step can process it normally,
        # bypassing AStarCommEnv.step() which would try new_action[0]=move on a scalar.
        from .marl_env_astar_comm import LunarRoverMeshAStarCommEnv
        wrapped = {}
        for aid, action in actions.items():
            move = self.heuristic_move_action(aid)
            wrapped[aid] = np.array([move, int(action)])
        result = super(LunarRoverMeshAStarCommEnv, self).step(wrapped)
        for agent in self.agent_map.values():
            if not agent.nav_path and not self.mission_done.get(agent.id, False):
                self._compute_path(agent)
        return result
