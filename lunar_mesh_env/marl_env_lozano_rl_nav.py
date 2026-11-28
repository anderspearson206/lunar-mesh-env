"""
Lozano-style comm env with RL-controlled navigation.

Same as LunarRoverMeshLozanoEnv except:
  - Inherits directly from LunarRoverMeshTouchedRewardEnv (no A* override)
  - Action space: MultiDiscrete([9, MAX_NODES]) — RL picks move direction AND comm edge
  - 9-way movement mask from _compute_move_mask (terrain + energy aware)

This is the fair RL-vs-RL comparison:
  train_ppo_lozano.py      — A* nav,  single-edge comm (comm policy only)
  train_ppo_lozano_rl_nav  — RL nav,  single-edge comm (joint nav+comm policy)
"""

import functools
import random
import numpy as np
from gymnasium import spaces

from .marl_env_touched_reward import LunarRoverMeshTouchedRewardEnv
from .marl_env_lozano_common import _LozanoSingleEdgeCommMixin


class LunarRoverMeshLozanoRLNavEnv(_LozanoSingleEdgeCommMixin, LunarRoverMeshTouchedRewardEnv):
    eps_nav: float = 1.0  # set by NavCurriculumCallback; 1.0=always hold, 0.0=full policy

    def __init__(self, *args, radio_aware=True, obs_extra=None, **kwargs):
        self.radio_aware = radio_aware
        self.obs_extra = obs_extra
        super().__init__(*args, **kwargs)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        max_nodes = len(self.possible_agents) + 1   # peers + BS
        return spaces.MultiDiscrete([9, max_nodes])

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        base = super().observation_space(agent)
        spaces_dict = dict(base.spaces)
        max_nodes = len(self.possible_agents) + 1
        # 9 movement directions + MAX_NODES comm edge options
        spaces_dict["action_mask"] = spaces.Box(0, 1, shape=(9 + max_nodes,), dtype=np.int8)
        return spaces.Dict(spaces_dict)

    def _get_obs(self, agent_id):
        obs   = super()._get_obs(agent_id)
        agent = self.agent_map[agent_id]

        move_mask = self._compute_move_mask(agent)          # (9,)
        non_self  = self._get_non_self_nodes(agent_id)
        comm_mask = self._lozano_comm_mask(agent, non_self)

        obs["action_mask"] = np.concatenate([move_mask, comm_mask]).astype(np.int8)
        return obs

    # ------------------------------------------------------------------
    # eps_nav curriculum: force comm-hold with probability eps_nav, so an
    # early-training policy can't learn to ignore navigation entirely by
    # farming comm reward while standing still.
    # ------------------------------------------------------------------

    def _nav_curriculum_hook(self, actions):
        if self.eps_nav <= 0.0:
            return actions
        actions = dict(actions)
        for agent_id, action in list(actions.items()):
            if random.random() < self.eps_nav:
                action = action.copy()
                action[1] = 0  # force hold — no comm this step
                actions[agent_id] = action
        return actions
