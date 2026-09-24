"""
Nav-only RL env with epidemic communication.

The RL policy controls 9-way movement only. Packet delivery is handled
automatically by epidemic routing; the RL action never triggers a manual
send — every comm flag is held at 0 every step.

Observation (compact, no spatial maps):
  - action_mask(9,): move mask only
  - move_history: (dx,dy) displacement vectors (HISTORY_LEN*2)
  - goal_dist(1,): distance to goal, normalised by map diagonal
  - goal_vector(2,), position(2,)
  - other_agent_connectivity: disabled — testing a single-agent setup where
    it's degenerate (always-0 self slot + BS slot, no real multi-agent info)
"""

import functools
import numpy as np
from gymnasium import spaces

from .marl_env import LunarRoverMeshEnv

# Action index → unit displacement. Matches _handle_movement_step direction mapping.
_ACTION_DX = np.array([0, 0, 0, -1, 1, 0.707, -0.707, 0.707, -0.707], dtype=np.float32)
_ACTION_DY = np.array([0, 1, -1, 0, 0, 0.707, 0.707, -0.707, -0.707], dtype=np.float32)


class LunarRoverMeshNavOnlyEpidemicEnv(LunarRoverMeshEnv):
    """9-way RL nav; epidemic handles all packet delivery."""

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return spaces.Discrete(9)

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return spaces.Dict({
            "action_mask":              spaces.Box(0, 1, shape=(9,), dtype=np.int8),
            "goal_dist":                spaces.Box(0, 1, shape=(1,), dtype=np.float32),
            "goal_vector":              spaces.Box(-256, 256, shape=(2,), dtype=np.float32),
            "move_history":             spaces.Box(-1, 1, shape=(self.HISTORY_LEN * 2,), dtype=np.float32),
            # "other_agent_connectivity": spaces.Box(0, 1, shape=(num_rovers + 1,), dtype=np.float32),
            "position":                 spaces.Box(0, 256, shape=(2,), dtype=np.float32),
        })

    def _get_obs(self, agent_id):
        agent    = self.agent_map[agent_id]
        obs_dict = agent.get_local_observation(list(self.agent_map.values()))

        move_mask = self._compute_move_mask(agent)  # (9,)

        idx = self._move_history[agent_id].astype(int)   # (HISTORY_LEN,)
        dx  = _ACTION_DX[idx]
        dy  = _ACTION_DY[idx]
        move_history = np.stack([dx, dy], axis=1).flatten()  # (HISTORY_LEN*2,)

        raw_dist = np.sqrt((agent.goal_x - agent.x) ** 2 + (agent.goal_y - agent.y) ** 2)

        return {
            "action_mask":              move_mask,
            "goal_dist":                np.array([raw_dist / 362.0], dtype=np.float32),
            "goal_vector":              np.clip(obs_dict["goal_vector"], -256.0, 256.0),
            "move_history":             move_history,
            # "other_agent_connectivity": np.clip(obs_dict["other_agent_connectivity"].astype(np.float32), 0.0, 1.0),
            "position":                 np.clip(obs_dict["position"], 0.0, 256.0),
        }

    def step(self, actions):
        # Lift the scalar nav action into the base env's expected
        # [nav, comm_flag_0, ..., comm_flag_N, comm_flag_BS] array, holding
        # every comm flag at 0 (no manual send — epidemic handles delivery).
        num_rovers = len(self.possible_agents)
        full = {
            aid: np.array([int(a)] + [0] * (num_rovers + 1), dtype=np.int64)
            for aid, a in actions.items()
        }
        return super().step(full)
