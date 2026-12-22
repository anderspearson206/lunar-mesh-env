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
import os
import numpy as np
from gymnasium import spaces

from .marl_env_astar_comm import LunarRoverMeshAStarCommEnv
from .marl_env_lozano_common import _LozanoSingleEdgeCommMixin


class LunarRoverMeshLozanoEnv(_LozanoSingleEdgeCommMixin, LunarRoverMeshAStarCommEnv):

    def __init__(self, *args, action_type='multidiscrete', radio_aware=True, obs_extra=None,
                 reward_mode='default', lozano_reward_cfg=None, **kwargs):
        self._action_type = action_type   # must be set before super().__init__ calls observation_space()
        self.radio_aware = radio_aware
        self.obs_extra = obs_extra
        # 'lozano': the whole per-agent reward is the paper's Eq. 5 for the chosen next
        # hop (marl_env_lozano_common._lozano_edge_reward); 'default': the shared
        # LunarRoverMeshEnv reward (goal, movement, links, relay credit). 'lozano_bits':
        # Eq. 5 with the gain terms scaled by the share of sendable packets actually sent.
        if reward_mode not in ('default', 'lozano', 'lozano_bits'):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        if reward_mode != 'default' and lozano_reward_cfg is None:
            raise ValueError("reward_mode='lozano' needs lozano_reward_cfg")
        self.reward_mode = reward_mode
        self.lozano_reward_cfg = lozano_reward_cfg
        self._lozano_rewards = {}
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
        obs, rewards, terms, truncs, infos = self._step(actions)
        if self.reward_mode in ('lozano', 'lozano_bits'):
            rewards = {aid: self._lozano_rewards.get(aid, 0.0) for aid in rewards}
        return obs, rewards, terms, truncs, infos

    def _step(self, actions):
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


class LunarRoverMeshLozanoLatticeEnv(LunarRoverMeshLozanoEnv):
    """Same single-edge comm env, but each rover's move comes from radio-map lattice A*
    (ctg.make_astar_lattice_action_fn, cost c + uplink loss) instead of pixel A* + pure
    pursuit, so a Lozano policy can be trained/benchmarked under the navigation the comms
    comparison fixes. The pixel nav_path is still maintained; lattice A* falls back to it
    when its plan is blocked."""
    LATTICE_C = 80.0
    # Disk cache of uplink RSSI columns (maps[:, :, by, bx], before calibration), one 256 KB
    # .npy per (map, BS pixel). The column read touches ~65k pages spread over the 8.6 GB
    # radio-map file; 36 training workers doing it at every episode start thrashed the page
    # cache (2026-12-20). Fill it with examples/precompute_uplink_cache.py.
    UPLINK_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "results", "uplink_cache")

    def _uplink_cache_path(self):
        bx = int(round(float(np.clip(self.base_station.x, 0, self.width - 1))))
        by = int(round(float(np.clip(self.base_station.y, 0, self.height - 1))))
        name = os.path.splitext(os.path.basename(str(self.hm_path)))[0]
        return os.path.join(self.UPLINK_CACHE_DIR, f"{name}_{bx}_{by}.npy")

    def _compute_bs_radio_map_uplink(self):
        if self.radio_model is None:
            return None
        path = self._uplink_cache_path()
        if os.path.exists(path):
            return np.load(path) + self.radio_model.calibration_offset_db
        return super()._compute_bs_radio_map_uplink()

    def heuristic_move_action(self, aid):
        if getattr(self, "_lat_busy", False):          # lattice fallback -> pixel pure pursuit
            return super().heuristic_move_action(aid)
        if getattr(self, "_lat_fn", None) is None:
            from .ctg import make_astar_lattice_action_fn
            self._lat_fn = make_astar_lattice_action_fn(self.LATTICE_C)
        self._lat_busy = True
        try:
            return int(self._lat_fn(self, aid)[0])
        finally:
            self._lat_busy = False
