"""
Lozano-style single-edge comm decision, MPPI-driven movement.

LunarRoverMeshLozanoEnv (marl_env_lozano.py) and its parent LunarRoverMeshAStarCommEnv
(marl_env_astar_comm.py) both get a rover's move via self.heuristic_move_action(aid) —
a single polymorphic hook. Overriding just that method here swaps the movement source
from A*'s pure-pursuit heuristic to an MPPIPlanner, without touching either file or
duplicating any of the comm-decision logic (obs/action spaces, _get_obs,
_handle_communication_step, reward) — all of it is inherited unchanged.

Exists so the comm policy can be trained under the SAME movement distribution it's
actually deployed under (lunar_mesh_env/algorithms.py's make_mpc_action_fn with
use_lozano_routing=True). Training against A*'s trajectories (the default
LunarRoverMeshLozanoEnv) and then deploying under MPPI's trajectories is a
train/deploy distribution mismatch — confirmed to badly degrade delivery (11.5% vs
81.1% for epidemic-routed MPC on the same checkpoint; see the comm_info_v1 tuning
study's lozano-routing benchmark comparison).
"""

from .marl_env_lozano import LunarRoverMeshLozanoEnv


class LunarRoverMeshLozanoMPCEnv(LunarRoverMeshLozanoEnv):

    def __init__(self, *args, mpc_cfg=None, **kwargs):
        self._mpc_cfg_raw = dict(mpc_cfg or {})
        self._planners = {}
        super().__init__(*args, **kwargs)

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._rebuild_planners()
        return obs, info

    def _rebuild_planners(self):
        from .mpc_planner import MPPIPlanner
        # Not MPPIPlanner constructor args. comm_info_checkpoint/w_comm_info/
        # use_lozano_routing configure the *separate* rollout-cost-signal / real-edge-
        # decision features used when MPC drives an ordinary env — meaningless here,
        # since this env's own DQN action already IS the comm decision being trained.
        cfg = {k: v for k, v in self._mpc_cfg_raw.items()
              if k not in ("use_agent_energy", "comm_info_checkpoint", "w_comm_info",
                          "use_lozano_routing")}
        use_agent_energy = self._mpc_cfg_raw.get("use_agent_energy", True)
        self._planners = {}
        for i, aid in enumerate(self.possible_agents):
            agent = self.agent_map[aid]
            self._planners[aid] = MPPIPlanner(
                radio_model=self.radio_model, heightmap=self.heightmap,
                env_width=self.width, env_height=self.height,
                max_dist_per_step=self.MAX_DIST_PER_STEP, max_incline=self.MAX_INCLINE_PER_STEP,
                min_dbm=self.MIN_DBM_THRESHOLD, agent=agent if use_agent_energy else None,
                # Same env seed -> same MPPI noise; offset per rover, matching
                # algorithms.py's make_mpc_action_fn.
                seed=self.seed + i,
                **cfg,
            )

    def heuristic_move_action(self, agent_id):
        """Overrides LunarRoverMeshEnv's A* pure-pursuit heuristic — the one hook
        point both AStarCommEnv.step() and LunarRoverMeshLozanoEnv's discrete-mode
        step() call to get each rover's move."""
        agent = self.agent_map[agent_id]
        others = [(o.x, o.y) for oid, o in self.agent_map.items() if oid != agent_id]
        return self._planners[agent_id].plan(
            (agent.x, agent.y), (agent.goal_x, agent.goal_y),
            others, (self.base_station.x, self.base_station.y),
        )

    def _compute_path(self, agent):
        """No-op: agent.nav_path is an A*-internal bookkeeping field MPPI never
        reads. Without this override, LunarRoverMeshLozanoEnv's discrete-mode step()
        (and AStarCommEnv.reset()) would recompute a real, unused A* path every time
        nav_path is empty — wasted search work on every step, not just once per
        episode, since nothing here ever consumes nav_path to clear the "empty"
        check the way A*-driven movement does. Setting a non-empty sentinel makes it
        fire once per episode (at reset) and never again."""
        agent.nav_path = [True]
