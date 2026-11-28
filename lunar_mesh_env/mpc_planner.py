# mpc_planner.py

import numpy as np
from typing import List, Tuple, Optional

from .radio_model_nn import RadioMapModelNN


# 8 direction angles matching the env's action encoding
# Action 0 = idle, Actions 1-8 = N, S, W, E, NE, NW, SE, SW
_ACTION_ANGLES = {
    1: np.pi / 2,        # N  (dy=+1)
    2: -np.pi / 2,       # S  (dy=-1)
    3: np.pi,            # W  (dx=-1)
    4: 0.0,              # E  (dx=+1)
    5: np.pi / 4,        # NE
    6: 3 * np.pi / 4,    # NW
    7: -np.pi / 4,       # SE
    8: -3 * np.pi / 4,   # SW
}

# Reverse: sorted list of (angle, action_id) for discretization
_ANGLE_TO_ACTION = sorted(
    [(angle, act) for act, angle in _ACTION_ANGLES.items()],
    key=lambda x: x[0],
)
_DISC_ANGLES = np.array([a for a, _ in _ANGLE_TO_ACTION])
_DISC_ACTIONS = np.array([a for _, a in _ANGLE_TO_ACTION])

# Finite stand-in for a comm-info score when every peer/BS edge is unreachable from a
# candidate position (comm_logits masked to -inf there). An unhandled -inf would
# propagate through `costs -= w_comm_info * (-inf)` into +inf costs, and if every
# sample hits this simultaneously, np.min(costs) becomes inf, costs_shifted becomes
# NaN, MPPI's softmin weights become NaN, and the warm-started `self.nominal` is
# permanently corrupted for the rest of the episode.
_COMM_INFO_NEG_INF_FLOOR = -50.0

# Mirrors marl_env_lozano_common.MAX_DATARATE_MBPS — duplicated rather than imported
# (that module pulls in the full marl_env/PettingZoo stack; this file has no such
# dependency today and _build_comm_info_graph_batch already duplicates that module's
# node-feature layout by the same precedent).
_MAX_DATARATE_MBPS = 100.0


def _angle_to_action(angle: float) -> int:
    """Map a continuous angle (radians) to the nearest discrete action (1-8)."""
    # Wrap angle to [-pi, pi]
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    diffs = np.abs(_DISC_ANGLES - angle)
    # Handle wrap-around at +/- pi
    diffs = np.minimum(diffs, 2 * np.pi - diffs)
    return int(_DISC_ACTIONS[np.argmin(diffs)])


def _action_to_direction(action: int) -> Tuple[float, float]:
    """Return (dx, dy) unit-ish vector for an action, matching the env."""
    if action == 0:
        return 0.0, 0.0
    if action == 1: return 0.0, 1.0
    if action == 2: return 0.0, -1.0
    if action == 3: return -1.0, 0.0
    if action == 4: return 1.0, 0.0
    if action == 5: return 0.707, 0.707
    if action == 6: return -0.707, 0.707
    if action == 7: return 0.707, -0.707
    if action == 8: return -0.707, -0.707
    return 0.0, 0.0


class MPPIPlanner:
    """
    Model Predictive Path Integral (MPPI) planner for lunar rover communication
    optimization. Plans movement trajectories that balance goal navigation with
    mesh network quality using the diffusion radio model as a forward predictor.
    """

    def __init__(
        self,
        radio_model: RadioMapModelNN,
        heightmap: np.ndarray,
        env_width: float = 256.0,
        env_height: float = 256.0,
        horizon: int = 15,
        num_samples: int = 128,
        temperature: float = 1.0,
        noise_sigma: float = 0.8,
        max_dist_per_step: float = 4.0,
        max_incline: float = 1.0,
        min_dbm: float = -82.0,
        w_comm: float = 1.0,
        w_bs: float = 5.0,
        w_goal: float = 2.0,
        w_energy: float = 0.1,
        comm_model=None,
        w_comm_info: float = 0.0,
        agent=None,
        dt_s: float = 0.1,
        bs_decay_rate: float = 0.9,
        radio_batch_size: int = 8,
        radio_eval_stride: int = 3,
        radio_pos_quant: int = 4,
        w_buffer_urgency: float = 0.0,
        buffer_urgency_threshold: float = 0.7,
        seed: Optional[int] = None,
        lozano_obs_extra: Optional[str] = None,
        value_fn=None,
        w_value: float = 0.0,
        mcts: Optional[dict] = None,
    ):
        # Private generator so sampling is reproducible per planner (seed=None
        # keeps it nondeterministic) and never touches the global np.random state.
        self.rng = np.random.default_rng(seed)
        self.radio_model = radio_model
        self.heightmap = heightmap
        self.env_width = env_width
        self.env_height = env_height
        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = temperature
        self.noise_sigma = noise_sigma
        self.max_dist_per_step = max_dist_per_step
        self.max_incline = max_incline
        self.min_dbm = min_dbm

        self.w_comm = w_comm
        self.w_bs = w_bs
        self.w_goal = w_goal
        self.w_energy = w_energy
        # Optional learned comm-value signal from the Lozano GAT-DQN model (see
        # _batch_comm_info_lookup/_run_comm_info_model). comm_model=None or
        # w_comm_info==0.0 skips all of the new code paths entirely — zero overhead
        # when this feature is unused, which is the default.
        self.comm_model = comm_model
        if self.comm_model is not None:
            self.comm_model.eval()   # GAT layers have dropout=0.2; must be off for scoring
        self.w_comm_info = w_comm_info
        # None (default) = node_feats slots 5/6 stay x_norm/y_norm, matching the
        # checkpoint this planner has always loaded. "linkaware" overrides those two
        # slots with live datarate-to-BS / best-datarate-to-peer, mirroring
        # marl_env_lozano_common.py's _build_graph_obs_linkaware exactly, so a
        # lozano_dqn_linkaware checkpoint sees the features it was trained on instead
        # of silently being fed position data in those slots. See
        # _build_comm_info_graph_batch's linkaware block.
        self.lozano_obs_extra = lozano_obs_extra
        self.agent = agent
        self.dt_s = dt_s
        self.bs_decay_rate = bs_decay_rate
        self.radio_batch_size = radio_batch_size
        self.radio_eval_stride = radio_eval_stride
        self.radio_pos_quant = radio_pos_quant
        # Buffer-aware urgency: scales up the BS-seeking reward once self_buffer_fill
        # crosses buffer_urgency_threshold, ramping from 1x (at the threshold) to
        # (1+w_buffer_urgency)x (at a full buffer) — zero overhead when
        # w_buffer_urgency=0.0 (default), matching every other optional-feature
        # convention in this planner (w_comm_info, use_agent_energy, etc.).
        self.w_buffer_urgency = w_buffer_urgency
        self.buffer_urgency_threshold = buffer_urgency_threshold
        # Learned terminal value (lunar_mesh_env/value_fn.py, POLO-style): adds
        # -w_value * V(features at the rollout's final position) to each sample's cost.
        # value_fn=None or w_value==0.0 (default) skips it entirely.
        self.value_fn = value_fn
        self.w_value = w_value
        # MCTS guidance (lunar_mesh_env/mcts_planner.py, mppi_playground-style): a UCT
        # search over heading primitives supplies a waypoint for the goal cost and/or a
        # prior sample. None (default) skips it entirely. Keys override mcts_planner.DEFAULTS.
        if mcts is not None:
            from .mcts_planner import DEFAULTS
            unknown = set(mcts) - set(DEFAULTS)
            if unknown:
                raise ValueError(f"unknown mcts option(s): {sorted(unknown)}")
            mcts = {**DEFAULTS, **mcts}
        self.mcts = mcts
        self._mcts_calls = 0
        self._mcts_waypoint: Optional[np.ndarray] = None
        self.last_mcts: Optional[dict] = None

        # Tracks consecutive steps the rover is in BS coverage
        self.bs_dwell_steps = 0

        # Nominal angle sequence (warm-started between calls)
        self.nominal: Optional[np.ndarray] = None
        self._prev_goal: Optional[Tuple[float, float]] = None

        # Debug: last rollout data (populated when plan() is called)
        self.last_rollout: Optional[dict] = None

    def _init_nominal(self, agent_pos: Tuple[float, float],
                      goal_pos: Tuple[float, float]) -> np.ndarray:
        """Initialize nominal sequence pointing toward the goal."""
        dx = goal_pos[0] - agent_pos[0]
        dy = goal_pos[1] - agent_pos[1]
        angle = np.arctan2(dy, dx)
        return np.full(self.horizon, angle, dtype=np.float64)

    def _rollout_positions(
        self, start: np.ndarray, angles: np.ndarray,
        goal_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Roll out positions for all samples simultaneously.

        Args:
            start: (2,) starting position
            angles: (N, H) angle sequences
            goal_pos: (2,) if provided, trajectories stop advancing once
                      within max_dist_per_step of the goal

        Returns:
            positions: (N, H+1, 2) trajectory positions (includes start)
            valid: (N, H) boolean mask of slope-valid steps
        """
        N, H = angles.shape
        positions = np.zeros((N, H + 1, 2), dtype=np.float64)
        positions[:, 0, :] = start
        valid = np.ones((N, H), dtype=bool)
        # Track which samples have already reached the goal
        arrived = np.zeros(N, dtype=bool)

        hm = self.heightmap
        hm_h, hm_w = hm.shape[:2]

        for k in range(H):
            dx = np.cos(angles[:, k]) * self.max_dist_per_step
            dy = np.sin(angles[:, k]) * self.max_dist_per_step

            new_x = np.clip(positions[:, k, 0] + dx, 0, self.env_width - 1)
            new_y = np.clip(positions[:, k, 1] + dy, 0, self.env_height - 1)

            # Slope check (vectorized)
            cx = np.clip(positions[:, k, 0].astype(int), 0, hm_w - 1)
            cy = np.clip(positions[:, k, 1].astype(int), 0, hm_h - 1)
            nx = np.clip(new_x.astype(int), 0, hm_w - 1)
            ny = np.clip(new_y.astype(int), 0, hm_h - 1)

            z_curr = hm[cy, cx]
            z_next = hm[ny, nx]
            dz = z_next - z_curr

            slope_ok = dz <= self.max_incline
            valid[:, k] = slope_ok

            # Blocked moves stay in place
            final_x = np.where(slope_ok, new_x, positions[:, k, 0])
            final_y = np.where(slope_ok, new_y, positions[:, k, 1])

            # Clamp samples that already reached the goal
            if goal_pos is not None:
                final_x = np.where(arrived, positions[:, k, 0], final_x)
                final_y = np.where(arrived, positions[:, k, 1], final_y)
                dist_to_goal = np.sqrt(
                    (final_x - goal_pos[0]) ** 2 + (final_y - goal_pos[1]) ** 2
                )
                arrived |= dist_to_goal < self.max_dist_per_step

            positions[:, k + 1, 0] = final_x
            positions[:, k + 1, 1] = final_y

        return positions, valid

    def _batch_radio_lookup(
        self, positions: np.ndarray
    ) -> dict:
        """
        Batch-generate radio maps for unique integer positions in the
        rolled-out trajectories. Only evaluates at strided horizon steps
        to limit the number of unique positions. Chunks inference into
        small sub-batches to avoid GPU OOM.

        Args:
            positions: (N, H+1, 2) array of positions

        Returns:
            maps: dict of {(ix, iy): np.ndarray(256, 256)}
        """
        # Only collect positions at the strided evaluation steps
        # (step 0 is start, step 1..H are the rolled-out steps)
        eval_steps = list(range(1, positions.shape[1], self.radio_eval_stride))
        # Always include the last step
        if eval_steps[-1] != positions.shape[1] - 1:
            eval_steps.append(positions.shape[1] - 1)

        subset = positions[:, eval_steps, :]  # (N, num_eval, 2)
        flat = subset.reshape(-1, 2)
        # Quantize to coarser grid to reduce unique positions
        q = self.radio_pos_quant
        ix = np.clip((flat[:, 0] / q).astype(int) * q, 0, int(self.env_width) - 1)
        iy = np.clip((flat[:, 1] / q).astype(int) * q, 0, int(self.env_height) - 1)

        unique_keys = list(set(zip(ix.tolist(), iy.tolist())))

        # Chunked inference to avoid GPU OOM. Maps are taken from the return
        # value of generate_map_batch (cache-aware in RadioMapModelNN, and the
        # only thing RadioMapModelLookup fills) rather than radio_model.cache,
        # which the lookup model never populates.
        maps = {}
        bs = self.radio_batch_size
        for i in range(0, len(unique_keys), bs):
            chunk = unique_keys[i : i + bs]
            batch = self.radio_model.generate_map_batch(
                [(float(x), float(y)) for x, y in chunk], '5.8'
            )
            for key, rm in zip(chunk, batch):
                maps[key] = rm

        return maps

    def _lookup_signal(
        self, radio_maps: dict, from_pos: np.ndarray, to_pos: np.ndarray
    ) -> np.ndarray:
        """
        Look up signal strength from from_pos to to_pos using pre-generated maps.

        Args:
            radio_maps: {(ix, iy): radio_map} dict
            from_pos: (N,2) transmitter positions
            to_pos: (2,) or (N,2) receiver position(s)

        Returns:
            rss: (N,) signal strengths in dBm
        """
        N = from_pos.shape[0]
        rss = np.full(N, -150.0)

        # Quantize transmitter positions to same grid used in _batch_radio_lookup
        q = self.radio_pos_quant
        from_ix = np.clip((from_pos[:, 0] / q).astype(int) * q, 0, int(self.env_width) - 1)
        from_iy = np.clip((from_pos[:, 1] / q).astype(int) * q, 0, int(self.env_height) - 1)

        # Receiver pixel coords
        if to_pos.ndim == 1:
            to_pos = np.broadcast_to(to_pos, (N, 2))
        r_idx = np.clip((to_pos[:, 1] / self.env_height * 255).astype(int), 0, 255)
        c_idx = np.clip((to_pos[:, 0] / self.env_width * 255).astype(int), 0, 255)

        for i in range(N):
            key = (int(from_ix[i]), int(from_iy[i]))
            rm = radio_maps.get(key)
            if rm is not None:
                rss[i] = rm[r_idx[i], c_idx[i]]

        return rss

    def _datarate_norm(self, x1: float, y1: float, x2: float, y2: float) -> float:
        """Live link throughput between two positions, normalized to [0,1] by
        _MAX_DATARATE_MBPS. Scalar lookup (radio_model_lookup.py: microseconds/call
        for the precomputed-lookup backend this repo trains/evaluates with) — exact
        mirror of marl_env_lozano_common.py's _datarate_norm."""
        mbps = self.radio_model.get_throughput_pos(x1, y1, x2, y2)
        return float(np.clip(mbps / _MAX_DATARATE_MBPS, 0.0, 1.0))

    def _build_comm_info_graph_batch(
        self, radio_maps: dict, other_positions: List[np.ndarray],
        other_buffer_fills: List[float], other_bs_connected: List[bool],
        bs_pos: np.ndarray, self_buffer_fill: float,
    ) -> Tuple[list, np.ndarray, np.ndarray]:
        """
        Pure-numpy construction of a batch of hypothetical Lozano graph observations,
        one row per unique quantized candidate (self) position already present in
        radio_maps (the same dedup set _batch_radio_lookup already built — no second
        independent dedup pass). Mirrors marl_env_mlp_gat.py's _build_graph_obs/
        _make_feat's 7-dim feature layout and star adjacency exactly, except node 0
        (self) is the hypothetical rollout position instead of a live agent, and
        reachability reuses _lookup_signal against the already-batched radio_maps
        (no extra radio_model calls) instead of live agent.neighbors/agent.bs_connected,
        which don't exist for a non-live candidate position. Other agents' positions/
        buffers are frozen for the whole plan() call, same precedent as the existing
        throughput cost terms.

        Returns:
            unique_keys: list of (ix, iy) — same keys as radio_maps
            node_feats: (K, max_nodes, 7) float32
            adj: (K, max_nodes) float32
        """
        unique_keys = list(radio_maps.keys())
        K = len(unique_keys)
        num_others = len(other_positions)
        max_nodes = num_others + 2  # self + peers + BS
        if K == 0:
            return [], np.zeros((0, max_nodes, 7), dtype=np.float32), np.zeros((0, max_nodes), dtype=np.float32)

        cand_pos = np.array(unique_keys, dtype=np.float64)  # (K, 2)
        max_dist = np.sqrt(self.env_width ** 2 + self.env_height ** 2)

        node_feats = np.zeros((K, max_nodes, 7), dtype=np.float32)
        adj = np.zeros((K, max_nodes), dtype=np.float32)

        # --- Node 0: self / hypothetical candidate position ---
        rss_bs = self._lookup_signal(radio_maps, cand_pos, bs_pos)
        reachable_bs = rss_bs > self.min_dbm
        dist0 = np.sqrt((cand_pos[:, 0] - bs_pos[0]) ** 2 + (cand_pos[:, 1] - bs_pos[1]) ** 2) / max_dist
        node_feats[:, 0, 0] = 1.0                                    # is_self
        node_feats[:, 0, 2] = reachable_bs.astype(np.float32)        # bs_connected
        node_feats[:, 0, 3] = np.clip(self_buffer_fill, 0.0, 1.0)    # buffer_fill
        node_feats[:, 0, 4] = np.clip(dist0, 0.0, 1.0).astype(np.float32)  # dist_to_lander_norm
        node_feats[:, 0, 5] = (cand_pos[:, 0] / self.env_width).astype(np.float32)   # x_norm
        node_feats[:, 0, 6] = (cand_pos[:, 1] / self.env_height).astype(np.float32)  # y_norm
        adj[:, 0] = 1.0  # self-loop

        # --- Nodes 1..N-2: other rovers (frozen for this plan() call) ---
        for i, other_pos in enumerate(other_positions):
            other_pos = np.asarray(other_pos, dtype=np.float64)
            # Reachability must be "candidate/self can HEAR other" (RX=candidate,
            # TX=other) to match agent.neighbors' convention (marl_env.py's
            # _update_connectivity_batch: `connected[i,j]` = RSSI at i from TX at j,
            # and _handle_communication_step checks `target in agent.neighbors`,
            # i.e. RX=self). radio_maps is keyed by TX=candidate, so it can't answer
            # this — generate one small map with TX=other instead (cheap: one call,
            # reused across all K candidates and shared with pick_comm_edge's single
            # query, since other_pos is frozen for the whole plan() call).
            other_map = self.radio_model.generate_map((float(other_pos[0]), float(other_pos[1])), "5.8")
            r_idx = np.clip((cand_pos[:, 1] / self.env_height * 255).astype(int), 0, 255)
            c_idx = np.clip((cand_pos[:, 0] / self.env_width * 255).astype(int), 0, 255)
            rss_i = other_map[r_idx, c_idx]
            reachable_i = rss_i > self.min_dbm
            dist_i = np.sqrt((other_pos[0] - bs_pos[0]) ** 2 + (other_pos[1] - bs_pos[1]) ** 2) / max_dist
            node_feats[:, i + 1, 2] = float(other_bs_connected[i])
            node_feats[:, i + 1, 3] = float(np.clip(other_buffer_fills[i], 0.0, 1.0))
            node_feats[:, i + 1, 4] = float(np.clip(dist_i, 0.0, 1.0))
            node_feats[:, i + 1, 5] = float(other_pos[0] / self.env_width)
            node_feats[:, i + 1, 6] = float(other_pos[1] / self.env_height)
            adj[:, i + 1] = reachable_i.astype(np.float32)

        # --- Node N-1: base station ---
        node_feats[:, -1, 1] = 1.0   # is_lander
        node_feats[:, -1, 2] = 1.0   # bs_connected (BS is always "connected" to itself)
        node_feats[:, -1, 5] = float(bs_pos[0] / self.env_width)
        node_feats[:, -1, 6] = float(bs_pos[1] / self.env_height)
        adj[:, -1] = reachable_bs.astype(np.float32)

        if self.lozano_obs_extra == "linkaware":
            # Overrides slots 5/6 (x_norm/y_norm above) with live link-quality data,
            # exactly mirroring _build_graph_obs_linkaware's feature choice — a
            # lozano_dqn_linkaware checkpoint was trained expecting datarate there,
            # not position. BS row (node N-1) keeps 0.0/0.0, same as that method's
            # BS row ("doesn't transmit, both datarate slots trivially 0.0").
            #
            # Node 0 (self/candidate): datarate to BS, best datarate to any peer.
            # Scalar per-row loop (K candidates) — get_throughput_pos has no batched
            # form, but K is small here (unique quantized positions only) and each
            # call is microseconds, same cost precedent as the rest of this method.
            for k in range(K):
                cx, cy = float(cand_pos[k, 0]), float(cand_pos[k, 1])
                node_feats[k, 0, 5] = self._datarate_norm(cx, cy, bs_pos[0], bs_pos[1])
                best_peer = 0.0
                for other_pos in other_positions:
                    other_pos = np.asarray(other_pos, dtype=np.float64)
                    best_peer = max(best_peer, self._datarate_norm(cx, cy, other_pos[0], other_pos[1]))
                node_feats[k, 0, 6] = best_peer

            # Nodes 1..N-2 (other rovers): datarate to BS, best datarate to any of
            # their neighbors — mirroring _best_peer_datarate_norm(other,
            # other.neighbors) from the live env, where "neighbors" can include the
            # deciding agent itself. The candidate position IS that agent (K=1 for
            # the real per-step decision in pick_comm_edge); for K>1 rollout-cost
            # batches (only reachable via w_comm_info, which this experiment doesn't
            # use) this treats each candidate as "self, provisionally there."
            for i, other_pos_i in enumerate(other_positions):
                other_pos_i = np.asarray(other_pos_i, dtype=np.float64)
                dr_bs_i = self._datarate_norm(other_pos_i[0], other_pos_i[1], bs_pos[0], bs_pos[1])
                node_feats[:, i + 1, 5] = dr_bs_i
                for k in range(K):
                    cx, cy = float(cand_pos[k, 0]), float(cand_pos[k, 1])
                    best_peer_i = self._datarate_norm(other_pos_i[0], other_pos_i[1], cx, cy)
                    for j, other_pos_j in enumerate(other_positions):
                        if j == i:
                            continue
                        other_pos_j = np.asarray(other_pos_j, dtype=np.float64)
                        best_peer_i = max(best_peer_i, self._datarate_norm(
                            other_pos_i[0], other_pos_i[1], other_pos_j[0], other_pos_j[1]))
                    node_feats[k, i + 1, 6] = best_peer_i

            node_feats[:, -1, 5] = 0.0
            node_feats[:, -1, 6] = 0.0

        return unique_keys, node_feats, adj

    def _comm_info_logits(self, node_feats: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """One batched forward pass of the Lozano GAT-DQN model over K candidate
        positions, returning raw (K, max_nodes) comm-logits (index 0 = hold, 1..N-2 =
        peers, N-1 = BS; unreachable edges are -inf, from the model's own adjacency
        masking). Local torch/model import: mpc_planner.py has no module-level torch
        dependency, so A*/no-comm-info runs never pay for it. Not chunked (unlike
        _batch_radio_lookup's radio_batch_size chunking, which exists specifically to
        bound GPU memory for 256x256 float32 radio maps — this model is tiny and K is
        small, so one call is fine)."""
        import torch
        from .marl_env import LunarRoverMeshEnv

        model = self.comm_model
        K = node_feats.shape[0]

        obs = {
            "graph_node_features": torch.as_tensor(node_feats, dtype=torch.float32),
            "graph_adj": torch.as_tensor(adj, dtype=torch.float32),
            # All-ones: let the model's own adjacency-derived -inf masking (inside
            # comm_logits) do the work, rather than layering a second artificial mask.
            "action_mask": torch.ones(K, model.mask_size, dtype=torch.float32),
        }
        # Scalar keys don't affect comm_logits (they only feed the unused-for-DQN
        # movement head and the value head) — zeros are safe. Shapes are hardcoded
        # from marl_env_mlp_gat.py's observation_space rather than introspected from
        # model.obs_space: RLlib's DQN wrapper reassigns that attribute to a flattened
        # Box post-construction (confirmed empirically), even with
        # _disable_preprocessor_api=True, so it can't be trusted to still expose the
        # original Dict space's .spaces mapping here. Only other_agent_connectivity's
        # size depends on the graph (num_rovers+1 == model.max_nodes); the rest are
        # fixed env-level constants.
        for key, dim in (("buffer_usage", 1), ("goal_vector", 2),
                        ("move_history", LunarRoverMeshEnv.HISTORY_LEN),
                        ("other_agent_connectivity", model.max_nodes), ("position", 2)):
            obs[key] = torch.zeros((K, dim), dtype=torch.float32)

        with torch.no_grad():
            logits, _ = model({"obs": obs}, [], None)
        return logits.numpy()

    def _run_comm_info_model(self, node_feats: np.ndarray, adj: np.ndarray) -> np.ndarray:
        """"Best reachable comm" score (max over peer/BS comm-logits, excluding hold)
        per row — the rollout cost signal. Hold is deliberately excluded here: it's
        trivially available everywhere, so including it would flatten this "how good
        IS this position for comms" signal toward ~0 everywhere. Contrast
        pick_comm_edge, which compares all options including hold for an actual
        transmission decision."""
        comm_logits = self._comm_info_logits(node_feats, adj)
        best = np.max(comm_logits[:, 1:], axis=1)  # exclude hold (index 0)
        return np.nan_to_num(best, nan=_COMM_INFO_NEG_INF_FLOOR,
                             posinf=-_COMM_INFO_NEG_INF_FLOOR, neginf=_COMM_INFO_NEG_INF_FLOOR)

    def pick_comm_edge(
        self, agent_pos: Tuple[float, float], other_positions: List[Tuple[float, float]],
        other_buffer_fills: List[float], other_bs_connected: List[bool],
        bs_pos: Tuple[float, float], self_buffer_fill: float,
    ) -> int:
        """Actual Lozano-style single-edge transmission decision (argmax over ALL
        edges, hold included) at the agent's real current position — unlike the
        rollout cost signal, this is a genuine "what should I do right now" call, one
        real radio_model.generate_map() at the live position (not a rollout batch).

        other_positions/other_buffer_fills/other_bs_connected MUST be sorted the same
        way the checkpoint was trained on (marl_env_lozano.py's _get_non_self_nodes:
        other rovers sorted by ue_id) — unlike _run_comm_info_model's cost signal,
        which only ever takes a max() and so doesn't care about peer ordering, an
        actual edge index is meaningless unless the caller's ordering matches.

        Returns 0 (hold) if comm_model is None, so callers can call this
        unconditionally and treat 0 as "do nothing" either way.
        """
        if self.comm_model is None:
            return 0
        agent_pos = np.asarray(agent_pos, dtype=np.float64)
        bs_pos = np.asarray(bs_pos, dtype=np.float64)
        other_positions = [np.asarray(p, dtype=np.float64) for p in other_positions]
        live_map = self.radio_model.generate_map((float(agent_pos[0]), float(agent_pos[1])), "5.8")
        # Key must match _lookup_signal's own re-quantization of cand_pos (floor to a
        # radio_pos_quant grid), not a plain round — otherwise the dict lookup inside
        # _build_comm_info_graph_batch misses on every call and silently falls back to
        # _lookup_signal's -150.0 dBm default (i.e. every non-hold edge reads as
        # unreachable, collapsing the decision to "hold" almost always).
        q = self.radio_pos_quant
        key = (
            int(np.clip(int(agent_pos[0] / q) * q, 0, int(self.env_width) - 1)),
            int(np.clip(int(agent_pos[1] / q) * q, 0, int(self.env_height) - 1)),
        )
        _, node_feats, adj = self._build_comm_info_graph_batch(
            {key: live_map}, other_positions, other_buffer_fills, other_bs_connected,
            bs_pos, self_buffer_fill,
        )
        logits = self._comm_info_logits(node_feats, adj)
        return int(np.argmax(logits[0]))

    def _batch_comm_info_lookup(
        self, radio_maps: dict, other_positions: List[np.ndarray],
        other_buffer_fills: List[float], other_bs_connected: List[bool],
        bs_pos: np.ndarray, self_buffer_fill: float,
    ) -> dict:
        """Orchestrates graph construction + one batched model call into
        {(ix, iy): comm_info_score}, keyed the same as radio_maps."""
        unique_keys, node_feats, adj = self._build_comm_info_graph_batch(
            radio_maps, other_positions, other_buffer_fills, other_bs_connected,
            bs_pos, self_buffer_fill,
        )
        if not unique_keys:
            return {}
        scores = self._run_comm_info_model(node_feats, adj)
        return dict(zip(unique_keys, scores.tolist()))

    def _lookup_comm_info(self, comm_info_map: dict, pos: np.ndarray) -> np.ndarray:
        """Mirrors _lookup_signal's quantize-then-dict-get pattern. Missing keys
        (shouldn't happen — pos comes from the same eval-step positions
        _batch_radio_lookup already quantized) return 0.0."""
        N = pos.shape[0]
        q = self.radio_pos_quant
        ix = np.clip((pos[:, 0] / q).astype(int) * q, 0, int(self.env_width) - 1)
        iy = np.clip((pos[:, 1] / q).astype(int) * q, 0, int(self.env_height) - 1)
        out = np.zeros(N)
        for i in range(N):
            out[i] = comm_info_map.get((int(ix[i]), int(iy[i])), 0.0)
        return out

    def _throughput_vectorized(self, rss: np.ndarray) -> np.ndarray:
        """Vectorized dBm -> Mbps conversion for 5.8 GHz band."""
        tp = np.zeros_like(rss)
        tp = np.where(rss >= -65, 54.0, tp)
        tp = np.where((rss >= -66) & (rss < -65), 48.0, tp)
        tp = np.where((rss >= -70) & (rss < -66), 36.0, tp)
        tp = np.where((rss >= -74) & (rss < -70), 24.0, tp)
        tp = np.where((rss >= -77) & (rss < -74), 18.0, tp)
        tp = np.where((rss >= -79) & (rss < -77), 12.0, tp)
        tp = np.where((rss >= -81) & (rss < -79), 9.0, tp)
        tp = np.where((rss >= -82) & (rss < -81), 6.0, tp)
        return tp

    def _compute_costs(
        self,
        positions: np.ndarray,
        valid: np.ndarray,
        goal_pos: np.ndarray,
        other_positions: List[np.ndarray],
        bs_pos: np.ndarray,
        radio_maps: dict,
        w_bs_effective: Optional[float] = None,
        comm_info_map: Optional[dict] = None,
        value_context: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Compute MPPI cost for each sample trajectory.

        Args:
            positions: (N, H+1, 2)
            valid: (N, H) slope validity
            goal_pos: (2,)
            other_positions: list of (2,) arrays for other rovers
            bs_pos: (2,)
            radio_maps: pre-built lookup dict
            comm_info_map: optional {(ix,iy): score} from _batch_comm_info_lookup
            value_context: scalars for the learned terminal value's features
                (buffer_fill, t_frac, goals_done_frac); only read when value_fn is set
                and w_value != 0.0

        Returns:
            costs: (N,)
        """
        N = positions.shape[0]
        H = self.horizon
        costs = np.zeros(N)

        # Steps where radio is evaluated (matches _batch_radio_lookup)
        radio_eval_steps = set(range(0, H, self.radio_eval_stride))
        # import pdb; pdb.set_trace()
        if H - 1 not in radio_eval_steps:
            radio_eval_steps.add(H - 1)

        for k in range(H):
            pos_k = positions[:, k + 1, :]       # (N, 2) current step position
            pos_prev = positions[:, k, :]         # (N, 2) previous position

            # --- Terrain infeasibility penalty ---
            costs += np.where(~valid[:, k], 1000.0, 0.0)
            # --- Communication (only at strided steps to match available maps) ---
            if k in radio_eval_steps:
                for other_pos in other_positions:
                    rss = self._lookup_signal(radio_maps, pos_k, np.array(other_pos))
                    tp = self._throughput_vectorized(rss)
                    costs -= self.w_comm * tp

                rss_bs = self._lookup_signal(radio_maps, pos_k, bs_pos)
                tp_bs = self._throughput_vectorized(rss_bs)
                w_bs_eff = w_bs_effective if w_bs_effective is not None else self.w_bs
                costs -= w_bs_eff * tp_bs

                # --- Learned comm-value signal (Lozano GAT-DQN), off by default ---
                if comm_info_map:
                    civ = self._lookup_comm_info(comm_info_map, pos_k)
                    costs -= self.w_comm_info * civ

            # --- Goal progress ---
            dist_prev = np.sqrt(
                (pos_prev[:, 0] - goal_pos[0]) ** 2
                + (pos_prev[:, 1] - goal_pos[1]) ** 2
            )
            dist_curr = np.sqrt(
                (pos_k[:, 0] - goal_pos[0]) ** 2
                + (pos_k[:, 1] - goal_pos[1]) ** 2
            )
            # Negative delta = getting closer = good → subtract to reduce cost
            costs -= self.w_goal * (dist_prev - dist_curr)

            # --- Energy (uses agent's drivetrain model) ---
            if self.agent is not None:
                for i in range(N):
                    energy_j, _ = self.agent.compute_step_energy_joules(
                        curr_xy=(pos_prev[i, 0], pos_prev[i, 1]),
                        next_xy=(pos_k[i, 0], pos_k[i, 1]),
                        dt_s=self.dt_s,
                        max_incline_per_step_m=self.max_incline,
                    )
                    costs[i] += self.w_energy * energy_j

        # --- Terminal cost: remaining distance to goal ---
        final_pos = positions[:, -1, :]
        final_dist = np.sqrt(
            (final_pos[:, 0] - goal_pos[0]) ** 2
            + (final_pos[:, 1] - goal_pos[1]) ** 2
        )
        costs += self.w_goal * final_dist

        # --- Learned terminal value (off by default) ---
        # The final position is always a radio-eval position (H-1 is forced into
        # radio_eval_steps above), so radio_maps already covers it.
        if self.value_fn is not None and self.w_value != 0.0:
            from .value_fn import build_features
            ctx = value_context or {}
            rss_bs = self._lookup_signal(radio_maps, final_pos, bs_pos)
            rss_peers = (np.stack([self._lookup_signal(radio_maps, final_pos, np.asarray(o))
                                   for o in other_positions], axis=1)
                         if other_positions else None)
            # The true goal: with MCTS guidance goal_pos here may be the tree's waypoint.
            feats = build_features(
                final_pos, ctx.get("goal_pos", goal_pos), bs_pos, other_positions, rss_bs, rss_peers,
                buffer_fill=ctx.get("buffer_fill", 0.0), t_frac=ctx.get("t_frac", 0.0),
                goals_done_frac=ctx.get("goals_done_frac", 0.0),
                env_width=self.env_width, env_height=self.env_height,
            )
            costs -= self.w_value * self.value_fn(feats)

        return costs

    def plan(
        self,
        agent_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        other_positions: List[Tuple[float, float]],
        bs_pos: Tuple[float, float],
        self_buffer_fill: float = 0.0,
        other_buffer_fills: Optional[List[float]] = None,
        other_bs_connected: Optional[List[bool]] = None,
        t_frac: float = 0.0,
        goals_done_frac: float = 0.0,
    ) -> int:
        """
        Run one MPPI planning iteration and return the best discrete action.

        Args:
            agent_pos: (x, y) current rover position
            goal_pos: (x, y) navigation goal
            other_positions: list of (x, y) positions of other rovers
            bs_pos: (x, y) base station position
            self_buffer_fill, other_buffer_fills, other_bs_connected: only read when
                comm_model is set and w_comm_info != 0.0 — buffer-fill ratios and
                BS-connectivity snapshots for the Lozano comm-info signal. Ignored
                otherwise, so callers that don't use the feature can omit them.
            t_frac, goals_done_frac: episode progress for the learned terminal value
                (value_fn). Ignored when value_fn is None or w_value == 0.0.

        Returns:
            action: int in [0, 8], discrete movement action
        """
        agent_pos = np.array(agent_pos, dtype=np.float64)
        goal_pos_arr = np.array(goal_pos, dtype=np.float64)
        bs_pos_arr = np.array(bs_pos, dtype=np.float64)
        other_pos_arr = [np.array(p, dtype=np.float64) for p in other_positions]

        # Check if near goal → idle
        dist_to_goal = np.linalg.norm(goal_pos_arr - agent_pos)
        if dist_to_goal < self.max_dist_per_step:
            return 0

        # Initialize or re-initialize nominal if goal changed
        if (self.nominal is None
                or self._prev_goal is None
                or self._prev_goal != goal_pos):
            self.nominal = self._init_nominal(tuple(agent_pos), goal_pos)
            self._prev_goal = goal_pos
            # A new goal invalidates the tree's waypoint; search again on this call.
            self._mcts_calls = 0
            self._mcts_waypoint = None

        N = self.num_samples
        H = self.horizon

        # MCTS guidance (off by default). The waypoint is held between searches, as the
        # playground's client does; the prior only exists on search steps.
        cost_goal = goal_pos_arr
        prior = None
        if self.mcts is not None:
            m = self.mcts
            if self._mcts_calls % max(1, int(m["every"])) == 0:
                from .mcts_planner import pick_waypoint, prior_angles, search
                tree = search(agent_pos, goal_pos_arr, self.heightmap, m, self.max_dist_per_step,
                              self.max_incline, self.env_width, self.env_height,
                              seed=int(self.rng.integers(2**31)), radio_model=self.radio_model,
                              bs_pos=bs_pos_arr)
                self.last_mcts = tree
                if m["inject"] in ("waypoint", "waypoint+prior"):
                    self._mcts_waypoint = pick_waypoint(tree, m["waypoint_dist"], m["waypoint_always"])
                if m["inject"] in ("prior", "waypoint+prior"):
                    prior = prior_angles(tree, m["action_steps"], H)
                elif m["inject"] == "nominal":
                    pa = prior_angles(tree, m["action_steps"], H)
                    if pa is not None:
                        self.nominal = pa
            self._mcts_calls += 1
            if self._mcts_waypoint is not None and dist_to_goal >= m["waypoint_release"]:
                cost_goal = self._mcts_waypoint

        # Sample angle perturbations around the nominal
        noise = self.rng.standard_normal((N, H)) * self.noise_sigma
        angles = self.nominal[np.newaxis, :] + noise  # (N, H)
        if prior is not None:
            # Sample 0 is the tree's path, unperturbed (the playground's `prior`); it
            # competes with the other samples under the same cost.
            angles[0] = prior

        # Roll out positions (clamp at goal to prevent overshoot)
        positions, valid = self._rollout_positions(agent_pos, angles, goal_pos=goal_pos_arr)

        # Batch radio map generation for all rolled-out positions
        radio_maps = self._batch_radio_lookup(positions)

        # Learned comm-value signal (Lozano GAT-DQN), off by default. Keys off the
        # same unique quantized positions radio_maps already built — no second dedup.
        comm_info_map = {}
        if self.comm_model is not None and self.w_comm_info != 0.0:
            comm_info_map = self._batch_comm_info_lookup(
                radio_maps, other_pos_arr,
                other_buffer_fills if other_buffer_fills is not None else [0.0] * len(other_pos_arr),
                other_bs_connected if other_bs_connected is not None else [False] * len(other_pos_arr),
                bs_pos_arr, self_buffer_fill,
            )

        # BS dwell tracking: check if agent is currently in BS coverage
        agent_pos_2d = agent_pos.reshape(1, 2)
        rss_at_agent = self._lookup_signal(radio_maps, agent_pos_2d, bs_pos_arr)
        tp_at_agent = self._throughput_vectorized(rss_at_agent)
        if tp_at_agent[0] > 0:
            self.bs_dwell_steps += 1
        else:
            self.bs_dwell_steps = 0

        # Buffer getting too full -> more urgently reward BS-seeking trajectories.
        # Ramps linearly from 0 at buffer_urgency_threshold to w_buffer_urgency at a
        # full buffer; zero below the threshold, so a comfortably empty buffer sees
        # no behavior change at all.
        if self.w_buffer_urgency != 0.0:
            headroom = max(1e-6, 1.0 - self.buffer_urgency_threshold)
            urgency = np.clip((self_buffer_fill - self.buffer_urgency_threshold) / headroom, 0.0, 1.0)
            buffer_urgency_mult = 1.0 + self.w_buffer_urgency * urgency
        else:
            buffer_urgency_mult = 1.0
        w_bs_effective = self.w_bs * (self.bs_decay_rate ** self.bs_dwell_steps) * buffer_urgency_mult

        # Compute costs
        costs = self._compute_costs(
            positions, valid, cost_goal, other_pos_arr, bs_pos_arr, radio_maps,
            w_bs_effective=w_bs_effective, comm_info_map=comm_info_map,
            value_context={"buffer_fill": self_buffer_fill, "t_frac": t_frac,
                           "goals_done_frac": goals_done_frac, "goal_pos": goal_pos_arr},
        )

        # MPPI weighting
        costs_shifted = costs - np.min(costs)  # numerical stability
        weights = np.exp(-costs_shifted / self.temperature)
        weights_sum = np.sum(weights)
        if weights_sum < 1e-10:
            weights = np.ones(N) / N
        else:
            weights = weights / weights_sum

        # Weighted average to update nominal
        self.nominal = np.sum(weights[:, np.newaxis] * angles, axis=0)

        # Extract first action and discretize
        best_angle = self.nominal[0]
        action = _angle_to_action(best_angle)

        # Validate the chosen action against terrain AND the map boundary.
        # A move that clips back to the current pixel (agent already pinned at
        # x/y 0 or width-1/height-1, heading further outward) is a guaranteed
        # no-op execution-side (env.py's _handle_movement_step clips the same
        # way) but was never flagged invalid here before -- only incline was
        # checked. Unlike an incline block, a boundary no-op isn't penalized by
        # the rollout cost either (rollout positions are clipped the same way,
        # so "keep heading into the wall" scores no worse than genuinely
        # reaching the edge), so nothing discouraged the sampler from
        # re-nominating it next call -- confirmed via direct trace: an
        # aggressively BS-weighted trial pinned a rover at x=255 for 128 of a
        # 154-step span, repeatedly choosing due-East with nothing to escape
        # the local optimum. A*'s equivalent fallback (_is_move_valid in
        # marl_env.py) already checks both; this mirrors that.
        hm = self.heightmap
        cx = int(np.clip(agent_pos[0], 0, hm.shape[1] - 1))
        cy = int(np.clip(agent_pos[1], 0, hm.shape[0] - 1))

        def _move_blocked(adx, ady):
            adist = np.sqrt(adx**2 + ady**2)
            ascale = self.max_dist_per_step / adist
            anx = np.clip(agent_pos[0] + adx * ascale, 0, self.env_width - 1)
            any_ = np.clip(agent_pos[1] + ady * ascale, 0, self.env_height - 1)
            if anx == agent_pos[0] and any_ == agent_pos[1]:
                return True  # boundary no-op
            anxi = int(np.clip(anx, 0, hm.shape[1] - 1))
            anyi = int(np.clip(any_, 0, hm.shape[0] - 1))
            return hm[anyi, anxi] - hm[cy, cx] > self.max_incline

        dx, dy = _action_to_direction(action)
        if (dx != 0 or dy != 0) and _move_blocked(dx, dy):
            # Fall back to goal-directed heuristic with nearby alternatives
            goal_angle = np.arctan2(
                goal_pos[1] - agent_pos[1],
                goal_pos[0] - agent_pos[0]
            )
            for offset in [0, np.pi/4, -np.pi/4, np.pi/2, -np.pi/2]:
                alt_action = _angle_to_action(goal_angle + offset)
                adx, ady = _action_to_direction(alt_action)
                if adx == 0 and ady == 0:
                    continue
                if not _move_blocked(adx, ady):
                    action = alt_action
                    break
            else:
                action = 0  # idle if all blocked

        # Store rollout data for debug visualization
        dx, dy = _action_to_direction(action)
        self.last_rollout = {
            'positions': positions,   # (N, H+1, 2)
            'costs': costs,           # (N,)
            'weights': weights,       # (N,)
            'agent_pos': agent_pos,   # (2,) start position
            'chosen_action': action,
            'chosen_dx_dy': (dx, dy),
            'nominal_angle': best_angle,
        }

        # Warm-start: shift nominal left for next call
        self.nominal = np.append(self.nominal[1:], self.nominal[-1])

        return action