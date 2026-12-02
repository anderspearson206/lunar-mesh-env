# marl_env_lozano_common.py
"""
Shared single-edge comm logic for the two Lozano environments
(LunarRoverMeshLozanoEnv, LunarRoverMeshLozanoRLNavEnv) — previously
copy-pasted independently in both because each fully replaces
_handle_communication_step: their single-edge action semantics (one comm
edge chosen per step) are incompatible with LunarRoverMeshTouchedRewardEnv's
inherited per-target binary-flag semantics, so they can't just call super()
for this and get it for free. That part isn't fixable by deduplication —
what *is* duplication is the two near-identical full overrides, now
collapsed into this one mixin.

Mix this in BEFORE the real env base class (LunarRoverMeshAStarCommEnv /
LunarRoverMeshTouchedRewardEnv) in each subclass's MRO, so these methods
shadow the base's per-target comm semantics the same way each class's own
full override used to.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .marl_env import PACKET_SIZE_BITS, BURST_SIZE_MBITS, BURST_PROBABILITY
from .reward_utils import credit_touched_relay

NODE_FEAT_DIM = 7
# Normalization cap for the new radio-feature slots (obs_extra="linkaware"/
# "lookahead") -- an approximate ceiling on get_throughput_pos's Mbps output
# at close range/strong RSSI in this radio model, used only to keep the
# feature in a stable [0,1] range for the network; values above it clip to
# 1.0 rather than needing an exact bound.
MAX_DATARATE_MBPS = 100.0


class _LozanoSingleEdgeCommMixin:

    def _get_non_self_nodes(self, agent_id):
        """Returns [*other_rovers_sorted_by_ue_id, base_station].

        Index i in this list corresponds to graph node (i+1), so
        action[1] = k maps to non_self[k-1].
        """
        others = sorted(
            [self.agent_map[a] for a in self.possible_agents if a != agent_id],
            key=lambda a: a.ue_id,
        )
        return others + [self.base_station]

    def _lozano_comm_mask(self, agent, non_self):
        """Comm-edge validity mask: [hold (always valid), *edge reachability]."""
        comm_mask = np.ones(len(non_self) + 1, dtype=np.int8)
        for i, target in enumerate(non_self):
            if target is self.base_station:
                comm_mask[i + 1] = 1 if agent.bs_connected else 0
            else:
                rssi = self.radio_model.get_signal_strength(
                    agent.x, agent.y, target.x, target.y)
                comm_mask[i + 1] = 1 if rssi > self.MIN_DBM_THRESHOLD else 0
        return comm_mask

    def _nav_curriculum_hook(self, actions):
        """No-op by default; overridden by LunarRoverMeshLozanoRLNavEnv for its
        eps_nav random-hold-forcing curriculum."""
        return actions

    def _build_graph_obs(self, agent_id):
        """Dispatches on self.radio_aware: False builds the paper-faithful
        variant. True reuses the inherited (MLPGATEnv) implementation, UNLESS
        self.obs_extra selects one of the two radio-feature variants (each
        replacing the inherited implementation's x_norm/y_norm slots with
        live link-quality / path-lookahead data instead) -- obs_extra is only
        meaningful when radio_aware=True; train_dqn_lozano.py's CLI rejects
        the combination of --no-radio with --obs-extra for that reason."""
        if not getattr(self, "radio_aware", True):
            return self._build_graph_obs_paper(agent_id)
        obs_extra = getattr(self, "obs_extra", None)
        if obs_extra == "linkaware":
            return self._build_graph_obs_linkaware(agent_id)
        if obs_extra == "lookahead":
            return self._build_graph_obs_lookahead(agent_id)
        if obs_extra == "peerlookahead":
            return self._build_graph_obs_lookahead(agent_id, peers_future=True)
        return super()._build_graph_obs(agent_id)

    # ------------------------------------------------------------------
    # radio_aware=False: paper-faithful observation (arXiv 2510.20436v1)
    #
    # Node features, 7-dim, paper's own order:
    #   x_n = [1{n=r}, 1{n=L}, 1{e_nL in E}, TTL_n, |B_n|, d(M_n,L), d(n,L)]
    # vs. the radio_aware=True composition (marl_env_mlp_gat.py::_build_graph_obs):
    #   [is_self, is_lander, bs_connected, buffer_fill, dist_to_lander_norm, x_norm, y_norm]
    # Five of seven values are identical (is_self, is_lander, bs_connected,
    # buffer_fill, dist_to_lander_norm), just reordered to match the paper's
    # field order; only the dropped x_norm/y_norm (absolute position, which the
    # paper explicitly does not include) are replaced by TTL_n and
    # d(M_n,L) (region-to-lander distance). Adjacency (graph_adj) is unchanged
    # in both modes -- see the module docstring / plan for why connectivity
    # itself stays RSSI-threshold-based rather than the paper's own distance+
    # line-of-sight rule (no LOS/raycasting mechanism exists in this repo).
    # ------------------------------------------------------------------

    def _compute_bs_ttl_field(self):
        """Once-per-episode (BS position is fixed for the episode) pixel-distance
        field: for every map cell, the distance to the nearest BS-connected cell,
        in step-count units. Used as an approximation of the paper's TTL_n ("steps
        until node n establishes a link to the lander, from precomputed paths to
        objectives") -- this repo has no equivalent "path to the lander" concept
        (A*'s nav_path targets a random sector waypoint, not the BS), so this
        substitutes straight-line pixel distance for path-following distance.
        Not bit-for-bit faithful to the paper (ignores terrain cost and other
        rovers' own movement) -- a documented, accepted approximation."""
        connected = self.bs_radio_map >= self.MIN_DBM_THRESHOLD
        if connected.all():
            return np.zeros_like(self.bs_radio_map, dtype=np.float32)
        if not connected.any():
            # No cell on this map/episode reaches the BS threshold at all --
            # degrade to straight-line distance to the BS itself rather than an
            # undefined distance-transform field.
            yy, xx = np.indices(connected.shape)
            dist_px = np.sqrt((xx - self.base_station.x) ** 2 + (yy - self.base_station.y) ** 2)
        else:
            dist_px = distance_transform_edt(~connected)
        return (dist_px / self.MAX_DIST_PER_STEP).astype(np.float32)

    def _ttl_norm(self, x, y, is_connected):
        if is_connected:
            return 0.0
        # Lazy, per-episode cached (not eager in reset()): the base env's own
        # reset() calls _get_obs() internally to build the initial observations
        # dict BEFORE control returns to this mixin's reset() override below, so
        # computing this only after super().reset() finishes would be too late
        # for that first observation. Computing it here, on first use, and
        # invalidating the cache in reset() sidesteps that ordering constraint.
        if getattr(self, "_bs_ttl_field", None) is None:
            self._bs_ttl_field = self._compute_bs_ttl_field()
        yi = int(np.clip(y, 0, self.height - 1))
        xi = int(np.clip(x, 0, self.width - 1))
        ttl_steps = float(self._bs_ttl_field[yi, xi])
        return float(np.clip(ttl_steps / self.PACKET_TTL, 0.0, 1.0))

    def _region_dist_to_lander_norm(self, node_agent_id):
        """d(M_n, L): distance from node n's own assigned sector's centroid to
        the BS, normalized. Reuses the existing _sector_bounds (marl_env.py) --
        M_n = centroid of node n's sector. With sector_restricted=False (the
        repo default), every agent's sector is the whole map, so this collapses
        to the same constant for every node -- only informative when run with
        sector_restricted=True (see the POC run config)."""
        x0, x1, y0, y1 = self._sector_bounds(node_agent_id)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        max_dist = np.sqrt(self.width ** 2 + self.height ** 2)
        d = np.sqrt((cx - self.base_station.x) ** 2 + (cy - self.base_station.y) ** 2)
        return float(np.clip(d / max_dist, 0.0, 1.0))

    def _build_graph_obs_paper(self, agent_id):
        agent  = self.agent_map[agent_id]
        others = sorted(
            [self.agent_map[a] for a in self.possible_agents if a != agent_id],
            key=lambda a: a.ue_id,
        )
        bs_x, bs_y = self.base_station.x, self.base_station.y
        max_dist  = np.sqrt(self.width ** 2 + self.height ** 2)
        MAX_NODES = len(self.possible_agents) + 1

        node_feats = np.zeros((MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
        adj        = np.zeros(MAX_NODES, dtype=np.float32)

        def _make_feat(is_self, is_lander, x, y, bs_connected, buf_fill, ttl, region_dist):
            dist = np.sqrt((x - bs_x) ** 2 + (y - bs_y) ** 2) / max_dist
            return [
                float(is_self),
                float(is_lander),
                float(bs_connected),
                float(ttl),
                float(np.clip(buf_fill, 0.0, 1.0)),
                float(region_dist),
                float(np.clip(dist, 0.0, 1.0)),
            ]

        # Node 0: self
        dtn = agent.payload_manager.get_state()
        buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
        ttl = self._ttl_norm(agent.x, agent.y, agent.bs_connected)
        region_dist = self._region_dist_to_lander_norm(agent_id)
        node_feats[0] = _make_feat(True, False, agent.x, agent.y, agent.bs_connected,
                                   buf, ttl, region_dist)
        adj[0] = 1.0  # self-loop

        # Nodes 1..N-2: other rovers sorted by ue_id
        for i, other in enumerate(others):
            dtn = other.payload_manager.get_state()
            buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
            ttl = self._ttl_norm(other.x, other.y, other.bs_connected)
            region_dist = self._region_dist_to_lander_norm(other.id)
            node_feats[i + 1] = _make_feat(False, False, other.x, other.y, other.bs_connected,
                                           buf, ttl, region_dist)
            adj[i + 1] = 1.0 if other in agent.neighbors else 0.0

        # Node N-1: base station (lander). d(M_L, L) := 0.0 (the lander's own region).
        node_feats[-1] = _make_feat(False, True, bs_x, bs_y, True, 0.0, 0.0, 0.0)
        adj[-1] = 1.0 if agent.bs_connected else 0.0

        return node_feats, adj

    # ------------------------------------------------------------------
    # obs_extra (only meaningful when radio_aware=True): two more node-
    # feature variants, each replacing the inherited implementation's
    # x_norm/y_norm with live radio-derived data instead of position.
    # NODE_FEAT_DIM stays 7 in both -- TorchMLPGATLozanoModel is reused
    # unchanged, no new model class/checkpoint-shape concerns.
    # ------------------------------------------------------------------

    def _datarate_norm(self, x1, y1, x2, y2):
        """Live link throughput between two positions, normalized to [0,1] by
        MAX_DATARATE_MBPS. Cheap: the precomputed lookup radio model
        (RadioMapModelLookup, what this repo actually trains/evaluates with)
        indexes a precomputed array -- microseconds per call, not live NN
        inference -- the same cost _lozano_comm_mask/_get_obs's per-target
        calls already pay every step for the action mask."""
        mbps = self.radio_model.get_throughput_pos(x1, y1, x2, y2)
        return float(np.clip(mbps / MAX_DATARATE_MBPS, 0.0, 1.0))

    def _best_peer_datarate_norm(self, node, neighbors):
        """Max normalized datarate from `node`'s position to any of its
        current neighbors (0.0 if it has none)."""
        if not neighbors:
            return 0.0
        return max(self._datarate_norm(node.x, node.y, n.x, n.y) for n in neighbors)

    def _build_graph_obs_linkaware(self, agent_id):
        """obs_extra="linkaware": replaces x_norm/y_norm with live link-
        quality data -- datarate to BS and the best datarate to any
        currently-visible peer -- so the policy can tell a strong link from
        one that's merely above the connectivity threshold, instead of only
        seeing the binary bs_connected flag. Computed identically for every
        node from that node's own position/neighbor set (same as
        bs_connected/buffer_fill already are) -- current state is fine to
        expose for any node, unlike obs_extra="lookahead" below."""
        agent  = self.agent_map[agent_id]
        others = sorted(
            [self.agent_map[a] for a in self.possible_agents if a != agent_id],
            key=lambda a: a.ue_id,
        )
        bs_x, bs_y = self.base_station.x, self.base_station.y
        max_dist   = np.sqrt(self.width ** 2 + self.height ** 2)
        MAX_NODES  = len(self.possible_agents) + 1

        node_feats = np.zeros((MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
        adj        = np.zeros(MAX_NODES, dtype=np.float32)

        def _make_feat(is_self, is_lander, x, y, bs_connected, buf_fill, dr_bs, dr_peer):
            dist = np.sqrt((x - bs_x) ** 2 + (y - bs_y) ** 2) / max_dist
            return [
                float(is_self),
                float(is_lander),
                float(bs_connected),
                float(np.clip(buf_fill, 0.0, 1.0)),
                float(np.clip(dist, 0.0, 1.0)),
                dr_bs,
                dr_peer,
            ]

        # Node 0: self
        dtn = agent.payload_manager.get_state()
        buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
        dr_bs = self._datarate_norm(agent.x, agent.y, bs_x, bs_y)
        dr_peer = self._best_peer_datarate_norm(agent, agent.neighbors)
        node_feats[0] = _make_feat(True, False, agent.x, agent.y, agent.bs_connected,
                                   buf, dr_bs, dr_peer)
        adj[0] = 1.0  # self-loop

        # Nodes 1..N-2: other rovers sorted by ue_id
        for i, other in enumerate(others):
            dtn = other.payload_manager.get_state()
            buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
            dr_bs = self._datarate_norm(other.x, other.y, bs_x, bs_y)
            dr_peer = self._best_peer_datarate_norm(other, other.neighbors)
            node_feats[i + 1] = _make_feat(False, False, other.x, other.y, other.bs_connected,
                                           buf, dr_bs, dr_peer)
            adj[i + 1] = 1.0 if other in agent.neighbors else 0.0

        # Node N-1: base station -- doesn't transmit, both datarate slots trivially 0.0
        node_feats[-1] = _make_feat(False, True, bs_x, bs_y, True, 0.0, 0.0, 0.0)
        adj[-1] = 1.0 if agent.bs_connected else 0.0

        return node_feats, adj

    _LOOKAHEAD_STEPS = 5

    def _future_bs_datarate_norm(self, agent):
        """Best datarate to BS over the next _LOOKAHEAD_STEPS waypoints of
        agent's OWN already-computed A* nav_path -- the radio model is a
        precomputed lookup table, so this is an exact future value, not an
        estimate inferred from history. Falls back to the agent's current
        datarate if nav_path is empty or doesn't hold (x,y) waypoints (e.g.
        LunarRoverMeshLozanoMPCEnv stubs nav_path=[True] for MPPI-driven
        movement -- nav_path's shape isn't guaranteed uniform across
        movement backends, only for the A*-driven envs this mode targets)."""
        bs_x, bs_y = self.base_station.x, self.base_station.y
        best = None
        for wp in agent.nav_path[:self._LOOKAHEAD_STEPS]:
            if not (isinstance(wp, (tuple, list)) and len(wp) == 2):
                continue
            wx, wy = wp
            dr = self._datarate_norm(wx, wy, bs_x, bs_y)
            best = dr if best is None else max(best, dr)
        if best is None:
            return self._datarate_norm(agent.x, agent.y, bs_x, bs_y)
        return best

    def _build_graph_obs_lookahead(self, agent_id, peers_future=False):
        """obs_extra="lookahead": first new slot is the same current
        datarate-to-BS as "linkaware" (current state, fine to share across
        every node). Second slot, the best datarate to BS over the agent's
        own next few A* waypoints, is populated ONLY for the self node
        (node 0) -- every other node's row gets 0.0 there. Explicit scope:
        the observing agent sees its own future path, never a peer's.

        obs_extra="peerlookahead" (peers_future=True): same two slots, but
        every rover row gets its own connectivity potential -- the best
        datarate to BS over THAT rover's next few A* waypoints -- so the
        policy can tell a peer that is about to reach coverage (a good relay
        even if not connected yet) from one that is not."""
        agent  = self.agent_map[agent_id]
        others = sorted(
            [self.agent_map[a] for a in self.possible_agents if a != agent_id],
            key=lambda a: a.ue_id,
        )
        bs_x, bs_y = self.base_station.x, self.base_station.y
        max_dist   = np.sqrt(self.width ** 2 + self.height ** 2)
        MAX_NODES  = len(self.possible_agents) + 1

        node_feats = np.zeros((MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
        adj        = np.zeros(MAX_NODES, dtype=np.float32)

        def _make_feat(is_self, is_lander, x, y, bs_connected, buf_fill, dr_bs, dr_future):
            dist = np.sqrt((x - bs_x) ** 2 + (y - bs_y) ** 2) / max_dist
            return [
                float(is_self),
                float(is_lander),
                float(bs_connected),
                float(np.clip(buf_fill, 0.0, 1.0)),
                float(np.clip(dist, 0.0, 1.0)),
                dr_bs,
                dr_future,
            ]

        # Node 0: self -- the only row with a real future-lookahead value (unless peers_future)
        dtn = agent.payload_manager.get_state()
        buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
        dr_bs = self._datarate_norm(agent.x, agent.y, bs_x, bs_y)
        dr_future = self._future_bs_datarate_norm(agent)
        node_feats[0] = _make_feat(True, False, agent.x, agent.y, agent.bs_connected,
                                   buf, dr_bs, dr_future)
        adj[0] = 1.0  # self-loop

        # Nodes 1..N-2: other rovers -- future slot stays 0.0 unless peers_future
        for i, other in enumerate(others):
            dtn = other.payload_manager.get_state()
            buf = float(dtn["payload_size"]) / max(float(dtn["buffer_size"]), 1.0)
            dr_bs = self._datarate_norm(other.x, other.y, bs_x, bs_y)
            dr_future = self._future_bs_datarate_norm(other) if peers_future else 0.0
            node_feats[i + 1] = _make_feat(False, False, other.x, other.y, other.bs_connected,
                                           buf, dr_bs, dr_future)
            adj[i + 1] = 1.0 if other in agent.neighbors else 0.0

        # Node N-1: base station -- trivial 0.0 for both new slots
        node_feats[-1] = _make_feat(False, True, bs_x, bs_y, True, 0.0, 0.0, 0.0)
        adj[-1] = 1.0 if agent.bs_connected else 0.0

        return node_feats, adj

    def reset(self, *args, **kwargs):
        # Invalidate the cached TTL field BEFORE super().reset() runs (which
        # internally calls _get_obs() to build the initial observations dict,
        # before this method gets control back) -- _ttl_norm recomputes it
        # lazily on first use each episode (BS position is fixed per episode,
        # so it's safe to reuse within one episode but must not leak into the
        # next, where the BS has moved).
        self._bs_ttl_field = None
        return super().reset(*args, **kwargs)

    def _handle_communication_step(self, actions, rewards, infos):
        actions = self._nav_curriculum_hook(actions)
        prev_received = set(self.base_station.packets_received)

        spray_copies = self.spray_copies if self.routing_protocol == 'spray_and_wait' else 1
        active_agents = [
            self.agent_map[aid] for aid in actions
            if self.agent_map[aid].energy > 0
        ]

        # Network state sync — standardized on the incremental sync_bs_knowledge
        # (previously only LunarRoverMeshLozanoRLNavEnv used this; LozanoEnv used
        # a full-set re-union, agent.network_state["BS_0"].update(...), which is
        # functionally equivalent but does more work every step).
        for agent in active_agents:
            if agent.bs_connected:
                agent.sync_bs_knowledge(self.base_station)
        for agent in active_agents:
            for neighbor in agent.neighbors:
                agent.merge_network_state(neighbor.network_state)

        # Buffer cleanup
        for agent in active_agents:
            agent.cleanup_buffer()
            agent.drop_expired_packets(self.sim_time)

        # Per-agent comm + packet generation
        for agent_id, action in actions.items():
            agent = self.agent_map[agent_id]
            if agent.energy <= 0:
                continue

            # action may be scalar (LozanoEnv's discrete action_type, wrapped to
            # [move, edge] by its own step() before reaching here) or already
            # [*, edge]-shaped (LozanoEnv's multidiscrete mode, or LozanoRLNavEnv's
            # [move, edge] MultiDiscrete action) — handle both.
            edge_idx = int(action[1] if np.ndim(action) > 0 else action)
            if edge_idx > 0:
                non_self = self._get_non_self_nodes(agent_id)
                target = non_self[edge_idx - 1]

                if target is self.base_station:
                    reachable = agent.bs_connected
                else:
                    reachable = target in agent.neighbors

                if reachable:
                    pre = self.base_station.num_packets_received
                    sent_ids = agent.send_packets_to_target(target, self.STEP_LENGTH, self.sim_time)
                    # packet_tx_log — standardized on always logging (previously only
                    # LunarRoverMeshLozanoRLNavEnv did; purely additive diagnostic
                    # data, no effect on reward/obs/action).
                    for pid in sent_ids:
                        self.packet_tx_log.append(
                            {"sender": agent_id, "target": target.id, "packet_id": pid})
                    delivered = self.base_station.num_packets_received - pre
                    if delivered > 0:
                        rewards[agent_id] += delivered * self.REWARD_PACKET_DELIVERY
                    link_color = 'cyan' if target is self.base_station else 'green'
                    self.custom_links[(agent, target)] = link_color

            # Packet generation (same as base)
            if self.packet_mode == 'boolean':
                if (np.random.rand() < self.PACKET_GEN_PROB
                        and not self.mission_done.get(agent_id, False)):
                    agent.generate_packet(
                        size=10, time_to_live=self.PACKET_TTL,
                        destination="BS_0", time=self.sim_time,
                        spray_copies=spray_copies,
                    )
            else:
                bits_needed = self.TELEMETRY_RATE_MBPS * self.STEP_LENGTH * 1e6
                num_telemetry = int(bits_needed / PACKET_SIZE_BITS)
                for _ in range(num_telemetry):
                    agent.generate_packet(
                        size=PACKET_SIZE_BITS, time_to_live=self.PACKET_TTL,
                        destination="BS_0", time=self.sim_time,
                        spray_copies=spray_copies,
                    )
                if np.random.rand() < BURST_PROBABILITY:
                    bits_burst = BURST_SIZE_MBITS * 1e6
                    num_burst = int(bits_burst / PACKET_SIZE_BITS)
                    dtn_state = agent.payload_manager.get_state()
                    space_left = dtn_state['buffer_size'] - dtn_state['payload_size']
                    packets_to_gen = min(num_burst, int(space_left / PACKET_SIZE_BITS))
                    for _ in range(packets_to_gen):
                        agent.generate_packet(
                            size=PACKET_SIZE_BITS, time_to_live=self.PACKET_TTL,
                            destination="BS_0", time=self.sim_time,
                            spray_copies=spray_copies,
                        )

        # Touched-based relay credit (mirrors LunarRoverMeshTouchedRewardEnv)
        new_ids = self.base_station.packets_received - prev_received
        credit_touched_relay(self, rewards, new_ids)

        return actions, rewards, infos
