# marl_env.py

import os
import numpy as np
import functools
import gymnasium
import yaml
from gymnasium import spaces
from pettingzoo import ParallelEnv
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import pygame
from collections import defaultdict
import random

from .marl_entities import MarlMeshDTNAgent as MeshAgent, BaseStation
from .radio_model_nn import RadioMapModelNN


def _load_config():
    """conf/config.yaml, with {} as fallback when the file is missing so behavior is
    unchanged (all callers below supply their own defaults). Also merges in
    conf/planner/ppo.yaml under the `ppo` key, mirroring
    lunar_mesh_env.algorithms.load_config() — duplicated here (not imported) since
    algorithms.py imports LunarRoverMeshEnv from this module's package, so importing
    it back from here would be circular."""
    conf_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conf")
    config_path = os.path.join(conf_dir, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
    else:
        config = {}
    ppo_path = os.path.join(conf_dir, "planner", "ppo.yaml")
    if os.path.exists(ppo_path):
        with open(ppo_path) as f:
            config["ppo"] = yaml.safe_load(f) or {}
    return config


_config = _load_config()
_dtn_cfg = _config.get("dtn", {})
_reward_cfg = _config.get("ppo", {}).get("rewards", {})

PACKET_SIZE_BITS = _dtn_cfg.get("packet_size_bits", 10000000)
BURST_SIZE_MBITS = _dtn_cfg.get("burst_size_mbits", 10.0)         # A "science event" generates 50 Mb of data
TELEMETRY_RATE_MBPS = _dtn_cfg.get("telemetry_rate_mbps", 10.0)   # Default background data rate, in Mbps
BURST_PROBABILITY = _dtn_cfg.get("burst_probability", 0.0)
BUFFER_CAPACITY_BITS = _dtn_cfg.get("buffer_capacity_bits", 100*1024**3)   # per-rover DTN buffer, in bits

def set_seed(seed=42):
    """Sets all possible seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

class LunarRoverMeshEnv(ParallelEnv):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "lunar_mesh_v1",
        "render_fps": 4
    }

    HISTORY_LEN = _config.get("history_len", 4)          # number of past movement actions kept in observation
    PACKET_TTL  = _dtn_cfg.get("packet_ttl", 50)          # steps before an undelivered packet expires
    # Rate-limited epidemic/spray routing: False = each link gets its full datarate at once
    # (one radio per link); True = a rover's links time-share one radio (see _apply_routing_protocol).
    ROUTING_SHARED_AIRTIME = False
    ROUTING_AIRTIME_BS_FIRST = False   # with shared airtime: a usable BS uplink takes all of it

    def __init__(self,
                 hm_path='../radio_data_2/radio_data_2/hm/hm_18.npy',
                 radio_model: RadioMapModelNN = None,
                 num_agents=3,
                 radio_bias=0.0,
                 render_mode=None,
                 num_goals = 1000,
                 packet_mode = 'boolean',
                 buffer_capacity_bits = BUFFER_CAPACITY_BITS,
                 data_rate_mbps = TELEMETRY_RATE_MBPS,
                 routing_protocol: str = 'none',
                 spray_copies: int = 4,
                 routing_bw_limit: bool = True,
                 seed=206,
                 seed_pool=None,
                 sector_restricted: bool = False,
                 min_dbm_threshold: float = None,
                 agent_sectors: dict = None,
                 bs_pos: tuple = None,
                 burst_probability: float = None,
                 burst_size_mbits: float = None,
                 scripted_paths: dict = None,
                 free_mask: np.ndarray = None,
                 relay_agents=None):

        self.render_mode = render_mode
        self.hm_path = hm_path
        self.radio_model = radio_model
        self.radio_bias = radio_bias
        self.sector_restricted = sector_restricted
        # Explicit per-agent (x_min,x_max,y_min,y_max) override — e.g. "confine this
        # rover to a named crater region" rather than an auto-computed equal strip.
        # Takes precedence over sector_restricted's own strip computation below.
        self._agent_sectors_override = agent_sectors
        # Fixed base-station position (skips reset()'s random uniform placement) —
        # e.g. "place the BS far from a specific rover's confined region."
        self.bs_pos_override = bs_pos
        # agent_id -> path_graph.ScriptedRoute: those rovers ignore their actions and
        # follow the route at a fixed speed (e.g. "mushrs" confined to asphalt), with
        # goals along the route. Everyone else is planned as usual.
        self.scripted_paths = dict(scripted_paths or {})
        self.scripted_agents = frozenset(self.scripted_paths)
        # Optional (H, W) bool: start/goal sampling for free-roaming rovers only lands
        # on True pixels (e.g. not on water). Movement is not restricted by it.
        self.free_mask = free_mask
        # Rovers with no goals and no data of their own: they just carry/forward the others'
        # packets (a pure relay). Their start is sampled in their sector (no start/goal
        # separation), they never complete goals, and generate no packets, so
        # packets_generated / delivery_ratio then refer to the other rovers' traffic only.
        self.relay_agents = frozenset(relay_agents or ())
        # conf/config.yaml's dtn.burst_probability, overridable per-instance (e.g. a
        # scenario that wants bursty traffic on regardless of the shared config default).
        self.BURST_PROBABILITY = burst_probability if burst_probability is not None else BURST_PROBABILITY
        self.BURST_SIZE_MBITS = burst_size_mbits if burst_size_mbits is not None else BURST_SIZE_MBITS
        self.num_goals = num_goals
        self.packet_mode = packet_mode
        self.seed = seed
        # Optional list[int]: if set, reset() draws a random seed from this
        # pool each episode (when the caller doesn't pass an explicit seed=),
        # instead of reusing self.seed forever. A fixed single seed makes
        # every episode's spawn/goal sequence identical, which lets a policy
        # memorize a fixed waypoint path instead of learning to navigate to
        # wherever the current goal actually is.
        self.seed_pool = seed_pool
        set_seed(self.seed)
        # Physics constants
        self.width = 256.0 
        self.height = 256.0
        
        # this was pulled from the viper 
        self.ROVER_SPEED = 0.2
        # 
        self.STEP_LENGTH = 20
        self.METERS_PER_PIXEL = 1.0
        self.MAX_DIST_PER_STEP = (self.ROVER_SPEED * self.STEP_LENGTH) / self.METERS_PER_PIXEL

        # restricts movement on steep inclines
        self.MAX_INCLINE_PER_STEP = self.MAX_DIST_PER_STEP*0.25

        # A*'s pure-pursuit path follower (heuristic_move_action) can lock into a
        # stable back-and-forth limit cycle: its fixed lookahead radius picks a
        # different path node as the steering target depending on which side of the
        # radius boundary the agent's (oscillating) position falls on, while the
        # path-trim step in _handle_movement_step never advances past a node that
        # keeps testing as "closest" to both oscillating positions. Net effect: valid
        # moves, zero net progress, nav_path never recomputed (it's never empty). If
        # distance-to-goal hasn't improved in this many steps, force a fresh replan.
        self.STAGNATION_REPLAN_STEPS = 10

        # heuristic_move_action's pure-pursuit lookahead target distance. Was a bare
        # 1.5x literal — close enough to MAX_DIST_PER_STEP (one step) that consecutive
        # positions can straddle the cutoff for the same pair of path nodes on
        # successive calls, flipping the selected target between "behind" and "ahead"
        # and producing a stable back-and-forth oscillation (see STAGNATION_REPLAN_STEPS
        # comment — that's a mitigation for this; this constant is a first attempt at
        # addressing the root cause by looking further ahead, so a single step's worth
        # of position change is a smaller fraction of the lookahead distance).
        self.PURSUIT_LOOKAHEAD_RADIUS = self.MAX_DIST_PER_STEP * 3.0

        # move-command pairs that exactly undo each other (N<->S, W<->E, NE<->SW,
        # NW<->SE) — used by heuristic_move_action's fallback search to avoid
        # resolving two adjacent terrain-constrained positions into a stable
        # back-and-forth reversal (see check_order comment there).
        self.OPPOSITE_MOVE = {1: 2, 2: 1, 3: 4, 4: 3, 5: 8, 6: 7, 7: 6, 8: 5}

        # precomputed displacements for actions 1-8 (N S W E NE NW SE SW)
        # all unit directions scaled by MAX_DIST_PER_STEP
        _s = self.MAX_DIST_PER_STEP
        _d = _s * 0.7071067811865476
        self._move_dx = np.array([0., 0., -_s, _s,  _d, -_d,  _d, -_d])
        self._move_dy = np.array([_s, -_s, 0., 0.,  _d,  _d, -_d, -_d])


        # Energy & Rewards. Values are conf/planner/ppo.yaml's `rewards:` section
        # (only PPO reads them; A*/MPPI/random still compute rewards each step but
        # ignore the values), with these literals as fallback if that file is missing.
        r = _reward_cfg
        self.START_ENERGY = 5000000.0
        self.COST_MOVE_PER_STEP = r.get("cost_move_per_step", 5.0)
        self.COST_TX_5G_PER_STEP = r.get("cost_tx_5g_per_step", 0.0)
        self.COST_TX_415_PER_STEP = r.get("cost_tx_415_per_step", 0.0)
        self.COST_IDLE_PER_STEP = r.get("cost_idle_per_step", 0.1)
        self.EP_MAX_TIME = 20000
        # conf/config.yaml's min_dbm_threshold — look at get_throughput_rss() in
        # radio_model_nn.py for where this value comes from. The constructor arg lets
        # a caller override it per-env-instance (e.g. examples/benchmark.py's
        # --min-dbm-threshold) without touching the shared config file.
        self.MIN_DBM_THRESHOLD = (min_dbm_threshold if min_dbm_threshold is not None
                                  else _config.get("min_dbm_threshold", -82.0))
        # Per-step reward for holding a live link to any peer rover (agent.neighbors
        # non-empty), symmetric to REWARD_BS_LINK below but for rover-to-rover links.
        self.REWARD_PEER_LINK = r.get("reward_peer_link", 1.0)
        self.REWARD_BS_LINK = r.get("reward_bs_link", 15.0)
        self.TELEMETRY_RATE_MBPS = data_rate_mbps
        self.REWARD_GOAL_ARRIVAL = r.get("reward_goal_arrival", 100.0)
        self.REWARD_DIST_SCALE = r.get("reward_dist_scale", 2.0)
        # Only used by LunarRoverMeshTouchedRewardEnv and its subclasses (touched-based
        # relay credit) — harmless no-op for every other env, but config-driven here
        # (rather than a class attribute override on TouchedRewardEnv) so it's tunable
        # the same way as every other reward weight.
        self.REWARD_RELAY = r.get("reward_relay", 10.0)
        self.PENALTY_FAIL = r.get("penalty_fail", -0.1)
        self.PENALTY_INVALID_MOVE = r.get("penalty_invalid_move", -1.0)
        self.REWARD_COVERAGE_PER_PIXEL = r.get("reward_coverage_per_pixel", 0.0)

        # DTN config
        self.PACKET_GEN_PROB = 0.5
        self.REWARD_PACKET_DELIVERY = r.get("reward_packet_delivery", 0.0)
        self.REWARD_LOW_BUFFER = r.get("reward_low_buffer", 0.0)  # per-step reward × (1 - buffer_fill); 0 = disabled
        self.PENALTY_BUFFER_OVERFLOW = r.get("penalty_buffer_overflow", 0.0)
        self.routing_protocol = routing_protocol  # 'none' | 'epidemic' | 'spray_and_wait'
        self.spray_copies = spray_copies
        self.routing_bw_limit = routing_bw_limit


        self.base_station = BaseStation(x=0.0, y=0.0)

        

        
        # Load Heightmap
        self.heightmap = None
        try:
            self.heightmap = np.load(self.hm_path).astype(np.float32)
        except Exception as e:
            print(f"Warning: Could not load heightmap: {e}")
            self.heightmap = np.zeros((int(self.height), int(self.width)), dtype=np.float32)
            
            
        # Agent set up
        # petting zoo style
        self.possible_agents = [f"rover_{i}" for i in range(num_agents)]
        self.agents = self.possible_agents[:]

        # CADRE-style sector restriction: each rover is confined to its own vertical
        # strip of the map (equal-width, full height) for both its start position and
        # every goal it's ever assigned — it never explores outside its own sector.
        # Off by default (full-map sampling, existing behavior unchanged). agent_sectors
        # maps agent_id -> (x_min, x_max, y_min, y_max); _sector_bounds(agent_id) is the
        # single place reset()/goal-reassignment read from, so turning this off just
        # means every agent's bounds are the full map.
        if self._agent_sectors_override is not None:
            self.agent_sectors = dict(self._agent_sectors_override)
        elif self.sector_restricted:
            sector_width = self.width / num_agents
            self.agent_sectors = {
                aid: (i * sector_width, (i + 1) * sector_width, 0.0, self.height)
                for i, aid in enumerate(self.possible_agents)
            }
        else:
            self.agent_sectors = {}
        # this capacity is unreasonably large to avoid overflow and test 
        # data rate.
        self.buffer_capacity_bits = buffer_capacity_bits
        # bridges petting zoo agent_id to actual agent object
        self.agent_map = {}
        for i, agent_id in enumerate(self.agents):
            self.agent_map[agent_id] = MeshAgent(ue_id=i, 
                                                 heightmap=self.heightmap,
                                                 radio_model=self.radio_model, 
                                                 bs=self.base_station, 
                                                 buffer_size=self.buffer_capacity_bits)


        self.observation_spaces = {
            agent: self.observation_space(agent) for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: self.action_space(agent) for agent in self.possible_agents
        }
        
        # Cache & History
        self.connections = defaultdict(set)
        self.custom_links = {}
        self.all_visible_links = []
        self.packet_tx_log = []
        self.sim_time = 0
        self.agent_goals_completed = {aid: 0 for aid in self.possible_agents}
        self.mission_done = {aid: False for aid in self.possible_agents}
        self.history = {"datarate": [], "energy": [], "bs_link_ratio": [], "avg_rss": []}
        self.agent_rss_history = {aid: [] for aid in self.possible_agents}
        self.total_energy_consumed_step = 0.0
        self.bs_radio_map = self.radio_model.generate_map((self.base_station.x, self.base_station.y), '5.8') if self.radio_model else None
        self._bs_radio_map_uplink_cache = None
        # Pygame
        self.window = None
        self.clock = None
    
    @property
    def packets_generated(self):
        """Calculates total packets generated across all agents."""
        return sum(
            self.agent_map[aid].payload_manager.num_packets_generated
            for aid in self.possible_agents if aid in self.agent_map
        )

    @property
    def packets_evicted_overflow(self):
        """Total packets evicted (oldest-first) to make room in a full buffer,
        across all agents -- distinct from TTL expiry (num_expired): this is data
        lost specifically because generation/relay outpaced buffer capacity."""
        return sum(
            self.agent_map[aid].payload_manager.num_evicted_overflow
            for aid in self.possible_agents if aid in self.agent_map
        )

    @property
    def unique_packets_rcvd(self):
        """Total unique packets received by the base station."""
        return len(self.base_station.packets_received)

    @property
    def total_packets_rcvd(self):
        """Total raw packets (including duplicates) received by base station."""
        return self.base_station.num_packets_received
    
    def _sector_bounds(self, agent_id):
        """(x_min, x_max, y_min, y_max) this agent's start position and goals must
        stay within. The full map when sector_restricted is off."""
        return self.agent_sectors.get(agent_id, (0.0, self.width, 0.0, self.height))

    def _is_free(self, x, y):
        """True if (x, y) is an allowed start/goal location (always, with no free_mask)."""
        if self.free_mask is None:
            return True
        return bool(self.free_mask[int(np.clip(y, 0, self.height - 1)), int(np.clip(x, 0, self.width - 1))])

    def reset(self, seed=None, options=None):
        # Explicit seed wins; otherwise draw a fresh one from seed_pool (if set)
        # so each episode's spawn/goal layout varies instead of being frozen.
        if seed is not None:
            self.seed = seed
        elif self.seed_pool:
            self.seed = int(np.random.choice(self.seed_pool))

        self.radio_model.clear_cache()
        self.agents = self.possible_agents[:]
        self.sim_time = 0
        self.connections = defaultdict(set)
        self.custom_links = {}
        self.all_visible_links = []
        self.packet_tx_log = []
        self.history = {"datarate": [], "energy": [], "bs_link_ratio": [], "avg_rss": []}
        self.agent_rss_history = {aid: [] for aid in self.possible_agents}
        self.agent_goals_completed = {aid: 0 for aid in self.possible_agents}
        self.mission_done = {aid: False for aid in self.possible_agents}
        
        # randomly place bs — use seeded local RNG so position is reproducible per seed
        # (skipped entirely when bs_pos_override is set, e.g. "place the BS far from
        # a specific rover's confined region" for a deliberately constructed scenario)
        rng_env = np.random.RandomState(self.seed)
        if self.bs_pos_override is not None:
            new_bs_x, new_bs_y = self.bs_pos_override
        else:
            new_bs_x, new_bs_y = rng_env.uniform(0, self.width, size=(2,))
        self.base_station.x = new_bs_x
        self.base_station.y = new_bs_y
        self.base_station.reset()

        self.bs_radio_map = self.radio_model.generate_map((self.base_station.x, self.base_station.y), '5.8')
        self._bs_radio_map_uplink_cache = None  # invalidate -- BS moved, lazily recomputed on next access

        # Coverage map: running max of dBm seen at each pixel from any agent radio map.
        # Seeded with BS coverage so rovers are only rewarded for extending beyond the BS.
        self.coverage_map = self.bs_radio_map.copy() if self.bs_radio_map is not None \
            else np.full((self.height, self.width), -np.inf, dtype=np.float32)

        # move-history buffers (one per agent, length = HISTORY_LEN)
        self._move_history = {
            a: np.zeros(self.HISTORY_LEN, dtype=np.float32) for a in self.agents
        }

        # reset agent states
        for i, agent_id in enumerate(self.agents):
            agent = self.agent_map[agent_id]
            agent.energy = self.START_ENERGY
            agent.total_distance = 0.0
            agent.active_route = None
            agent.current_datarate = 0.0
            agent._cached_radio_map = None
            agent.nav_path = []
            agent.reset_dtn_state()
            agent_rng = np.random.RandomState(self.seed + i)
            x_min, x_max, y_min, y_max = self._sector_bounds(agent_id)
            if agent_id in self.relay_agents:
                for _ in range(100):
                    cx, cy = agent_rng.uniform(x_min, x_max), agent_rng.uniform(y_min, y_max)
                    if self._is_free(cx, cy):
                        break
                agent.x, agent.y = cx, cy
                agent.goal_x, agent.goal_y = cx, cy
                continue
            max_retries = 100
            best = None   # (dist, x, y, gx, gy) — fallback if no candidate clears 50.0
            for _ in range(max_retries):
                candidate_x = agent_rng.uniform(x_min, x_max)
                candidate_y = agent_rng.uniform(y_min, y_max)
                gx = agent_rng.uniform(x_min, x_max)
                gy = agent_rng.uniform(y_min, y_max)
                if not (self._is_free(candidate_x, candidate_y) and self._is_free(gx, gy)):
                    continue
                dist = np.sqrt((gx - candidate_x)**2 + (gy - candidate_y)**2)
                if best is None or dist > best[0]:
                    best = (dist, candidate_x, candidate_y, gx, gy)
                if dist > 50.0:
                    agent.x, agent.y = candidate_x, candidate_y
                    agent.goal_x, agent.goal_y = gx, gy
                    break
            else:
                if best is None:
                    raise RuntimeError(f"{agent_id}: no free start/goal found in {self._sector_bounds(agent_id)}")
                # Sector too small for any start/goal pair to clear 50.0 units apart
                # (e.g. a box whose diagonal is itself < 50) — every single-rejection-
                # sampling pass above returned without `break`, so agent.x/.y would
                # otherwise be left at their __init__ default (0.0, 0.0), silently
                # placing the rover far outside its own sector. Use the best (largest
                # separation found) candidate instead of leaving the position unset.
                dist, candidate_x, candidate_y, gx, gy = best
                agent.x, agent.y = candidate_x, candidate_y
                agent.goal_x, agent.goal_y = gx, gy
                print(f"Warning: {agent_id}'s sector {self._sector_bounds(agent_id)} is too small "
                     f"for a 50.0-unit start/goal separation (best found: {dist:.1f}) — "
                     f"using the best candidate found instead of the default (0,0).")
                    
        for agent_id, route in self.scripted_paths.items():
            agent = self.agent_map[agent_id]
            agent._script_s, agent._script_goal_s = route.start_s, route.start_s + route.goal_spacing
            agent.x, agent.y = route.point_at(route.start_s)
            agent.goal_x, agent.goal_y = route.point_at(agent._script_goal_s)

        # initial radio cache update
        self.radio_model.generate_map_batch([(self.agent_map[a].x, self.agent_map[a].y) for a in self.agents], '5.8')

        # Neighbors + bs_connected for the initial observation. Uses the same vectorized
        # lookup as every step() (agent-as-transmitter convention) instead of the older
        # per-agent update_neighbors()/update_bs_connection() (which computed bs_connected
        # with the opposite, BS-as-transmitter convention) — the radio model is measurably
        # non-reciprocal (~8 dB mean difference between directions), so the two conventions
        # disagreed on the boolean for roughly 1 in 6 random positions, making step 0 of
        # every episode inconsistent with the rest of it.
        self._update_connectivity_batch()

        observations = {a: self._get_obs(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        
        return observations, infos

    def step(self, actions):
        # Drop cached radio maps from the previous step to prevent unbounded
        # memory growth (each unique position caches a 256 KB float32 array).
        self.radio_model.clear_cache()

        rewards = {a: 0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}

        self.total_energy_consumed_step = 0.0
        self.sim_time += 1
        
        # Reset viz and metrics for this step
        self.all_visible_links = []
        self.custom_links = {}
        self.packet_tx_log = []
        for agent in self.agent_map.values():
            agent.current_datarate = 0.0  

        # we first need to process the input actions
        # after these are processed (move, send packets),
        # then we update all the observation information
        # including radio maps, connected neighbors
        self._handle_communication_step(actions, rewards, infos)

        if self.routing_protocol != 'none':
            self._apply_routing_protocol(rewards)

        self._handle_movement_step(actions, rewards, infos)

        self._compute_coverage_reward(rewards)

        # Batch update connectivity + RSS with a single vectorized map lookup
        bs_rssi_per_agent = self._update_connectivity_batch()

        # Per-step reward for maintaining a live link to the base station,
        # using bs_connected as just refreshed above for this step's position.
        for agent_id in self.agents:
            agent = self.agent_map[agent_id]
            if agent.energy > 0 and agent.bs_connected:
                rewards[agent_id] += self.REWARD_BS_LINK
            if agent.energy > 0 and agent.neighbors:
                rewards[agent_id] += self.REWARD_PEER_LINK

        # metrics and cleanup
        global_truncate = self.sim_time >= self.EP_MAX_TIME

        active_datarates = [self.agent_map[a].current_datarate for a in self.agents if not terminations[a]]
        avg_datarate = np.mean(active_datarates) if active_datarates else 0.0
        self.history['datarate'].append(avg_datarate)
        self.history['energy'].append(self.total_energy_consumed_step)

        # BS link ratio
        bs_links = sum(1 for a in self.agent_map.values() if a.bs_connected)
        link_ratio = bs_links / len(self.agents) if self.agents else 0.0
        self.history['bs_link_ratio'].append(link_ratio)

        # RSS history — reuse the values already computed in _update_connectivity_batch
        current_step_rss = []
        for i, aid in enumerate(self.possible_agents):
            agent = self.agent_map[aid]
            if agent.energy > 0:
                rssi = float(bs_rssi_per_agent[i])
                self.agent_rss_history[aid].append(rssi)
                current_step_rss.append(rssi)
        self.history["avg_rss"].append(np.mean(current_step_rss) if current_step_rss else -150.0)
            
        # final termination checks
        active_this_step = list(actions.keys())
        for agent_id in active_this_step:
            agent = self.agent_map[agent_id]
            if agent.energy <= 0:
                terminations[agent_id] = True
            truncations[agent_id] = global_truncate
            infos[agent_id].update({
                "energy": agent.energy,
                "pos": (agent.x, agent.y),
                "mission_completed": self.mission_done[agent_id],
                "goals_reached": self.agent_goals_completed[agent_id],
            })
        
        # record movement actions taken this step into per-agent history
        for agent_id in active_this_step:
            move_cmd = float(actions[agent_id][0])
            hist = self._move_history[agent_id]
            hist[:-1] = hist[1:]
            hist[-1]  = move_cmd

        observations = {a: self._get_obs(a) for a in active_this_step}
        
        # Filter dead agents from the loop
        self.agents = [a for a in self.agents if not terminations.get(a, False) and not truncations.get(a, False)]
        return observations, rewards, terminations, truncations, infos



    @property
    def bs_radio_map_uplink(self) -> np.ndarray:
        """Companion to bs_radio_map, in the opposite direction: signal received AT the
        base station as a function of WHERE an agent (transmitter) stands, vs.
        bs_radio_map's BS-transmits-outward convention. generate_map() only supports
        TX-fixed/RX-varying, so this bypasses it (same as _update_connectivity_batch)
        and reads self.radio_model.maps directly — meaning the calibration offset must
        be applied here too. Used by astar_cfg's radio_direction="uplink" (compute_path
        in algorithms.py) and debug_visualizer.py's "Uplink (BS)" view to make
        radio-weighted A* optimize the same direction that bs_connected/bs_connected_frac
        actually measure (agent-as-TX, BS-as-RX), unlike the default bs_radio_map
        (BS-as-TX), which the radio model's non-reciprocity means isn't the same thing.

        Lazily computed and cached per episode (invalidated in __init__/reset, see
        _bs_radio_map_uplink_cache), NOT eager: the underlying read is a scattered,
        strided slice across the full 256x256x256x256 mmapped array (one value from
        each of 65536 different TX-position slabs, see the module's uplink-map
        investigation), which is near-instant on a warm page cache but pathologically
        slow — tens of seconds — on a cold one (effectively random-access I/O across an
        8.6 GB file). Almost nothing reads this attribute (only the two uses named
        above), so computing it unconditionally on every single env construction/reset
        — which it did before this became a property — was a severe, almost always
        wasted cost; confirmed directly: multi-map DQN training that round-robins
        through many never-before-touched map files, each paying that cold-cache
        penalty once per worker, went from ~33 min/300-iter to a projected ~29 hours
        for the exact same job once this was being computed eagerly."""
        if self._bs_radio_map_uplink_cache is None:
            self._bs_radio_map_uplink_cache = self._compute_bs_radio_map_uplink()
        return self._bs_radio_map_uplink_cache

    def _compute_bs_radio_map_uplink(self) -> np.ndarray:
        if self.radio_model is None:
            return None
        bx = int(round(float(np.clip(self.base_station.x, 0, self.width  - 1))))
        by = int(round(float(np.clip(self.base_station.y, 0, self.height - 1))))
        return (self.radio_model.maps[:, :, by, bx].astype(np.float32)
                + self.radio_model.calibration_offset_db)

    def _update_connectivity_batch(self) -> np.ndarray:
        """
        Update agent.neighbors and agent.bs_connected for all agents in one
        vectorized mmap lookup instead of N² individual get_signal_strength calls.

        Returns bs_rssi_per_agent (shape: num_possible_agents) so the caller can
        reuse the values for the RSS history without a second lookup round.
        """
        agents = [self.agent_map[a] for a in self.possible_agents]
        n = len(agents)

        ax = np.clip(np.round([a.x for a in agents]), 0, self.width  - 1).astype(int)
        ay = np.clip(np.round([a.y for a in agents]), 0, self.height - 1).astype(int)
        bx = int(round(float(np.clip(self.base_station.x, 0, self.width  - 1))))
        by = int(round(float(np.clip(self.base_station.y, 0, self.height - 1))))

        # conn[i, j] = RSSI at agent i from TX at agent j  (N×N batch lookup)
        # Reads self.radio_model.maps directly (bypassing get_signal_strength/
        # generate_map), so the field calibration offset (RadioMapModelNN.__init__'s
        # calibration_offset_db) must be applied here too, not just in those methods.
        cal = self.radio_model.calibration_offset_db
        conn    = self.radio_model.maps[ay[np.newaxis, :], ax[np.newaxis, :],
                                        ay[:, np.newaxis], ax[:, np.newaxis]].astype(np.float32) + cal
        # bs_rssi[i] = RSSI at BS from TX at agent i
        bs_rssi = self.radio_model.maps[ay, ax, by, bx].astype(np.float32) + cal

        connected = conn    > self.MIN_DBM_THRESHOLD   # (n, n) bool
        bs_conn   = bs_rssi > self.MIN_DBM_THRESHOLD   # (n,)   bool

        self.all_visible_links = []
        for i, agent in enumerate(agents):
            if agent.energy <= 0:
                agent.neighbors  = set()
                agent.bs_connected = False
                continue

            agent.bs_connected = bool(bs_conn[i])
            agent.neighbors    = {agents[j] for j in range(n) if connected[i, j] and j != i}

            if agent.bs_connected:
                self.all_visible_links.append((agent, self.base_station))
            for neighbor in agent.neighbors:
                if agent.ue_id < neighbor.ue_id:
                    self.all_visible_links.append((agent, neighbor))

        return bs_rssi

    def _compute_coverage_reward(self, rewards):
        """Reward agents for each newly illuminated pixel above the connectivity threshold."""
        if not rewards:
            return
        prev_covered = int((self.coverage_map >= self.MIN_DBM_THRESHOLD).sum())
        for agent in self.agent_map.values():
            rm = self.radio_model.generate_map((agent.x, agent.y), '5.8')
            if rm is not None:
                agent._cached_radio_map = rm          # reused by _get_obs — avoids second mmap read
                np.maximum(self.coverage_map, rm, out=self.coverage_map)
        new_covered = int((self.coverage_map >= self.MIN_DBM_THRESHOLD).sum())
        delta = new_covered - prev_covered
        if delta > 0:
            per_agent = delta * self.REWARD_COVERAGE_PER_PIXEL / len(rewards)
            for aid in rewards:
                rewards[aid] += per_agent

    def _peer_targets_from_flags(self, agent, _agent_id, comm_flags_peer):
        """Map peer comm_flags → connected MarlAgent targets (possible_agents order)."""
        targets = []
        for i, flag in enumerate(comm_flags_peer):
            if flag == 1:
                target = self.agent_map[self.possible_agents[i]]
                if target in agent.neighbors:
                    targets.append(target)
        return targets

    def _handle_communication_step(self, actions, rewards, infos):
        spray_copies = self.spray_copies if self.routing_protocol == 'spray_and_wait' else 1
        active_agents = [self.agent_map[aid] for aid in actions.keys() if self.agent_map[aid].energy > 0]
        
        # if the bs is connected, get the network state info
        for agent in active_agents:
            if agent.bs_connected:
                # agent learns what bs has
                agent.sync_bs_knowledge(self.base_station)

                
        # If agents are neighbors, they also share their net state info
        for agent in active_agents:
            for neighbor in agent.neighbors:
                # we share what we know about the whole network
                agent.merge_network_state(neighbor.network_state)

        # clean up expired and delivered (to BS) packets
        for agent in active_agents:
            agent.cleanup_buffer()
            agent.drop_expired_packets(self.sim_time)
            
        # comm step
        for agent_id, action in actions.items():
            agent = self.agent_map[agent_id]
            if agent.energy <= 0: continue

            comm_flags = action[1:]
            targets_to_send = []

            # Determine peer targets using current neighbors
            peer_targets = self._peer_targets_from_flags(agent, agent_id, comm_flags[:-1])
            for t in peer_targets:
                targets_to_send.append(t)
                self.custom_links[(agent, t)] = 'green'

            # BS target
            if comm_flags[-1] == 1 and agent.bs_connected:
                targets_to_send.append(self.base_station)
                self.custom_links[(agent, self.base_station)] = 'cyan'

            # send packets
            if targets_to_send:
                pre_delivery = self.base_station.num_packets_received
                if self.packet_mode == 'boolean':
                    sent_id = agent.send_packet(targets_to_send, self.sim_time)
                    if sent_id is not None:
                        for t in targets_to_send:
                            dr = self.radio_model.get_throughput_pos(agent.x, agent.y, t.x, t.y)
                            self.packet_tx_log.append(
                                {"sender": agent_id, "target": t.id, "packet_id": sent_id,
                                 "datarate_mbps": dr})
                else:
                    for target in targets_to_send:
                        # Recomputed here (send_packets_to_target already computes the same
                        # value internally for its own bandwidth cap, but doesn't return it)
                        # purely so tx_log carries the EXACT datarate/positions actually used
                        # for this transfer -- communication runs before movement each step,
                        # so by the time a post-step snapshot is captured, the agent may have
                        # already moved and its live datarate would no longer match what was
                        # used here, silently distorting any utilization computed from it.
                        dr = self.radio_model.get_throughput_pos(agent.x, agent.y, target.x, target.y)
                        sent_ids = agent.send_packets_to_target(target, self.STEP_LENGTH, self.sim_time)
                        for pid in sent_ids:
                            self.packet_tx_log.append(
                                {"sender": agent_id, "target": target.id, "packet_id": pid,
                                 "datarate_mbps": dr})
                delivered_now = self.base_station.num_packets_received - pre_delivery
                rewards[agent_id] += delivered_now * self.REWARD_PACKET_DELIVERY
                
                tx_cost = self.COST_TX_5G_PER_STEP * len(targets_to_send)
                agent.energy -= tx_cost
                self.total_energy_consumed_step += tx_cost
               
    
            # random packet generation
            if agent_id in self.relay_agents:
                continue
            if self.packet_mode == 'boolean':
                if np.random.rand() < self.PACKET_GEN_PROB and not self.mission_done.get(agent_id, False):
                    agent.generate_packet(size=10, time_to_live=self.PACKET_TTL, destination="BS_0", time=self.sim_time,
                                          spray_copies=spray_copies)
            else:
                # constant amount
                bits_needed = self.TELEMETRY_RATE_MBPS * self.STEP_LENGTH * 1e6
                num_telemetry = int(bits_needed / PACKET_SIZE_BITS)
                
                for _ in range(num_telemetry):
                    agent.generate_packet(size=PACKET_SIZE_BITS, time_to_live=self.PACKET_TTL, destination="BS_0", time=self.sim_time,
                                          spray_copies=spray_copies)

                # science burst (simulating finding area of interest and generating large amounts of data)
                if np.random.rand() < self.BURST_PROBABILITY:
                    bits_burst = self.BURST_SIZE_MBITS * 1e6
                    num_burst = int(bits_burst / PACKET_SIZE_BITS)
                    
                    dtn_state = agent.payload_manager.get_state()
                    space_left = dtn_state['buffer_size'] - dtn_state['payload_size']
                    
                    packets_to_gen = min(num_burst, int(space_left / PACKET_SIZE_BITS))
                    
                    if packets_to_gen > 0:
                        for _ in range(packets_to_gen):
                            agent.generate_packet(size=PACKET_SIZE_BITS, time_to_live=self.PACKET_TTL, destination="BS_0", time=self.sim_time,
                                                  spray_copies=spray_copies)
                            
        return actions, rewards, infos



    def _apply_routing_protocol(self, rewards):
        """DTN-layer epidemic / spray-and-wait, independent of RL comm actions.

        Runs after _handle_communication_step each step.  Every pair of physical
        neighbors exchanges packets directly via payload_manager, and every agent
        connected to the BS delivers its full buffer.
        """
        if self.routing_protocol == 'lp':
            # Receding-horizon LP router (lp_router.py), attached by the algorithm's action_fn.
            self.lp_router.route(self, rewards)
            return
        active = [self.agent_map[aid] for aid in self.agents
                  if self.agent_map[aid].energy > 0]

        # Per-sender share of a step's airtime: 1 by default (every link at full rate
        # at once, i.e. one radio per link); 1/links when ROUTING_SHARED_AIRTIME, so a
        # rover's peer links and BS uplink time-share one radio. Work-conserving: only
        # links that would carry something this step count -- a nonzero datarate (a radio
        # doesn't schedule a 0 Mbps link, which a MIN_DBM_THRESHOLD under -82 dBm still
        # calls "connected") and at least one packet the other end doesn't have yet.
        # With ROUTING_AIRTIME_BS_FIRST, a rover with a usable BS uplink gives it all its
        # airtime (no peer copies that step); otherwise its peer links split it.
        airtime, airtime_bs = {}, {}
        if self.ROUTING_SHARED_AIRTIME:
            rate = self.radio_model.get_throughput_pos
            bs = self.base_station
            for agent in active:
                held = [p.packet_id for p in agent.payload_manager.buffer]
                peer_links = sum(rate(agent.x, agent.y, n.x, n.y) > 0
                                 and any(pid not in n.payload_manager._ids for pid in held)
                                 for n in agent.neighbors if hasattr(n, 'payload_manager'))
                bs_link = int(agent.bs_connected and rate(agent.x, agent.y, bs.x, bs.y) > 0
                              and any(pid not in bs.packets_received for pid in held))
                if self.ROUTING_AIRTIME_BS_FIRST and bs_link:
                    airtime[agent.id], airtime_bs[agent.id] = 0.0, 1.0
                else:
                    links = peer_links + bs_link
                    airtime[agent.id] = airtime_bs[agent.id] = 1.0 / links if links else 1.0

        seen_pairs: set = set()
        for agent in active:
            for neighbor in list(agent.neighbors):
                if not hasattr(neighbor, 'payload_manager'):
                    continue  # skip BS object
                pair = frozenset((agent.id, neighbor.id))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Computed once regardless of routing_bw_limit, symmetric both directions
                # (same physical link) -- also recorded into tx_log below so utilization
                # display uses the datarate actually in effect at transfer time, not one
                # reconstructed later from a post-movement snapshot (see the analogous
                # comment on the RL-send path above).
                dr = self.radio_model.get_throughput_pos(agent.x, agent.y, neighbor.x, neighbor.y)
                if self.routing_protocol == 'epidemic':
                    if self.routing_bw_limit:
                        sent_a = agent.payload_manager.send_packets_rate_aware(
                            neighbor, neighbor.payload_manager._ids, dr * airtime.get(agent.id, 1.0),
                            self.STEP_LENGTH, self.sim_time)
                        sent_b = neighbor.payload_manager.send_packets_rate_aware(
                            agent, agent.payload_manager._ids, dr * airtime.get(neighbor.id, 1.0),
                            self.STEP_LENGTH, self.sim_time)
                    else:
                        sent_a = agent.payload_manager.epidemic_forward(neighbor.payload_manager)
                        sent_b = neighbor.payload_manager.epidemic_forward(agent.payload_manager)
                elif self.routing_protocol == 'spray_and_wait':
                    if self.routing_bw_limit:
                        sent_a = agent.payload_manager.spray_forward_rate_aware(
                            neighbor.payload_manager, dr * airtime.get(agent.id, 1.0), self.STEP_LENGTH)
                        sent_b = neighbor.payload_manager.spray_forward_rate_aware(
                            agent.payload_manager, dr * airtime.get(neighbor.id, 1.0), self.STEP_LENGTH)
                    else:
                        sent_a = agent.payload_manager.spray_forward(neighbor.payload_manager)
                        sent_b = neighbor.payload_manager.spray_forward(agent.payload_manager)
                else:
                    sent_a, sent_b = [], []

                self.packet_tx_log.extend(
                    {"sender": agent.id, "target": neighbor.id, "packet_id": pid, "datarate_mbps": dr}
                    for pid in sent_a)
                self.packet_tx_log.extend(
                    {"sender": neighbor.id, "target": agent.id, "packet_id": pid, "datarate_mbps": dr}
                    for pid in sent_b)
                if sent_a:
                    self.custom_links[(agent, neighbor)] = 'green'
                if sent_b:
                    self.custom_links[(neighbor, agent)] = 'green'

        # Self-knowledge sync: once per active agent per step (not once per
        # neighbor pair) — network_state[agent.id] tracks everything the agent
        # has ever held, used when it shares state with neighbors.
        for agent in active:
            agent.network_state[agent.id].update(agent.payload_manager._ids)

        # Deliver to BS whenever directly connected -- capped by the link's
        # per-step bit budget when routing_bw_limit (same cap peer hops use
        # above), uncapped (whole buffer at once) otherwise. Deliberately keeps
        # the existing re-announce-every-connected-step semantics either way
        # (packets already at the BS are still (re)sent, counted as duplicates
        # by BaseStation.receive_packet) -- capping only limits how MANY of the
        # buffer's packets fit in one step's budget, it doesn't add dedup-aware
        # skipping the way send_packets_rate_aware's peer-to-peer cap does.
        for agent in active:
            if not agent.bs_connected:
                continue
            pre = self.base_station.num_packets_received
            # Computed regardless of routing_bw_limit -- recorded into tx_log below for
            # the same stale-snapshot reason as the two transfer sites above.
            dr = self.radio_model.get_throughput_pos(
                agent.x, agent.y, self.base_station.x, self.base_station.y)
            if self.routing_bw_limit:
                limit_bits = dr * airtime_bs.get(agent.id, 1.0) * 1e6 * self.STEP_LENGTH
                bits_sent = 0
                buffer_snapshot = []
                for packet in agent.payload_manager.buffer:
                    if bits_sent + packet.size > limit_bits:
                        break
                    buffer_snapshot.append(packet)
                    bits_sent += packet.size
            else:
                buffer_snapshot = list(agent.payload_manager.buffer)
            for packet in buffer_snapshot:
                is_dup = packet.packet_id in self.base_station.packets_received
                self.base_station.receive_packet(packet, self.sim_time)
                self.packet_tx_log.append({
                    "sender": agent.id, "target": self.base_station.id,
                    "packet_id": packet.packet_id, "duplicate": is_dup, "datarate_mbps": dr,
                })
            if buffer_snapshot:
                self.custom_links[(agent, self.base_station)] = 'cyan'
            delivered = self.base_station.num_packets_received - pre
            if delivered > 0:
                rewards[agent.id] += delivered * self.REWARD_PACKET_DELIVERY

    def _handle_movement_step(self, actions, rewards, infos):
        for agent_id, action in actions.items():
            agent = self.agent_map[agent_id]

            if agent_id in self.scripted_agents:
                self._advance_scripted(agent_id, rewards, infos)
                continue

            # nav_path trimming now happens inside heuristic_move_action, driven by a
            # monotonic cursor instead of a fresh nearest-point search every call (see
            # PURSUIT_LOOKAHEAD_RADIUS comment) — a nearest-point trim here could pick
            # index 0 again on the very next call if the agent's position oscillates,
            # which was the root cause of a stable back-and-forth limit cycle.

            prev_dist = np.sqrt((agent.goal_x - agent.x)**2 + (agent.goal_y - agent.y)**2)
            
            if self.mission_done.get(agent_id, False):
                move_cmd = 0 
            else:
                move_cmd = action[0]
                
            
            dx, dy = 0, 0
            
            if move_cmd == 1: dy = 1        # North
            elif move_cmd == 2: dy = -1     # South
            elif move_cmd == 3: dx = -1     # West
            elif move_cmd == 4: dx = 1      # East
            elif move_cmd == 5: dx, dy = 0.707, 0.707   # NE
            elif move_cmd == 6: dx, dy = -0.707, 0.707  # NW
            elif move_cmd == 7: dx, dy = 0.707, -0.707  # SE
            elif move_cmd == 8: dx, dy = -0.707, -0.707 # SW
            
            step_energy = 0.0

            if dx != 0 or dy != 0:
                dist = np.sqrt(dx**2 + dy**2)
                scale = self.MAX_DIST_PER_STEP / dist

                new_x = np.clip(agent.x + dx * scale, 0, self.width - 1)
                new_y = np.clip(agent.y + dy * scale, 0, self.height - 1)

                step_energy, invalid = agent.compute_step_energy_joules(
                    curr_xy=(agent.x, agent.y),
                    next_xy=(new_x, new_y),
                    dt_s=0.1, #self.DT,
                    max_incline_per_step_m=self.MAX_INCLINE_PER_STEP,
                )

                if invalid:
                    rewards[agent_id] += self.PENALTY_INVALID_MOVE
                else:
                    agent.x, agent.y = new_x, new_y
                    agent.total_distance += self.MAX_DIST_PER_STEP

            else:
                step_energy, _ = agent.compute_step_energy_joules(
                    curr_xy=(agent.x, agent.y),
                    next_xy=(agent.x, agent.y),
                    dt_s=0.1, #self.DT,
                    max_incline_per_step_m=self.MAX_INCLINE_PER_STEP,
                )

            agent.energy -= step_energy
            self.total_energy_consumed_step += step_energy

            if agent_id in self.relay_agents:
                infos[agent_id]['task_complete'] = False
                continue

            # rewards and arrival logic
            curr_dist = np.sqrt((agent.goal_x - agent.x)**2 + (agent.goal_y - agent.y)**2)
            dist_delta = prev_dist - curr_dist
            rewards[agent_id] += dist_delta * self.REWARD_DIST_SCALE
            if self.REWARD_LOW_BUFFER > 0.0:
                dtn = agent.payload_manager.get_state()
                buf_fill = dtn["payload_size"] / max(dtn["buffer_size"], 1)
                rewards[agent_id] += self.REWARD_LOW_BUFFER * (1.0 - buf_fill)
            
            if curr_dist < (self.MAX_DIST_PER_STEP*4.0) and not self.mission_done[agent_id]:
                rewards[agent_id] += self.REWARD_GOAL_ARRIVAL
                infos[agent_id]['task_complete'] = True
                self.agent_goals_completed[agent_id] += 1
                
                if self.agent_goals_completed[agent_id] >= self.num_goals:
                    self.mission_done[agent_id] = True
                    agent.nav_path = [] 
                    agent.goal_x, agent.goal_y = agent.x, agent.y 
                else:
                    rng = np.random.RandomState(self.seed + self.agent_goals_completed[agent_id] + int(agent_id[-1]) * self.num_goals * 2)
                    x_min, x_max, y_min, y_max = self._sector_bounds(agent_id)
                    best = None   # (dist, gx, gy) — fallback if no candidate clears 25.0
                    for _ in range(100):
                        gx = rng.uniform(x_min, x_max)
                        gy = rng.uniform(y_min, y_max)
                        if not self._is_free(gx, gy):
                            continue
                        dist = np.sqrt((gx - agent.x)**2 + (gy - agent.y)**2)
                        if best is None or dist > best[0]:
                            best = (dist, gx, gy)
                        if dist > 25.0:
                            agent.goal_x = gx
                            agent.goal_y = gy
                            agent.nav_path = []
                            break
                    else:
                        if best is None:
                            raise RuntimeError(f"{agent_id}: no free goal found in {self._sector_bounds(agent_id)}")
                        # Sector too small/agent too centered for any goal candidate to
                        # clear 25.0 units away — same silent-stale-goal failure mode as
                        # reset()'s start/goal sampling; use the best candidate found.
                        dist, gx, gy = best
                        agent.goal_x = gx
                        agent.goal_y = gy
                        agent.nav_path = []
                        print(f"Warning: {agent_id}'s sector {self._sector_bounds(agent_id)} is too small "
                             f"for a 25.0-unit goal separation from ({agent.x:.1f},{agent.y:.1f}) "
                             f"(best found: {dist:.1f}) — using the best candidate found.")
            else:
                infos[agent_id]['task_complete'] = False
                goal_key = (agent.goal_x, agent.goal_y)
                if getattr(agent, "_stagnation_goal", None) != goal_key:
                    agent._stagnation_goal = goal_key
                    agent._best_dist_to_goal = curr_dist
                    agent._stagnant_steps = 0
                elif curr_dist < agent._best_dist_to_goal - 0.5:
                    agent._best_dist_to_goal = curr_dist
                    agent._stagnant_steps = 0
                else:
                    agent._stagnant_steps += 1
                    if agent._stagnant_steps >= self.STAGNATION_REPLAN_STEPS:
                        # Force a fresh A* search next call instead of re-pursuing the
                        # same stale path that produced zero progress (see
                        # STAGNATION_REPLAN_STEPS comment). No-op for non-A* planners
                        # (e.g. MPC), which never read agent.nav_path.
                        agent.nav_path = []
                        agent._stagnant_steps = 0
                        agent._best_dist_to_goal = curr_dist

        return actions, rewards, infos
            
                
            
    def _advance_scripted(self, agent_id, rewards, infos):
        """One step for a rover following a fixed route: move MAX_DIST_PER_STEP *
        speed_scale along it (slope limits don't apply — it's on its own path), then
        credit every goal the route has passed."""
        agent, route = self.agent_map[agent_id], self.scripted_paths[agent_id]
        infos[agent_id]['task_complete'] = False
        if self.mission_done.get(agent_id, False):
            return
        step = self.MAX_DIST_PER_STEP * route.speed_scale
        new_x, new_y = route.point_at(agent._script_s + step)
        step_energy, _ = agent.compute_step_energy_joules(
            curr_xy=(agent.x, agent.y), next_xy=(new_x, new_y), dt_s=0.1,
            max_incline_per_step_m=np.inf)
        agent.energy -= step_energy
        self.total_energy_consumed_step += step_energy
        agent._script_s += step
        agent.x, agent.y = new_x, new_y
        agent.total_distance += step

        while agent._script_s >= agent._script_goal_s and not self.mission_done[agent_id]:
            rewards[agent_id] += self.REWARD_GOAL_ARRIVAL
            infos[agent_id]['task_complete'] = True
            self.agent_goals_completed[agent_id] += 1
            agent._script_goal_s += route.goal_spacing
            if self.agent_goals_completed[agent_id] >= self.num_goals:
                self.mission_done[agent_id] = True
        agent.goal_x, agent.goal_y = route.point_at(agent._script_goal_s)

    def heuristic_move_action(self, agent_id):
        """
        picks movement action based on pure pursuit to follow the precomputed path
        """
        agent = self.agent_map[agent_id]
        
        if self.mission_done.get(agent_id, False):
            return 0
        
        if not agent.nav_path:
            return 0

        # path is in pixel coords, but our actions are in directions
        # so we need to find the next target node along the path.
        #
        # Monotonic lookahead cursor (hysteresis fix): advance an index into
        # agent.nav_path that only ever moves forward, instead of re-scanning from
        # node 0 and picking "first node past lookahead_radius" fresh every call.
        # The old from-scratch scan could pick a node slightly behind the agent on
        # one call and slightly ahead on the next whenever the agent's position
        # oscillated near the radius boundary for the same pair of nodes — flipping
        # the steering heading by ~180 degrees and producing a stable back-and-forth
        # limit cycle (confirmed via direct trajectory replay; see
        # PURSUIT_LOOKAHEAD_RADIUS and STAGNATION_REPLAN_STEPS comments). Re-targeting
        # an already-passed node is impossible here since the cursor never regresses.
        if getattr(agent, "_path_cursor_for", None) is not agent.nav_path:
            agent._path_cursor_for = agent.nav_path
            cursor = 0
        else:
            cursor = agent._path_cursor

        lookahead_radius = self.PURSUIT_LOOKAHEAD_RADIUS
        path = agent.nav_path
        while cursor < len(path) - 1:
            dx0 = path[cursor][0] - agent.x
            dy0 = path[cursor][1] - agent.y
            if dx0 * dx0 + dy0 * dy0 > lookahead_radius ** 2:
                break
            cursor += 1

        # Drop the consumed prefix so nav_path keeps reflecting "what's left" (debug
        # visualizer / episode recorder read it directly), cursor becomes 0 again
        # relative to the shorter list.
        if cursor > 0:
            agent.nav_path = agent.nav_path[cursor:]
            agent._path_cursor_for = agent.nav_path
            cursor = 0
        agent._path_cursor = cursor
        target_node = agent.nav_path[cursor]

        if cursor == len(agent.nav_path) - 1:
             tx, ty = agent.goal_x, agent.goal_y
        else:
             tx, ty = target_node


        dx = tx - agent.x
        dy = ty - agent.y

        if abs(dx) < 0.5 and abs(dy) < 0.5:
             return 0
        
        # determine angle
        angle = np.arctan2(dy, dx)
        
        sector_idx = int(np.round(angle / (np.pi / 4))) % 8
        
        # map sector to action
        map_sector_to_action = {
            0: 4, # East
            1: 5, # NE
            2: 1, # North
            3: 6, # NW
            4: 3, # West
            5: 8, # SW
            6: 2, # South
            7: 7  # SE
        }

        check_order = [0, 1, -1, 2, -2]

        # _is_move_valid checks incline over the full single-jump distance (coarser
        # than A*'s per-pixel path validation), so the "ideal" sector and its nearest
        # neighbors can all be blocked at a specific terrain spot while the EXACT
        # OPPOSITE heading happens to be the one that's valid. Two adjacent positions
        # can each independently resolve to "my only valid option is the heading
        # opposite whatever I came from", producing a stable back-and-forth 2-cycle
        # unrelated to path-node targeting (that failure mode is fixed separately —
        # see PURSUIT_LOOKAHEAD_RADIUS comment). Fix: don't let the fallback search
        # pick the exact reverse of the last real move unless nothing else is valid.
        last_move = getattr(agent, "_last_move_cmd", None)
        forbidden_reversal = self.OPPOSITE_MOVE.get(last_move)

        candidates = []
        for offset in check_order:
            check_idx = (sector_idx + offset) % 8
            candidates.append(map_sector_to_action[check_idx])

        for proposed_action in candidates:
            if proposed_action == forbidden_reversal:
                continue
            if self._is_move_valid(agent, proposed_action):
                agent._last_move_cmd = proposed_action
                return proposed_action

        # Nothing valid besides reversing (or no history yet) — allow it rather than
        # idling, but still only as an explicit last resort.
        for proposed_action in candidates:
            if self._is_move_valid(agent, proposed_action):
                agent._last_move_cmd = proposed_action
                return proposed_action

        # all moves are blocked
        return 0


    def _is_move_valid(self, agent, move_cmd):
        """Helper to check if a move is valid (in bounds and valid slope)"""
        if move_cmd == 0: return True # Idle is always valid
        
        dx, dy = 0, 0
        # cardinal
        if move_cmd == 1: dy = 1        # N
        elif move_cmd == 2: dy = -1     # S
        elif move_cmd == 3: dx = -1     # W
        elif move_cmd == 4: dx = 1      # E
        # diagonal
        elif move_cmd == 5: dx, dy = 0.707, 0.707   # NE
        elif move_cmd == 6: dx, dy = -0.707, 0.707  # NW
        elif move_cmd == 7: dx, dy = 0.707, -0.707  # SE
        elif move_cmd == 8: dx, dy = -0.707, -0.707 # SW

        dist = np.sqrt(dx**2 + dy**2)
        scale = self.MAX_DIST_PER_STEP / dist
        
        new_x = np.clip(agent.x + dx*scale, 0, self.width - 1)
        new_y = np.clip(agent.y + dy*scale, 0, self.height - 1)

        # If clipping kept us in place, the move is blocked by the boundary
        if new_x == agent.x and new_y == agent.y:
            return False

        current_z = self.heightmap[int(agent.y), int(agent.x)]
        target_z = self.heightmap[int(new_y), int(new_x)]
        height_diff = target_z - current_z

        if height_diff > self.MAX_INCLINE_PER_STEP:
            return False # blocked by slope

        return True
    
    

    def _compute_move_mask(self, agent) -> np.ndarray:
        """Vectorized validity check for all 8 movement actions at once."""
        new_x = np.clip(agent.x + self._move_dx, 0, self.width  - 1)
        new_y = np.clip(agent.y + self._move_dy, 0, self.height - 1)
        moved = (new_x != agent.x) | (new_y != agent.y)
        curr_z   = self.heightmap[int(agent.y), int(agent.x)]
        target_z = self.heightmap[new_y.astype(int), new_x.astype(int)]
        slope_ok = (target_z - curr_z) <= self.MAX_INCLINE_PER_STEP
        mask = np.ones(9, dtype=np.int8)
        mask[1:] = (moved & slope_ok).astype(np.int8)
        return mask

    def _get_obs(self, agent_id):
        agent = self.agent_map[agent_id]
        all_agents = list(self.agent_map.values())
        
        # get raw obs from agent
        obs_dict = agent.get_local_observation(all_agents=all_agents)

        # build action mask
        num_rovers = len(self.possible_agents)
        # 9 movement actions + (num_rovers peer targets + 1 BS target)
        move_mask = self._compute_move_mask(agent)


        comm_masks = []
        #comm masks for peers
        for target_id in self.possible_agents:
            if target_id == agent_id:
                comm_masks.append([1, 1]) # can always send to self
                continue
            
            target_rover = self.agent_map[target_id]
            rssi = self.radio_model.get_signal_strength(agent.x, agent.y, target_rover.x, target_rover.y)
            # 1st bit is don't send, 2nd bit is send
            # rllib expects [valid_no_send, valid_send]
            mask = [1, 1] if rssi > self.MIN_DBM_THRESHOLD else [1, 0]
            comm_masks.append(mask)
        
        # base station mask
        rssi_bs = self.radio_model.get_signal_strength(agent.x, agent.y, self.base_station.x, self.base_station.y)
        comm_masks.append([1, 1] if rssi_bs > self.MIN_DBM_THRESHOLD else [1, 0])

        # flatten the mask for rllib
        action_mask = np.concatenate([move_mask, np.array(comm_masks).flatten()]).astype(np.int8)

        # scale move_history [0..8] → [0..256] so both flat (/256) and dict (_NORM=256) paths agree
        move_history = self._move_history[agent_id] * (256.0 / 8.0)

        # final dictionary assembly
        final_obs = {
            # -- disabled (kept for future use) --
            # "energy": np.clip(np.array([obs_dict["energy"]], dtype=np.float32), 0.0, 5_000_000.0),
            # ------------------------------------
            "buffer_usage": np.clip(obs_dict["buffer_usage"].astype(np.float32), 0.0, 1.0),
            "position":     np.clip(obs_dict["position"],    0.0,    256.0),
            "goal_vector":  np.clip(obs_dict["goal_vector"], -256.0, 256.0),
            "move_history": move_history,
            # "num_packets": np.clip(obs_dict["num_packets"].astype(np.float32), 0.0, 1000.0),
            # "other_agent_vectors": np.clip(obs_dict["other_agent_vectors"].astype(np.float32), -256.0, 256.0),
            "other_agent_connectivity": np.clip(obs_dict["other_agent_connectivity"].astype(np.float32), 0.0, 1.0),
            "terrain":      obs_dict["terrain"],
            "radio_map":    np.clip(obs_dict["radio_map"],   -200.0, 0.0),
            "action_mask":  action_mask,
        }

        return final_obs
    
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        num_rovers = len(self.possible_agents)
        # 9 movement + (num_rovers + bs) comm targets
        mask_dim = 9 + (num_rovers + 1) * 2
        
        f32_min = np.finfo(np.float32).min
        f32_max = np.finfo(np.float32).max

        return spaces.Dict({
            # -- disabled (kept for future use) --
            # "energy": spaces.Box(low=0, high=self.START_ENERGY, shape=(1,), dtype=np.float32),
            # ------------------------------------
            "buffer_usage": spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32),
            "position":     spaces.Box(low=0,    high=256, shape=(2,),              dtype=np.float32),
            "goal_vector":  spaces.Box(low=-256, high=256, shape=(2,),              dtype=np.float32),
            "move_history": spaces.Box(low=0,    high=256, shape=(self.HISTORY_LEN,), dtype=np.float32),
            # "num_packets": spaces.Box(low=0, high=1000, shape=(1,), dtype=np.float32),
            # "other_agent_vectors": spaces.Box(low=-256, high=256, shape=(num_rovers + 1, 2), dtype=np.float32),
            "other_agent_connectivity": spaces.Box(low=0, high=1, shape=(num_rovers + 1,), dtype=np.float32),
            "terrain": spaces.Box(low=0, high=500, shape=(1, 256, 256), dtype=np.float32),
            "radio_map": spaces.Box(low=-200, high=0, shape=(1, 256, 256), dtype=np.float32),
            "action_mask": spaces.Box(low=0, high=1, shape=(mask_dim,), dtype=np.int8)
        })

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        # action [0]movement
        # 0: Idle
        # 1-4: N, S, W, E
        # 5-8: NE, NW, SE, SW
        num_rovers = len(self.possible_agents)
        # action[1-N]: comm target
        # action[N+1]: base station
        shape = [9] + [2]*(num_rovers+1)
        # print(shape)
        return spaces.MultiDiscrete(shape)



# duplicate packets, unique packets, 
# Run A* with comms

# find optimum packet in epidemic
# number of times you have seen a rover: frequency of connection to certain rovers
# Add quadrants to rover instead of random goals. More like Roaming DTN
# Observation space could include area rover is working in




    """
    |||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
    |||||||||||||||||   RENDERING  METHODS   ||||||||||||||||||||||||||||||||||||
    |||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
    """



    def render(self):
        if self.render_mode is None: return

        n_agents = len(self.possible_agents)
        # We keep the column ratios but add a row for the dashboard
        width_ratios = [4, 4] + ([4] * n_agents) + [3.5]
        num_cols = len(width_ratios)
        fx = 5.0 * num_cols
        fy = 15.0

        plt.close()
        fig = plt.figure(figsize=(fx, fy), dpi=65)

        fig.suptitle(f"Radio Bias: {self.radio_bias} | Seed: {self.seed}", 
                 fontsize=20, fontweight='bold', y=0.98)
        

        gs = fig.add_gridspec(
            ncols=num_cols, nrows=5,
            width_ratios=width_ratios, height_ratios=(2, 2, 2, 2, 1.5),
            hspace=0.6, wspace=0.6,
            top=0.95, bottom=0.05, left=0.025, right=0.955,
        )

        sim_ax = fig.add_subplot(gs[0:4, 0]) # Simulation spans top 4 rows
        bs_map_ax = fig.add_subplot(gs[0:4, 1]) # BS Map spans top 4 rows

        self.render_simulation(sim_ax)
        
        all_agent_paths = {
            aid: self.agent_map[aid].nav_path 
            for aid in self.possible_agents if aid in self.agent_map
        }

        self.render_radio_map(bs_map_ax, self.bs_radio_map, "BS Coverage", agent_paths=all_agent_paths)

        # Agent Radio Maps span top 4 rows
        for i, agent_id in enumerate(self.possible_agents):
            col_idx = i + 2 
            map_ax = fig.add_subplot(gs[0:4, col_idx])
            if agent_id in self.agent_map:
                agent = self.agent_map[agent_id]
                if agent.energy > 0:
                    radio_map = self.radio_model.generate_map((agent.x, agent.y), '5.8')
                    self.render_radio_map(map_ax, radio_map, f"Radio Map (Agent {chr(ord('A') + i)})")
                else:
                    map_ax.text(0.5, 0.5, "SIGNAL LOST", ha='center', va='center', color='red')
                    map_ax.axis('off')
            else:
                map_ax.axis('off')

        # Metrics remain in the last column, top 4 rows
        conn_ax = fig.add_subplot(gs[0, -1]) 
        rss_ax = fig.add_subplot(gs[1, -1])    
        energy_ax = fig.add_subplot(gs[2, -1]) 
        # (gs[3, -1] is currently empty, or you can add another metric here)

        # Dashboard now gets the ENTIRE bottom row
        dash_ax = fig.add_subplot(gs[4, :]) 

        self.render_dashboard(dash_ax)
        self.render_bs_connectivity(conn_ax) 
        self.render_avg_rss(rss_ax)             
        self.render_avg_energy(energy_ax)

        canvas = FigureCanvas(fig)
        canvas.draw()

        plt.close()

        if self.render_mode == "rgb_array":
            data = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
            return data.reshape(canvas.get_width_height()[::-1] + (4,))[..., :3]
        elif self.render_mode == "human":
            self._render_human(canvas, fig)

    def render_simulation(self, ax):
        if self.heightmap is not None:
            ax.imshow(self.heightmap, cmap='terrain', extent=[0, self.width, 0, self.height], origin='lower', zorder=0)

        # fixed routes of scripted rovers (e.g. mushrs on asphalt)
        for route in self.scripted_paths.values():
            ax.plot(route.polyline[:, 0], route.polyline[:, 1], color='black', linewidth=1.5,
                    linestyle=':', alpha=0.7, zorder=0.5)

        #draw bs
        ax.scatter(self.base_station.x, self.base_station.y, s=300, c='cyan', marker='^', edgecolors='black', zorder=3, label="Base Station")
        ax.annotate("BS", xy=(self.base_station.x, self.base_station.y), xytext=(0, 10), textcoords='offset points', ha='center', color='cyan', fontweight='bold')

        # draw agents and goals
        for agent_id, agent in self.agent_map.items():
            if agent.energy <= 0: continue
            
            color = 'gray'
            if agent_id == "rover_0": color = 'blue'
            elif agent_id == "rover_1": color = 'purple'
            elif agent_id == "rover_2": color = 'green'

            # agent
            ax.scatter(agent.x, agent.y, s=200, zorder=2, color=color, marker="o")
            
            # goal
            ax.scatter(agent.goal_x, agent.goal_y, s=200, zorder=1, color=color, marker="x", linewidth=3)

            if agent.nav_path and len(agent.nav_path) > 1:
                path_x = [p[0] for p in agent.nav_path]
                path_y = [p[1] for p in agent.nav_path]
                ax.plot(path_x, path_y, color=color, linestyle='-', linewidth=1, alpha=0.6, zorder=1)
                
                
            label_map = {"rover_0": "A", "rover_1": "B", "rover_2": "C"}
            label = label_map.get(agent_id, agent_id[-1])
            ax.annotate(label, xy=(agent.x, agent.y), ha="center", va="center", color='white', fontweight='bold')

        # possible links
        for (u, v) in self.all_visible_links:
            ax.plot([u.x, v.x], [u.y, v.y], color='red', 
                    linestyle='--', linewidth=1, alpha=0.5, zorder=0.5)

        # active links
        for (u, v), color in self.custom_links.items():
            ax.plot([u.x, v.x], [u.y, v.y], color=color, 
                    linewidth=4, alpha=0.6, zorder=2,
                    path_effects=[pe.withStroke(linewidth=6, foreground='white')])
            
            # draw a small arrowhead or marker to show direction
            ax.annotate("", xy=(v.x, v.y), xytext=(u.x, u.y),
            arrowprops=dict(
                arrowstyle="->, head_width=0.8, head_length=1.0", 
                color=color, 
                lw=2
            ))

        ax.axis('off')
        ax.set_xlim([0, self.width])
        ax.set_ylim([0, self.height])


    def render_dashboard(self, ax):
        ax.axis('off')
        
        bs_total = self.base_station.num_packets_received
        bs_unique = len(self.base_station.packets_received)
        
        packets_generated = sum(
            self.agent_map[aid].payload_manager.get_state().get('num_packets_generated', 0)
            for aid in self.possible_agents if aid in self.agent_map
        )
        ax.set_title(f"DTN Network State | Time: {self.sim_time:.0f} | Total BS Recv: {bs_unique} ({bs_total} raw), Packets Generated: {packets_generated}", 
                     fontweight='bold', fontsize=12, pad=20)

        rows = [f"{chr(ord('A') + i)}" for i in range(len(self.possible_agents))]
        cols = ["Buf%", "Stored", "Gen", "Goals", "Energy", "Dist (m)"]
        cell_text = []

        for agent_id in self.possible_agents:
            if agent_id in self.agent_map:
                agent = self.agent_map[agent_id]
                dtn = agent.payload_manager.get_state()
                buf_per = (dtn["payload_size"] / dtn["buffer_size"]) * 100
                goals_done = self.agent_goals_completed.get(agent_id, 0)
                cell_text.append([
                    f"{buf_per:.1f}%",
                    f"{dtn.get('num_packets', 0)}",
                    f"{dtn.get('num_packets_generated', 0)}",
                    f"{goals_done}/{self.num_goals}",
                    f"{agent.energy:.0f}",
                    f"{agent.total_distance:.1f}"
                ])
            else:
                cell_text.append(["N/A", "N/A", "N/A", "Dead", "N/A"])

        table = ax.table(
            cellText=cell_text, 
            rowLabels=rows, 
            colLabels=cols, 
            loc="center", 
            bbox=[0.15, 0.2, 0.8, 0.7] 
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        
        # summary
        bs_state = self.base_station.get_state()
        bs_text = (f"BASE STATION SUMMARY: {bs_state['num_packets_received']} Total Received | "
                   f"{bs_state['num_duplicates_received']} Duplicates")
     
        ax.text(0.5, -0.1, bs_text, transform=ax.transAxes, 
                ha='center', va='top', fontsize=11, fontweight='bold',
                bbox=dict(facecolor='cyan', alpha=0.2, edgecolor='black', boxstyle='round,pad=0.5'),
                clip_on=False)

        for (row, col), cell in table.get_celld().items():
            if row == 0 or col == -1:
                cell.get_text().set_weight('bold')
        
    def _render_human(self, canvas, fig):

        data = canvas.buffer_rgba()
        width, height = canvas.get_width_height()
        
        if self.window is None:
            pygame.init()
            self.clock = pygame.time.Clock()

            self.window = pygame.display.set_mode((width+(width/10.0), height))
            pygame.display.set_caption("Lunar Mesh Env (MARL)")

        # specify RGBA for conversion from matplotlib
        plot = pygame.image.frombuffer(data, (width, height), "RGBA")
        
        # draw
        self.window.fill("white")
        self.window.blit(plot, (0, 0))
        pygame.display.flip()
        
        self.clock.tick(self.metadata["render_fps"])

        pygame.event.pump()

        
    def render_radio_map(self, ax, radio_map, title, agent_paths=None, threshold=None):
        """threshold=None (default): continuous dBm heatmap, as before. A float
        (typically self.MIN_DBM_THRESHOLD) instead renders a 2-color mask of
        radio_map >= threshold -- the exact comparison _update_connectivity_batch
        uses to decide bs_connected/neighbor links -- so coverage footprint reads
        at a glance instead of having to mentally threshold a continuous colormap."""
        ax.set_title(title)
        # divider.append_axes() below creates a new sibling Axes on the figure each call
        # (not a child of `ax`, so the caller's ax.clear() before this call doesn't touch
        # it) — reused axes (as in debug_visualizer.py's EpisodeScrubber, which redraws the
        # same ax every step) would otherwise accumulate one orphaned colorbar axes per
        # call, making every later redraw progressively slower. Removing the previous one
        # (stashed on `ax`, which survives ax.clear() since that's a plain attribute) keeps
        # the figure's axes count constant across repeated calls on the same ax.
        old_cax = getattr(ax, "_radio_cax", None)
        if old_cax is not None:
            old_cax.remove()
            ax._radio_cax = None
        if radio_map is not None:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            if threshold is not None:
                mask = (radio_map >= threshold).astype(float)
                cmap = mcolors.ListedColormap(['#3a3a3a', '#2ca02c'])  # no comms / comms
                im = ax.imshow(mask, cmap=cmap, origin='lower',
                               extent=[0, self.width, 0, self.height], vmin=0, vmax=1)
                cbar = ax.figure.colorbar(im, cax=cax, orientation="vertical", ticks=[0.25, 0.75])
                cbar.ax.set_yticklabels([f"< {threshold:.0f} dBm", f">= {threshold:.0f} dBm"])
            else:
                im = ax.imshow(radio_map, cmap='viridis', origin='lower',
                               extent=[0, self.width, 0, self.height], vmin=-130, vmax=0)
                ax.figure.colorbar(im, cax=cax, orientation="vertical", label="Signal (dBm)")
            ax._radio_cax = cax

        if agent_paths:
            for agent_id, path in agent_paths.items():
                if path and len(path) > 1:
                    color = 'blue' if agent_id == "rover_0" else ('purple' if agent_id == "rover_1" else 'green')
                    
                    px = [p[0] for p in path]
                    py = [p[1] for p in path]
                    ax.plot(px, py, color=color, linestyle='--', linewidth=1.2, alpha=0.7)

        for agent_id, agent in self.agent_map.items():
            if agent.energy <= 0: continue
            
            is_owner = (title.find(agent_id[-1]) != -1) or (agent_id == "rover_0" and title.find("A") != -1)
            
            color = 'blue' if agent_id == "rover_0" else ('purple' if agent_id == "rover_1" else 'green')
            size = 150 if is_owner else 80
            edge = 'white' if is_owner else 'black'
            
            ax.scatter(agent.x, agent.y, s=size, color=color, edgecolors=edge, linewidth=2, zorder=5)

        ax.scatter(self.base_station.x, self.base_station.y, s=300, c='cyan', marker='^',
                  edgecolors='black', zorder=6, label="Base Station")
        ax.annotate("BS", xy=(self.base_station.x, self.base_station.y), xytext=(0, 10),
                   textcoords='offset points', ha='center', color='cyan', fontweight='bold')

        ax.axis('off')
        ax.set_xlim([0, self.width])
        ax.set_ylim([0, self.height])


    def render_avg_datarate(self, ax):
        if len(self.history['datarate']) > 0:
            ax.plot(self.history['datarate'], color="black")
        ax.set_ylabel("Avg Rate (Mbps)")
        ax.set_xlim([0, self.EP_MAX_TIME])
        ax.set_ylim([0, 550])

    def render_avg_energy(self, ax):
        if len(self.history['energy']) > 0:
            ax.plot(self.history['energy'], color="black")
        ax.set_ylabel("Step Energy")
        ax.set_xlabel("Step")
        ax.set_xlim([0, self.EP_MAX_TIME])
        ax.set_ylim([0, 100])
        
    def render_avg_rss(self, ax):
        """Plots RSS of each agent and the global average over time."""
        colors = ['blue', 'purple', 'green'] 
        
        # plot rss per agent
        for i, aid in enumerate(self.possible_agents):
            if aid in self.agent_rss_history and len(self.agent_rss_history[aid]) > 0:
                ax.plot(self.agent_rss_history[aid], color=colors[i % len(colors)], 
                        alpha=0.3, linewidth=1)
        
        # plot global avg
        if len(self.history['avg_rss']) > 0:
            ax.plot(self.history['avg_rss'], color="red", linewidth=2, label="Avg")
            
        ax.set_ylabel("RSS to BS (dBm)")
        ax.set_xlim([0, self.EP_MAX_TIME])
        ax.set_ylim([-130, -30])
        ax.grid(True, alpha=0.3)
        
    def render_bs_connectivity(self, ax):
        """Tracks what % of agents have a valid link to BS over time."""
        if len(self.history['bs_link_ratio']) > 0:
            ax.plot(self.history['bs_link_ratio'], color="cyan", linewidth=2)
            # Calculate moving average for clarity
            if len(self.history['bs_link_ratio']) > 10:
                avg = np.convolve(self.history['bs_link_ratio'], np.ones(10)/10, mode='valid')
                ax.plot(range(9, len(self.history['bs_link_ratio'])), avg, color="blue", alpha=0.5)
                
        ax.set_ylabel("BS Connectivity (%)")
        ax.set_ylim([-0.05, 1.05])
        ax.set_xlim([0, self.EP_MAX_TIME])
        ax.grid(True, alpha=0.3)

        
