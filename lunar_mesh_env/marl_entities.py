import numpy as np
from typing import List, Dict, Tuple
from abc import ABC, abstractmethod
from .payload_manager import Packet, PayloadManager

from .radio_model_nn import RadioMapModelNN
from collections import defaultdict

class BaseStation:
    """
    A static entity representing the Lander/Base Station.
    """
    def __init__(self, x: float, y: float, height: float = 1.0):
        self.x = x
        self.y = y
        self.height = height # bs could be higher than rovers, 
        # but we'd have to retrain the model for that.
        # Can we use the 3m height model for BS used in RLD paper?
        self.id = "BS_0"
        self.num_packets_received = 0
        self.num_duplicates_received = 0
        self.packets_received = set()
        # Arrival-ordered log mirroring packets_received, so agents can sync
        # incrementally (only the new tail) instead of re-scanning the full set.
        self.packets_received_log = []
        self.delivered_metrics = []

    def get_position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def receive_packet(self, packet: Packet, current_step: int):
        self.num_packets_received += 1
        if packet.packet_id in self.packets_received:
            self.num_duplicates_received += 1
        else:
            self.packets_received.add(packet.packet_id)
            self.packets_received_log.append(packet.packet_id)

            # Calculate space-time metrics on first arrival
            delay_steps = current_step - packet.gen_step
            distance_m = np.sqrt((self.x - packet.origin_x)**2 + (self.y - packet.origin_y)**2)
            
            self.delivered_metrics.append({
                'packet_id': packet.packet_id,
                'size_bits': packet.size,
                'delay_steps': delay_steps,
                'distance_m': distance_m,
                'gen_step': packet.gen_step,
                'deliv_step': current_step
            })
    
    def get_state(self):
        state = {
            "id": self.id,
            "pos": (self.x, self.y),
            "num_packets_received": self.num_packets_received,
            "num_duplicates_received": self.num_duplicates_received
        }
        return state

    def reset(self):
        self.num_packets_received = 0
        self.num_duplicates_received = 0
        self.packets_received = set()
        self.packets_received_log = []
        self.delivered_metrics = []


class MarlAgent(ABC):
    """
    Abstract Base Class for Agents in the Lunar Mesh Environment.
    """
    @abstractmethod
    def receive_packet(self, packet:Packet, current_step: int):
        pass
    
    
    
class MarlMeshDTNAgent(MarlAgent):
    """
    A rover agent with full communication capabilities using DTN logic and movement logic.
    """
    def __init__(self,
                 ue_id: int,
                 x: float = 0.0,
                 y: float = 0.0,
                 heightmap: np.ndarray = None,
                 radio_model: 'RadioMapModelNN' = None,
                 buffer_size: int = 1000, 
                 bs: BaseStation = None):        
        
        self.ue_id = ue_id 
        self.id = f"rover_{ue_id}" 
        
        # position and movement state
        self.x = x
        self.y = y
        self.goal_x: float = 0.0
        self.goal_y: float = 0.0
        self.is_moving = False 
        self.total_distance = 0.0
                
        self.heightmap = heightmap
        if heightmap is None:
            heightmap = np.zeros((2, 256), dtype=np.float32)
        _t = heightmap.astype(np.float32)
        self._terrain_obs = _t[np.newaxis] if _t.ndim == 2 else _t

        if radio_model is None:
            raise ValueError("MarlMeshAgent requires a RadioMapModelNN instance.")
        self.radio_model = radio_model

        # energy (Joules, if you treat it that way)
        self.energy = 2000.0

        self.GRAVITATIONAL_CONSTANT = 9.81

        # --- drivetrain / energy model params ---
        self.BATT_V = 12.0
        self.N_MOTORS = 4

        # Pololu #4890 @ 12V (no-load current, stall current, stall torque)
        # https://www.pololu.com/product/4890/specs
        self.MOTOR_I0_A = 0.060
        self.MOTOR_I_STALL_A = 0.90
        self.MOTOR_TAU_STALL_NM = 23.0 * 0.0980665  # 23 kg*cm -> N*m

        # rover physical params (set defaults; you can overwrite from env if needed)
        self.MASS_KG = 8.0
        self.WHEEL_RADIUS_M = 0.06
        self.CRR = 0.1  # rolling resistance coeff "hard ground" ~0.01-0.03, "sand/loose dirt" ~0.05-0.2

        # optional skid-steer turning scrub model (set 0 to disable)
        self.TURN_SCRUB_W_PER_RADPS = 0.0
        
        # dtn logic
        self.neighbors: set['MarlAgent'] = set()
        
        bs = bs if bs is not None else BaseStation(0.0, 0.0)
        self.base_station = bs
        
        self.bs_connected: bool = False
        
        self.payload_manager = PayloadManager(self.id, buffer_size=buffer_size)
        
        self.network_state = defaultdict(set)
        # Initialize self state
        self.network_state[self.id] = set()
        # How many entries of base_station.packets_received_log this agent has
        # already synced into network_state["BS_0"] — lets sync_bs_knowledge
        # copy only the new tail instead of re-scanning the whole BS set.
        self._bs_sync_idx = 0

        self.nav_path: List[Tuple[int, int]] = []  # pathfinding state


    def __str__(self):
        return self.id

    def __lt__(self, other):
        """Allows auto-sorting by ue_id."""
        if not isinstance(other, MarlMeshDTNAgent):
            return NotImplemented
        return self.ue_id < other.ue_id

    def reset_dtn_state(self):
        self.payload_manager.reset()
        self.network_state = defaultdict(set)
        self.network_state[self.id] = set()
        self._bs_sync_idx = 0

    def receive_packet(self, packet: Packet, current_step: int):
        self.payload_manager.receive_packet(packet)
        self.network_state[self.id].add(packet.packet_id)
        
    def merge_network_state(self, other_agent_state: Dict[str, set]):
        """
        Updates local knowledge of what packets exist in the network.
        """
        for agent_id, packet_set in other_agent_state.items():
            self.network_state[agent_id].update(packet_set)

    def sync_bs_knowledge(self, base_station: 'BaseStation'):
        """
        Incrementally copies newly-arrived BS packet ids into network_state["BS_0"].
        Only scans the tail added since the last sync, instead of re-unioning the
        full (monotonically growing) packets_received set every step.
        """
        log = base_station.packets_received_log
        if self._bs_sync_idx < len(log):
            self.network_state["BS_0"].update(log[self._bs_sync_idx:])
            self._bs_sync_idx = len(log)



    def send_packet(self, targets: List[MarlAgent|BaseStation], current_step: int):
        """Returns the sent packet's id, or None if the buffer was empty."""
        return self.payload_manager.send_packet(targets, current_step)

    def send_packets_to_target(self, target, step_duration, current_step: int):
        """
        for rate based sending. Returns the list of packet ids sent.
        """
        target_id = target.id
        data_rate = self.radio_model.get_throughput_pos(self.x, self.y, target.x, target.y)

        # get network state
        target_known = self.network_state.get(target_id, set())

        # Send
        sent_ids = self.payload_manager.send_packets_rate_aware(
            target, target_known, data_rate, step_duration, current_step
        )

        return sent_ids
    
    
    def cleanup_buffer(self):
        """
        Removes packets that the BS has received.
        """
        if "BS_0" in self.network_state:
            acked_ids = self.network_state["BS_0"]
            self.payload_manager.cleanup_acked_packets(acked_ids)
            
    
    def send_packets(self, targets: List[MarlAgent|BaseStation], step_duration: float, sim_time: float):
        """
        Sends packets to multiple targets based on calculated throughput.
        """
        for target in targets:
            # get throughput based on pos
            rate = self.radio_model.get_throughput_pos(self.x, self.y, target.x, target.y, freq='5.8')
            
            if rate > 0:
                self.payload_manager.send_packets(target, rate, step_duration, sim_time)

    def generate_packet(self, size: int, time_to_live: float, destination: str, time: float,
                        spray_copies: int = 1):
        self.payload_manager.generate_packet(size, time_to_live, destination, time,
                                             self.x, self.y, spray_copies)

    def drop_expired_packets(self, time: float):
        self.payload_manager.drop_expired_packets(time)
    
    def update_neighbors(self, 
                        all_agents: List['MarlMeshAgent'], 
                        width: float, 
                        height: float, 
                        dbm_thresh: float = -82, 
                        frequency: str = '5.8'
                       ) -> set['MarlMeshAgent']:
        """
        Updates the set of neighboring agents based on radio signal strength.
        """
        # get map centered at self
        # map_a = self.radio_model.generate_map((self.x, self.y), frequency)
        self.neighbors = set()
        
        # check signal strength to all other agents and add to neighbors if above threshold
        for agent in all_agents:
            if agent.ue_id == self.ue_id:
                continue
                
            dbm = self.radio_model.get_signal_strength(self.x, self.y, agent.x, agent.y, frequency)
            if dbm > dbm_thresh:
                self.neighbors.add(agent)
        
        return self.neighbors

    def update_bs_connection(self, 
                             radio_model,
                             width: float,
                             height: float,
                             dbm_thresh: float = -82.0,
                             frequency: str = '5.8'
                            ) -> bool:
        """
        Updates the connection status to the base station.
        """

        dbm = self.radio_model.get_signal_strength(self.base_station.x, self.base_station.y, self.x, self.y, frequency)

        self.bs_connected = dbm > dbm_thresh
        return self.bs_connected
        
    def get_local_observation(self, 
                              all_agents: List['MarlMeshAgent']) -> Dict[str, np.ndarray]:
        """
        returns the local observation dictionary for the agent.
        """
        
        dtn_state = self.payload_manager.get_state()
        
        # Self State (enegy, position, neighbors, DTN buffer state)
        # I think the normalized buffer usage is better than both the buffer size (doesnt change)
        # and the total payload size seperately. I also don't think we need to keep track of the 
        # number of packets generated, but we can keep it in the payload manager state for logging.
        my_state = np.array([
            self.energy, 
            self.x, 
            self.y, 
            dtn_state["payload_size"] / dtn_state["buffer_size"], 
            float(dtn_state["num_packets"])
        ], dtype=np.float32)
        
        # terrain processing
        # we expand the dimensions to add a channel dim if needed (for input to NN)
        terrain_obs = self.heightmap.astype(np.float32)
        if len(terrain_obs.shape) == 2:
            terrain_obs = np.expand_dims(terrain_obs, axis=0)

        # radio map
        radio_map = self.radio_model.generate_map((self.x, self.y), frequency='5.8')
        
        if radio_map is None:
            rm_obs = np.zeros_like(terrain_obs)
        else:
            rm_obs = radio_map.astype(np.float32)
            if len(rm_obs.shape) == 2:
                rm_obs = np.expand_dims(rm_obs, axis=0)

        # neighbor relative positions
        # the neighbor positions are different than the set of connected neighbors above
        # these are also stored as relative positions (works better for RL)
        num_others = len(all_agents)
        connectivity = np.zeros(num_others + 1, dtype=np.float32)
        rel_positions = np.zeros((num_others + 1, 2), dtype=np.float32)

        # for all rovers
        all_agents = sorted(all_agents, key=lambda a: a.ue_id)
        for i, other in enumerate(all_agents):
            if other.ue_id == self.ue_id:
                # always 0 for self (already initialized to zero)
                continue
            
            # check connectivity
            if other in self.neighbors:
                connectivity[i] = 1.0
            
            # Relative position
            rel_positions[i] = [other.x - self.x, other.y - self.y]
        
        bs_location = (self.base_station.x, self.base_station.y)
        # vectors to goal and bs
        bs_obs = np.array([bs_location[0] - self.x, bs_location[1] - self.y], dtype=np.float32)
        goal_obs = np.array([self.goal_x - self.x, self.goal_y - self.y], dtype=np.float32)
        
        bs_idx = -1
        # the bs_connected should be updated every environment step before calling this
        # (or after??)
        if self.bs_connected:
            connectivity[bs_idx] = 1.0
        rel_positions[bs_idx] = [bs_location[0] - self.x, bs_location[1] - self.y]

        # updating this to unpack everything into the observation dict
        return {
            "energy": self.energy,
            "position": np.array([self.x, self.y], dtype=np.float32),
            "buffer_usage": np.array([dtn_state["payload_size"] / dtn_state["buffer_size"]], dtype=np.float32),
            "num_packets": np.array([dtn_state["num_packets"]], dtype=np.float32),
            "other_agent_vectors": rel_positions,
            "other_agent_connectivity": connectivity,
            "goal_vector": goal_obs,
            "terrain": terrain_obs,
            "radio_map": rm_obs
        }

    def compute_step_energy_joules(
        self,
        curr_xy: tuple[float, float],
        next_xy: tuple[float, float],
        dt_s: float,
        max_incline_per_step_m: float,
        *,
        yaw_rate_rad_s: float = 0.0,
        downhill_cost_mode: str = "none",  # "none" | "brake"
        invalid_move_draw_idle: bool = True,
    ) -> tuple[float, bool]:
        """
        Returns (energy_J, invalid_move).
        Uses agent heightmap and agent motor/rover params stored in self.*.
        """
        x0, y0 = curr_xy
        x1, y1 = next_xy

        dx = float(x1 - x0)
        dy = float(y1 - y0)
        dxy = float(np.sqrt(dx*dx + dy*dy))
        dt = float(max(dt_s, 1e-6))

        # idle power baseline: P = VI
        p_idle = self.N_MOTORS * self.BATT_V * self.MOTOR_I0_A

        # no movement
        if dxy <= 1e-9:
            p_turn = self.TURN_SCRUB_W_PER_RADPS * abs(float(yaw_rate_rad_s))
            return (p_idle + p_turn) * dt, False

        # heightmap lookup
        H, W = self.heightmap.shape[:2]
        ix0 = int(np.clip(np.floor(x0), 0, W - 1))
        iy0 = int(np.clip(np.floor(y0), 0, H - 1))
        ix1 = int(np.clip(np.floor(x1), 0, W - 1))
        iy1 = int(np.clip(np.floor(y1), 0, H - 1))

        z0 = float(self.heightmap[iy0, ix0])
        z1 = float(self.heightmap[iy1, ix1])
        dz = float(z1 - z0)

        # incline constraint
        if dz > float(max_incline_per_step_m):
            if invalid_move_draw_idle:
                p_turn = self.TURN_SCRUB_W_PER_RADPS * abs(float(yaw_rate_rad_s))
                return (p_idle + p_turn) * dt, True
            return 0.0, True

        # slope
        grade = dz / max(dxy, 1e-6)
        theta = float(np.arctan(grade))

        g = self.GRAVITATIONAL_CONSTANT
        m = self.MASS_KG

        # rolling resistance + slope component
        # F_req = C_rr * mgcos(theta) + mgsin(theta)
        f_roll = self.CRR * m * g * float(np.cos(theta))
        f_slope = m * g * float(np.sin(theta))

        if downhill_cost_mode == "none":
            f_slope_term = max(0.0, f_slope)
        elif downhill_cost_mode == "brake":
            f_slope_term = abs(f_slope)
        else:
            raise ValueError("downhill_cost_mode must be 'none' or 'brake'")

        f_req = f_roll + f_slope_term

        # brushed DC motor approximation: current increases roughly linearly with torque
        tau_total = f_req * self.WHEEL_RADIUS_M # Total torque 
        tau_per_wheel = tau_total / self.N_MOTORS # Torque per wheel

        # between no-load and stall:
        #   1. No-load:  τ = 0        → current = I0
        #   2. Stall:    τ = τ_stall  → current = I_stall
        tau = float(np.clip(tau_per_wheel, 0.0, self.MOTOR_TAU_STALL_NM))

        # I(τ) ≈ I0 + (τ/τ_stall)(I_stall - I0)
        i_per = self.MOTOR_I0_A + (tau / self.MOTOR_TAU_STALL_NM) * (self.MOTOR_I_STALL_A - self.MOTOR_I0_A)

        # Then: P = V*I
        p_drive = self.N_MOTORS * self.BATT_V * i_per
        # Skid steer loses for Astrobotic rover
        p_turn = self.TURN_SCRUB_W_PER_RADPS * abs(float(yaw_rate_rad_s))
        # E = P*dt in Joules. For Wh divide by 3600
        return (p_drive + p_turn) * dt, False








"""
|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
||||||||||||||||||| BELOW IS DEPRECATED/LEGACY CODE |||||||||||||||||||||||||
|||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||||
"""




class MarlMeshAgent(MarlAgent):
    """
    A Standalone Agent that acts as a Mesh Node.
    """
    def __init__(self,
                 ue_id: int,
                 x: float = 0.0,
                 y: float = 0.0, 
                 heightmap: np.ndarray = None, 
                 radio_model: 'RadioMapModelNN' = None, 
                 bs: BaseStation = None):        
        
        self.ue_id = ue_id
        # position (initialize at 0, will be set by env.reset)
        self.x = x
        self.y = y
        
        self.heightmap = heightmap
        if heightmap is None:
            heightmap = np.zeros((2, 256), dtype=np.float32)
            
            
        if radio_model is None:
            raise ValueError("MarlMeshAgent requires a RadioMapModelNN instance.")
        self.radio_model = radio_model
        
        self.base_station = bs if bs is not None else BaseStation(0.0, 0.0)
        
        
        self.goal_x: float = 0.0
        self.goal_y: float = 0.0
        
        # sim state
        self.active_route = None 
        self.current_datarate = 0.0
        self.energy = 2000.0 
        self.is_moving = False 
        self.total_distance = 0.0
        
        # pathfinding state
        self.nav_path: List[Tuple[int, int]] = []

    def __str__(self):
        return f"MeshAgent_{self.ue_id}"
    
    def receive_packet(self, packet):
        return super().receive_packet(packet)
    
    def update_bs_location(self, new_location: Tuple[float, float]):
        self.bs_location = new_location

    def update_heightmap(self, new_heightmap: np.ndarray):
        self.heightmap = new_heightmap

    def get_local_observation(self, 
                              all_agents: List['MarlMeshAgent']) -> Dict[str, np.ndarray]:
        """
        Generates the agent observation dictionary.
        1. Self State
        2. Terrain
        3. Neighbor Relative Positions
        4. Base Station Relative Position
        5. Radio Map
        """
        my_state = np.array([
            self.energy, 
            self.x, 
            self.y, 
            self.current_datarate
        ], dtype=np.float32)
        
        
        
        terrain_obs = self._terrain_obs  # pre-computed at init, never changes

        # Use radio map cached by _compute_coverage_reward this step to avoid
        # a second cold mmap read for the same position.
        radio_map = getattr(self, '_cached_radio_map', None)
        if radio_map is None:
            radio_map = self.radio_model.generate_map((self.x, self.y), frequency='5.8')
        if radio_map is None:
            rm_obs = np.zeros_like(terrain_obs)
        else:
            rm_obs = radio_map[np.newaxis] if radio_map.ndim == 2 else radio_map

        # get neighbor relative positions
        neighbor_features = []
        for other in all_agents:
            if other.ue_id == self.ue_id:
                continue
            
            # calculate rel position
            dx = other.x - self.x
            dy = other.y - self.y
            neighbor_features.append([dx, dy])
        
        if len(neighbor_features) == 0:
            neighbor_features = [[0.0, 0.0]]

        neighbors_arr = np.array(neighbor_features, dtype=np.float32)
        
        # base station vector
        bs_dx = self.base_station.x - self.x
        bs_dy = self.base_station.y - self.y
        bs_obs = np.array([bs_dx, bs_dy], dtype=np.float32)
        
        # goal vector
        goal_dx = self.goal_x - self.x
        goal_dy = self.goal_y - self.y
        goal_obs = np.array([goal_dx, goal_dy], dtype=np.float32)

        return {
            "self_state": my_state,
            "terrain": terrain_obs,
            "neighbors": neighbors_arr,
            "base_station": bs_obs,
            "goal_vector": goal_obs,
            "radio_map": rm_obs
        }


    @staticmethod
    def get_signal_strength(radio_map, target_agent, width, height):
        """
        Gets the signal strength (dBm) from a given radio_map at target's location.
        """
        if radio_map is None:
            return -np.inf 
        
        map_shape = radio_map.shape
        
        col_idx = int((target_agent.x / width) * (map_shape[1] - 1))
        row_idx = int((target_agent.y / height) * (map_shape[0] - 1))
        
        col_idx = np.clip(col_idx, 0, map_shape[1] - 1)
        row_idx = np.clip(row_idx, 0, map_shape[0] - 1)
        
        return radio_map[row_idx, col_idx]


    # UNUSED
    def heuristic_resolve_route(self,
                             target_agent: 'MarlMeshAgent', 
                             all_agents: List['MarlMeshAgent'], 
                             radio_model, 
                             width: float, 
                             height: float
                            ) -> Dict[Tuple['MarlMeshAgent', 'MarlMeshAgent'], str]:
        """
        LEGACY: Agent's hardcoded logic to find a route.
        """
        HIGH_SPEED_THRESH_DBM = -82.0
        ROBUST_THRESH_DBM = -100.0 

        # try 5.8GHz
        route_5g = self.find_route(target_agent, all_agents, radio_model, 
                                   width, height, 
                                   dbm_thresh=HIGH_SPEED_THRESH_DBM, 
                                   frequency='5.8')
        
        if route_5g:
            self.active_route = (route_5g, '5.8')
            self.current_datarate = 100.0
            return {link: 'green' for link in route_5g}

        # fallback to 415MHz 
        route_415 = self.find_route(target_agent, all_agents, radio_model, 
                                    width, height, 
                                    dbm_thresh=ROBUST_THRESH_DBM, 
                                    frequency='415')
        if route_415:
            self.active_route = (route_415, '415')
            self.current_datarate = 10.0
            return {link: 'orange' for link in route_415}

        self.active_route = None
        self.current_datarate = 0.0
        return {} 

    # UNUSED
    def find_route(self, 
                   target_agent: 'MarlMeshAgent', 
                   all_agents: List['MarlMeshAgent'], 
                   radio_model, 
                   width: float, 
                   height: float, 
                   dbm_thresh: float, 
                   frequency: str
                  ) -> List[Tuple['MarlMeshAgent', 'MarlMeshAgent']]:
        """
        Internal pathfinding helper for the heuristic policy.
        """
        # NOTE: In the new system, we should try to use a cached map at some point
        map_a = radio_model.generate_map((self.x, self.y), frequency)
        
        # direct link
        dbm_a_c = MarlMeshAgent.get_signal_strength(map_a, target_agent, width, height)
        if dbm_a_c > dbm_thresh:
            return [(self, target_agent)] 

        # check simple relay
        agent_b = next((a for a in all_agents if a.ue_id == 2), None)
        
        if agent_b is None or agent_b.ue_id == self.ue_id or agent_b.ue_id == target_agent.ue_id:
            return [] 
            
        map_b = radio_model.generate_map((agent_b.x, agent_b.y), frequency)
        dbm_a_b = MarlMeshAgent.get_signal_strength(map_a, agent_b, width, height)
        dbm_b_c = MarlMeshAgent.get_signal_strength(map_b, target_agent, width, height)

        if dbm_a_b > dbm_thresh and dbm_b_c > dbm_thresh:
            return [(self, agent_b), (agent_b, target_agent)]

        return []

class MarlDtnAgent(MarlAgent):
    counter = 0  # Class-level counter for unique IDs

    def __init__(self,
                 x: float = 0.0,
                 y: float = 0.0):        
        
        self.id = f'MeshAgent_{MarlDtnAgent.counter}'
        MarlDtnAgent.counter += 1
        
        # Position (initialize at provided values, will be set by env.reset)
        self.x = x
        self.y = y
        
        self.neighbors = set()
        self.payload_manager = PayloadManager(self.id)

    def __str__(self):
        return self.id

    def send_packet(self, targets:list[MarlAgent|BaseStation]):
        self.payload_manager.send_packet(targets)

    def receive_packet(self, packet:Packet):
        self.payload_manager.receive_packet(packet)

    def generate_packet(self, size, time_to_live, destination):
        self.payload_manager.generate_packet(size, time_to_live, destination)


    def update_neighbors(self, 
                   agents: List['MarlDtnAgent'], 
                   radio_model, 
                   width: float, 
                   height: float, 
                   dbm_thresh: float, 
                   frequency: str
                  ) -> set['MarlDtnAgent']:
        
        map_a = radio_model.generate_map((self.x, self.y), frequency)
        self.neighbors = set()
        for agent in agents:
            # direct link
            dbm_a_c = MarlDtnAgent.get_signal_strength(map_a, agent, width, height)
            if dbm_a_c > dbm_thresh:
                self.neighbors.add(agent)

        return self.neighbors

    def get_state(self) -> Dict[str, any]:
        state = {
            "id": self.id,
            "pos": (self.x, self.y),
            
            # Payload/bundle delivery metrics
            "payloads": self.payload_manager.get_state(),
        }
        return state
