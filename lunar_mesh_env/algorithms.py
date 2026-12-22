"""
Navigation algorithms (A*, MPPI, random, trained PPO policy) behind one interface,
shared by examples/debug_visualizer.py and examples/benchmark.py so both run
identical algorithm code.

An algorithm is an `Algorithm`: an env class plus a factory for a fresh
`action_fn(env, agent_id) -> action` (optionally exposing `get_debug()`).
A fresh action_fn per episode keeps A*/MPPI state from leaking between episodes.
"""

import os
import pickle
from dataclasses import dataclass
from typing import Callable

import numpy as np
import yaml

from lunar_mesh_env import LunarRoverMeshEnv, RadioMapModelNN
from lunar_mesh_env.marl_env_nav_only_epidemic import LunarRoverMeshNavOnlyEpidemicEnv
from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv, LunarRoverMeshLozanoLatticeEnv
from lunar_mesh_env.marl_env_lozano_rl_nav import LunarRoverMeshLozanoRLNavEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from lunar_mesh_env.pathfinding import a_star_search, a_star_search_rm
from lunar_mesh_env.mpc_planner import MPPIPlanner

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "conf", "config.yaml")

PLANNER_CONFIG_DIR = os.path.join(REPO_ROOT, "conf", "planner")

DATA_ROOT = "/home/paolo/Documents/lunar-mesh-env/DATA/radio_data_2/radio_data_2"
LOOKUP_ROOT = "/home/paolo/Documents/lunar-mesh-env/DATA_MAPS"
_PRETRAINED = os.path.join(REPO_ROOT, "RadioLunaDiff/pretrained_models_network")
MODEL_PATHS = {
    "k2_model":        os.path.join(_PRETRAINED, "k2unet/best_k2_model.pth"),
    "pmnet_model":     os.path.join(_PRETRAINED, "pmnet/best_pm_model.pt"),
    "diffusion_model": os.path.join(_PRETRAINED, "diffusion"),
}

LATEST_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint.txt")
# Separate pointer file for the DDQN Lozano model — a different RLlib algorithm and
# checkpoint format than the PPO models above, so it must never share a file with
# LATEST_CHECKPOINT_FILE (restoring one as the other would fail or silently misload).
LATEST_LOZANO_DQN_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn.txt")
# Separate pointer for a checkpoint trained under MPPI-driven movement (examples/
# train_dqn_lozano.py --movement mpc, lunar_mesh_env.marl_env_lozano_mpc) rather than
# A*. Same model architecture/checkpoint format as the A*-trained one — either can be
# loaded via either mechanism — but kept as a separate "latest" so training one
# doesn't silently overwrite the other; pick explicitly via comm_info_checkpoint /
# dqn:<path> when you want a specific one.
LATEST_LOZANO_DQN_MPC_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_mpc.txt")
# Separate pointer for the paper-faithful no-radio-info variant (radio_aware=False —
# see marl_env_lozano_common.py / "lozano_dqn_noradio" below) — same checkpoint format
# as the radio-aware DQN, but the observation composition differs (TTL_n/d(M_n,L)
# instead of absolute position), so a checkpoint trained under one mode would silently
# misinterpret its node features if restored under the other.
LATEST_LOZANO_DQN_NORADIO_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_noradio.txt")
# Separate pointers for the two obs_extra radio-feature variants (see
# marl_env_lozano_common.py / "lozano_dqn_linkaware", "lozano_dqn_lookahead"
# below) -- same checkpoint format as the radio-aware DQN (NODE_FEAT_DIM=7
# unchanged, x_norm/y_norm replaced by live datarate fields instead), so this
# is purely about not overwriting a different experiment's "latest" pointer,
# same reasoning as every other pointer constant in this file.
LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_linkaware.txt")
LATEST_LOZANO_DQN_LOOKAHEAD_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_lookahead.txt")
LATEST_LOZANO_DQN_PEERLOOKAHEAD_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_peerlookahead.txt")
# The generic linkaware pointer above happens to hold the 5-agent checkpoint (written
# for the "Navigation + comms" experiment's astar_tuned_dqn_linkaware/mpc_linkaware
# specs). A checkpoint's input width is sized to num_agents (see train_dqn_lozano.py's
# --num-agents help text), so a 7-agent run needs its own checkpoint and its own
# pointer file rather than overwriting the 5-agent one.
LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_linkaware_7agents.txt")
# Same reasoning, for the 10-agent case.
LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_linkaware_10agents.txt")
# Separate pointer for the joint PPO nav+comm policy (examples/train_ppo_lozano_rl_nav.py,
# lunar_mesh_env.marl_env_lozano_rl_nav) — same RLlib algorithm (PPO) as
# LATEST_CHECKPOINT_FILE's nav_only_epidemic model, but a different action space/model
# config ("lozano_rl_nav" in _model_registry()), so it needs its own "latest" pointer.
LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE = os.path.join(REPO_ROOT, "conf", "latest_checkpoint_lozano_rl_nav.txt")

DEFAULT_NUM_AGENTS = 3
DEFAULT_ASTAR_CFG = {"algorithm": "4dir", "radio_weight": 0.0}

# model choice -> (env class, custom_model name, model class, custom_model_config, rllib_algo)
# rllib_algo picks which RLlib AlgorithmConfig restores the checkpoint in load_policy()
# ("ppo" for every PPO-trained model, "dqn" for the DDQN-trained Lozano comm-only model).
def _model_registry():
    from models.action_mask_model import TorchActionMaskModel
    from models.mlp_nav_only_model import TorchMLPNavOnlyModel
    from models.mlp_gat_lozano_model import TorchMLPGATLozanoModel
    return {
        "mlp": (LunarRoverMeshEnv, "action_mask_model", TorchActionMaskModel, {}, "ppo"),
        "nav_only_epidemic": (LunarRoverMeshNavOnlyEpidemicEnv, "mlp_nav_only_model", TorchMLPNavOnlyModel, {}, "ppo"),
        "lozano_rl_nav": (LunarRoverMeshLozanoRLNavEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"move_dirs": 9}, "ppo"),
        # A* handles movement (LunarRoverMeshAStarCommEnv); DDQN picks one comm edge per
        # step (hold / peer / BS). action_type="discrete" and routing="none" are forced
        # in build_env() below — the Lozano single-edge policy IS the routing decision,
        # so the epidemic/spray_and_wait auto-router must stay off or the two would
        # fight over the same packets.
        "lozano_dqn": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {}, "dqn"),
        # Same env/model classes as "lozano_dqn" -- radio_aware is a constructor kwarg
        # on LunarRoverMeshLozanoEnv, not a registry-tuple field, so build_env() sets
        # it to False for this key specifically (see build_env()'s radio_aware param).
        "lozano_dqn_noradio": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {}, "dqn"),
        # obs_extra is likewise a constructor kwarg, not a registry-tuple field --
        # see obs_extra_for_model() and build_env()'s obs_extra param.
        "lozano_dqn_linkaware": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {}, "dqn"),
        "lozano_dqn_lookahead": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {}, "dqn"),
        "lozano_dqn_peerlookahead": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {}, "dqn"),
        # State-dependent hold score (train_dqn_lozano.py --hold-head); the suffix keeps
        # obs_extra_for_model() working.
        "lozano_dqn_holdhead_linkaware": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
        "lozano_dqn_holdhead_peerlookahead": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
        # linkaware with one slot swapped (marl_env_lozano_common._build_graph_obs_linkaware).
        "lozano_dqn_holdhead_linkttl": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
        "lozano_dqn_holdhead_linkedge": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
        "lozano_dqn_holdhead_pathttl": (LunarRoverMeshLozanoEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
        # Same model, trained/benchmarked under radio-map lattice A* (c=80) navigation.
        "lozano_dqn_lat_holdhead_linkaware": (LunarRoverMeshLozanoLatticeEnv, "mlp_gat_lozano_model", TorchMLPGATLozanoModel, {"hold_head": True}, "dqn"),
    }


MODEL_CHOICES = ["mlp", "nav_only_epidemic", "lozano_rl_nav", "lozano_dqn", "lozano_dqn_noradio",
                 "lozano_dqn_linkaware", "lozano_dqn_lookahead", "lozano_dqn_peerlookahead",
                 "lozano_dqn_holdhead_linkaware", "lozano_dqn_holdhead_peerlookahead",
                 "lozano_dqn_holdhead_linkttl", "lozano_dqn_holdhead_linkedge",
                 "lozano_dqn_holdhead_pathttl", "lozano_dqn_lat_holdhead_linkaware"]


def load_config(path=DEFAULT_CONFIG_PATH):
    """Loads conf/config.yaml, then merges in conf/planner/{mpc,ppo,dqn}.yaml under the
    `mpc:` / `ppo:` / `dqn:` keys (always from conf/planner/, regardless of `path`) —
    same shape as before those lived in their own files, so config["mpc"]/config["ppo"]/
    config["dqn"] work unchanged everywhere. Each file's own `tuning:`/`reward_tuning:`
    key is lifted out to config["mpc_tuning"]/config["ppo_reward_tuning"] (kept alongside
    its planner file since it's a search over that same planner/reward function, but it
    isn't itself a planner argument or a reward weight, so it doesn't belong in
    config["mpc"]/config["ppo"]["rewards"]). A planner file under a key already set
    inline in `path` wins over the inline value, so an inline mpc:/ppo:/dqn: section
    would be silently shadowed; there shouldn't be one."""
    if not os.path.exists(path):
        print(f"Config file not found at {path} — using defaults.")
        config = {}
    else:
        with open(path) as f:
            config = yaml.safe_load(f) or {}
    for name in ("astar", "mpc", "ppo", "dqn"):
        planner_path = os.path.join(PLANNER_CONFIG_DIR, f"{name}.yaml")
        if os.path.exists(planner_path):
            with open(planner_path) as f:
                config[name] = yaml.safe_load(f) or {}
    if "tuning" in config.get("astar", {}):
        config["astar_tuning"] = config["astar"].pop("tuning")
    if "tuning" in config.get("mpc", {}):
        config["mpc_tuning"] = config["mpc"].pop("tuning")
    if "reward_tuning" in config.get("ppo", {}):
        config["ppo_reward_tuning"] = config["ppo"].pop("reward_tuning")
    if "lozano_rl_nav_reward_tuning" in config.get("ppo", {}):
        config["lozano_rl_nav_reward_tuning"] = config["ppo"].pop("lozano_rl_nav_reward_tuning")
    return config


def read_latest_checkpoint(path=LATEST_CHECKPOINT_FILE):
    """Path written by train_ppo_nav_only_epidemic.py after training finishes,
    or None if that file doesn't exist yet (no training run has completed)."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        ckpt = f.read().strip()
    return ckpt or None


def hm_path(map_name):
    return f"{DATA_ROOT}/hm/{map_name}.npy"


def lookup_maps_path(map_name):
    """Precomputed radio-map file for map_name, or None if it doesn't exist."""
    p = f"{LOOKUP_ROOT}/radio_maps_{map_name}.npy"
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------------------
# A* baseline helpers (mirrors examples/diagnose_packet_fate.py)
# ---------------------------------------------------------------------------

def compute_path(env, agent_id, astar_cfg=DEFAULT_ASTAR_CFG):
    agent = env.agent_map[agent_id]
    start = (int(agent.x), int(agent.y))
    goal = (int(agent.goal_x), int(agent.goal_y))
    if astar_cfg.get("algorithm", "4dir") == "8dir":
        # radio_direction="uplink" uses env.bs_radio_map_uplink (agent-as-TX, BS-as-RX —
        # the same direction bs_connected/bs_connected_frac measure) instead of the
        # default env.bs_radio_map (BS-as-TX) — see _compute_bs_radio_map_uplink's
        # docstring for why these can disagree under a non-reciprocal radio model.
        radiomap = (env.bs_radio_map_uplink if astar_cfg.get("radio_direction") == "uplink"
                   else env.bs_radio_map)
        path = a_star_search_rm(
            env.heightmap, radiomap, start, goal,
            max_incline=env.MAX_INCLINE_PER_STEP,
            radio_weight=astar_cfg.get("radio_weight", 0.0),
        )
    else:
        path = a_star_search(
            env.heightmap, start, goal,
            max_incline=env.MAX_INCLINE_PER_STEP,
        )
    return path if path else []


def astar_action(env, agent_id):
    move = env.heuristic_move_action(agent_id)
    num_rovers = len(env.possible_agents)
    return [move] + [0] * (num_rovers + 1)


def make_astar_action_fn(astar_cfg=DEFAULT_ASTAR_CFG):
    prev_goals = {}

    def action_fn(env, aid):
        agent = env.agent_map[aid]
        goal = (agent.goal_x, agent.goal_y)
        if prev_goals.get(aid) != goal or not agent.nav_path:
            agent.nav_path = compute_path(env, aid, astar_cfg)
            prev_goals[aid] = goal
        return astar_action(env, aid)

    return action_fn


def load_comm_info_model(checkpoint, probe_env_fn, model_name="lozano_dqn"):
    """One-time load of the trained Lozano GAT-DQN policy's model, for MPPIPlanner's
    optional w_comm_info term. Reuses load_policy's existing DQN-checkpoint path
    (heavyweight — spins up Ray, builds a full DQN Algorithm just to reach the
    policy). Callers MUST load this once per process/run and share the returned
    object across every MPPIPlanner instance (see make_mpc_action_fn) — reloading it
    per rover or per episode would add minutes of pure overhead to a benchmark run."""
    policy = load_policy(checkpoint, model_name, lambda: probe_env_fn(LunarRoverMeshLozanoEnv))
    model = policy.model
    model.eval()
    return model


def make_mpc_action_fn(mpc_cfg=None, probe_env_fn=None, comm_model=None):
    """One MPPIPlanner per rover (each carries its own warm-start / BS-dwell
    state). Planners are rebuilt whenever sim_time fails to advance, i.e. at
    the start of any new episode (first run or a seed reload), so no state
    leaks between episodes, and each is seeded from the env seed so a given
    seed reproduces the same trajectory. mpc_cfg overrides MPPIPlanner's defaults;
    `use_agent_energy` and `comm_info_checkpoint` are consumed here and aren't
    planner kwargs. probe_env_fn (optional) is only needed to load the Lozano
    comm-info model (config-driven via mpc_cfg's w_comm_info/comm_info_checkpoint);
    omit it for plain MPC — the feature just stays off. comm_model (optional): an
    already-loaded model (see load_comm_info_model) to reuse across many
    make_mpc_action_fn calls — e.g. examples/tune_mppi.py loads it once per worker
    process and passes the same object into every trial/episode's call, instead of
    reloading the full RLlib DQN algorithm each time (which is what would happen if
    every call resolved comm_info_checkpoint itself). Takes priority over mpc_cfg's
    comm_info_checkpoint, which is then never even consulted."""
    mpc_cfg = dict(mpc_cfg or {})
    use_agent_energy = mpc_cfg.pop("use_agent_energy", True)
    comm_info_checkpoint = mpc_cfg.pop("comm_info_checkpoint", None)
    # Lozano-style single-edge transmission decision, as an option independent of
    # w_comm_info (that's a rollout *cost* signal biasing navigation; this is an
    # actual per-step *transmission* decision, replacing epidemic auto-routing for
    # MPC-driven rovers — see action_fn below). Off by default.
    use_lozano_routing = mpc_cfg.pop("use_lozano_routing", False)
    # Only meaningful alongside comm_info_checkpoint/use_lozano_routing — selects
    # which node-feature layout the loaded comm model expects (see MPPIPlanner's
    # lozano_obs_extra / _build_comm_info_graph_batch). None (default) = the
    # position-based layout every comm_model here has always used.
    lozano_obs_extra = mpc_cfg.pop("lozano_obs_extra", None)
    # Registry key of the comm checkpoint's model (custom_model_config, e.g. hold_head)
    # -- a hold-head checkpoint does not restore into the default "lozano_dqn" model.
    comm_model_name = mpc_cfg.pop("comm_model_name", "lozano_dqn")
    # Learned terminal value (lunar_mesh_env/value_fn.py). value_fn_path is consumed
    # here (loaded once per closure); w_value stays in mpc_cfg as a planner kwarg.
    value_fn_path = mpc_cfg.pop("value_fn_path", None)
    value_fn = None
    if value_fn_path and mpc_cfg.get("w_value", 0.0):
        from lunar_mesh_env.value_fn import ValueFunction
        value_fn = ValueFunction.load(value_fn_path)

    # Load once per closure (i.e. once per benchmark/visualizer run), never per rover
    # or per episode — see load_comm_info_model's docstring. Skipped entirely when
    # comm_model was already supplied by the caller. Needed for either w_comm_info or
    # use_lozano_routing — they can be enabled independently of each other.
    if comm_model is None and comm_info_checkpoint and (mpc_cfg.get("w_comm_info", 0.0) or use_lozano_routing):
        if probe_env_fn is None:
            print("Warning: mpc.comm_info_checkpoint is set but make_mpc_action_fn "
                 "was called without probe_env_fn — w_comm_info disabled.")
        else:
            ckpt = (read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
                   if comm_info_checkpoint == "latest" else comm_info_checkpoint)
            if ckpt is None:
                print("Warning: mpc.comm_info_checkpoint is 'latest' but "
                     f"{LATEST_LOZANO_DQN_CHECKPOINT_FILE} is missing — w_comm_info disabled.")
            else:
                try:
                    comm_model = load_comm_info_model(ckpt, probe_env_fn, comm_model_name)
                except Exception as e:
                    # With use_lozano_routing the model IS the routing policy: without
                    # it every rover would silently hold everything, so fail loudly.
                    if use_lozano_routing:
                        raise
                    print(f"Warning: failed to load comm-info model from {ckpt} ({e}) — "
                         "w_comm_info disabled.")

    planners, last_time = {}, {}
    latest = {}   # aid -> rollout dict (or None) from the most recent plan()

    def action_fn(env, aid):
        agent = env.agent_map[aid]
        if aid not in planners or env.sim_time <= last_time[aid]:
            planners[aid] = MPPIPlanner(**{
                "radio_model": env.radio_model,
                "heightmap": env.heightmap,
                "env_width": env.width,
                "env_height": env.height,
                "max_dist_per_step": env.MAX_DIST_PER_STEP,
                "max_incline": env.MAX_INCLINE_PER_STEP,
                "min_dbm": env.MIN_DBM_THRESHOLD,
                "agent": agent if use_agent_energy else None,
                "comm_model": comm_model,
                "lozano_obs_extra": lozano_obs_extra,
                "value_fn": value_fn,
                # Same env seed -> same MPPI noise; offset per rover so they
                # don't all sample identical sequences.
                "seed": env.seed + env.possible_agents.index(aid),
                **mpc_cfg,
            })
        last_time[aid] = env.sim_time

        # Buffer-fill/BS-connectivity snapshots for the (possibly-off) comm-info term.
        # Always computed — cheap, O(num_agents) — MPPIPlanner itself is the gate that
        # skips all NN work when comm_model is None or w_comm_info == 0.0.
        others, other_buffer_fills, other_bs_connected = [], [], []
        for oid, o in env.agent_map.items():
            if oid == aid:
                continue
            others.append((o.x, o.y))
            st = o.payload_manager.get_state()
            other_buffer_fills.append(float(st["payload_size"]) / max(float(st["buffer_size"]), 1.0))
            other_bs_connected.append(bool(o.bs_connected))
        self_st = agent.payload_manager.get_state()
        self_buffer_fill = float(self_st["payload_size"]) / max(float(self_st["buffer_size"]), 1.0)

        planners[aid].last_rollout = None   # plan() leaves it untouched on its near-goal early return
        move = planners[aid].plan(
            (agent.x, agent.y), (agent.goal_x, agent.goal_y),
            others, (env.base_station.x, env.base_station.y),
            self_buffer_fill=self_buffer_fill,
            other_buffer_fills=other_buffer_fills,
            other_bs_connected=other_bs_connected,
            t_frac=env.sim_time / max(env.EP_MAX_TIME, 1),
            goals_done_frac=env.agent_goals_completed[aid] / max(env.num_goals, 1),
        )
        r = planners[aid].last_rollout
        latest[aid] = None if r is None else {
            "positions": r["positions"].astype(np.float32),   # (N, H+1, 2)
            "costs": r["costs"].astype(np.float32),           # (N,)
            "weights": r["weights"].astype(np.float32),       # (N,)
            "chosen_action": int(r["chosen_action"]),
        }

        num_rovers = len(env.possible_agents)
        if use_lozano_routing and comm_model is not None:
            # The Lozano policy IS the routing decision — epidemic auto-routing must
            # stay off, or the two would both try to move the same packets (mirrors
            # build_env's identical override for the real LunarRoverMeshLozanoEnv).
            # Idempotent; cheap to set every step rather than tracking per-episode.
            env.routing_protocol = "none"

            # Edge index correctness (unlike the cost signal's max(), which is
            # order-invariant) requires the same ordering the checkpoint trained on:
            # other rovers sorted by ue_id, matching marl_env_lozano.py's
            # _get_non_self_nodes.
            others_sorted = sorted(
                ((oid, o) for oid, o in env.agent_map.items() if oid != aid),
                key=lambda t: t[1].ue_id,
            )
            sorted_positions = [(o.x, o.y) for _, o in others_sorted]
            sorted_buffer_fills = []
            sorted_bs_connected = []
            for _, o in others_sorted:
                st = o.payload_manager.get_state()
                sorted_buffer_fills.append(float(st["payload_size"]) / max(float(st["buffer_size"]), 1.0))
                sorted_bs_connected.append(bool(o.bs_connected))

            edge = planners[aid].pick_comm_edge(
                (agent.x, agent.y), sorted_positions, sorted_buffer_fills,
                sorted_bs_connected, (env.base_station.x, env.base_station.y), self_buffer_fill,
            )
            comm_flags = [0] * (num_rovers + 1)
            if edge > 0:
                if edge - 1 < len(others_sorted):
                    target_oid, _ = others_sorted[edge - 1]
                    comm_flags[env.possible_agents.index(target_oid)] = 1
                else:
                    comm_flags[-1] = 1  # BS
            return [move] + comm_flags

        return [move] + [0] * (num_rovers + 1)

    def get_debug():
        """Rollouts produced since the last call (then cleared, so a rover that
        stops being planned for can't leak a stale one into later steps)."""
        out = dict(latest)
        latest.clear()
        return out

    action_fn.get_debug = get_debug
    return action_fn


def make_random_action_fn():
    def action_fn(env, aid):
        return env.action_space(aid).sample()
    return action_fn


LOZANO_SCRIPTED_MODES = ("direct", "relay_connected", "relay_better", "relay_future", "relay_rate")


class LunarRoverMeshSharedAirtimeEnv(LunarRoverMeshEnv):
    """LunarRoverMeshEnv whose epidemic/spray routing time-shares each rover's radio
    across its live links (see LunarRoverMeshEnv._apply_routing_protocol)."""
    ROUTING_SHARED_AIRTIME = True


class LunarRoverMeshAirtimeBSFirstEnv(LunarRoverMeshSharedAirtimeEnv):
    """Shared airtime, but a rover with a usable BS uplink spends all of it there and
    only floods to peers on steps it can't reach the BS."""
    ROUTING_AIRTIME_BS_FIRST = True


def _steps_to_bs_coverage(env, agent, horizon):
    """Steps until agent's own A* nav_path first reaches a BS-connected cell (RSSI to BS
    above MIN_DBM_THRESHOLD, the same lookup _update_connectivity uses), assuming it
    moves MAX_DIST_PER_STEP per step. 0 if connected now; inf if not within horizon
    steps or the path holds no (x,y) waypoints."""
    if agent.bs_connected:
        return 0
    rm, w, h = env.radio_model, env.width, env.height
    bx = int(round(float(np.clip(env.base_station.x, 0, w - 1))))
    by = int(round(float(np.clip(env.base_station.y, 0, h - 1))))
    px, py, dist = agent.x, agent.y, 0.0
    for wp in agent.nav_path:
        if not (isinstance(wp, (tuple, list)) and len(wp) == 2):
            return float("inf")
        wx, wy = wp
        dist += float(np.hypot(wx - px, wy - py))
        px, py = wx, wy
        steps = int(np.ceil(dist / env.MAX_DIST_PER_STEP))
        if steps > horizon:
            break
        ix = int(np.clip(round(wx), 0, w - 1))
        iy = int(np.clip(round(wy), 0, h - 1))
        if rm.maps[iy, ix, by, bx] + rm.calibration_offset_db > env.MIN_DBM_THRESHOLD:
            return max(steps, 1)
    return float("inf")


def make_lozano_scripted_action_fn(mode):
    """Hand-written single-edge comm rules for LunarRoverMeshLozanoEnv (discrete
    edge index: 0 = hold, k = non_self[k-1], last = BS), used to locate the ceiling
    the Lozano DQN converges to. Every mode sends to the BS whenever connected;
    they differ only in what to do otherwise:
      direct          -- hold (direct delivery, no relaying)
      relay_connected -- send to the BS-connected neighbor with the best BS datarate
      relay_better    -- send to the neighbor with the best BS datarate, if it beats
                         the agent's own (even when that neighbor is not yet connected)
      relay_future    -- path lookahead: send to the neighbor whose own A* path reaches BS
                         coverage soonest (0 if connected now), if sooner than the agent's
                         own path does, within PACKET_TTL steps; ties -> best BS datarate
      relay_rate      -- ignores the connected flag's priority: picks whichever reachable
                         target moves the most data toward the BS this step -- the BS at
                         its own datarate, or a neighbor at min(link datarate, that
                         neighbor's BS datarate); holds if every option is 0 Mbps"""
    if mode not in LOZANO_SCRIPTED_MODES:
        raise ValueError(f"lozano_scripted mode must be one of {LOZANO_SCRIPTED_MODES}, got {mode!r}")

    def action_fn(env, aid):
        agent = env.agent_map[aid]
        non_self = env._get_non_self_nodes(aid)
        if mode == "relay_rate":
            bs, rate = env.base_station, env.radio_model.get_throughput_pos
            best_idx, best_dr = 0, 0.0
            if agent.bs_connected:
                best_idx, best_dr = len(non_self), rate(agent.x, agent.y, bs.x, bs.y)
            for i, target in enumerate(non_self[:-1]):
                if target not in agent.neighbors or not target.bs_connected:
                    continue
                dr = min(rate(agent.x, agent.y, target.x, target.y), rate(target.x, target.y, bs.x, bs.y))
                if dr > best_dr:
                    best_idx, best_dr = i + 1, dr
            return best_idx
        if agent.bs_connected:
            return len(non_self)
        if mode == "direct":
            return 0
        bs = env.base_station
        if mode == "relay_future":
            horizon = env.PACKET_TTL
            best_idx, best_key = 0, (_steps_to_bs_coverage(env, agent, horizon), 0.0)
            for i, target in enumerate(non_self[:-1]):
                if target not in agent.neighbors:
                    continue
                eta = _steps_to_bs_coverage(env, target, horizon)
                dr = env.radio_model.get_throughput_pos(target.x, target.y, bs.x, bs.y)
                if eta < best_key[0] or (eta == best_key[0] and best_idx and dr > best_key[1]):
                    best_idx, best_key = i + 1, (eta, dr)
            return best_idx
        own = env.radio_model.get_throughput_pos(agent.x, agent.y, bs.x, bs.y)
        best_idx, best_dr = 0, own if mode == "relay_better" else -1.0
        for i, target in enumerate(non_self[:-1]):
            if target not in agent.neighbors:
                continue
            if mode == "relay_connected" and not target.bs_connected:
                continue
            dr = env.radio_model.get_throughput_pos(target.x, target.y, bs.x, bs.y)
            if dr > best_dr:
                best_idx, best_dr = i + 1, dr
        return best_idx
    return action_fn


def make_policy_action_fn(policy):
    def action_fn(env, aid):
        obs = env._get_obs(aid)
        action, _, _ = policy.compute_single_action(obs, policy_id="shared_policy", explore=False)
        return action
    return action_fn


# ---------------------------------------------------------------------------
# Env / radio model / policy construction
# ---------------------------------------------------------------------------

def build_radio_model(hm, maps_path):
    if maps_path:
        return RadioMapModelLookup(maps_path=maps_path, heightmap=hm, env_width=256, env_height=256)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return RadioMapModelNN(model_paths=MODEL_PATHS, heightmap=hm, env_width=256, env_height=256,
                           dummy_mode=True, device=device)


def build_env(map_name, radio_model, env_cls, num_agents=DEFAULT_NUM_AGENTS, *,
              seed, routing="none", ttl=None, steps=250, radio_bias=0.0, sector_restricted=False,
              min_dbm_threshold=None, agent_sectors=None, bs_pos=None, burst_probability=None,
              buffer_capacity_bits=None, burst_size_mbits=None, radio_aware=True,
              routing_bw_limit=True, obs_extra=None, spray_copies=None,
              scripted_paths=None, free_mask=None, relay_agents=None):
    # packet_mode="rate" for every algorithm (the mode policies train in): the default
    # "boolean" mode generates ~40x less traffic, so packet metrics would not be comparable.
    extra_kwargs = {}
    if env_cls in (LunarRoverMeshLozanoEnv, LunarRoverMeshLozanoLatticeEnv):
        # The DDQN comm policy IS the routing decision (single edge per step) — the
        # epidemic/spray_and_wait auto-router must stay off, or the two would both try
        # to move the same packets. action_type="discrete" matches how it was trained
        # (RLlib DQN only supports a flat Discrete action space, not MultiDiscrete).
        extra_kwargs["action_type"] = "discrete"
        extra_kwargs["radio_aware"] = radio_aware
        extra_kwargs["obs_extra"] = obs_extra
        routing = "none"
    if env_cls is LunarRoverMeshLozanoRLNavEnv:
        # Same reasoning as LunarRoverMeshLozanoEnv above: the PPO policy's action[1]
        # IS the single-edge comm/routing decision — the auto-router must stay off, or
        # both would try to move the same packets (this env was never given the same
        # special-case as LunarRoverMeshLozanoEnv, so a caller passing routing=
        # "epidemic" — e.g. the benchmark's scenario default — silently double-routed
        # packets, inflating delivery/duplicate counts independent of what the trained
        # policy actually chose to send).
        extra_kwargs["radio_aware"] = radio_aware
        extra_kwargs["obs_extra"] = obs_extra
        routing = "none"
    if buffer_capacity_bits is not None:
        extra_kwargs["buffer_capacity_bits"] = buffer_capacity_bits
    if spray_copies is not None:
        extra_kwargs["spray_copies"] = spray_copies
    if scripted_paths:
        extra_kwargs["scripted_paths"] = scripted_paths
    if free_mask is not None:
        extra_kwargs["free_mask"] = free_mask
    if relay_agents:
        extra_kwargs["relay_agents"] = relay_agents
    env = env_cls(hm_path=hm_path(map_name), radio_model=radio_model, num_agents=num_agents,
                  render_mode=None, seed=seed, routing_protocol=routing, packet_mode="rate",
                  radio_bias=radio_bias, sector_restricted=sector_restricted,
                  min_dbm_threshold=min_dbm_threshold, agent_sectors=agent_sectors,
                  bs_pos=bs_pos, burst_probability=burst_probability, burst_size_mbits=burst_size_mbits,
                  routing_bw_limit=routing_bw_limit, **extra_kwargs)
    if ttl is not None:
        env.PACKET_TTL = ttl
    env.EP_MAX_TIME = steps
    if env_cls is LunarRoverMeshLozanoRLNavEnv:
        env.eps_nav = 0.0
    return env


def make_probe_env_fn(map_name, maps_path, num_agents, *, seed, routing="none", ttl=None, steps=250,
                      radio_aware=True, obs_extra=None):
    """env_cls -> raw env, for PPO policy loading. Closes over plain values only and
    builds its own radio model: RLlib pickles the env creator, and a live lookup model
    would drag its 8.6 GB mmapped array along."""
    def probe(env_cls):
        radio_model = build_radio_model(np.load(hm_path(map_name)), maps_path)
        return build_env(map_name, radio_model, env_cls, num_agents, seed=seed,
                         routing=routing, ttl=ttl, steps=steps, radio_aware=radio_aware,
                         obs_extra=obs_extra)
    return probe


def load_policy(checkpoint, model, probe_env_fn):
    """Restore the shared policy from an RLlib checkpoint dir (PPO- or DQN-trained,
    per _model_registry()'s rllib_algo field). probe_env_fn() -> raw env (see
    make_probe_env_fn); used for the spaces and for RLlib's own env creation (the
    policy weights themselves are map-independent)."""
    import ray
    from ray.rllib.models import ModelCatalog
    from ray.tune.registry import register_env
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

    _, custom_model, model_cls, extra_cfg, rllib_algo = _model_registry()[model]
    ModelCatalog.register_custom_model(custom_model, model_cls)

    probe = probe_env_fn()
    obs_space = probe.observation_space(probe.possible_agents[0])
    act_space = probe.action_space(probe.possible_agents[0])

    def _probe_env_creator(config):
        raw_env = probe_env_fn()
        env = ParallelPettingZooEnv(raw_env)
        env.observation_space = raw_env.observation_spaces[raw_env.possible_agents[0]]
        env.action_space = raw_env.action_space(raw_env.possible_agents[0])
        return env

    register_env("lunar_mesh_debug_v1", _probe_env_creator)
    ray.init(ignore_reinit_error=True, num_gpus=0)

    model_cfg = {
        "custom_model": custom_model,
        "_disable_preprocessor_api": True,
        "custom_model_config": extra_cfg,
    }
    if rllib_algo == "dqn":
        from ray.rllib.algorithms.dqn import DQNConfig
        # hiddens=[] must match training (train_dqn_lozano.py): the custom model already
        # outputs Q-values directly, so DQN shouldn't add its own head on top — a
        # mismatch here would break checkpoint restore (wrong parameter shapes).
        # replay_buffer_config's type must be set even for restore-only use — the old
        # API stack's default (EpisodeReplayBuffer) fails config validation outright.
        config_cls, extra_training = DQNConfig, {
            "hiddens": [],
            "replay_buffer_config": {"type": "MultiAgentPrioritizedReplayBuffer"},
        }
    else:
        from ray.rllib.algorithms.ppo import PPOConfig
        config_cls, extra_training = PPOConfig, {}

    cfg = (
        config_cls()
        .environment("lunar_mesh_debug_v1")
        .framework("torch")
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .multi_agent(
            policies={"shared_policy": (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda agent_id, *a, **k: "shared_policy",
        )
        .env_runners(num_env_runners=0)
        .resources(num_gpus=0)
        .training(model=model_cfg, **extra_training)
    )
    algo = cfg.build()
    try:
        algo.restore(checkpoint)
    except (ValueError, RuntimeError) as e:
        if "optimizer" in str(e).lower() or "parameter group" in str(e).lower():
            policy_pkl = os.path.join(checkpoint, "policies", "shared_policy", "policy_state.pkl")
            with open(policy_pkl, "rb") as f:
                policy_state = pickle.load(f)
            algo.get_policy("shared_policy").set_weights(policy_state["weights"])
            print(f"Warning: optimizer state skipped ({e})")
        else:
            raise
    policy = algo.get_policy("shared_policy")
    # algo.build() allocates real resources (actors, object-store entries, etc.) that
    # ignore_reinit_error=True's shared local Ray cluster never reclaims on its own —
    # across a long sequential tuning run (one load_policy() call per trial, same
    # process, cluster never restarted) this was observed to accumulate to 320 ray::
    # processes over ~18h and trip systemd-oomd. stop() releases this trial's resources;
    # the returned policy object itself (plain torch weights) stays valid afterward.
    algo.stop()
    return policy


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass
class Algorithm:
    name: str                              # stable id used in result files
    label: str                             # human-readable
    env_cls: type
    make_action_fn: Callable[[], Callable]  # fresh action_fn per episode
    checkpoint: str = None
    model: str = None                       # _model_registry() key, for trained checkpoints
    # Overrides the benchmark scenario's global routing_protocol for this algorithm
    # only (e.g. "spray_and_wait" for a plain A*/MPC variant that has no internal
    # comm mechanism of its own to force a particular routing — unlike Lozano
    # DQN/PPO/MPC-routing, which already self-override routing_protocol="none" at
    # the env/action_fn level regardless of what they're constructed with).
    routing_override: str = None
    # Overrides the env's radio_bias constructor kwarg (LunarRoverMeshAStarCommEnv's
    # internal A* nav cost bias toward BS signal strength) for algorithms whose
    # navigation runs through that shared base-class path — e.g. "astar_tuned_dqn"
    # pairs the tuned A* radio_weight with the Lozano DQN comm policy. 0.0 (untuned)
    # for every other algorithm, matching plain "astar"/"dqn"'s shared default.
    radio_bias: float = 0.0
    # Whether this algorithm's env/probe should be built with the radio-aware
    # observation (RSSI/absolute position) vs. the paper-faithful one (TTL/region
    # distance, no radio info) — see model_is_radio_aware().
    radio_aware: bool = True
    # "linkaware"/"lookahead"/None — see obs_extra_for_model(). Only meaningful
    # when radio_aware=True.
    obs_extra: str = None


def model_is_radio_aware(model):
    """lozano_dqn_noradio/lozano_rl_nav_noradio (by convention, any '<x>_noradio'
    registry key) were trained on the paper-faithful observation; every other model
    uses the original radio-aware one. Centralizes the naming convention so callers
    that build their own probe_env_fn/env for a given model (benchmark.py,
    debug_visualizer.py) derive radio_aware the same way get_algorithm does,
    instead of each re-deriving it (and risking disagreement)."""
    return not str(model).endswith("_noradio")


def obs_extra_for_model(model):
    """"lozano_dqn_linkaware"/"lozano_dqn_lookahead" (by convention, any
    "<x>_linkaware"/"<x>_lookahead" registry key) need the matching obs_extra
    constructor kwarg threaded into both their probe_env_fn and their real
    env -- same centralization reasoning as model_is_radio_aware. Only
    meaningful for models with radio_aware=True; "_noradio" models never
    match either suffix, so this and model_is_radio_aware never conflict."""
    model = str(model)
    if model.endswith("_linkaware"):
        return "linkaware"
    if model.endswith("_linkttl"):
        return "linkttl"
    if model.endswith("_linkedge"):
        return "linkedge"
    if model.endswith("_pathttl"):
        return "pathttl"
    if model.endswith("_lookahead"):
        return "lookahead"
    if model.endswith("_peerlookahead"):
        return "peerlookahead"
    return None


def _load_mpc_trial_params(trial_num):
    """mpc: section of a saved Optuna trial file (results/optuna/train0_25/pareto/
    trial_<n>.yaml) — the fixed study this benchmark's MPC tuning used (see
    examples/tune_mppi.py). Lets a benchmark spec pin a *specific* trial's tuned
    params instead of whatever --mpc-params supplied for the plain "mpc" entry."""
    path = os.path.join(REPO_ROOT, "results", "optuna", "train0_25", "pareto", f"trial_{trial_num}.yaml")
    with open(path) as f:
        return yaml.safe_load(f)["mpc"]



_RELAY_KEYS = {"h": ("horizon_steps", int), "m": ("margin_db", float), "noise": ("loc_noise_std", float),
               "robust": ("robust_radius", float), "corr": ("loc_corr", float)}


def _relay_algorithm(spec, mpc_cfg):
    """Goal-free relay for env.relay_agents (lunar_mesh_env/relay_planner.py). "relay" is the
    predictive-coverage planner; options are ":"-separated and combinable, e.g.
    relay:geo:noise=5:robust=5. Keys (key=value): h horizon steps, m margin dB, noise localization
    error std (px), robust robustness radius (px), corr error correlation. Flags: geo = map-free
    disc link model (no radio map), static = best static position over a full lap, computed once
    at t=0 then parked (offline oracle), mobile = replan every 2 steps, no target stickiness.
    A bare "relay:<h>:<m>" is shorthand for h=, m=."""
    from lunar_mesh_env.relay_planner import make_relay_action_fn
    toks = spec.split(":")[1:]
    rc, nums = {}, []
    for t in toks:
        if "=" in t:
            k, v = t.split("=")
            key, cast = _RELAY_KEYS[k]
            rc[key] = cast(v)
        elif t == "geo":
            rc["link_model"] = "disc"
        elif t == "static":
            rc.update(lap=True, replan_every=10 ** 9)
        elif t == "mobile":
            rc.update(replan_every=2, margin=0.0, plateau=0.0)
        else:
            nums.append(t)
    for t, key in zip(nums, ("horizon_steps", "margin_db")):
        rc[key] = int(t) if key == "horizon_steps" else float(t)
    name = "relay" + "".join("_" + t.replace("=", "") for t in toks)
    label = "Relay (predictive coverage)" + (f" [{', '.join(toks)}]" if toks else "")
    return Algorithm(name, label, LunarRoverMeshEnv, lambda: make_relay_action_fn(mpc_cfg, rc))


def get_algorithm(spec, astar_cfg=None, astar_tuned_cfg=None, mpc_cfg=None, probe_env_fn=None):
    """Resolve a spec into an Algorithm. spec is 'astar', 'astar_spray', 'astar_tuned',
    'astar_tuned_spray', 'mpc', 'mpc_spray', 'mpc_lozano', 'random', or a dict
    {name, type: ppo, model, checkpoint} for a trained policy.
    probe_env_fn(env_cls) -> raw env is only needed for PPO specs."""
    astar_cfg = {**DEFAULT_ASTAR_CFG, **(astar_cfg or {})}
    if spec == "astar":
        label = "A* (8dir)" if astar_cfg.get("algorithm") == "8dir" else "A* (4dir)"
        return Algorithm("astar", label, LunarRoverMeshEnv,
                         lambda: make_astar_action_fn(astar_cfg))
    if spec == "astar_airtime":
        # Same as "astar" (epidemic), but each rover's links time-share one radio instead
        # of every link running at its full datarate at once.
        label = "A* + epidemic, shared airtime"
        return Algorithm("astar_airtime", label, LunarRoverMeshSharedAirtimeEnv,
                         lambda: make_astar_action_fn(astar_cfg))
    if spec == "astar_airtime_bsfirst":
        return Algorithm("astar_airtime_bsfirst", "A* + epidemic, shared airtime, BS first",
                         LunarRoverMeshAirtimeBSFirstEnv, lambda: make_astar_action_fn(astar_cfg))
    if spec == "astar_spray":
        return Algorithm("astar_spray", "A* + Spray-and-Wait", LunarRoverMeshEnv,
                         lambda: make_astar_action_fn(astar_cfg),
                         routing_override="spray_and_wait")
    if spec == "astar_tuned":
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        return Algorithm("astar_tuned", "A* (tuned radio_weight)", LunarRoverMeshEnv,
                         lambda: make_astar_action_fn(tuned_cfg))
    if spec == "astar_tuned_spray":
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        return Algorithm("astar_tuned_spray", "A* (tuned radio_weight) + Spray-and-Wait",
                         LunarRoverMeshEnv, lambda: make_astar_action_fn(tuned_cfg),
                         routing_override="spray_and_wait")
    if spec == "astar_uplink_tuned":
        # Same radio_weight as astar_tuned, but costed against bs_radio_map_uplink
        # (agent-as-TX, BS-as-RX) instead of bs_radio_map (BS-as-TX) — the direction
        # bs_connected/bs_connected_frac actually measure. Experimental A/B against
        # astar_tuned to isolate the effect of direction alone (same weight, same maps,
        # only the radio-cost basis differs). See compute_path's radio_direction handling.
        uplink_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {}), "radio_direction": "uplink"}
        return Algorithm("astar_uplink_tuned", "A* (uplink-tuned radio_weight)", LunarRoverMeshEnv,
                         lambda: make_astar_action_fn(uplink_cfg))
    if spec == "mpc":
        return Algorithm("mpc", "MPC (MPPI)", LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(mpc_cfg, probe_env_fn=probe_env_fn))
    if isinstance(spec, str) and spec.startswith("mpc_plan:"):
        # "mpc_plan:c=<c>[:h=][:dw=][:ex=][:wb=][:dm=][:ss=1]" — lattice-A* plan + backlog-aware
        # dwell / out-and-back candidates (ctg.PlanMPC).
        from lunar_mesh_env.ctg import make_mpc_plan_action_fn
        toks = spec.split(":")[1:]
        opts = {k: float(v) for k, v in (t.split("=") for t in toks)}
        keys = {"c": "c", "h": "horizon", "dw": "max_dwell", "ex": "max_exc", "wb": "w_backlog",
                "dm": "dev_margin", "ss": "steady", "mesh": "mesh"}
        cfg = {keys[k]: (int(v) if k in ("h", "dw", "ex", "ss", "mesh") else v) for k, v in opts.items()}
        name = "mpc_plan_" + "_".join(t.replace("=", "") for t in toks)
        return Algorithm(name, f"Plan-anchored MPC (c={opts['c']:g})", LunarRoverMeshEnv,
                         lambda: make_mpc_plan_action_fn(cfg))
    if isinstance(spec, str) and spec.startswith("astar_lat_gnn:"):
        # "astar_lat_gnn:c=<c>[:ckpt=<path>][:collect=<dir>][:beta=<p>][:tag=<name>]" — lattice A*
        # navigation + GNN-LSTM router imitating the k=5 LP router (gnn_router.py).
        from lunar_mesh_env.ctg import make_astar_lattice_gnn_action_fn
        opts = dict(t.split("=", 1) for t in spec.split(":")[1:])
        cval = float(opts["c"])
        ckpt, collect = opts.get("ckpt"), opts.get("collect")
        beta = float(opts["beta"]) if "beta" in opts else None
        tag = opts.get("tag") or (os.path.splitext(os.path.basename(ckpt))[0] if ckpt else "lp")
        fill = bool(int(opts.get("fill", 0)))      # top up each BS link to capacity after the policy
        return Algorithm(f"astar_lat_c{cval:g}_gnn_{tag}" + (f"_b{beta:g}" if beta is not None else "") + ("_fill" if fill else ""),
                         f"Lattice A* (c={cval:g}) + GNN-LSTM routing ({tag})", LunarRoverMeshEnv,
                         lambda: make_astar_lattice_gnn_action_fn(cval, ckpt, collect, beta, fill_bs=fill),
                         routing_override="lp")
    if isinstance(spec, str) and spec.startswith("astar_lat_lp:"):
        # "astar_lat_lp:c=<c>:k=<k>[:air=1][:cap=map|pl|plf]" — lattice A* navigation + receding-horizon LP routing
        # (lp_router.py) with k steps of plan-predicted links; air=1 = one radio per rover.
        from lunar_mesh_env.ctg import make_astar_lattice_lp_action_fn
        opts = dict(t.split("=") for t in spec.split(":")[1:])
        cval, kval, air = float(opts["c"]), int(opts.get("k", 0)), bool(int(opts.get("air", 0)))
        cap = opts.get("cap", "map")   # map | pl (path loss, no map/measurement) | plf (measured now + path loss)
        return Algorithm(f"astar_lat_c{cval:g}_lp_k{kval}" + ("_air" if air else "") + ("" if cap == "map" else f"_{cap}"),
                         f"Lattice A* (c={cval:g}) + LP routing (k={kval}{', one radio' if air else ''}, caps={cap})",
                         LunarRoverMeshEnv, lambda: make_astar_lattice_lp_action_fn(cval, kval, air, cap),
                         routing_override="lp")
    if isinstance(spec, str) and spec.startswith("astar_lat:"):
        # "astar_lat:c=<c>" — exact A* over the env's 4 px moves on the steady-state ctg cost.
        from lunar_mesh_env.ctg import make_astar_lattice_action_fn
        # "astar_lat:c=<c>:noradio=1" — same planner with the radio-map loss term removed.
        # "astar_lat:c=<c>:route=spray" — same navigation, spray-and-wait routing (--spray-copies).
        kv = dict(t.split("=", 1) for t in spec.split(":")[1:])
        cval, nr = float(kv["c"]), kv.get("noradio", "0") == "1"
        spray = kv.get("route", "epidemic") == "spray"
        return Algorithm(f"astar_lat_c{cval:g}" + ("_noradio" if nr else "") + ("_spray" if spray else ""),
                         f"Lattice A* on cost-to-go (c={cval:g}{', no radio' if nr else ''})" + (" + Spray-and-Wait" if spray else ""),
                         LunarRoverMeshEnv, lambda: make_astar_lattice_action_fn(cval, nr),
                         routing_override="spray_and_wait" if spray else None)
    if isinstance(spec, str) and (spec.startswith("astar_ctg:") or spec.startswith("mpc_ctg:")):
        # "astar_ctg:c=<c>" / "mpc_ctg:c=<c>[:h=..][:T=..][:sig=..][:n=..][:wb=..]" — shared
        # cost-to-go objective (ctg.py): c = packet value of one step of travel time.
        from lunar_mesh_env.ctg import make_astar_ctg_action_fn, make_mpc_ctg_action_fn
        kind, *toks = spec.split(":")
        opts = {k: float(v) for k, v in (t.split("=") for t in toks)}
        name = kind + "_" + "_".join(t.replace("=", "") for t in toks)
        if kind == "astar_ctg":
            return Algorithm(name, f"A* on cost-to-go (c={opts['c']:g})", LunarRoverMeshEnv,
                             lambda: make_astar_ctg_action_fn(opts["c"]))
        keys = {"c": "c", "h": "horizon", "T": "temperature", "sig": "noise_sigma",
                "n": "num_samples", "wb": "w_backlog", "greedy": "greedy", "ss": "steady", "lat": "lat", "dm": "dev_margin"}
        cfg = {keys[k]: (int(v) if k in ("h", "n", "greedy", "ss", "lat") else v) for k, v in opts.items()}
        return Algorithm(name, f"MPC on cost-to-go (c={opts['c']:g})", LunarRoverMeshEnv,
                         lambda: make_mpc_ctg_action_fn(cfg))
    if isinstance(spec, str) and spec.startswith("site:"):
        # "site:<mode>[:rw=<radio_weight>]" — remote-site scenario: workers drive with A*
        # (tuned radio_weight unless rw= is given), relays follow <mode> (site_relay.py).
        from lunar_mesh_env.site_relay import make_site_action_fn
        toks = spec.split(":")[1:]
        mode, opts = toks[0], dict(t.split("=") for t in toks[1:])
        wcfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        if "rw" in opts:
            wcfg["radio_weight"] = float(opts["rw"])
        name = "site_" + "_".join(t.replace("=", "") for t in toks)
        return Algorithm(name, f"Remote site: A* workers + relays [{mode}]", LunarRoverMeshEnv,
                         lambda: make_site_action_fn(make_astar_action_fn(wcfg), mpc_cfg, mode))
    if spec == "relay" or (isinstance(spec, str) and spec.startswith("relay:")):
        return _relay_algorithm(spec, mpc_cfg)
    if isinstance(spec, str) and spec.startswith("relay_fixed:"):
        # "relay_fixed:<x>:<y>" — the relay drives to that pixel and parks there (baseline).
        # Colon-separated because the benchmark's --suite list is comma-separated.
        from lunar_mesh_env.relay_planner import make_relay_action_fn
        xy = tuple(float(v) for v in spec.split(":")[1:3])
        return Algorithm(f"relay_fixed_{int(xy[0])}_{int(xy[1])}", f"Relay parked at {xy}", LunarRoverMeshEnv,
                         lambda: make_relay_action_fn(mpc_cfg, fixed_target=xy))
    if spec == "mpc_spray":
        return Algorithm("mpc_spray", "MPC (tuned) + Spray-and-Wait", LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(mpc_cfg, probe_env_fn=probe_env_fn),
                         routing_override="spray_and_wait")
    if isinstance(spec, str) and spec.startswith("mpc_value:"):
        # "mpc_value:<w_value>:<value_fn .npz path>[:<tag>]" — same MPC as "mpc" plus
        # the learned terminal value (lunar_mesh_env/value_fn.py). Weight is in the spec
        # so one suite can sweep several w_value settings side by side; the optional
        # tag keeps names distinct when one suite compares several value functions.
        _, w_str, rest = spec.split(":", 2)
        vf_path, _, tag = rest.partition(":")
        value_cfg = {**(mpc_cfg or {}), "w_value": float(w_str), "value_fn_path": vf_path}
        name = f"mpc_value_w{w_str}" + (f"_{tag}" if tag else "")
        return Algorithm(name, f"MPC (tuned) + learned terminal value (w={w_str})",
                         LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(value_cfg, probe_env_fn=probe_env_fn))
    if isinstance(spec, str) and spec.startswith("mpc_mcts:"):
        # "mpc_mcts:<yaml path>" — "mpc" plus MCTS guidance (lunar_mesh_env/mcts_planner.py).
        # The YAML's `mcts:` block overrides mcts_planner.DEFAULTS; an optional `mpc:` block
        # overrides mpc_cfg (e.g. w_value + value_fn_path for MCTS + learned value).
        # Named after the file, so one suite can compare several configs.
        import yaml
        path = spec.split(":", 1)[1]
        with open(path) as f:
            mcts_spec = yaml.safe_load(f) or {}
        mcts_cfg = {**(mpc_cfg or {}), **(mcts_spec.get("mpc") or {}), "mcts": mcts_spec.get("mcts") or {}}
        tag = os.path.splitext(os.path.basename(path))[0]
        return Algorithm(f"mpc_mcts_{tag}", f"MPC (tuned) + MCTS guidance [{tag}]", LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(mcts_cfg, probe_env_fn=probe_env_fn))
    if spec == "mpc_lozano":
        # use_lozano_routing/comm_info_checkpoint are popped out of mpc_cfg by
        # make_mpc_action_fn, so a fresh dict copy here never mutates the shared
        # mpc_cfg object other specs (plain "mpc"/"mpc_spray") also use.
        lozano_cfg = {**(mpc_cfg or {}), "use_lozano_routing": True, "comm_info_checkpoint": "latest"}
        return Algorithm("mpc_lozano", "MPC (tuned) + Lozano routing", LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(lozano_cfg, probe_env_fn=probe_env_fn))
    if spec == "mpc_linkaware":
        # Same MPC navigation as "mpc"/"mpc_lozano" (same MPPIPlanner, same mpc_cfg),
        # but the single-edge comm decision uses the lozano_dqn_linkaware checkpoint
        # with its linkaware feature layout (MPPIPlanner.lozano_obs_extra), instead of
        # the position-aware checkpoint "mpc_lozano" uses. Resolves the checkpoint
        # path itself (rather than "latest") since LATEST_LOZANO_DQN_CHECKPOINT_FILE
        # is the position-aware pointer, not this one.
        ckpt = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE)
        if ckpt is None:
            raise ValueError(f"mpc_linkaware: no checkpoint found at {LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE}")
        linkaware_cfg = {**(mpc_cfg or {}), "use_lozano_routing": True,
                         "comm_info_checkpoint": ckpt, "lozano_obs_extra": "linkaware"}
        ckpt_name = os.path.basename(os.path.normpath(ckpt))
        return Algorithm("mpc_linkaware", f"MPC (tuned) + Lozano linkaware routing [{ckpt_name}]",
                         LunarRoverMeshEnv, lambda: make_mpc_action_fn(linkaware_cfg, probe_env_fn=probe_env_fn))
    if spec == "mpc_linkaware_7agents":
        # Same as "mpc_linkaware" but reads the 7-agent checkpoint/pointer file —
        # see LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE's comment.
        ckpt = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE)
        if ckpt is None:
            raise ValueError(f"mpc_linkaware_7agents: no checkpoint found at {LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE}")
        linkaware_cfg = {**(mpc_cfg or {}), "use_lozano_routing": True,
                         "comm_info_checkpoint": ckpt, "lozano_obs_extra": "linkaware"}
        ckpt_name = os.path.basename(os.path.normpath(ckpt))
        return Algorithm("mpc_linkaware_7agents", f"MPC (tuned) + Lozano linkaware routing, 7 agents [{ckpt_name}]",
                         LunarRoverMeshEnv, lambda: make_mpc_action_fn(linkaware_cfg, probe_env_fn=probe_env_fn))
    if spec == "mpc_linkaware_10agents":
        # Same as "mpc_linkaware" but reads the 10-agent checkpoint/pointer file —
        # see LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE's comment.
        ckpt = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE)
        if ckpt is None:
            raise ValueError(f"mpc_linkaware_10agents: no checkpoint found at {LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE}")
        linkaware_cfg = {**(mpc_cfg or {}), "use_lozano_routing": True,
                         "comm_info_checkpoint": ckpt, "lozano_obs_extra": "linkaware"}
        ckpt_name = os.path.basename(os.path.normpath(ckpt))
        return Algorithm("mpc_linkaware_10agents", f"MPC (tuned) + Lozano linkaware routing, 10 agents [{ckpt_name}]",
                         LunarRoverMeshEnv, lambda: make_mpc_action_fn(linkaware_cfg, probe_env_fn=probe_env_fn))
    if isinstance(spec, str) and spec.startswith("mpc_linkaware_value:"):
        # "mpc_linkaware_value:<num_agents>:<w_value>:<value_fn .npz path>" — the
        # "mpc_linkaware[_7agents|_10agents]" comm policy (picked by num_agents: 5/7/10)
        # plus the learned terminal value of "mpc_value". The two are independent:
        # V only enters the planner's rollout costs, linkaware only the comm decision.
        _, n_str, w_str, vf_path = spec.split(":", 3)
        pointer = {"5": LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE,
                   "7": LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE,
                   "10": LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE}[n_str]
        ckpt = read_latest_checkpoint(pointer)
        if ckpt is None:
            raise ValueError(f"mpc_linkaware_value: no checkpoint found at {pointer}")
        cfg = {**(mpc_cfg or {}), "use_lozano_routing": True, "comm_info_checkpoint": ckpt,
               "lozano_obs_extra": "linkaware", "w_value": float(w_str), "value_fn_path": vf_path}
        ckpt_name = os.path.basename(os.path.normpath(ckpt))
        suffix = "" if n_str == "5" else f"_{n_str}agents"
        return Algorithm(f"mpc_linkaware{suffix}_value_w{w_str}",
                         f"MPC (tuned) + Lozano linkaware routing + learned terminal value (w={w_str}) [{ckpt_name}]",
                         LunarRoverMeshEnv, lambda: make_mpc_action_fn(cfg, probe_env_fn=probe_env_fn))
    if spec in ("mpc_trial34", "mpc_trial51"):
        # Pin a specific Optuna Pareto-front trial's tuned params (distinct from
        # whatever --mpc-params supplied for the plain "mpc" entry) so multiple
        # points along the goals_completed/unique_packets tradeoff can be compared
        # side by side in the same benchmark run.
        trial_num = 34 if spec == "mpc_trial34" else 51
        trial_cfg = {**(mpc_cfg or {}), **_load_mpc_trial_params(trial_num)}
        return Algorithm(spec, f"MPC (trial {trial_num})", LunarRoverMeshEnv,
                         lambda: make_mpc_action_fn(trial_cfg, probe_env_fn=probe_env_fn))
    if spec == "astar_tuned_dqn":
        # A* (tuned radio_weight) navigation + the Lozano DQN comm-only RL policy —
        # same trained checkpoint as "dqn:latest", but with the env's internal A*
        # (LunarRoverMeshAStarCommEnv._compute_path, inherited by LunarRoverMeshLozanoEnv)
        # biased toward BS signal strength instead of the untuned radio_bias=0.0
        # "dqn:latest" uses. radio_bias only feeds A*'s path-cost function, not the
        # policy's observation/action space, so the same checkpoint loads unchanged.
        model = "lozano_dqn"
        env_cls = _model_registry()[model][0]
        checkpoint = read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
        if checkpoint is None:
            raise ValueError(f"astar_tuned_dqn: no checkpoint found at {LATEST_LOZANO_DQN_CHECKPOINT_FILE}")
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        return Algorithm("astar_tuned_dqn", f"A* (tuned radio_weight) + Lozano DQN [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_bias=tuned_cfg.get("radio_weight", 0.0))
    if spec == "astar_tuned_dqn_linkaware":
        # Same A* (tuned radio_weight) navigation as "astar_tuned_dqn", but the comm
        # decision uses the lozano_dqn_linkaware checkpoint/env (real per-episode env
        # built from this Algorithm's radio_aware/obs_extra fields below, independent
        # of the model name passed to load_policy here — see run_benchmark's
        # alg.obs_extra-driven make_env call).
        model = "lozano_dqn_linkaware"
        env_cls = _model_registry()[model][0]
        checkpoint = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE)
        if checkpoint is None:
            raise ValueError(f"astar_tuned_dqn_linkaware: no checkpoint found at "
                            f"{LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE}")
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        return Algorithm("astar_tuned_dqn_linkaware",
                         f"A* (tuned radio_weight) + Lozano DQN linkaware [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_bias=tuned_cfg.get("radio_weight", 0.0),
                         radio_aware=True, obs_extra="linkaware")
    if spec == "astar_tuned_dqn_linkaware_7agents":
        # Same as "astar_tuned_dqn_linkaware" but reads the 7-agent checkpoint/pointer
        # file — see LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE's comment.
        model = "lozano_dqn_linkaware"
        env_cls = _model_registry()[model][0]
        checkpoint = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE)
        if checkpoint is None:
            raise ValueError(f"astar_tuned_dqn_linkaware_7agents: no checkpoint found at "
                            f"{LATEST_LOZANO_DQN_LINKAWARE_7AGENTS_CHECKPOINT_FILE}")
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        return Algorithm("astar_tuned_dqn_linkaware_7agents",
                         f"A* (tuned radio_weight) + Lozano DQN linkaware, 7 agents [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_bias=tuned_cfg.get("radio_weight", 0.0),
                         radio_aware=True, obs_extra="linkaware")
    if spec == "astar_tuned_dqn_linkaware_10agents":
        # Same as "astar_tuned_dqn_linkaware" but reads the 10-agent checkpoint/pointer
        # file — see LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE's comment.
        model = "lozano_dqn_linkaware"
        env_cls = _model_registry()[model][0]
        checkpoint = read_latest_checkpoint(LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE)
        if checkpoint is None:
            raise ValueError(f"astar_tuned_dqn_linkaware_10agents: no checkpoint found at "
                            f"{LATEST_LOZANO_DQN_LINKAWARE_10AGENTS_CHECKPOINT_FILE}")
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        return Algorithm("astar_tuned_dqn_linkaware_10agents",
                         f"A* (tuned radio_weight) + Lozano DQN linkaware, 10 agents [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_bias=tuned_cfg.get("radio_weight", 0.0),
                         radio_aware=True, obs_extra="linkaware")
    if isinstance(spec, str) and spec.startswith("mpc_dqn:"):
        # "mpc_dqn:<model>:<checkpoint>:<w_value>[:<value_fn .npz>[:<tag>]]" -- MPC
        # navigation with any Lozano DQN checkpoint as the single-edge comm policy
        # (registry key <model> sets its custom_model_config, e.g. hold_head), plus the
        # learned terminal value when w_value > 0. The pointer-file specs above
        # (mpc_linkaware*, mpc_linkaware_value) only load hold-head-free checkpoints.
        parts = spec.split(":")
        model, ckpt, w_str = parts[1], parts[2], parts[3]
        vf_path = parts[4] if len(parts) > 4 and parts[4] else None
        tag = parts[5] if len(parts) > 5 else ""
        obs_extra = obs_extra_for_model(model)
        if obs_extra not in (None, "linkaware"):
            raise ValueError(f"mpc_dqn: MPPIPlanner builds only the linkaware/position layouts, not {obs_extra!r}")
        cfg = {**(mpc_cfg or {}), "use_lozano_routing": True, "comm_info_checkpoint": ckpt,
               "comm_model_name": model, "lozano_obs_extra": obs_extra}
        name = f"mpc_dqn_{model}"
        if float(w_str) > 0:
            if not vf_path:
                raise ValueError("mpc_dqn: w_value > 0 needs a value_fn path")
            cfg.update({"w_value": float(w_str), "value_fn_path": vf_path})
            name += f"_value_w{w_str}"
        if tag:
            name += f"_{tag}"
        ckpt_name = os.path.basename(os.path.normpath(ckpt))
        return Algorithm(name, f"MPC (tuned) + {model} routing [{ckpt_name}]"
                         + (f" + learned terminal value (w={w_str})" if float(w_str) > 0 else ""),
                         LunarRoverMeshEnv, lambda: make_mpc_action_fn(cfg, probe_env_fn=probe_env_fn))
    if isinstance(spec, str) and spec.startswith("astar_tuned_dqn:"):
        # "astar_tuned_dqn:<model>:<checkpoint>[:<tag>]" -- tuned-radio_weight A*
        # navigation + any Lozano DQN checkpoint (the generic form of
        # astar_tuned_dqn_linkaware*, which read fixed pointer files).
        parts = spec.split(":")
        model, checkpoint = parts[1], parts[2]
        tag = parts[3] if len(parts) > 3 else ""
        env_cls = _model_registry()[model][0]
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        tuned_cfg = {**DEFAULT_ASTAR_CFG, **(astar_tuned_cfg or {})}
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        return Algorithm(f"astar_tuned_dqn_{model}" + (f"_{tag}" if tag else ""),
                         f"A* (tuned radio_weight) + {model} [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_bias=tuned_cfg.get("radio_weight", 0.0),
                         radio_aware=model_is_radio_aware(model), obs_extra=obs_extra_for_model(model))
    if spec == "random":
        return Algorithm("random", "Random", LunarRoverMeshEnv, make_random_action_fn)
    if isinstance(spec, str) and spec.startswith("lozano_scripted_lat:"):
        # Same scripted single-edge rules, under radio-map lattice A* (c=80) navigation.
        mode = spec.split(":", 1)[1]
        return Algorithm(f"lozano_scripted_lat_{mode}", f"Lattice A* (c=80) + Lozano single-edge, scripted ({mode})",
                         LunarRoverMeshLozanoLatticeEnv, lambda: make_lozano_scripted_action_fn(mode))
    if isinstance(spec, str) and spec.startswith("lozano_scripted:"):
        # Same env, plain A* nav and single-edge comm semantics as the Lozano DQN rows;
        # only the edge choice is scripted. See make_lozano_scripted_action_fn.
        mode = spec.split(":", 1)[1]
        return Algorithm(f"lozano_scripted_{mode}", f"Lozano single-edge, scripted ({mode})",
                         LunarRoverMeshLozanoEnv, lambda: make_lozano_scripted_action_fn(mode))
    if isinstance(spec, dict) and spec.get("type") in ("ppo", "dqn"):
        model = spec.get("model", "nav_only_epidemic")
        checkpoint = spec["checkpoint"]
        env_cls = _model_registry()[model][0]
        policy = load_policy(checkpoint, model, lambda: probe_env_fn(env_cls))
        ckpt_name = os.path.basename(os.path.normpath(checkpoint))
        # RLlib names every checkpoint's leaf dir "checkpoint_00000N" regardless of
        # experiment, so two different runs' Nth checkpoint collide on ckpt_name alone
        # (e.g. comparing a radio-aware vs. no-radio Lozano DQN, both saved as
        # checkpoint_000005) — include model + the trial dir too. The trial dir alone
        # is not unique either: runs launched in the same second can draw the same
        # trial id, so prefix the experiment dir (the --name passed to training).
        trial_path = os.path.dirname(os.path.normpath(checkpoint))
        trial_dir = os.path.basename(trial_path)
        exp_dir = os.path.basename(os.path.dirname(trial_path))
        name = spec.get("name") or f"{spec['type']}_{model}_{exp_dir}_{trial_dir}_{ckpt_name}"
        return Algorithm(name, f"{model} [{ckpt_name}]",
                         env_cls, lambda: make_policy_action_fn(policy), checkpoint, model,
                         radio_aware=model_is_radio_aware(model),
                         obs_extra=obs_extra_for_model(model))
    raise ValueError(f"Unknown algorithm spec: {spec!r}")
