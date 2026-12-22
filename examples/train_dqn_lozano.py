"""
DDQN training with Lozano-style single-edge comm + rate-fill forwarding.

Implements the GAT-DDQN algorithm from:
  "Learning Decentralized Routing Policies via Graph Attention-based
  Multi-Agent Reinforcement Learning in Lunar Delay-Tolerant Networks"
  — Federico Lozano-Cuadra

A* handles movement by default (lunar_mesh_env/marl_env_astar_comm.py); the DDQN policy
picks one comm edge per step (hold / a peer / the base station) — lunar_mesh_env/
marl_env_lozano.py, action_type="discrete" (RLlib DQN only supports a flat Discrete
action space). The Lozano policy IS the routing decision, so routing_protocol is forced
to "none" — running the epidemic/spray_and_wait auto-router alongside it would have both
trying to move the same packets.

--movement mpc trains under MPPI-driven movement instead (lunar_mesh_env/
marl_env_lozano_mpc.py, using the same mpc: config MPPIPlanner uses elsewhere) — needed
because a checkpoint trained under A*'s trajectories and then deployed under MPPI's
(lunar_mesh_env/algorithms.py's make_mpc_action_fn with use_lozano_routing=True)
suffers a real train/deploy distribution mismatch: delivery dropped from 81% (epidemic
MPC) to 11.5% on the same test split with an A*-trained checkpoint. Writes to a
separate checkpoint file (conf/latest_checkpoint_lozano_dqn_mpc.txt) so it doesn't
overwrite the A*-trained one.

Config-driven the same way as train_ppo_nav_only_epidemic.py: num_agents, dtn.packet_ttl,
training.num_env_runners and reward weights (conf/planner/ppo.yaml's rewards: section —
shared across algorithms, since it's a LunarRoverMeshEnv-level property) come from
conf/config.yaml / conf/planner/*.yaml. DQN hyperparameters are conf/planner/dqn.yaml.
Trains on the multi-map pool (conf/config.yaml's benchmark.maps.train) by default, one
map per env runner (round-robined by worker_index), same as the PPO script, so the
result is directly comparable on examples/benchmark.py's held-out test split.

Usage:
    python examples/train_dqn_lozano.py
    python examples/train_dqn_lozano.py --name my_dqn_run --iterations 100
    python examples/train_dqn_lozano.py --map hm_5      # single-map override
    python examples/train_dqn_lozano.py --ttl 20
    python examples/train_dqn_lozano.py --movement mpc --name lozano_mpc_run
"""

import argparse
import os
import sys
import numpy as np

import wandb
import ray
from ray import tune
from ray.tune.progress_reporter import CLIReporter
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.callbacks import DefaultCallbacks

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lunar_mesh_env.algorithms import (
    LATEST_LOZANO_DQN_CHECKPOINT_FILE, LATEST_LOZANO_DQN_MPC_CHECKPOINT_FILE,
    LATEST_LOZANO_DQN_NORADIO_CHECKPOINT_FILE, LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE,
    LATEST_LOZANO_DQN_LOOKAHEAD_CHECKPOINT_FILE, LATEST_LOZANO_DQN_PEERLOOKAHEAD_CHECKPOINT_FILE, hm_path,
    load_config, lookup_maps_path,
)
from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv, LunarRoverMeshLozanoLatticeEnv
from lunar_mesh_env.marl_env_lozano_mpc import LunarRoverMeshLozanoMPCEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from models.mlp_gat_lozano_model import TorchMLPGATLozanoModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_config = load_config()
_training_cfg = _config.get("training", {})
_dqn_cfg = _config.get("dqn", {})
_mpc_cfg = _config.get("mpc", {})   # only used when --movement mpc

_MAP_NAME = _config.get("map_name", "hm_18")   # single-map fallback if benchmark.maps.train is unset

# ---------------------------------------------------------------------------
# Hyperparameters (conf/planner/dqn.yaml, except env/scenario settings shared with
# the rest of the codebase, which stay in the main conf/config.yaml)
# ---------------------------------------------------------------------------
NUM_AGENTS          = _config.get("num_agents", 3)
LR                  = _dqn_cfg.get("lr", 1e-4)
NUM_ENV_RUNNERS     = _training_cfg.get("num_env_runners", 4)
CPUS_PER_ENV_RUNNER = _training_cfg.get("cpus_per_env_runner", 1.0)
TOTAL_ITERATIONS    = _dqn_cfg.get("total_iterations", 200)
CHECKPOINT_FREQ     = _dqn_cfg.get("checkpoint_freq", 50)
EXPERIMENT_NAME     = "lunar_mesh_ddqn_lozano"
WANDB_PROJECT       = _dqn_cfg.get("wandb_project", "lunar-mesh-rl")

# DQN-specific
REPLAY_BUFFER_SIZE  = _dqn_cfg.get("replay_buffer_size", 50_000)
TRAIN_BATCH_SIZE    = _dqn_cfg.get("train_batch_size", 32)
DOUBLE_Q            = _dqn_cfg.get("double_q", True)
TARGET_UPDATE_FREQ  = _dqn_cfg.get("target_update_freq", 500)   # env steps between target-network syncs
N_STEP              = _dqn_cfg.get("n_step", 3)
GAMMA               = _dqn_cfg.get("gamma", 0.99)
GRAD_CLIP           = _dqn_cfg.get("grad_clip", 1.0)
EPSILON_START       = _dqn_cfg.get("epsilon_start", 1.0)
EPSILON_END         = _dqn_cfg.get("epsilon_end", 0.02)
EPSILON_TIMESTEPS   = _dqn_cfg.get("epsilon_timesteps", 200_000)

# Default training map pool: benchmark.maps.train, so a fresh run trains on exactly the
# maps the benchmark and Optuna tuners never evaluate on (benchmark.maps.test).
TRAIN_MAPS = _config.get("benchmark", {}).get("maps", {}).get("train", [_MAP_NAME])

# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

TRAIN_SEEDS = _config.get("seeds", {}).get("train", [19])


class _RandomMapLayoutEnv:
    """Parallel env that re-draws the map and the layout seed at every reset.

    Each reset picks a map from the pool and a layout seed (BS position, rover starts,
    goals) from seeds.train. Before this, every worker kept one map (by worker_index) and
    seed 19 forever, so each worker replayed nearly the same episode (18 fixed scenarios,
    8 training maps never used). One env per map is built on first use and cached; the
    radio maps are mmap'd, so that is cheap. Everything else is delegated to the current
    map's env."""

    def __init__(self, make_env, map_names, seed_pool, rng):
        self._make_env, self._maps, self._seeds, self._rng = make_env, list(map_names), list(seed_pool), rng
        self._cache = {}
        self._env = self._get(self._maps[0])

    def _get(self, map_name):
        if map_name not in self._cache:
            self._cache[map_name] = self._make_env(map_name)
        return self._cache[map_name]

    def reset(self, seed=None, options=None):
        self._env = self._get(self._maps[self._rng.integers(len(self._maps))])
        if seed is None:
            seed = int(self._seeds[self._rng.integers(len(self._seeds))])
        return self._env.reset(seed=seed, options=options)

    def step(self, actions):
        return self._env.step(actions)

    def close(self):
        for env in self._cache.values():
            env.close()

    def __getattr__(self, name):
        return getattr(self._env, name)


def _make_raw_env(config, map_hm_path, map_maps_path):
    hm = np.load(map_hm_path)
    radio_model = RadioMapModelLookup(
        maps_path=map_maps_path,
        heightmap=hm,
        env_width=256,
        env_height=256,
    )
    env_kwargs = dict(
        hm_path=map_hm_path,
        radio_model=radio_model,
        num_agents=config.get("num_agents", NUM_AGENTS),
        packet_mode="rate",
        action_type="discrete",
        routing_protocol="none",   # the Lozano policy IS the routing decision
        seed=19,
        radio_aware=config.get("radio_aware", True),
        sector_restricted=config.get("sector_restricted", False),
        obs_extra=config.get("obs_extra"),
        reward_mode=config.get("reward_mode", "default"),
        lozano_reward_cfg=_dqn_cfg.get("lozano_reward"),
    )
    if config.get("min_dbm_threshold") is not None:
        env_kwargs["min_dbm_threshold"] = config["min_dbm_threshold"]
    if config.get("movement", "astar") == "mpc":
        raw_env = LunarRoverMeshLozanoMPCEnv(mpc_cfg=config.get("mpc_cfg"), **env_kwargs)
    elif config.get("movement") == "lattice":
        raw_env = LunarRoverMeshLozanoLatticeEnv(**env_kwargs)
    else:
        raw_env = LunarRoverMeshLozanoEnv(**env_kwargs)
    raw_env.EP_MAX_TIME = config.get("max_episode_steps", 250)
    if "packet_ttl" in config:
        raw_env.PACKET_TTL = config["packet_ttl"]
    return raw_env


def env_creator(config):
    # Single-map override via an explicit hm_path/maps_path; otherwise a random map from
    # the pool and a random seeds.train layout every episode (_RandomMapLayoutEnv).
    worker_idx = getattr(config, "worker_index", 0) or 0
    rng = np.random.default_rng([worker_idx, config.get("train_seed") or 0])
    if "hm_path" in config and "maps_path" in config:
        map_names = ["fixed"]
        make = lambda _: _make_raw_env(config, config["hm_path"], config["maps_path"])
    else:
        pool = config.get("maps") or TRAIN_MAPS
        # Each env runner draws from its own fixed slice of maps_per_worker maps (still a
        # random layout seed every episode); together the runners cover the whole pool.
        # Every worker drawing from all maps made each 8.6 GB radio-map file a random-read
        # working set, and page-cache thrashing got the run killed by systemd-oomd.
        k = min(config.get("maps_per_worker", 3), len(pool))
        start = max(worker_idx - 1, 0) * k
        map_names = [pool[(start + j) % len(pool)] for j in range(k)]
        make = lambda m: _make_raw_env(config, hm_path(m), lookup_maps_path(m))
    raw_env = _RandomMapLayoutEnv(make, map_names, config.get("seed_pool") or TRAIN_SEEDS, rng)
    env = ParallelPettingZooEnv(raw_env)
    env.observation_space = raw_env.observation_spaces[raw_env.possible_agents[0]]
    env.action_space      = raw_env.action_space(raw_env.possible_agents[0])
    return env


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class RewardLoggerCallback(DefaultCallbacks):
    def on_episode_end(self, *, base_env, episode, env_index=None, **_):
        # Packet outcomes, defined as in lunar_mesh_env/benchmark.py, plus the share of
        # hold / peer / BS edge choices. RLlib reports each as
        # env_runners/custom_metrics/<name>_mean (also _min/_max) in progress.csv and W&B.
        env = base_env.get_sub_environments()[env_index or 0].par_env
        bs = env.base_station
        generated = env.packets_generated
        unique = env.unique_packets_rcvd
        held = {p.packet_id for a in env.agent_map.values() for p in a.payload_manager.buffer}
        in_flight = len(held - bs.packets_received)
        m = episode.custom_metrics
        m["unique_packets"] = unique
        m["packets_generated"] = generated
        m["delivery_ratio"] = unique / generated if generated else float("nan")
        m["packets_dropped"] = generated - unique - in_flight
        m["duplicates"] = bs.num_duplicates_received
        counts = getattr(env, "edge_choice_counts", {})
        total = sum(counts.values())
        for kind in ("hold", "peer", "bs"):
            m[f"frac_{kind}"] = counts.get(kind, 0) / total if total else float("nan")

    def on_train_result(self, *, algorithm=None, result, **_):
        it  = result.get("training_iteration", 0)
        rew = result.get("episode_reward_mean")
        if rew is None or (isinstance(rew, float) and np.isnan(rew)):
            rew = result.get("env_runners", {}).get("episode_reward_mean")
        env_runners = result.get("env_runners", {})
        eps = (result.get("episodes_this_iter")
               or env_runners.get("num_episodes")
               or env_runners.get("num_episodes_lifetime"))
        # Exploration epsilon isn't in RLlib's old-stack result dict. Adding it here puts
        # it in progress.csv and, through WandbLoggerCallback (which logs the whole
        # result dict), in W&B. The schedule runs on env steps (policy global_timestep).
        # Evaluated from the schedule: the local worker's own cur_epsilon never moves,
        # since only the remote env runners sample actions.
        epsilon = None
        if algorithm is not None:
            policy = algorithm.get_policy("shared_policy")
            epsilon = float(policy.exploration.epsilon_schedule.value(policy.global_timestep))
            result["epsilon"] = epsilon
        print(f"[iter {it:>4}]  episode_reward_mean={rew}  episodes={eps}  epsilon={epsilon}")
        if wandb.run is not None and rew is not None and not np.isnan(float(rew)):
            wandb.log({"episode_reward_mean": rew,
                       "episodes_this_iter":  eps or 0}, step=it)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
ModelCatalog.register_custom_model("mlp_gat_lozano_model", TorchMLPGATLozanoModel)
register_env("lunar_mesh_lozano_v1", env_creator)

# ---------------------------------------------------------------------------
# Build config
# ---------------------------------------------------------------------------

def build_config(obs_space, act_space, extra_env_cfg: dict | None = None, seed: int | None = None,
                 hold_head: bool = False, training_intensity: float | None = None):
    env_cfg = {
        "num_agents":        NUM_AGENTS,
        "max_episode_steps": 250,
    }
    if extra_env_cfg:
        env_cfg.update(extra_env_cfg)
    cfg = (
        DQNConfig()
        .environment("lunar_mesh_lozano_v1", env_config=env_cfg)
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .training(
            model={
                "custom_model":              "mlp_gat_lozano_model",
                "_disable_preprocessor_api": True,
                "custom_model_config":       {"hold_head": hold_head},
            },
            hiddens=[],                             # model outputs Q-values directly; no extra DQN head
            double_q=DOUBLE_Q,
            target_network_update_freq=TARGET_UPDATE_FREQ,
            replay_buffer_config={
                "type":     "MultiAgentPrioritizedReplayBuffer",
                "capacity": REPLAY_BUFFER_SIZE,
            },
            train_batch_size=TRAIN_BATCH_SIZE,
            n_step=N_STEP,
            lr=LR,
            gamma=GAMMA,
            grad_clip=GRAD_CLIP,
            training_intensity=training_intensity,
        )
        .callbacks(RewardLoggerCallback)
        .multi_agent(
            policies={"shared_policy": (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy",
        )
        .env_runners(
            num_env_runners=NUM_ENV_RUNNERS,
            num_cpus_per_env_runner=CPUS_PER_ENV_RUNNER,
            num_gpus_per_env_runner=0,
            rollout_fragment_length=4,
            sample_timeout_s=120,
            # The old API stack ignores DQNConfig.training(epsilon=...) (new-stack only)
            # and reads exploration_config instead; without this, runs silently used
            # RLlib's default EpsilonGreedy schedule (1.0 -> 0.02 over 10000 env steps).
            exploration_config={
                "type":              "EpsilonGreedy",
                "initial_epsilon":   EPSILON_START,
                "final_epsilon":     EPSILON_END,
                "epsilon_timesteps": EPSILON_TIMESTEPS,
            },
        )
        .resources(num_gpus=0)
    )
    if seed is not None:
        cfg = cfg.debugging(seed=seed)
    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default=None,
                        help="Train on a single named map (e.g. hm_5) instead of the default "
                             f"multi-map pool ({TRAIN_MAPS}, from conf/config.yaml's "
                             "benchmark.maps.train), round-robined one per env runner")
    parser.add_argument("--name", default=EXPERIMENT_NAME,
                        help="Run name for W&B and Ray experiment dir")
    parser.add_argument("--restore", default=None, metavar="CHECKPOINT_DIR",
                        help="Warm-start from an existing checkpoint directory")
    parser.add_argument("--iterations", type=int, default=TOTAL_ITERATIONS,
                        help=f"Number of training iterations (default: {TOTAL_ITERATIONS})")
    parser.add_argument("--ttl", type=int, default=None,
                        help="Packet TTL in steps (default: dtn.packet_ttl from conf/config.yaml)")
    parser.add_argument("--movement", choices=["astar", "mpc", "lattice"], default="astar",
                        help="astar (default): LunarRoverMeshLozanoEnv, A* pure-pursuit movement. "
                             "mpc: LunarRoverMeshLozanoMPCEnv, MPPI-driven movement (conf/planner/"
                             "mpc.yaml's mpc: section) — train under this when the checkpoint will "
                             "be deployed via make_mpc_action_fn(use_lozano_routing=True). "
                             "lattice: LunarRoverMeshLozanoLatticeEnv, radio-map lattice A* (c=80) movement; "
                             "benchmark as model lozano_dqn_lat_holdhead_linkaware.")
    parser.add_argument("--checkpoint-out", type=str, default=None,
                        help="Where to write the best checkpoint's path. Default: "
                             f"{LATEST_LOZANO_DQN_CHECKPOINT_FILE} (--movement astar) or "
                             f"{LATEST_LOZANO_DQN_MPC_CHECKPOINT_FILE} (--movement mpc) — separate "
                             "files from each other and from the PPO models' "
                             "conf/latest_checkpoint.txt, since none of these are interchangeable")
    parser.add_argument("--no-radio", action="store_true",
                        help="Train the paper-faithful observation (radio_aware=False — no absolute "
                             "position; TTL_n/d(M_n,L) instead, see marl_env_lozano_common.py) instead "
                             "of the default radio-aware one. Changes graph_node_features content, not "
                             "shape — a checkpoint trained with this flag is NOT interchangeable with "
                             "one trained without it, even though both load fine shape-wise.")
    parser.add_argument("--sector-restricted", action="store_true",
                        help="CADRE-style per-rover sector confinement (marl_env.py's sector_restricted) "
                             "— needed for --no-radio's d(M_n,L) feature to carry real information; "
                             "without it every agent's sector is the whole map, so that feature "
                             "collapses to the same constant for every node.")
    parser.add_argument("--num-agents", type=int, default=None,
                        help=f"Override config num_agents (default: {NUM_AGENTS}) for this training "
                             "run. The model's input width is sized to num_agents, so a checkpoint "
                             "trained at one count cannot be loaded/evaluated at another — always "
                             "pass a distinct --checkpoint-out when overriding this.")
    parser.add_argument("--min-dbm-threshold", type=float, default=None,
                        help="Override conf/config.yaml's min_dbm_threshold (default -82.0) for this "
                             "run — the RSSI floor for a link to count as connected (bs_connected, "
                             "peer masks, routing, and the TTL/link-quality obs_extra features all use "
                             "it). Mirrors examples/benchmark.py's identical flag. A checkpoint trained "
                             "at one threshold is not guaranteed to behave sensibly evaluated at "
                             "another — pass a distinct --checkpoint-out when overriding this.")
    parser.add_argument("--obs-extra", choices=["linkaware", "linkttl", "linkedge", "pathttl", "lookahead", "peerlookahead"], default=None,
                        help="Replace the radio-aware observation's x_norm/y_norm with live radio-"
                             "feature data instead: 'linkaware' adds datarate to BS and to the best "
                             "visible peer; 'lookahead' adds datarate to BS sampled along the agent's "
                             "own A*-planned nav_path (only its own, not other agents'); "
                             "'peerlookahead' does the same for every rover row, each along its own "
                             "nav_path; 'pathttl' replaces the distance slot with TTL_n walked along each rover's own "
                             "nav_path on the radio map (also used by the Lozano reward's TTL term). Only "
                             "meaningful with the default radio-aware observation — mutually exclusive "
                             "with --no-radio. See marl_env_lozano_common.py's obs_extra dispatch.")
    parser.add_argument("--train-batch-size", type=int, default=None,
                        help=f"Override conf/planner/dqn.yaml's train_batch_size (default: "
                             f"{TRAIN_BATCH_SIZE}) for this run. RLlib paces the number of SGD draws "
                             "per training iteration off env-steps sampled, which is agent-count-"
                             "invariant — so a higher agent count (bigger comm action space, "
                             "MAX_NODES=num_agents+1) gets the same gradient-update budget per "
                             "iteration as a lower one unless this is raised to compensate.")
    parser.add_argument("--hold-head", action="store_true",
                        help="Score the hold action from the agent's own state instead of one "
                             "state-independent learnable logit (mlp_gat_lozano_model's hold_head). "
                             "Benchmark the checkpoint as model lozano_dqn_holdhead_<obs_extra>.")
    parser.add_argument("--epsilon-timesteps", type=int, default=None,
                        help="Env steps for epsilon to decay from epsilon_start to epsilon_end "
                             f"(default: conf/planner/dqn.yaml, {EPSILON_TIMESTEPS}). About 1008 "
                             "env steps per iteration.")
    parser.add_argument("--training-intensity", type=float, default=None,
                        help="RLlib DQN training_intensity: replayed / sampled env steps. Default "
                             "(unset): one SGD batch per sample round (18 runners x 4 env steps), "
                             "~14 updates per iteration, i.e. each agent transition is replayed "
                             "~0.06 times. RLlib converts it to N updates per sample round with "
                             "N = intensity / (train_batch_size / (4 x (num_env_runners + 1))); with "
                             "batch 32 and 18 runners, 6.7 -> N=16 (~1 replay per agent transition at "
                             "7 agents), 27 -> N=64 (~4).")
    parser.add_argument("--reward", choices=["default", "lozano", "lozano_bits"], default="default",
                        help="default: the shared env reward (goal, movement, links, relay "
                             "credit). lozano: only the paper's Eq. 5 per-step reward for the "
                             "chosen next hop, weights from conf/planner/dqn.yaml lozano_reward "
                             "(see marl_env_lozano_common._lozano_edge_reward). lozano_bits: Eq. 5 with "
                             "the gain terms scaled by the share of sendable packets actually sent "
                             "(0 for empty-buffer / dead-link / nothing-new sends).")
    parser.add_argument("--seed", type=int, default=None,
                        help="RLlib algorithm seed (torch/numpy/python random init, exploration, "
                             "worker seeding) via DQNConfig.debugging(seed=...). Default: unset, i.e. "
                             "whatever Ray/torch pick from system entropy — runs are not reproducible "
                             "and can land in very different basins (see the 10-agent linkaware "
                             "variance: three otherwise-identical runs produced final rewards of "
                             "54715.7 / 42142.7 / 30471.1). Also seeds each worker's per-episode "
                             "map and layout draws (env_creator's _RandomMapLayoutEnv).")
    args = parser.parse_args()
    if args.obs_extra and args.no_radio:
        parser.error("--obs-extra is only meaningful with the radio-aware observation "
                     "(radio_aware=True) — it cannot be combined with --no-radio.")
    if args.num_agents is not None:
        NUM_AGENTS = args.num_agents
    if args.train_batch_size is not None:
        TRAIN_BATCH_SIZE = args.train_batch_size
    if args.epsilon_timesteps is not None:
        EPSILON_TIMESTEPS = args.epsilon_timesteps
    run_name = args.name
    if args.checkpoint_out is None:
        if args.no_radio:
            args.checkpoint_out = LATEST_LOZANO_DQN_NORADIO_CHECKPOINT_FILE
        elif args.obs_extra == "linkaware":
            args.checkpoint_out = LATEST_LOZANO_DQN_LINKAWARE_CHECKPOINT_FILE
        elif args.obs_extra == "lookahead":
            args.checkpoint_out = LATEST_LOZANO_DQN_LOOKAHEAD_CHECKPOINT_FILE
        elif args.obs_extra == "peerlookahead":
            args.checkpoint_out = LATEST_LOZANO_DQN_PEERLOOKAHEAD_CHECKPOINT_FILE
        else:
            args.checkpoint_out = (LATEST_LOZANO_DQN_MPC_CHECKPOINT_FILE if args.movement == "mpc"
                                   else LATEST_LOZANO_DQN_CHECKPOINT_FILE)

    _env_cfg = {
        "num_agents":        NUM_AGENTS,
        "max_episode_steps": 250,
        "movement":          args.movement,
        "radio_aware":       not args.no_radio,
        "sector_restricted": args.sector_restricted,
        "obs_extra":         args.obs_extra,
        "min_dbm_threshold": args.min_dbm_threshold,
        "reward_mode":       args.reward,
        "train_seed":        args.seed,
    }
    if args.movement == "mpc":
        _env_cfg["mpc_cfg"] = _mpc_cfg
    if args.map:
        _env_cfg["hm_path"], _env_cfg["maps_path"] = hm_path(args.map), lookup_maps_path(args.map)
        train_maps_used = [args.map]
    else:
        _env_cfg["maps"] = TRAIN_MAPS
        train_maps_used = TRAIN_MAPS
    if args.ttl is not None:
        _env_cfg["packet_ttl"] = args.ttl

    missing = [m for m in train_maps_used
              if not os.path.exists(hm_path(m)) or lookup_maps_path(m) is None]
    if missing:
        print(f"ERROR: missing heightmap or precomputed radio map for: {missing}")
        print("Run examples/precompute_radio_maps.py first.")
        raise SystemExit(1)
    print(f"Training maps: {train_maps_used}")

    probe_env = env_creator(_env_cfg)
    obs_space = probe_env.observation_space
    act_space = probe_env.action_space
    print(f"Observation space : {obs_space}")
    print(f"Action space      : {act_space}")
    probe_env.close()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ray_temp  = os.path.expanduser("~/ray_temp")
    os.makedirs(ray_temp, exist_ok=True)
    ray.init(
        ignore_reinit_error=True,
        runtime_env={"env_vars": {"PYTHONPATH": repo_root}},
        _temp_dir=ray_temp,
        _system_config={"memory_usage_threshold": 0.99},
    )

    config = build_config(obs_space, act_space, extra_env_cfg=_env_cfg, seed=args.seed,
                          hold_head=args.hold_head, training_intensity=args.training_intensity)
    param_space = config.to_dict()
    if args.restore:
        param_space["restore"] = os.path.expanduser(args.restore)
        print(f"Warm-starting from: {param_space['restore']}")

    reporter = CLIReporter(
        metric_columns={
            "training_iteration":               "iter",
            "episode_reward_mean":              "rew_mean",
            "episodes_this_iter":               "eps",
            "policy_reward_mean/shared_policy": "policy_rew",
            "info/learner/shared_policy/mean_td_error": "td_err",
        },
        max_progress_rows=5,
        print_intermediate_tables=True,
    )

    tuner = tune.Tuner(
        "DQN",
        run_config=tune.RunConfig(
            name=run_name,
            stop={"training_iteration": args.iterations},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=CHECKPOINT_FREQ,
                checkpoint_at_end=True,
            ),
            callbacks=[
                WandbLoggerCallback(
                    project=WANDB_PROJECT,
                    name=run_name,
                    log_config=False,
                )
            ],
            progress_reporter=reporter,
        ),
        param_space=param_space,
    )

    results = tuner.fit()
    best = results.get_best_result(metric="episode_reward_mean", mode="max")
    print(f"\nBest checkpoint: {best.checkpoint}")

    if best.checkpoint is not None:
        ckpt_path = getattr(best.checkpoint, "path", None) or str(best.checkpoint)
        with open(args.checkpoint_out, "w") as f:
            f.write(ckpt_path)
        print(f"Wrote best checkpoint path to {args.checkpoint_out}")

    ray.shutdown()
