"""
PPO training: nav-only RL with epidemic communication.

The policy controls only 9-way movement (action_space = Discrete(9)).
Epidemic routing handles all packet delivery automatically each step.
This isolates whether the policy learns to navigate through better signal areas.

Compare against:
  train_ppo_lozano_rl_nav.py  — RL nav + RL comm (Lozano single-edge)
  diagnose_packet_fate.py     — A* nav + epidemic (delivery ceiling benchmark)

Usage:
    python examples/train_ppo_nav_only_epidemic.py
    python examples/train_ppo_nav_only_epidemic.py --name my_run --iterations 200
    python examples/train_ppo_nav_only_epidemic.py --ttl 200
    python examples/train_ppo_nav_only_epidemic.py --reward-overrides '{"reward_bs_link": 5.0}'
    python examples/train_ppo_nav_only_epidemic.py --checkpoint-out /tmp/ckpt.txt   # see examples/tune_ppo_rewards.py
"""

import argparse
import json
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
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.callbacks import DefaultCallbacks

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lunar_mesh_env.algorithms import hm_path, load_config, lookup_maps_path
from lunar_mesh_env.marl_env_nav_only_epidemic import LunarRoverMeshNavOnlyEpidemicEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from models.mlp_nav_only_model import TorchMLPNavOnlyModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_config = load_config()
_training_cfg = _config.get("training", {})
_ppo_cfg = _config.get("ppo", {})
LATEST_CHECKPOINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conf", "latest_checkpoint.txt")

_MAP_NAME = _config.get("map_name", "hm_18")   # single-map fallback if benchmark.maps.train is unset

# ---------------------------------------------------------------------------
# Hyperparameters (conf/planner/ppo.yaml, except env/scenario settings shared
# with the benchmark and MPC planner, which stay in the main conf/config.yaml)
# ---------------------------------------------------------------------------
NUM_AGENTS       = _config.get("num_agents", 3)
TRAIN_BATCH_SIZE = _ppo_cfg.get("train_batch_size", 4000)
LR               = _ppo_cfg.get("lr", 5e-5)
NUM_ENV_RUNNERS  = _training_cfg.get("num_env_runners", 6)
CPUS_PER_ENV_RUNNER = _training_cfg.get("cpus_per_env_runner", 1.0)
TRAIN_SEEDS      = _config.get("seeds", {}).get("train", [19])
TOTAL_ITERATIONS = _ppo_cfg.get("total_iterations", 100)
CHECKPOINT_FREQ  = _ppo_cfg.get("checkpoint_freq", 50)
EXPERIMENT_NAME  = "nav_only_epidemic"
WANDB_PROJECT    = _ppo_cfg.get("wandb_project", "lunar-mesh-rl")

# Default training map pool: benchmark.maps.train (hm_0-9), so a fresh run trains on
# exactly the maps the benchmark and Optuna tuner never evaluate on (benchmark.maps.test,
# hm_10-19), matching the astar/mpc protocol instead of overfitting to one map.
TRAIN_MAPS = _config.get("benchmark", {}).get("maps", {}).get("train", [_MAP_NAME])

# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def env_creator(config):
    # Multi-map training: RLlib gives each env runner a stable worker_index (the local/
    # driver worker is 0), so a worker keeps the same map for its whole lifetime instead
    # of switching mid-training (the radio model's mmap is tied to one map at construction
    # anyway). Round-robining by worker_index spreads terrain across the training batch —
    # with more workers than maps, several workers share a map. Passing an explicit
    # hm_path/maps_path (as the CLI's --map does) overrides this for single-map training.
    if "hm_path" in config and "maps_path" in config:
        map_hm_path, map_maps_path = config["hm_path"], config["maps_path"]
    else:
        train_maps = config.get("maps") or TRAIN_MAPS
        worker_idx = getattr(config, "worker_index", 0) or 0
        map_name = train_maps[worker_idx % len(train_maps)]
        map_hm_path, map_maps_path = hm_path(map_name), lookup_maps_path(map_name)

    hm = np.load(map_hm_path)
    radio_model = RadioMapModelLookup(
        maps_path=map_maps_path,
        heightmap=hm,
        env_width=256,
        env_height=256,
    )
    train_seeds = config.get("seed_pool", TRAIN_SEEDS)
    raw_env = LunarRoverMeshNavOnlyEpidemicEnv(
        hm_path=map_hm_path,
        radio_model=radio_model,
        num_agents=config.get("num_agents", NUM_AGENTS),
        packet_mode="rate",
        routing_protocol="epidemic",
        seed=train_seeds[0],
        seed_pool=train_seeds,
    )
    raw_env.EP_MAX_TIME = config.get("max_episode_steps", 250)
    if "packet_ttl" in config:
        raw_env.PACKET_TTL = config["packet_ttl"]
    # Reward-weight overrides (examples/tune_ppo_rewards.py's --reward-overrides), applied
    # identically on every RLlib worker since env_config is broadcast to each env_creator
    # call. Keys match conf/planner/ppo.yaml's rewards: section (lowercase); values land on
    # the matching uppercase LunarRoverMeshEnv attribute (e.g. reward_bs_link -> REWARD_BS_LINK).
    for key, val in (config.get("rewards") or {}).items():
        setattr(raw_env, key.upper(), val)
    env = ParallelPettingZooEnv(raw_env)
    env.observation_space = raw_env.observation_spaces[raw_env.possible_agents[0]]
    env.action_space      = raw_env.action_space(raw_env.possible_agents[0])
    return env


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

class RewardLoggerCallback(DefaultCallbacks):
    def on_train_result(self, *, algorithm=None, result, **_):
        it  = result.get("training_iteration", 0)
        rew = result.get("episode_reward_mean")
        if rew is None or (isinstance(rew, float) and np.isnan(rew)):
            rew = result.get("env_runners", {}).get("episode_reward_mean")
        env_runners = result.get("env_runners", {})
        n_eps = (result.get("episodes_this_iter")
                 or env_runners.get("num_episodes")
                 or env_runners.get("num_episodes_lifetime"))
        print(f"[iter {it:>4}]  episode_reward_mean={rew}  episodes={n_eps}")
        if wandb.run is not None and rew is not None and not np.isnan(float(rew)):
            wandb.log({"episode_reward_mean": rew, "episodes_this_iter": n_eps or 0},
                      step=it)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
ModelCatalog.register_custom_model("mlp_nav_only_model", TorchMLPNavOnlyModel)
register_env("lunar_mesh_nav_only_epidemic_v1", env_creator)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def build_config(obs_space, act_space, extra_env_cfg: dict | None = None):
    env_cfg = {
        "num_agents":        NUM_AGENTS,
        "max_episode_steps": 250,
    }
    if extra_env_cfg:
        env_cfg.update(extra_env_cfg)
    return (
        PPOConfig()
        .environment(
            "lunar_mesh_nav_only_epidemic_v1",
            env_config=env_cfg,
        )
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .training(
            model={
                "custom_model":              "mlp_nav_only_model",
                "_disable_preprocessor_api": True,
                "custom_model_config":       {},
            },
            train_batch_size=TRAIN_BATCH_SIZE,
            lr=LR,
            lambda_=_ppo_cfg.get("lambda_", 0.95),
            clip_param=_ppo_cfg.get("clip_param", 0.2),
            entropy_coeff=_ppo_cfg.get("entropy_coeff", 0.05),
            num_sgd_iter=_ppo_cfg.get("num_sgd_iter", 10),
            grad_clip=_ppo_cfg.get("grad_clip", 1.0),
            minibatch_size=_ppo_cfg.get("minibatch_size", 512),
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
            rollout_fragment_length="auto",
            sample_timeout_s=120,
        )
        .resources(num_gpus=0)
    )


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
                        help="Packet TTL in steps (default: env default, 5000 in rate mode)")
    parser.add_argument("--reward-overrides", type=str, default=None,
                        help='JSON dict overriding conf/planner/ppo.yaml\'s rewards: section for '
                             'this run only, e.g. \'{"reward_bs_link": 12.3}\' '
                             "(examples/tune_ppo_rewards.py)")
    parser.add_argument("--checkpoint-out", type=str, default=LATEST_CHECKPOINT_FILE,
                        help="Where to write the best checkpoint's path (default: "
                             f"{LATEST_CHECKPOINT_FILE}). Point this elsewhere (as "
                             "examples/tune_ppo_rewards.py does, one temp file per trial) to "
                             "avoid overwriting the checkpoint other tools default to.")
    args = parser.parse_args()
    TOTAL_ITERATIONS = args.iterations
    run_name = args.name

    _env_cfg = {
        "num_agents":        NUM_AGENTS,
        "max_episode_steps": 250,
    }
    if args.map:
        _env_cfg["hm_path"], _env_cfg["maps_path"] = hm_path(args.map), lookup_maps_path(args.map)
        train_maps_used = [args.map]
    else:
        _env_cfg["maps"] = TRAIN_MAPS
        train_maps_used = TRAIN_MAPS
    if args.ttl is not None:
        _env_cfg["packet_ttl"] = args.ttl
    if args.reward_overrides:
        _env_cfg["rewards"] = json.loads(args.reward_overrides)
        print(f"Reward overrides: {_env_cfg['rewards']}")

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

    config  = build_config(obs_space, act_space, extra_env_cfg=_env_cfg)
    param_space = config.to_dict()
    if args.restore:
        param_space["restore"] = os.path.expanduser(args.restore)
        print(f"Warm-starting from: {param_space['restore']}")

    reporter = CLIReporter(
        metric_columns={
            "training_iteration":               "iter",
            "episode_reward_mean":              "rew_mean",
            "episode_reward_min":               "rew_min",
            "episode_reward_max":               "rew_max",
            "episodes_this_iter":               "eps",
            "policy_reward_mean/shared_policy": "policy_rew",
        },
        max_progress_rows=5,
        print_intermediate_tables=True,
    )

    tuner = tune.Tuner(
        "PPO",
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
