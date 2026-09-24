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
"""

import argparse
import os
import sys
import numpy as np
import yaml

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

from lunar_mesh_env.marl_env_nav_only_epidemic import LunarRoverMeshNavOnlyEpidemicEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from models.mlp_nav_only_model import TorchMLPNavOnlyModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conf", "config.yaml")


def _load_config():
    if not os.path.exists(_CONFIG_PATH):
        return {}
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f) or {}


_config = _load_config()
_training_cfg = _config.get("training", {})
LATEST_CHECKPOINT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conf", "latest_checkpoint.txt")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT = "/home/paolo/Documents/lunar-mesh-env/DATA/radio_data_2/radio_data_2"
_MAP_NAME = _config.get("map_name", "hm_18")
HM_PATH   = f"{DATA_ROOT}/hm/{_MAP_NAME}.npy"
MAPS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         f"radio_maps_{_MAP_NAME}.npy")

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
NUM_AGENTS       = _config.get("num_agents", 3)
TRAIN_BATCH_SIZE = 4000
LR               = 5e-5
NUM_ENV_RUNNERS  = _training_cfg.get("num_env_runners", 6)
CPUS_PER_ENV_RUNNER = _training_cfg.get("cpus_per_env_runner", 1.0)
TRAIN_SEEDS      = _config.get("seeds", {}).get("train", [19])
TOTAL_ITERATIONS = 100
CHECKPOINT_FREQ  = 50
EXPERIMENT_NAME  = "nav_only_epidemic"
WANDB_PROJECT    = "lunar-mesh-rl"

# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def env_creator(config):
    hm = np.load(config.get("hm_path", HM_PATH))
    radio_model = RadioMapModelLookup(
        maps_path=config.get("maps_path", MAPS_PATH),
        heightmap=hm,
        env_width=256,
        env_height=256,
    )
    train_seeds = config.get("seed_pool", TRAIN_SEEDS)
    raw_env = LunarRoverMeshNavOnlyEpidemicEnv(
        hm_path=config.get("hm_path", HM_PATH),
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

def build_config(obs_space, act_space, maps_path: str, extra_env_cfg: dict | None = None):
    env_cfg = {
        "num_agents":        NUM_AGENTS,
        "hm_path":           HM_PATH,
        "maps_path":         maps_path,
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
            lambda_=0.95,
            clip_param=0.2,
            entropy_coeff=0.05,
            num_sgd_iter=10,
            grad_clip=1.0,
            minibatch_size=512,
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
    parser.add_argument("--maps", default=MAPS_PATH,
                        help="Path to precomputed radio maps .npy")
    parser.add_argument("--name", default=EXPERIMENT_NAME,
                        help="Run name for W&B and Ray experiment dir")
    parser.add_argument("--restore", default=None, metavar="CHECKPOINT_DIR",
                        help="Warm-start from an existing checkpoint directory")
    parser.add_argument("--iterations", type=int, default=TOTAL_ITERATIONS,
                        help=f"Number of training iterations (default: {TOTAL_ITERATIONS})")
    parser.add_argument("--ttl", type=int, default=None,
                        help="Packet TTL in steps (default: env default, 5000 in rate mode)")
    args = parser.parse_args()
    TOTAL_ITERATIONS = args.iterations
    run_name = args.name

    if not os.path.exists(args.maps):
        print(f"ERROR: maps file not found: {args.maps}")
        print("Run examples/precompute_radio_maps.py first.")
        raise SystemExit(1)

    _env_cfg = {
        "hm_path":           HM_PATH,
        "num_agents":        NUM_AGENTS,
        "max_episode_steps": 250,
        "maps_path":         args.maps,
    }
    if args.ttl is not None:
        _env_cfg["packet_ttl"] = args.ttl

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

    _extra = {"packet_ttl": args.ttl} if args.ttl is not None else None
    config  = build_config(obs_space, act_space, args.maps, extra_env_cfg=_extra)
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
        with open(LATEST_CHECKPOINT_FILE, "w") as f:
            f.write(ckpt_path)
        print(f"Wrote latest checkpoint path to {LATEST_CHECKPOINT_FILE}")

    ray.shutdown()
