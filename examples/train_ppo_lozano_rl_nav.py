"""
PPO training: joint RL navigation + Lozano-style single-edge RL comm decision.

Both the movement (9-way direction) and the comm decision (hold / a peer / the base
station) come from the same GAT-hybrid policy (models/mlp_gat_lozano_model.py),
trained jointly by PPO — lunar_mesh_env/marl_env_lozano_rl_nav.py. Unlike
train_dqn_lozano.py's comm-only DDQN (movement from A* or MPPI), there's no separate
--movement option here: navigation IS the RL action, so there's nothing to swap out.

routing_protocol defaults to 'none' (LunarRoverMeshEnv's own default) — the policy's
comm action already is the routing decision, so running epidemic/spray_and_wait
alongside it would double up.

Config-driven the same way as train_dqn_lozano.py / train_ppo_nav_only_epidemic.py:
num_agents, dtn.packet_ttl, training.num_env_runners and reward weights (conf/planner/
ppo.yaml's rewards: section) come from conf/config.yaml / conf/planner/ppo.yaml.
Trains on the multi-map pool (conf/config.yaml's benchmark.maps.train) by default, one
map per env runner (round-robined by worker_index), so the result is directly
comparable on examples/benchmark.py's held-out test split via 'lozano_rl_nav:latest'.

Usage:
    python examples/train_ppo_lozano_rl_nav.py
    python examples/train_ppo_lozano_rl_nav.py --name my_run --iterations 200
    python examples/train_ppo_lozano_rl_nav.py --map hm_5      # single-map override
    python examples/train_ppo_lozano_rl_nav.py --ttl 5
    python examples/train_ppo_lozano_rl_nav.py --reward-overrides '{"reward_bs_link": 5.0}'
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

from lunar_mesh_env.algorithms import LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE, hm_path, load_config, lookup_maps_path
from lunar_mesh_env.marl_env_lozano_rl_nav import LunarRoverMeshLozanoRLNavEnv
from lunar_mesh_env.radio_model_lookup import RadioMapModelLookup
from models.mlp_gat_lozano_model import TorchMLPGATLozanoModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_config = load_config()
_training_cfg = _config.get("training", {})
_ppo_cfg = _config.get("ppo", {})

_MAP_NAME = _config.get("map_name", "hm_18")   # single-map fallback if benchmark.maps.train is unset

# ---------------------------------------------------------------------------
# Hyperparameters (conf/planner/ppo.yaml, except env/scenario settings shared with
# the rest of the codebase, which stay in the main conf/config.yaml)
# ---------------------------------------------------------------------------
NUM_AGENTS       = _config.get("num_agents", 2)
TRAIN_BATCH_SIZE = _ppo_cfg.get("train_batch_size", 4000)
LR               = _ppo_cfg.get("lr", 5e-5)
NUM_ENV_RUNNERS  = _training_cfg.get("num_env_runners", 6)
CPUS_PER_ENV_RUNNER = _training_cfg.get("cpus_per_env_runner", 1.0)
TOTAL_ITERATIONS = _ppo_cfg.get("total_iterations", 100)
CHECKPOINT_FREQ  = _ppo_cfg.get("checkpoint_freq", 50)
EXPERIMENT_NAME  = "lozano_rl_nav"
WANDB_PROJECT    = _ppo_cfg.get("wandb_project", "lunar-mesh-rl")

# Default training map pool: benchmark.maps.train, so a fresh run trains on exactly the
# maps the benchmark never evaluates on (benchmark.maps.test), same protocol as every
# other training script this session.
TRAIN_MAPS = _config.get("benchmark", {}).get("maps", {}).get("train", [_MAP_NAME])

# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def env_creator(config):
    # Multi-map training: see train_ppo_nav_only_epidemic.py's env_creator for the full
    # rationale (worker_index round-robin over TRAIN_MAPS, single-map override via an
    # explicit hm_path/maps_path).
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
    raw_env = LunarRoverMeshLozanoRLNavEnv(
        hm_path=map_hm_path,
        radio_model=radio_model,
        num_agents=config.get("num_agents", NUM_AGENTS),
        packet_mode="rate",
        seed=19,
    )
    raw_env.REWARD_LOW_BUFFER = 0.1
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
# Callbacks
# ---------------------------------------------------------------------------

class NavCurriculumCallback(DefaultCallbacks):
    """Decay eps_nav 1.0 -> 0.0 over first half of training (nav-first curriculum:
    comm actions are forced to hold early on so the policy learns to navigate before
    it has to juggle comm decisions too)."""

    def on_train_result(self, *, algorithm=None, result, **_):
        it  = result.get("training_iteration", 0)
        eps_nav = max(0.0, 1.0 - it / (TOTAL_ITERATIONS / 2))

        def _set_eps(env):
            if hasattr(env, "eps_nav"):
                env.eps_nav = eps_nav
            if hasattr(env, "par_env") and hasattr(env.par_env, "eps_nav"):
                env.par_env.eps_nav = eps_nav

        for attr in ("workers", "env_runner_group"):
            obj = getattr(algorithm, attr, None)
            if obj is None or callable(obj):
                continue
            if hasattr(obj, "foreach_worker"):
                obj.foreach_worker(lambda w: w.foreach_env(_set_eps))
            elif hasattr(obj, "foreach_env"):
                obj.foreach_env(_set_eps)
            break

        rew = result.get("episode_reward_mean")
        if rew is None or (isinstance(rew, float) and np.isnan(rew)):
            rew = result.get("env_runners", {}).get("episode_reward_mean")
        env_runners = result.get("env_runners", {})
        n_eps = (result.get("episodes_this_iter")
                 or env_runners.get("num_episodes")
                 or env_runners.get("num_episodes_lifetime"))
        goals = result.get("custom_metrics", {}).get("goals_completed_mean", None)

        print(f"[iter {it:>4}]  eps_nav={eps_nav:.3f}  episode_reward_mean={rew}  episodes={n_eps}")
        if wandb.run is not None and rew is not None and not np.isnan(float(rew)):
            log = {"episode_reward_mean": rew, "eps_nav": eps_nav, "episodes_this_iter": n_eps or 0}
            if goals is not None:
                log["goals_completed_mean"] = goals
            wandb.log(log, step=it)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
ModelCatalog.register_custom_model("mlp_gat_lozano_model", TorchMLPGATLozanoModel)
register_env("lunar_mesh_lozano_rl_nav_v1", env_creator)

# ---------------------------------------------------------------------------
# Build config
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
            "lunar_mesh_lozano_rl_nav_v1",
            env_config=env_cfg,
        )
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .training(
            model={
                "custom_model":              "mlp_gat_lozano_model",
                "_disable_preprocessor_api": True,
                "custom_model_config":       {"move_dirs": 9},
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
        .callbacks(NavCurriculumCallback)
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
                        help="Packet TTL in steps (default: dtn.packet_ttl from conf/config.yaml)")
    parser.add_argument("--reward-overrides", type=str, default=None,
                        help='JSON dict overriding conf/planner/ppo.yaml\'s rewards: section for '
                             'this run only, e.g. \'{"reward_bs_link": 12.3}\'')
    parser.add_argument("--checkpoint-out", type=str, default=LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE,
                        help="Where to write the best checkpoint's path (default: "
                             f"{LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE}) — a separate pointer from "
                             "the nav_only_epidemic and Lozano-DQN checkpoints, since none of "
                             "these are interchangeable.")
    parser.add_argument("--num-agents", type=int, default=None,
                        help=f"Override config num_agents (default: {NUM_AGENTS}) for this training "
                             "run. The model's input width is sized to num_agents, so a checkpoint "
                             "trained at one count cannot be loaded/evaluated at another — always "
                             "pass a distinct --checkpoint-out when overriding this.")
    args = parser.parse_args()
    if args.num_agents is not None:
        NUM_AGENTS = args.num_agents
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

    config = build_config(obs_space, act_space, extra_env_cfg=_env_cfg)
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
