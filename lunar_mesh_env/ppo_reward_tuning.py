"""
Support for examples/tune_ppo_rewards.py: an Optuna search over PPO's reward-shaping
weights (conf/planner/ppo.yaml's `rewards:` section, search space in that file's
reward_tuning: key).

Each trial (1) trains a fresh policy via a subprocess call to
examples/train_ppo_nav_only_epidemic.py, passing the sampled reward weights through
--reward-overrides (applied by env_creator as env_config["rewards"], so every RLlib
rollout worker for that trial sees the same values), then (2) scores the resulting
checkpoint in-process on the TRAIN split (benchmark.maps.train + seeds.train — never
the held-out test split or seeds.eval, per the benchmark's protocol rule 3).
"""

import json
import math
import os
import subprocess
import sys

import numpy as np

from lunar_mesh_env.algorithms import (
    REPO_ROOT, build_env, build_radio_model, get_algorithm, hm_path, lookup_maps_path,
    make_probe_env_fn,
)
from lunar_mesh_env.benchmark import METRICS, episode_seed, run_episode

TRAIN_SCRIPT = os.path.join(REPO_ROOT, "examples", "train_ppo_nav_only_epidemic.py")


def build_eval_episodes(config, tuning_key="ppo_reward_tuning"):
    """[(map_name, seed)] for scoring a trial's checkpoint: every benchmark.maps.train
    map, at the first eval_seeds_per_map seeds of seeds.train. Uses benchmark.episode_seed
    (map-index offset) so different train maps don't replay an identical layout."""
    tcfg = config[tuning_key]
    train_maps = config["benchmark"]["maps"]["train"]
    seed_pool = config["seeds"]["train"]
    n_seeds = tcfg.get("eval_seeds_per_map", 1)
    assert len(seed_pool) >= n_seeds, "not enough seeds.train"
    return [(m, episode_seed(s, i)) for i, m in enumerate(train_maps) for s in seed_pool[:n_seeds]]


def train_trial(reward_params, iterations, run_name, checkpoint_out, log_path, train_script=TRAIN_SCRIPT,
                 num_agents=None):
    """Blocking subprocess call to the training script (default: train_ppo_nav_only_
    epidemic.py; pass train_script=... for a different one, e.g. train_ppo_lozano_rl_nav.py
    — both accept the same --name/--iterations/--reward-overrides/--checkpoint-out flags).
    Returns the checkpoint path it wrote to checkpoint_out (a per-trial temp file — the
    script's own default "latest" pointer is left untouched so tuning trials don't
    clobber it). num_agents: forwarded as --num-agents when given (both training scripts
    default to conf/config.yaml's num_agents otherwise, currently 2)."""
    cmd = [
        sys.executable, train_script,
        "--name", run_name,
        "--iterations", str(iterations),
        "--reward-overrides", json.dumps(reward_params),
        "--checkpoint-out", checkpoint_out,
    ]
    if num_agents is not None:
        cmd += ["--num-agents", str(num_agents)]
    with open(log_path, "w") as log:
        result = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not os.path.exists(checkpoint_out):
        raise RuntimeError(f"Training trial {run_name!r} failed (exit {result.returncode}); see {log_path}")
    with open(checkpoint_out) as f:
        return f.read().strip()


def evaluate_ppo_checkpoint(checkpoint, model, episodes, settings, radio_cache):
    """Mean metrics of the PPO policy at `checkpoint` over the given (map, seed) episodes.
    Loads the policy once and reuses it (it's stateless at inference, explore=False, so
    safe across episodes/envs — unlike A*/MPPI's action_fns, which carry per-episode state
    and must be rebuilt). radio_cache: dict reused across trials in one process so each
    map's radio model (a lazily mmapped 8.6 GB file) is only opened once."""
    probe_env_fn = make_probe_env_fn(episodes[0][0], lookup_maps_path(episodes[0][0]), settings["num_agents"],
                                     seed=episodes[0][1], routing=settings["routing"], ttl=settings["ttl"],
                                     steps=settings["steps"])
    alg = get_algorithm({"type": "ppo", "model": model, "checkpoint": checkpoint}, probe_env_fn=probe_env_fn)
    action_fn = alg.make_action_fn()

    rows = []
    for map_name, seed in episodes:
        if map_name not in radio_cache:
            radio_cache[map_name] = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        env = build_env(map_name, radio_cache[map_name], alg.env_cls, settings["num_agents"],
                        seed=seed, routing=settings["routing"], ttl=settings["ttl"], steps=settings["steps"])
        rows.append(run_episode(env, action_fn, settings["steps"], seed))

    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if not (isinstance(r[m], float) and math.isnan(r[m]))]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    out["per_episode_goals"] = [r["goals_completed"] for r in rows]
    return out
