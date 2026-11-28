"""
Hyperparameter tuning support for the MPPI planner (used by examples/tune_mppi.py).

Trials are scored by running the planner on a fixed subset of the *train* split
(benchmark protocol rule 3: test maps and seeds.eval are never used for tuning).
Episode seeds follow benchmark.episode_seed with the map's index in the full train
list, so every tuning episode is also an episode of `benchmark.py --split train`.
"""

import math

import numpy as np

from lunar_mesh_env import LunarRoverMeshEnv
from lunar_mesh_env.algorithms import (
    DEFAULT_ASTAR_CFG, build_env, build_radio_model, hm_path, lookup_maps_path,
    make_astar_action_fn, make_mpc_action_fn,
)
from lunar_mesh_env.benchmark import METRICS, episode_seed, run_episode

# Metrics that can be NaN for an episode, so they can't be optimised directly.
_NAN_PRONE = {"time_to_first_goal", "path_efficiency_first_goal", "mean_delay_steps"}


def objective_directions(objectives):
    dirs = []
    for m in objectives:
        if m not in METRICS:
            raise ValueError(f"unknown objective {m!r}; choose from {sorted(METRICS)}")
        higher = METRICS[m][0]
        if higher is None or m in _NAN_PRONE:
            raise ValueError(f"{m!r} has no fixed direction or can be NaN; can't be an objective")
        dirs.append("maximize" if higher else "minimize")
    return dirs


def build_episodes(config, tuning_key="mpc_tuning"):
    """[(map_name, seed)] for the tuning subset, plus the shared run settings."""
    tcfg = config[tuning_key]
    bench = config["benchmark"]
    train_maps = bench["maps"]["train"]
    unknown = set(tcfg["maps"]) - set(train_maps)
    assert not unknown, f"{tuning_key}.maps must be train maps (not test): {sorted(unknown)}"
    seed_pool = config["seeds"]["train"]
    assert len(seed_pool) >= tcfg["seeds_per_map"], "not enough seeds.train"
    episodes = [(m, episode_seed(s, train_maps.index(m)))
                for m in tcfg["maps"] for s in seed_pool[:tcfg["seeds_per_map"]]]
    settings = {"steps": tcfg.get("steps", bench["steps"]), "routing": bench["routing"],
                "ttl": bench["ttl"], "num_agents": config.get("num_agents", 3)}
    return episodes, settings


def suggest_params(trial, space):
    """Sample one value per entry of the config's search space.
    Entry: {type: float|int, low, high, log?: bool, step?: int}."""
    params = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            raise ValueError(f"{name}: type must be float or int, got {spec['type']!r}")
    return params


def evaluate_params(mpc_cfg, episodes, settings, radio_cache, comm_model=None,
                    agent_sectors=None, bs_pos=None):
    """Mean metrics of the MPPI planner over the tuning episodes.
    radio_cache: dict reused across trials in one process so each map's radio model
    (a lazily mmapped 8.6 GB file) is only opened once. comm_model: an already-loaded
    Lozano comm-info model (see algorithms.load_comm_info_model), reused across every
    trial/episode the same way radio_cache is — passed straight through to
    make_mpc_action_fn so it never reloads the full RLlib DQN algorithm per episode.
    agent_sectors/bs_pos: optional overrides for a custom-scenario tuning run (e.g.
    a specific map/sector-restriction combo), passed straight through to build_env —
    None (default) preserves the standard full-map tuning behavior."""
    rows = []
    for map_name, seed in episodes:
        if map_name not in radio_cache:
            radio_cache[map_name] = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        env = build_env(map_name, radio_cache[map_name], LunarRoverMeshEnv, settings["num_agents"],
                        seed=seed, routing=settings["routing"], ttl=settings["ttl"], steps=settings["steps"],
                        agent_sectors=agent_sectors, bs_pos=bs_pos)
        action_fn = make_mpc_action_fn(mpc_cfg, comm_model=comm_model)
        rows.append(run_episode(env, action_fn, settings["steps"], seed))
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if not (isinstance(r[m], float) and math.isnan(r[m]))]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    out["per_episode_goals"] = [r["goals_completed"] for r in rows]
    return out


def evaluate_astar_params(astar_cfg, episodes, settings, radio_cache):
    """Mean metrics of A* (8dir, radio_weight-biased) over the tuning episodes —
    sibling to evaluate_params, simpler since A* has no comm_model dependency.
    radio_cache: dict reused across trials in one process, same purpose as in
    evaluate_params (each map's radio model, a lazily mmapped 8.6 GB file, is only
    opened once)."""
    cfg = {**DEFAULT_ASTAR_CFG, **astar_cfg}
    rows = []
    for map_name, seed in episodes:
        if map_name not in radio_cache:
            radio_cache[map_name] = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        env = build_env(map_name, radio_cache[map_name], LunarRoverMeshEnv, settings["num_agents"],
                        seed=seed, routing=settings["routing"], ttl=settings["ttl"], steps=settings["steps"])
        action_fn = make_astar_action_fn(cfg)
        rows.append(run_episode(env, action_fn, settings["steps"], seed))
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if not (isinstance(r[m], float) and math.isnan(r[m]))]
        out[m] = float(np.mean(vals)) if vals else float("nan")
    out["per_episode_goals"] = [r["goals_completed"] for r in rows]
    return out
