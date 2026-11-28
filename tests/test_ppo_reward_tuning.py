"""
Fast, pure-config checks for examples/tune_ppo_rewards.py. Deliberately doesn't exercise
train_trial() (a real subprocess PPO training run, minutes) or evaluate_ppo_checkpoint()
(needs Ray/torch and a real checkpoint) — those are exercised by hand, the same way
multi-map training and tune_mppi.py were validated in this session.
"""

import optuna
import pytest

from lunar_mesh_env.ppo_reward_tuning import build_eval_episodes
from lunar_mesh_env.tuning import objective_directions, suggest_params


def test_reward_tuning_space_keys_are_reward_keys(config):
    for k in config["ppo_reward_tuning"]["space"]:
        assert k in config["ppo"]["rewards"], k


def test_reward_tuning_space_contains_current_config(config):
    """Trial 0 enqueues the current ppo.rewards values, which must lie inside the search space."""
    for k, spec in config["ppo_reward_tuning"]["space"].items():
        assert spec["low"] <= config["ppo"]["rewards"][k] <= spec["high"], k


def test_reward_tuning_suggestions_within_bounds(config):
    space = config["ppo_reward_tuning"]["space"]
    study = optuna.create_study()
    for _ in range(20):
        t = study.ask()
        params = suggest_params(t, space)
        for k, spec in space.items():
            assert spec["low"] <= params[k] <= spec["high"]
            assert isinstance(params[k], int) == (spec["type"] == "int")


def test_reward_tuning_eval_uses_train_split_only(config):
    episodes = build_eval_episodes(config)
    train_maps = set(config["benchmark"]["maps"]["train"])
    test_maps = set(config["benchmark"]["maps"]["test"])
    eval_maps = {m for m, _ in episodes}
    assert eval_maps <= train_maps
    assert not eval_maps & test_maps
    eval_seeds = {s for _, s in episodes}
    assert eval_seeds & set(config["seeds"]["eval"]) == set()
    n_seeds = config["ppo_reward_tuning"]["eval_seeds_per_map"]
    assert len(episodes) == len(train_maps) * n_seeds


def test_reward_tuning_objectives(config):
    dirs = objective_directions(config["ppo_reward_tuning"]["objectives"])
    assert set(dirs) <= {"maximize", "minimize"}
    with pytest.raises(ValueError):
        objective_directions(["nonsense"])
