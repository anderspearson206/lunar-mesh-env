import inspect
import math

import optuna
import pytest

from lunar_mesh_env.mpc_planner import MPPIPlanner
from lunar_mesh_env.tuning import build_episodes, evaluate_params, objective_directions, suggest_params


def test_space_keys_are_planner_args(config):
    params = set(inspect.signature(MPPIPlanner.__init__).parameters)
    for k in config["mpc_tuning"]["space"]:
        assert k in params and k in config["mpc"], k


def test_space_contains_current_config(config):
    """Trial 0 enqueues the current mpc: values, which must lie inside the search space."""
    for k, spec in config["mpc_tuning"]["space"].items():
        assert spec["low"] <= config["mpc"][k] <= spec["high"], k


def test_suggestions_within_bounds(config):
    space = config["mpc_tuning"]["space"]
    study = optuna.create_study()
    for _ in range(20):
        t = study.ask()
        params = suggest_params(t, space)
        for k, spec in space.items():
            assert spec["low"] <= params[k] <= spec["high"]
            assert isinstance(params[k], int) == (spec["type"] == "int")


def test_tuning_uses_train_split_only(config):
    episodes, _ = build_episodes(config)
    assert {m for m, _ in episodes} <= set(config["benchmark"]["maps"]["train"])
    assert not {m for m, _ in episodes} & set(config["benchmark"]["maps"]["test"])


def test_objectives(config):
    dirs = objective_directions(config["mpc_tuning"]["objectives"])
    assert set(dirs) <= {"maximize", "minimize"}
    with pytest.raises(ValueError):
        objective_directions(["time_to_first_goal"])   # can be NaN
    with pytest.raises(ValueError):
        objective_directions(["nonsense"])


def test_evaluate_params_finite_and_deterministic(config, radio_models):
    episodes, settings = build_episodes(config)
    episodes, settings = episodes[:1], {**settings, "steps": 15}
    cache = {episodes[0][0]: radio_models(episodes[0][0])}
    a = evaluate_params(config["mpc"], episodes, settings, cache)
    b = evaluate_params(config["mpc"], episodes, settings, cache)
    for m in ("goals_completed", "unique_packets"):
        assert math.isfinite(a[m]) and a[m] == b[m]
