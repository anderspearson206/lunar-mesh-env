"""MCTS guidance (lunar_mesh_env/mcts_planner.py) and its MPPIPlanner hook."""

import math

import numpy as np
import pytest

from lunar_mesh_env.mcts_planner import DEFAULTS, HEADINGS, pick_waypoint, prior_angles, search
from lunar_mesh_env.mpc_planner import MPPIPlanner, _action_to_direction

STEP, INCLINE = 4.0, 1.0


def _search(hm, start, goal, **over):
    return search(np.array(start), np.array(goal), hm, {**DEFAULTS, "iterations": 800, **over},
                  STEP, INCLINE, 256.0, 256.0, seed=0)


def test_headings_match_env_actions():
    for a, h in enumerate(HEADINGS, start=1):
        dx, dy = _action_to_direction(a)
        assert math.isclose(math.cos(h), dx, abs_tol=1e-3) and math.isclose(math.sin(h), dy, abs_tol=1e-3)


def test_flat_map_heads_for_goal():
    tree = _search(np.zeros((256, 256)), (50.0, 50.0), (130.0, 50.0))
    path = np.array(tree["best_path"])
    assert path[-1, 0] - path[0, 0] > 60          # moved most of the way east
    assert abs(path[-1, 1] - path[0, 1]) < 20


def test_routes_around_a_cliff():
    hm = np.zeros((256, 256))
    hm[30:90, 80:84] = 50.0                       # wall between start and goal, open at both ends
    tree = _search(hm, (60.0, 60.0), (110.0, 60.0), depth=10, iterations=3000)
    assert tree["best_term"] != 1                 # best path does not end in a collision
    wp = pick_waypoint(tree, 16.0, always=True)
    assert wp is not None


def test_prior_angles_on_mppi_grid():
    tree = {"best_actions": [3, 4], "best_path": [], "best_term": 0}
    pa = prior_angles(tree, action_steps=2, horizon=6)
    assert np.allclose(pa, [HEADINGS[3]] * 2 + [HEADINGS[4]] * 4)
    assert prior_angles({"best_actions": []}, 2, 6) is None


class _ConstRadio:
    def generate_map_batch(self, positions, *a, **k):
        return [np.full((256, 256), -60.0) for _ in positions]

    def get_signal_strength(self, *a, **k):
        return -60.0


def _plan(mcts):
    planner = MPPIPlanner(_ConstRadio(), np.zeros((256, 256)), horizon=3, num_samples=16,
                          w_energy=0.0, seed=0, mcts=mcts)
    a = planner.plan((50.0, 50.0), (150.0, 150.0), [(60.0, 60.0)], (0.0, 0.0))
    return planner, a


def test_planner_mcts_off_by_default_and_runs_when_on():
    p_off, _ = _plan(None)
    assert p_off.last_mcts is None
    p_on, a = _plan({"iterations": 200})
    assert p_on.last_mcts is not None and 0 <= a <= 8
    with pytest.raises(ValueError):
        _plan({"not_an_option": 1})
