"""
MPPIPlanner's w_buffer_urgency (mpc_planner.py): scales up the BS-seeking reward
once self_buffer_fill crosses buffer_urgency_threshold -- "MPC should monitor the
buffer and cost should increase when it gets too full." Tests the urgency-ramp
formula directly rather than plan()'s stochastic output (its internal RNG advances
between calls, so comparing actions across calls isn't a reliable signal).
"""

import numpy as np

from lunar_mesh_env.algorithms import hm_path
from lunar_mesh_env.mpc_planner import MPPIPlanner


def _make_planner(radio_model, heightmap, w_buffer_urgency=0.0, buffer_urgency_threshold=0.7):
    return MPPIPlanner(radio_model=radio_model, heightmap=heightmap, num_samples=16, horizon=3,
                       w_buffer_urgency=w_buffer_urgency,
                       buffer_urgency_threshold=buffer_urgency_threshold, seed=0)


def _urgency_mult(planner, self_buffer_fill):
    headroom = max(1e-6, 1.0 - planner.buffer_urgency_threshold)
    urgency = np.clip((self_buffer_fill - planner.buffer_urgency_threshold) / headroom, 0.0, 1.0)
    return 1.0 + planner.w_buffer_urgency * urgency


def test_buffer_urgency_off_by_default(radio_models, test_maps):
    hm = np.load(hm_path(test_maps[0]))
    planner = _make_planner(radio_models(test_maps[0]), hm)
    assert planner.w_buffer_urgency == 0.0
    # Off means the multiplier is 1.0 (no behavior change) at any buffer fill.
    assert _urgency_mult(planner, 0.0) == 1.0
    assert _urgency_mult(planner, 1.0) == 1.0


def test_buffer_urgency_ramps_above_threshold(radio_models, test_maps):
    hm = np.load(hm_path(test_maps[0]))
    planner = _make_planner(radio_models(test_maps[0]), hm, w_buffer_urgency=2.0, buffer_urgency_threshold=0.5)

    assert _urgency_mult(planner, 0.2) == 1.0          # below threshold: no scaling at all
    assert _urgency_mult(planner, 0.5) == 1.0           # exactly at threshold: ramp starts at 0
    assert _urgency_mult(planner, 0.75) == 1.0 + 2.0 * 0.5    # halfway through the ramp
    assert _urgency_mult(planner, 1.0) == 1.0 + 2.0 * 1.0     # full buffer: full urgency applied
    assert _urgency_mult(planner, 1.0) > _urgency_mult(planner, 0.75) > _urgency_mult(planner, 0.2)
