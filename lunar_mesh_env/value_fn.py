# value_fn.py
"""
Learned terminal value for MPPIPlanner (POLO-style: Lowrey et al., "Plan Online,
Learn Offline", ICLR 2019). MPPI's horizon is short (conf/planner/mpc.yaml: 3 steps),
so its only view past the horizon is the w_goal * final-distance term. V(s) estimates
one rover's discounted future return from a hand-picked, position-dependent feature
vector that can be computed for any hypothetical rollout endpoint, and is added to the
planner's cost as -w_value * V(s_H).

Return definition (per rover, per step), shared by data collection
(examples/collect_value_data.py) and training (examples/train_value_fn.py):
    r_t = goals reached this step + unique packets this rover delivered to the BS / PACKET_SCALE

Inference is plain numpy (weights saved as .npz), so the planner gains no torch
dependency and a forward pass over 128 samples costs microseconds.
"""

import json
import os
from typing import List, Optional

import numpy as np

# Divides per-step unique BS deliveries in the return. At 5 agents an episode has
# ~37 goals and ~5000 unique packets, so 100 puts a goal and ~100 packets on par.
PACKET_SCALE = 100.0

# Mirrors MPPIPlanner._throughput_vectorized's top rate (5.8 GHz table, 54 Mbps).
_MAX_TP_MBPS = 54.0

FEATURE_NAMES = [
    "dist_goal",          # / map diagonal
    "dist_bs",            # / map diagonal
    "tp_bs",              # throughput to BS, / 54 Mbps
    "tp_peer_best",       # best throughput to any other rover, / 54 Mbps
    "dist_peer_nearest",  # / map diagonal (1.0 if no other rovers)
    "peers_in_range",     # fraction of other rovers with throughput > 0
    "buffer_fill",        # own buffer fill ratio
    "t_frac",             # sim_time / episode length
    "goals_done_frac",    # goals completed / num_goals
]
NUM_FEATURES = len(FEATURE_NAMES)


def throughput_mbps(rss: np.ndarray) -> np.ndarray:
    """Vectorized dBm -> Mbps, identical to MPPIPlanner._throughput_vectorized, so
    features computed during data collection and inside the planner agree."""
    rss = np.asarray(rss, dtype=np.float64)
    tp = np.zeros_like(rss)
    tp = np.where(rss >= -65, 54.0, tp)
    tp = np.where((rss >= -66) & (rss < -65), 48.0, tp)
    tp = np.where((rss >= -70) & (rss < -66), 36.0, tp)
    tp = np.where((rss >= -74) & (rss < -70), 24.0, tp)
    tp = np.where((rss >= -77) & (rss < -74), 18.0, tp)
    tp = np.where((rss >= -79) & (rss < -77), 12.0, tp)
    tp = np.where((rss >= -81) & (rss < -79), 9.0, tp)
    tp = np.where((rss >= -82) & (rss < -81), 6.0, tp)
    return tp


def build_features(
    pos: np.ndarray,
    goal_pos: np.ndarray,
    bs_pos: np.ndarray,
    other_positions: List[np.ndarray],
    rss_bs: np.ndarray,
    rss_peers: Optional[np.ndarray],
    buffer_fill: float,
    t_frac: float,
    goals_done_frac: float,
    env_width: float,
    env_height: float,
) -> np.ndarray:
    """Feature matrix for N candidate positions of one rover.

    Args:
        pos: (N, 2) positions
        goal_pos, bs_pos: (2,)
        other_positions: list of (2,) positions of the other rovers
        rss_bs: (N,) dBm from each position to the BS
        rss_peers: (N, P) dBm from each position to each other rover, or None if P == 0
        buffer_fill, t_frac, goals_done_frac: scalars shared by all N rows

    Returns:
        (N, NUM_FEATURES) float32
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    n = pos.shape[0]
    diag = float(np.hypot(env_width, env_height))
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    feats[:, 0] = np.linalg.norm(pos - goal_pos, axis=1) / diag
    feats[:, 1] = np.linalg.norm(pos - bs_pos, axis=1) / diag
    feats[:, 2] = throughput_mbps(rss_bs) / _MAX_TP_MBPS
    if other_positions and rss_peers is not None:
        others = np.asarray(other_positions, dtype=np.float64).reshape(-1, 2)
        tp_peers = throughput_mbps(rss_peers)                      # (N, P)
        feats[:, 3] = tp_peers.max(axis=1) / _MAX_TP_MBPS
        d = np.linalg.norm(pos[:, None, :] - others[None, :, :], axis=2)
        feats[:, 4] = d.min(axis=1) / diag
        feats[:, 5] = (tp_peers > 0).mean(axis=1)
    else:
        feats[:, 4] = 1.0
    feats[:, 6] = buffer_fill
    feats[:, 7] = t_frac
    feats[:, 8] = goals_done_frac
    return feats


class ValueFunction:
    """Numpy MLP: standardized features -> ReLU hidden layers -> scalar value."""

    def __init__(self, weights: List[np.ndarray], biases: List[np.ndarray],
                 feat_mean: np.ndarray, feat_std: np.ndarray, meta: Optional[dict] = None):
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.feat_mean = np.asarray(feat_mean, dtype=np.float32)
        self.feat_std = np.asarray(feat_std, dtype=np.float32)
        self.meta = meta or {}

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        h = (np.asarray(feats, dtype=np.float32) - self.feat_mean) / self.feat_std
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(h @ w + b, 0.0)
        return (h @ self.weights[-1] + self.biases[-1]).reshape(-1)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {"feat_mean": self.feat_mean, "feat_std": self.feat_std}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, meta=json.dumps(self.meta), **arrays)

    @classmethod
    def load(cls, path: str) -> "ValueFunction":
        d = np.load(path, allow_pickle=False)
        n_layers = sum(1 for k in d.files if k.startswith("w"))
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        assert meta.get("feature_names", FEATURE_NAMES) == FEATURE_NAMES, \
            f"{path} was trained on features {meta.get('feature_names')}, expected {FEATURE_NAMES}"
        return cls([d[f"w{i}"] for i in range(n_layers)], [d[f"b{i}"] for i in range(n_layers)],
                   d["feat_mean"], d["feat_std"], meta)
