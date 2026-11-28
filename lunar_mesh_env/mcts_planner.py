"""
UCT Monte-Carlo tree search over heading primitives, used to guide MPPIPlanner
(port of mcts.py / server.py from github.com/patorrad/mppi_playground).

The rover is holonomic in heading, so an action is one of the env's 8 compass
headings held for `action_steps` env steps of max_dist_per_step each. Terrain is
the obstacle: a step whose climb exceeds max_incline (the same slope rule as
MPPIPlanner._rollout_positions and the env), or one that runs into the map edge,
is a collision.

Reward (accumulated along the path; a node's value is its expected return-to-go):
  - collision (slope-blocked step or map edge): -w_collision, terminal
  - goal reached (within max_dist_per_step): +1, terminal
  - per-action costs: w_time, and w_dturn * (heading change / pi) between
    consecutive actions (anti-zigzag)
  - optional per-action comm reward: w_bs * BS throughput / 54 Mbps at the
    action's end point (0 by default, as in the playground, whose tree only knows
    the goal and obstacles)
  - non-terminal leaf: 1 - distance_to_goal / initial_distance (progress, in [0, 1])

search() returns the most-visited path, which MPPIPlanner uses as a waypoint
(pick_waypoint), as an unperturbed prior sample (prior_angles), or both.
"""

import math
import random
from typing import Optional

import numpy as np

from .value_fn import throughput_mbps

# Same compass headings as the env's movement actions 1-8 (mpc_planner._DISC_ANGLES).
HEADINGS = [math.pi / 2, -math.pi / 2, math.pi, 0.0,
            math.pi / 4, 3 * math.pi / 4, -math.pi / 4, -3 * math.pi / 4]
MAX_TP_MBPS = 54.0

DEFAULTS = {
    "every": 1,                 # run the search every N plan() calls (the playground app's mcts_every)
    "inject": "waypoint+prior",  # "waypoint" | "prior" | "waypoint+prior" | "nominal"
    "iterations": 1000,
    "c": 0.2,                   # UCT exploration constant
    "depth": 8,                 # tree depth, in actions
    "rollout_depth": 4,         # random-rollout length from a new leaf, in actions
    "action_steps": 3,          # env steps per action (12 px at 4 px/step)
    "w_collision": 2.0,
    "w_time": 0.0,
    "w_dturn": 0.02,
    "w_bs": 0.0,
    "waypoint_dist": 16.0,      # px along the best path to the waypoint
    "waypoint_always": True,    # use the best path even when it doesn't reach the goal
    "waypoint_release": 8.0,    # within this many px of the goal, MPPI aims at the goal itself
}


def search(start, goal, heightmap, p, max_dist_per_step, max_incline, env_width, env_height,
           seed, radio_model=None, bs_pos=None):
    """UCT from `start` toward `goal`. Returns {"best_path": [(x, y), ...], "best_actions": [...],
    "best_term": 0/1/2, "num_nodes": int} where best_actions index HEADINGS."""
    rng = random.Random(seed)
    hm = heightmap
    hm_h, hm_w = hm.shape[:2]
    gx, gy = float(goal[0]), float(goal[1])
    n_act = len(HEADINGS)
    step = float(max_dist_per_step)
    n_sub = max(1, int(p["action_steps"]))
    c_uct, max_depth, rollout_depth = p["c"], int(p["depth"]), int(p["rollout_depth"])
    w_col, w_time, w_dturn = p["w_collision"], p["w_time"], p["w_dturn"]
    w_bs = p["w_bs"] if radio_model is not None and bs_pos is not None else 0.0
    d0 = max(math.hypot(start[0] - gx, start[1] - gy), 1e-6)
    tp_cache = {}

    def bs_reward(x, y):
        key = (int(x), int(y))
        r = tp_cache.get(key)
        if r is None:
            rss = radio_model.get_signal_strength(x, y, bs_pos[0], bs_pos[1])
            r = w_bs * float(throughput_mbps(np.array([rss]))[0]) / MAX_TP_MBPS
            tp_cache[key] = r
        return r

    def turn(a, prev):
        if prev < 0:
            return 0.0
        d = abs(HEADINGS[a] - HEADINGS[prev]) % (2 * math.pi)
        return min(d, 2 * math.pi - d) / math.pi

    def simulate(x, y, a, prev):
        """Apply one action. Returns (x, y, term, reward); term 0 = alive, 1 = collision, 2 = goal."""
        dx, dy = math.cos(HEADINGS[a]) * step, math.sin(HEADINGS[a]) * step
        step_cost = w_time + w_dturn * turn(a, prev)
        for _ in range(n_sub):
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx > env_width - 1 or ny > env_height - 1:
                return x, y, 1, -w_col
            cz = hm[min(int(y), hm_h - 1), min(int(x), hm_w - 1)]
            nz = hm[min(int(ny), hm_h - 1), min(int(nx), hm_w - 1)]
            if nz - cz > max_incline:
                return x, y, 1, -w_col
            x, y = nx, ny
            if math.hypot(x - gx, y - gy) < step:
                return x, y, 2, 1.0 - step_cost
        r = -step_cost + (bs_reward(x, y) if w_bs else 0.0)
        return x, y, 0, r

    def heuristic(x, y):
        return max(0.0, 1.0 - math.hypot(x - gx, y - gy) / d0)

    def rollout(x, y, steps, prev):
        total = 0.0
        for _ in range(steps):
            a = rng.randrange(n_act)
            x, y, term, r = simulate(x, y, a, prev)
            prev = a
            total += r
            if term:
                return total
        return total + heuristic(x, y)

    # Tree as parallel lists; node 0 is the root. REWARD[n] = reward of the action leading into n.
    X, Y, DEPTH, ACT = [float(start[0])], [float(start[1])], [0], [-1]
    N, Wsum, TERM, REWARD = [0], [0.0], [0], [0.0]
    children = [[]]
    untried = [list(range(n_act))]

    for _ in range(int(p["iterations"])):
        node, path = 0, [0]
        while True:
            if TERM[node] or DEPTH[node] >= max_depth:
                break
            if untried[node]:  # expansion
                a = untried[node].pop(rng.randrange(len(untried[node])))
                x, y, term, r = simulate(X[node], Y[node], a, ACT[node])
                child = len(X)
                X.append(x); Y.append(y); DEPTH.append(DEPTH[node] + 1); ACT.append(a)
                N.append(0); Wsum.append(0.0); TERM.append(term); REWARD.append(r)
                children.append([]); untried.append(list(range(n_act)))
                children[node].append(child)
                node = child
                path.append(node)
                break
            log_n = math.log(N[node])  # selection: UCT on edge reward + mean return-to-go
            node = max(children[node], key=lambda c: REWARD[c] + Wsum[c] / N[c] + c_uct * math.sqrt(log_n / N[c]))
            path.append(node)

        if TERM[node]:
            g = 0.0
        elif DEPTH[node] >= max_depth:
            g = heuristic(X[node], Y[node])
        else:
            g = rollout(X[node], Y[node], rollout_depth, ACT[node])
        for n in reversed(path):  # backup: each node's G includes the rewards of the edges below it
            N[n] += 1
            Wsum[n] += g
            g += REWARD[n]

    best, best_nodes, node = [(X[0], Y[0])], [], 0
    while children[node] and not TERM[node]:
        node = max(children[node], key=lambda c: (N[c], REWARD[c] + Wsum[c] / N[c]))  # visits, then value
        best.append((X[node], Y[node]))
        best_nodes.append(node)
    return {"best_path": best, "best_actions": [ACT[n] for n in best_nodes if TERM[n] != 1],
            "best_term": TERM[node], "num_nodes": len(X)}


def pick_waypoint(tree, lookahead, always=False) -> Optional[np.ndarray]:
    """Point on the tree's best path about `lookahead` px ahead (the path's end if it is shorter).
    Without `always` only used when the path reaches the goal."""
    if tree["best_term"] != 2 and not always:
        return None
    path = np.array(tree["best_path"], dtype=np.float64)
    if tree["best_term"] == 1 and len(path) > 2:
        path = path[:-1]  # a path that ended in a collision: drop the blocked node
    if len(path) < 2:
        return None
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    i = int(np.searchsorted(arc, lookahead))
    return path[min(i, len(path) - 1)]


def prior_angles(tree, action_steps, horizon) -> Optional[np.ndarray]:
    """The best path's headings on MPPI's per-step grid, padded with the last heading."""
    acts = tree["best_actions"]
    if not acts:
        return None
    seq = [HEADINGS[a] for a in acts for _ in range(max(1, int(action_steps)))]
    seq += [seq[-1]] * max(0, horizon - len(seq))
    return np.array(seq[:horizon], dtype=np.float64)
