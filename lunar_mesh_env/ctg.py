"""Exact cost-to-go navigation: a shared objective for A* and MPC.

Objective, in packets: every step of travel costs `c` (the packet value of one step of
time, i.e. the goals-vs-packets trade-off) plus the rover's own packets lost that step.
In rate mode a rover makes GEN = 20 packets/step and an r-Mbps uplink carries 2r packets
per step, so at steady state the loss at x is max(0, GEN - cap(x)) (cap = uplink packets/
step to the BS). Packets live TTL steps, so a rover out of coverage keeps a backlog that a
later strong uplink can still clear -- the steady-state field misses that, rollouts don't.

  * CtgField: per-episode uplink capacity field + J_goal(x) = min over 8-connected pixel
    paths to the goal disc of sum (len/step_px) * (c + loss(next)) + incline penalty, by
    one backward Dijkstra per goal (scipy, ~0.1 s). Same feasibility rule as A*.
  * make_astar_ctg_action_fn: follows the J-optimal path (the "fair A*" baseline: A* with
    the same cost the MPC uses).
  * make_mpc_ctg_action_fn: MPPI whose rollouts simulate the rover's own packet backlog
    (ages 0..TTL, oldest delivered first) on the uplink field and end in J -- so it can
    only beat the J path by exploiting the backlog/TTL dynamics the static field ignores.
    Sample 0 is always the J-descent path, so it starts from the A* answer.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .mpc_planner import _angle_to_action, _action_to_direction
from .value_fn import throughput_mbps as _table_mbps


def _rate_mbps(env, rss):
    """value_fn's 5.8 GHz table plus the radio model's optional low-rate tier (set_low_rate),
    so planner capacities match what the env actually delivers."""
    tp = _table_mbps(rss)
    rm = getattr(env, "radio_model", None)
    lr = float(getattr(rm, "low_rate_mbps", 0.0) or 0.0)
    if lr:
        rss = np.asarray(rss, np.float64)
        tp = np.where((tp == 0) & (rss >= float(rm.low_rate_min_dbm)), lr, tp)
    return tp

_NBRS = [(0, 1), (0, -1), (-1, 0), (1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def _env_consts(env):
    from .marl_env import PACKET_SIZE_BITS
    gen = int(env.TELEMETRY_RATE_MBPS * env.STEP_LENGTH * 1e6 / PACKET_SIZE_BITS)
    pkts_per_mbps = env.STEP_LENGTH * 1e6 / PACKET_SIZE_BITS
    return gen, pkts_per_mbps, int(env.PACKET_TTL), float(env.MAX_DIST_PER_STEP), \
        float(env.MAX_DIST_PER_STEP * 4.0)


class CtgField:
    """Uplink capacity + per-goal cost-to-go fields for one episode (map + BS fixed)."""

    def __init__(self, env, c):
        self.c = float(c)
        self.gen, ppm, self.ttl, self.step_px, self.goal_r = _env_consts(env)
        self.ppm = ppm
        rssi = env._compute_bs_radio_map_uplink()                     # [y, x], TX at the pixel
        tp = np.where(rssi > env.MIN_DBM_THRESHOLD, _rate_mbps(env, rssi), 0.0)
        self.cap = np.floor(tp * ppm + 1e-9)                          # packets/step to the BS
        self.loss = np.maximum(0.0, self.gen - self.cap)
        hm = np.asarray(env.heightmap, np.float64)
        self.h, self.w = hm.shape
        self.max_incline = float(env.MAX_INCLINE_PER_STEP)
        self._graph_T = self._build(hm)
        self._cache = {}

    def _build(self, hm):
        h, w = hm.shape
        idx = np.arange(h * w).reshape(h, w)
        rows, cols, wts = [], [], []
        for dx, dy in _NBRS:
            ys0, ys1 = max(0, -dy), h - max(0, dy)
            xs0, xs1 = max(0, -dx), w - max(0, dx)
            u = idx[ys0:ys1, xs0:xs1]
            v = idx[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
            dh = hm[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] - hm[ys0:ys1, xs0:xs1]
            ok = dh <= self.max_incline                                # A*'s uphill limit
            L = np.hypot(dx, dy)
            loss_v = self.loss[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
            # steps spent on the edge * (time + packets lost) + A*'s incline penalty in steps
            cost = (L / self.step_px) * (self.c + loss_v) + self.c * np.maximum(0, 2 * dh) / self.step_px
            rows.append(v[ok]); cols.append(u[ok]); wts.append(cost[ok])   # transposed: v -> u
        n = h * w
        return csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n))

    def field(self, goal):
        """(J (h, w), nxt (h*w,) next pixel toward the goal disc, -1 at sources/unreachable)."""
        key = (int(round(goal[0])), int(round(goal[1])))
        if key not in self._cache:
            gx, gy = key
            ys, xs = np.mgrid[0:self.h, 0:self.w]
            src = np.flatnonzero(np.hypot(xs - gx, ys - gy) < self.goal_r)
            J, pred, _ = dijkstra(self._graph_T, directed=True, indices=src, min_only=True,
                                  return_predecessors=True)
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = (J.reshape(self.h, self.w), pred)
        return self._cache[key]

    def path(self, start, goal, max_len=None):
        """Pixel path [(x, y), ...] from start following the J-optimal next pixels."""
        J, nxt = self.field(goal)
        x, y = int(np.clip(round(start[0]), 0, self.w - 1)), int(np.clip(round(start[1]), 0, self.h - 1))
        p, out = y * self.w + x, []
        for _ in range(max_len or self.h * self.w):
            out.append((p % self.w, p // self.w))
            q = nxt[p]
            if q < 0:
                break
            p = q
        return out

    def J_at(self, xy, goal, inf_cost=1e4):
        J, _ = self.field(goal)
        xi = np.clip(np.round(xy[..., 0]).astype(int), 0, self.w - 1)
        yi = np.clip(np.round(xy[..., 1]).astype(int), 0, self.h - 1)
        v = J[yi, xi]
        return np.where(np.isfinite(v), v, inf_cost)

    def cap_at(self, xy):
        xi = np.clip(np.round(xy[..., 0]).astype(int), 0, self.w - 1)
        yi = np.clip(np.round(xy[..., 1]).astype(int), 0, self.h - 1)
        return self.cap[yi, xi]


class FineField:
    """Cost-to-go over the env's own moves on a res-px grid of positions (default 0.5 px).

    Node = position snapped to the grid; edge = one env move (4 px, 0.707 diagonals, clipped,
    env-exact incline check on int-truncated coordinates), cost = c + steady-state loss at the
    pre-move position (comm happens before movement). Backward Dijkstra from the goal disc.
    Unlike the 1 px CtgField graph, this matches what the rover can actually execute."""

    def __init__(self, env, f, res=0.5):
        self.f, self.res = f, float(res)
        hm = np.asarray(env.heightmap, np.float64)
        H, W = hm.shape
        self.nx, self.ny = int(round((W - 1) / res)) + 1, int(round((H - 1) / res)) + 1
        n = self.nx * self.ny
        ys, xs = np.divmod(np.arange(n), self.nx)
        px, py = xs * res, ys * res
        inc, step = float(env.MAX_INCLINE_PER_STEP), float(env.MAX_DIST_PER_STEP)
        h0 = hm[py.astype(int), px.astype(int)]
        cost_u = f.c + f.loss[np.clip(np.round(py).astype(int), 0, H - 1), np.clip(np.round(px).astype(int), 0, W - 1)]
        rows, cols, wts = [], [], []
        for dx, dy in _ENV_MOVES.values():
            sc = step / np.sqrt(dx ** 2 + dy ** 2)
            ex = np.clip(px + dx * sc, 0, W - 1); ey = np.clip(py + dy * sc, 0, H - 1)
            ok = ((ex != px) | (ey != py)) & (hm[ey.astype(int), ex.astype(int)] - h0 <= inc)
            v = self.node(ex, ey)
            u = np.arange(n)
            rows.append(v[ok]); cols.append(u[ok]); wts.append(cost_u[ok])   # transposed v -> u
        self.G_T = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.px, self.py = px, py
        self._cache = {}

    def node(self, x, y):
        xi = np.clip(np.round(np.asarray(x) / self.res).astype(int), 0, self.nx - 1)
        yi = np.clip(np.round(np.asarray(y) / self.res).astype(int), 0, self.ny - 1)
        return yi * self.nx + xi

    def J(self, goal):
        key = (round(goal[0], 3), round(goal[1], 3))
        if key not in self._cache:
            src = np.flatnonzero(np.hypot(self.px - goal[0], self.py - goal[1]) < self.f.goal_r)
            J = dijkstra(self.G_T, directed=True, indices=src, min_only=True)
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = J
        return self._cache[key]

    def J_at(self, xy, goal, inf_cost=1e5):
        v = self.J(goal)[self.node(xy[..., 0], xy[..., 1])]
        return np.where(np.isfinite(v), v, inf_cost)


_FIELD_CACHE = {}   # (heightmap path, BS x, BS y, c, dBm threshold) -> CtgField; see _EpisodeFields


class _EpisodeFields:
    """One CtgField per episode, rebuilt when sim_time goes backwards (new episode).
    The field depends only on the map, the BS position, c and the dBm threshold, so it is
    cached per process on that key: DQN training revisits the same few (map, layout) pairs
    every episode, and a build costs ~45 s. Goal fields are dropped on reuse (memory)."""

    def __init__(self, c):
        self.c, self.f, self.t = c, None, None

    def get(self, env):
        if self.f is None or self.t is None or env.sim_time < self.t:
            bs = env.base_station
            key = (getattr(env, "hm_path", None), float(bs.x), float(bs.y), float(self.c),
                   float(env.MIN_DBM_THRESHOLD))
            f = _FIELD_CACHE.get(key) if key[0] is not None else None
            if f is None:
                f = CtgField(env, self.c)
                if key[0] is not None:
                    if len(_FIELD_CACHE) >= 24:   # 3 maps x 8 layout seeds per env runner, ~8 MB each
                        _FIELD_CACHE.pop(next(iter(_FIELD_CACHE)))
                    _FIELD_CACHE[key] = f
            else:
                f._cache.clear()
            self.f = f
        self.t = env.sim_time
        return self.f


def make_astar_ctg_action_fn(c):
    """A* with the cost-to-go objective: the rover follows the J-optimal pixel path."""
    ep, prev_goals = _EpisodeFields(c), {}

    def action_fn(env, aid):
        f = ep.get(env)
        agent = env.agent_map[aid]
        goal = (agent.goal_x, agent.goal_y)
        if prev_goals.get(aid) != goal or not agent.nav_path:
            agent.nav_path = f.path((agent.x, agent.y), goal)
            prev_goals[aid] = goal
        move = env.heuristic_move_action(aid)
        return [move] + [0] * (len(env.possible_agents) + 1)

    return action_fn


def _own_backlog(env, agent, ttl):
    """Counts of the rover's own undelivered packets by age = sim_time - gen_step, 0..ttl+1
    (age ttl+1 expires at the start of the coming step)."""
    q = np.zeros(ttl + 2)
    got, me = env.base_station.packets_received, agent.payload_manager.id
    for p in agent.payload_manager.buffer:
        if p.source == me and p.packet_id not in got:
            a = env.sim_time - p.gen_step
            if 0 <= a <= ttl + 1:
                q[a] += 1
    return q


class CtgMPPI:
    """MPPI on the cost-to-go objective. Cost per sample, in packets:
        sum_k [ c + packets of own traffic lost/undelivered this step ]  (until the goal disc)
        + J(final position)
    The backlog simulation mirrors the env step: expire (age > TTL), generate GEN at age 0,
    deliver up to cap(x_k) oldest-first at the pre-move position x_k."""

    def __init__(self, env, horizon=8, num_samples=128, temperature=5.0, noise_sigma=0.6,
                 w_backlog=1.0, greedy=False, steady=False, lat=False, dev_margin=1.0, seed=None):
        self.w_backlog = float(w_backlog)
        self.greedy = bool(greedy)   # ablation: execute the J-descent move only (no rollouts)
        # Ablation: score rollouts with the steady-state per-pixel loss max(0, gen - cap) (the
        # field J is built from) instead of simulating the TTL backlog queue; no backlog term.
        self.steady = bool(steady)
        # lat: sample 0 = descent of the fine lattice cost-to-go (FineField: exact env moves,
        # steady-state cost) and terminal = that field, so MPC only leaves the steady-state
        # optimum where the backlog rollouts say it pays (by more than dev_margin packets).
        self.lat = bool(lat)
        self.dev_margin = float(dev_margin)
        self.stats = {"replans": 0, "steps": 0}
        self.H, self.N, self.T, self.sigma = int(horizon), int(num_samples), float(temperature), float(noise_sigma)
        self.rng = np.random.default_rng(seed)
        self.hm = np.asarray(env.heightmap, np.float64)
        self.step_px = float(env.MAX_DIST_PER_STEP)
        self.max_incline = float(env.MAX_INCLINE_PER_STEP)
        self.W, self.Hh = float(env.width), float(env.height)
        self.nominal, self._goal = None, None

    # The env's 8 moves, indexed by heading k*pi/4 (k=0 E, 1 NE, 2 N, ... 7 SE), scaled exactly
    # as _handle_movement_step does (diagonals use 0.707 components).
    _DIRS = np.array([(1, 0), (0.707, 0.707), (0, 1), (-0.707, 0.707),
                      (-1, 0), (-0.707, -0.707), (0, -1), (0.707, -0.707)], float)

    def _step(self, p, k):
        """Env-exact move of positions p (N, 2) along heading indices k (N,): (new p, ok)."""
        d = self._DIRS[k]
        d = d * (self.step_px / np.hypot(d[:, 0], d[:, 1]))[:, None]
        nx = np.clip(p[:, 0] + d[:, 0], 0, self.W - 1)
        ny = np.clip(p[:, 1] + d[:, 1], 0, self.Hh - 1)
        moved = (nx != p[:, 0]) | (ny != p[:, 1])                     # edge no-op = blocked
        ok = moved & (self.hm[ny.astype(int), nx.astype(int)] - self.hm[p[:, 1].astype(int), p[:, 0].astype(int)]
                      <= self.max_incline)
        return np.where(ok[:, None], np.stack([nx, ny], 1), p), ok

    def _descent_angles(self, f, start, goal):
        """Sample 0: greedy cost-to-go descent over env-valid moves (no immediate reversal)."""
        p, prev, out = np.array([start], float), None, []
        for _ in range(self.H):
            ks = np.arange(8)
            nxt, ok = self._step(np.repeat(p, 8, 0), ks)
            j = np.where(ok, f.J_at(nxt, goal), np.inf)
            if prev is not None:
                j[(prev + 4) % 8] = np.inf
            k = int(np.argmin(j)) if np.isfinite(j).any() else (prev if prev is not None else 0)
            out.append(k * np.pi / 4)
            p, prev = nxt[k:k + 1] if np.isfinite(j[k]) else p, k
        return np.array(out)

    def _rollout(self, start, angles, goal, goal_r):
        """Headings snap to the env's 8 moves (what plan() executes), env-exact validity."""
        N, H = angles.shape
        ks = np.round(angles / (np.pi / 4)).astype(int) % 8
        pos = np.zeros((N, H + 1, 2)); pos[:, 0] = start
        valid = np.ones((N, H), bool)
        arrived = np.zeros((N, H + 1), bool)
        arrived[:, 0] = np.hypot(*(start - goal)) < goal_r
        for k in range(H):
            nxt, ok = self._step(pos[:, k], ks[:, k])
            valid[:, k] = ok | arrived[:, k]
            pos[:, k + 1] = np.where(arrived[:, k][:, None], pos[:, k], nxt)
            arrived[:, k + 1] = arrived[:, k] | (np.hypot(pos[:, k + 1, 0] - goal[0], pos[:, k + 1, 1] - goal[1]) < goal_r)
        return pos, valid, arrived


    def _fine(self, env, f):
        if getattr(f, "fine", None) is None:
            f.fine = FineField(env, f)
        return f.fine

    def _bellman_angles(self, ff, f, start, goal):
        """Sample 0 (lat mode): follow the fine lattice cost-to-go with exact env moves,
        picking argmin_k [c + loss(x) + Jfine(x + move_k)] (identical step cost for all k, so
        argmin Jfine(endpoint))."""
        p, out = np.array([start], float), []
        for _ in range(self.H):
            nxt, ok = self._step(np.repeat(p, 8, 0), np.arange(8))
            j = np.where(ok, ff.J_at(nxt, goal), np.inf)
            k = int(np.argmin(j))
            out.append(k * np.pi / 4)
            if np.isfinite(j[k]):
                p = nxt[k:k + 1]
        return np.array(out)

    def _terminal(self, f, p_end, goal):
        return self._ff.J_at(p_end, goal) if self.lat else f.J_at(p_end, goal)

    def _costs(self, f, pos, valid, arrived, goal, q0):
        N, H = valid.shape
        if self.steady:
            cost = np.zeros(N)
            for k in range(H):
                loss = np.maximum(0.0, f.gen - f.cap_at(pos[:, k]).astype(float))
                cost += np.where(~arrived[:, k], f.c + loss, 0.0) + np.where(valid[:, k], 0.0, 1000.0)
            return cost + np.where(arrived[:, -1], 0.0, self._terminal(f, pos[:, -1], goal))
        q = np.repeat(q0[None], N, 0)                                 # (N, ttl+2) by age
        cost = np.zeros(N)
        for k in range(H):
            live = ~arrived[:, k]
            lost = q[:, -1].copy(); q[:, -1] = 0                       # age > TTL: expired
            q[:, 0] += f.gen                                          # this step's packets
            cap = f.cap_at(pos[:, k]).astype(float)                   # pre-move position
            for a in range(q.shape[1] - 1, -1, -1):                    # oldest first
                d = np.minimum(q[:, a], cap); q[:, a] -= d; cap -= d
            cost += np.where(live, f.c + lost, 0.0) + np.where(valid[:, k], 0.0, 1000.0)
            q = np.concatenate([np.zeros((N, 1)), q[:, :-1]], 1)       # age by one step
        # Terminal: J (steady-state travel to the goal) + the backlog left at the horizon that
        # the final position cannot clear on top of new traffic (counted as lost, x w_backlog).
        spare = np.maximum(0.0, f.cap_at(pos[:, -1]) - f.gen)
        left = np.maximum(0.0, q.sum(1) - spare)
        cost += np.where(arrived[:, -1], 0.0, self._terminal(f, pos[:, -1], goal) + self.w_backlog * left)
        return cost

    def plan(self, env, f, agent):
        start = np.array([agent.x, agent.y], float)
        goal = np.array([agent.goal_x, agent.goal_y], float)
        if np.hypot(*(start - goal)) < f.goal_r:
            return 0
        g = (agent.goal_x, agent.goal_y)
        self.stats["steps"] += 1
        if self.lat:
            self._ff = self._fine(env, f)
            desc = self._bellman_angles(self._ff, f, tuple(start), g)
        else:
            desc = self._descent_angles(f, tuple(start), g)
        if self.greedy:
            return _angle_to_action(desc[0])
        if self.nominal is None or self._goal != g:
            self.nominal, self._goal = desc.copy(), g
        angles = self.nominal[None] + self.rng.standard_normal((self.N, self.H)) * self.sigma
        angles[0] = desc
        angles[1] = self.nominal
        pos, valid, arrived = self._rollout(start, angles, goal, f.goal_r)
        q0 = _own_backlog(env, agent, f.ttl)
        costs = self._costs(f, pos, valid, arrived, goal, q0)
        w = np.exp(-(costs - costs.min()) / self.T); w /= w.sum()
        # Circular mean of headings (angles near +-pi must not average to 0).
        self.nominal = np.arctan2((w[:, None] * np.sin(angles)).sum(0), (w[:, None] * np.cos(angles)).sum(0))
        self.last = {"positions": pos, "costs": costs, "weights": w}
        # Execute the first move with the most sample weight (rollouts are discrete, so a
        # snapped average heading could be a move no good sample took).
        k0 = np.round(angles[:, 0] / (np.pi / 4)).astype(int) % 8
        action = _angle_to_action(int(np.argmax(np.bincount(k0, weights=w, minlength=8))) * np.pi / 4)
        if self.lat:
            # Lattice mode: sample 0 is the steady-state optimum, so only leave it for a sample
            # that is strictly cheaper under the backlog model (equal-cost alternatives would
            # otherwise pull the rover off it through the vote).
            b = int(np.argmin(costs))
            b = 0 if costs[0] <= costs[b] + self.dev_margin else b
            action = _angle_to_action(k0[b] * np.pi / 4)
        if not env._is_move_valid(agent, action):
            # MPPI's average heading can land on a blocked direction: take the env-valid move
            # whose endpoint has the lowest cost-to-go (idle only if every move is blocked).
            best, action = np.inf, 0
            for a in range(1, 9):
                if env._is_move_valid(agent, a):
                    dx, dy = _action_to_direction(a)
                    n = np.hypot(dx, dy)
                    end = start + self.step_px * np.array([dx, dy]) / n
                    j = float(f.J_at(end, g))
                    if j < best:
                        best, action = j, a
        self.nominal = np.append(self.nominal[1:], self.nominal[-1])
        if self.lat:
            self.stats["dev"] = self.stats.get("dev", 0) + int(k0[b] != k0[0])
        return action


def make_mpc_ctg_action_fn(cfg):
    """cfg: c (required), horizon, num_samples, temperature, noise_sigma, w_backlog."""
    cfg = dict(cfg)
    ep = _EpisodeFields(cfg.pop("c"))
    planners, last_t = {}, {}

    def action_fn(env, aid):
        f = ep.get(env)
        agent = env.agent_map[aid]
        if aid not in planners or env.sim_time <= last_t[aid]:
            planners[aid] = CtgMPPI(env, seed=env.seed + env.possible_agents.index(aid), **cfg)
        last_t[aid] = env.sim_time
        # Fallback path for blocked moves (heuristic_move_action follows nav_path).
        g = (agent.goal_x, agent.goal_y)
        if getattr(agent, "_ctg_goal", None) != g:
            agent.nav_path, agent._ctg_goal = f.path((agent.x, agent.y), g), g
        move = planners[aid].plan(env, f, agent)
        return [move] + [0] * (len(env.possible_agents) + 1)

    return action_fn


# ---------------------------------------------------------------------------------------------
# Lattice A*: exact search over the env's own 4 px moves (fair A* for the steady-state MPC).
# ---------------------------------------------------------------------------------------------
_ENV_MOVES = {1: (0, 1), 2: (0, -1), 3: (-1, 0), 4: (1, 0),
              5: (0.707, 0.707), 6: (-0.707, 0.707), 7: (0.707, -0.707), 8: (-0.707, -0.707)}


def lattice_plan(env, f, start, goal, key_res=0.5, max_expand=2_000_000, noradio=False):
    """Min-cost action sequence from start to the goal disc using env-exact moves.

    Step cost = c + max(0, gen - cap(pre-move position)) — the same per-step cost as the
    steady-state MPC rollouts (comm happens before movement), with invalid moves excluded
    exactly as the env rejects them. Heuristic c * max(0, dist - goal_r) / step_px is
    admissible (every step costs >= c and moves <= step_px). States are merged on a key_res
    grid of the float position. Returns (actions, positions) or (None, None)."""
    import heapq
    W, H = int(env.width), int(env.height)
    hm = np.asarray(env.heightmap, np.float64)
    inc, step = float(env.MAX_INCLINE_PER_STEP), float(env.MAX_DIST_PER_STEP)
    moves = []
    for a, (dx, dy) in _ENV_MOVES.items():
        s = step / np.sqrt(dx ** 2 + dy ** 2)
        moves.append((a, dx * s, dy * s))
    loss = np.maximum(0.0, f.gen - f.cap.astype(float))
    if noradio:   # ablation: no radio-map term, every move costs c -> fewest-moves (shortest) path
        loss = np.zeros_like(loss)
    gx, gy = goal

    def h(x, y):
        return f.c * max(0.0, np.hypot(x - gx, y - gy) - f.goal_r) / step

    def key(x, y):
        return (int(round(x / key_res)), int(round(y / key_res)))

    def lossat(x, y):
        return loss[min(max(int(round(y)), 0), H - 1), min(max(int(round(x)), 0), W - 1)]

    sx, sy = float(start[0]), float(start[1])
    k0 = key(sx, sy)
    g = {k0: 0.0}
    parent = {k0: (None, 0, sx, sy)}
    heap = [(h(sx, sy), 0.0, sx, sy, k0)]
    n = 0
    while heap:
        _, gc, x, y, k = heapq.heappop(heap)
        if gc > g[k] + 1e-9:
            continue
        if np.hypot(x - gx, y - gy) < f.goal_r:
            acts, pos = [], []
            while parent[k][0] is not None:
                pk, a, px, py = parent[k]
                acts.append(a); pos.append((px, py)); k = pk
            return acts[::-1], pos[::-1]
        n += 1
        if n > max_expand:
            break
        c_step = f.c + lossat(x, y)
        hy, hx = int(y), int(x)
        for a, mx, my in moves:
            nx = min(max(x + mx, 0.0), W - 1.0)
            ny = min(max(y + my, 0.0), H - 1.0)
            if (nx == x and ny == y) or hm[int(ny), int(nx)] - hm[hy, hx] > inc:
                continue
            nk = key(nx, ny)
            ng = gc + c_step
            if ng < g.get(nk, np.inf) - 1e-9:
                g[nk] = ng
                parent[nk] = (k, a, nx, ny)
                heapq.heappush(heap, (ng + h(nx, ny), ng, nx, ny, nk))
    return None, None


def make_astar_lattice_action_fn(c, noradio=False):
    """Rover executes the lattice-A* action sequence; replans on goal change or drift.
    noradio=True drops the radio-map loss term (plain A* on the motion lattice)."""
    ep, plans = _EpisodeFields(c), {}

    def action_fn(env, aid):
        f = ep.get(env)
        agent = env.agent_map[aid]
        goal = (agent.goal_x, agent.goal_y)
        pl = plans.get(aid)
        if (pl is None or pl["goal"] != goal or not pl["acts"]
                or np.hypot(agent.x - pl["exp"][0], agent.y - pl["exp"][1]) > 1e-6):
            acts, pos = lattice_plan(env, f, (agent.x, agent.y), goal, noradio=noradio)
            if acts is None:   # unreachable on the lattice: fall back to the pixel J path
                agent.nav_path = f.path((agent.x, agent.y), goal)
            pl = {"goal": goal, "acts": list(acts or []), "pos": list(pos or []),
                  "exp": (agent.x, agent.y), "fails": 0}
            plans[aid] = pl
        if pl["acts"] and env._is_move_valid(agent, pl["acts"][0]):
            move = pl["acts"].pop(0)
            pl["exp"] = pl["pos"].pop(0)
        else:
            pl["acts"] = []
            move = env.heuristic_move_action(aid) if agent.nav_path else 0
        return [move] + [0] * (len(env.possible_agents) + 1)

    action_fn.plans = plans
    return action_fn


def make_astar_lattice_lp_action_fn(c, k, airtime=False, cap_model="map"):
    """Lattice A* navigation + receding-horizon LP routing (lp_router.LPRouter, env routing
    "lp"). Future positions for the LP window come from every rover's lattice plan: at routing
    time (inside env.step, after all actions were chosen) plans[aid]["exp"] is the position
    after this step's move (layer t+1) and plans[aid]["pos"] the ones after it. Rovers past the
    end of their plan (goal reached, next goal unknown) are assumed to stay put."""
    from .lp_router import LPRouter
    inner = make_astar_lattice_action_fn(c)
    plans = inner.plans

    def predict(env, kk):
        out = np.zeros((kk, len(env.possible_agents), 2))
        for n, aid in enumerate(env.possible_agents):
            a = env.agent_map[aid]
            pl = plans.get(aid)
            seq = [pl["exp"]] + list(pl["pos"]) if pl else []
            last = (a.x, a.y)
            for L in range(kk):
                if L < len(seq):
                    last = seq[L]
                out[L, n] = last
        return out

    def action_fn(env, aid):
        if getattr(env, "lp_router", None) is None or getattr(env.lp_router, "_owner", None) is not action_fn:
            env.lp_router = LPRouter(k, predict=predict, airtime=airtime, cap_model=cap_model)
            env.lp_router._owner = action_fn
        return inner(env, aid)

    action_fn.plans = plans
    return action_fn


# ---------------------------------------------------------------------------------------------
# Plan-anchored MPC: lattice-A* plan + backlog-aware dwell/excursion candidates.
# ---------------------------------------------------------------------------------------------
_REV = {1: 2, 2: 1, 3: 4, 4: 3, 5: 8, 8: 5, 6: 7, 7: 6}


class PlanMPC:
    """Every candidate is the lattice-A* plan with at most one inserted primitive:
        dwell k steps (k = 1..max_dwell), or an out-and-back excursion of m straight steps in
        one of the 8 directions and m steps back (m = 1..max_exc),
    inserted at any step j < horizon. All candidates end exactly on a plan point, so the
    terminal cost (remaining steady-state plan cost R) is exact and comparable; the horizon
    is scored with the simulated own-traffic backlog (same model as CtgMPPI._costs). The
    rover only leaves the plan when that is cheaper by more than dev_margin packets."""

    def __init__(self, env, horizon=10, max_dwell=3, max_exc=3, w_backlog=1.0, dev_margin=1.0,
                 steady=False, mesh=0):
        # mesh: 0 = own uplink only; 1 = also offload own packets through peers (predicted
        # from their shared plans) at min(link packets, peer's spare uplink), summed over
        # peers (epidemic-like); 2 = only the single best peer (relay_connected-like).
        self.mesh = int(mesh)
        rm = env.radio_model
        self._maps, self._cal = rm.maps, float(rm.calibration_offset_db)
        self._min_dbm = float(env.MIN_DBM_THRESHOLD)
        self._env = env
        self.H, self.max_dwell, self.max_exc = int(horizon), int(max_dwell), int(max_exc)
        self.w_backlog, self.dev_margin, self.steady = float(w_backlog), float(dev_margin), bool(steady)
        self.hm = np.asarray(env.heightmap, np.float64)
        self.inc, self.W, self.Hh = float(env.MAX_INCLINE_PER_STEP), int(env.width), int(env.height)
        self.vec = {0: (0.0, 0.0)}
        for a, (dx, dy) in _ENV_MOVES.items():
            sc = float(env.MAX_DIST_PER_STEP) / np.sqrt(dx ** 2 + dy ** 2)
            self.vec[a] = (dx * sc, dy * sc)
        self.plan, self.commit = None, []
        self.peers = None                               # (n_peers, >= H+1, 2) predicted
        self.stats = {"replans": 0, "dev": 0, "steps": 0}

    def predict(self, agent, H):
        """This rover's own predicted pre-move positions for the next H+1 steps (shared with
        peers): committed primitive moves, then the plan; hold position when unknown."""
        p = np.array([agent.x, agent.y], float)
        out = [p.copy()]
        for a in self.commit:
            nx = np.clip(p[0] + self.vec[a][0], 0, self.W - 1); ny = np.clip(p[1] + self.vec[a][1], 0, self.Hh - 1)
            p = np.array([nx, ny]); out.append(p.copy())
        pl = self.plan
        if pl is not None and pl["goal"] == (agent.goal_x, agent.goal_y) and \
                pl["i"] < len(pl["P"]) and np.hypot(*(pl["P"][pl["i"]] - p)) < 1e-6:
            out.extend(pl["P"][pl["i"] + 1:])
        out = out[:H + 1]
        out += [out[-1]] * (H + 1 - len(out))
        return np.array(out)

    def _relay(self, f, p, k):
        """Packets/step this rover (positions p (N, 2)) can offload via peers at step k."""
        if self.peers is None or not len(self.peers):
            return 0.0
        tx = np.clip(np.round(p[:, 0]).astype(int), 0, self.W - 1)
        ty = np.clip(np.round(p[:, 1]).astype(int), 0, self.Hh - 1)
        out = np.zeros(len(p))
        for traj in self.peers:
            q = traj[min(k, len(traj) - 1)]
            spare = max(0.0, float(f.cap_at(q)) - f.gen)
            if spare <= 0:
                continue
            rx = int(np.clip(round(q[0]), 0, self.W - 1)); ry = int(np.clip(round(q[1]), 0, self.Hh - 1))
            rss = np.asarray(self._maps[ty, tx, ry, rx], np.float64) + self._cal
            tp = np.where(rss > self._min_dbm, _rate_mbps(self._env, rss), 0.0)
            r = np.minimum(np.floor(tp * f.ppm + 1e-9), spare)
            out = out + r if self.mesh == 1 else np.maximum(out, r)
        return out

    def _replan(self, env, f, start, g):
        acts, pos = lattice_plan(env, f, start, g)
        self.stats["replans"] += 1
        if acts is None:
            self.plan = None
            return
        P = np.array([start] + list(pos), float)
        sc = f.c + np.maximum(0.0, f.gen - f.cap_at(P[:-1]).astype(float))
        R = np.concatenate([np.cumsum(sc[::-1])[::-1], [0.0]])
        self.plan = {"goal": g, "P": P, "R": R, "acts": list(acts), "i": 0}

    def _candidates(self, base):
        H = self.H
        cands = [(list(base[:H]), 0, False)]           # (actions, prim length, starts now)
        prims = [[0] * k for k in range(1, self.max_dwell + 1)]
        for a in range(1, 9):
            for m in range(1, self.max_exc + 1):
                prims.append([a] * m + [_REV[a]] * m)
        for j in range(min(H, len(base))):
            for pr in prims:
                seq = (list(base[:j]) + pr + list(base[j:]))[:H]
                if len(seq) < j + len(pr):
                    continue                            # primitive must complete in the horizon
                cands.append((seq, len(pr), j == 0))
        return cands

    def _score(self, f, start, goal, cands, q0, i):
        N, H = len(cands), self.H
        L = max(len(c[0]) for c in cands)
        A = np.zeros((N, L), int)
        nact = np.zeros(N, int)
        for n, (seq, _, _) in enumerate(cands):
            A[n, :len(seq)] = seq; nact[n] = len(seq)
        V = np.array([self.vec[a] for a in range(9)])
        p = np.repeat(np.asarray(start, float)[None], N, 0)
        arrived = np.hypot(*(p - goal).T) < f.goal_r
        ok_all = np.ones(N, bool)
        q = np.repeat(q0[None].astype(float), N, 0)
        cost = np.zeros(N)
        for k in range(L):
            live = ~arrived & (k < nact)
            if not self.steady:
                lost = q[:, -1].copy(); q[:, -1] = 0
                q[:, 0] += f.gen
                cap = f.cap_at(p).astype(float)
                if self.mesh:
                    cap = cap + self._relay(f, p, k)
                for a in range(q.shape[1] - 1, -1, -1):
                    d = np.minimum(q[:, a], cap); q[:, a] -= d; cap -= d
                q = np.concatenate([np.zeros((N, 1)), q[:, :-1]], 1)
                cost += np.where(live, f.c + lost, 0.0)
            else:
                cost += np.where(live, f.c + np.maximum(0.0, f.gen - f.cap_at(p).astype(float)), 0.0)
            a = A[:, k]
            mv = live & (a > 0)
            nx = np.clip(p[:, 0] + V[a, 0], 0, self.W - 1); ny = np.clip(p[:, 1] + V[a, 1], 0, self.Hh - 1)
            ok = ((nx != p[:, 0]) | (ny != p[:, 1])) & (
                self.hm[ny.astype(int), nx.astype(int)] - self.hm[p[:, 1].astype(int), p[:, 0].astype(int)] <= self.inc)
            ok_all &= ~mv | ok
            p = np.where((mv & ok)[:, None], np.stack([nx, ny], 1), p)
            arrived = arrived | (np.hypot(*(p - goal).T) < f.goal_r)
        # Plan steps advanced = actions minus primitive length; end must be that plan point.
        adv = np.array([nact[n] - c[1] for n, c in enumerate(cands)])
        P, R = self.plan["P"], self.plan["R"]
        idx = np.minimum(i + adv, len(R) - 1)
        on = np.hypot(*(p - P[idx]).T) < 1e-6
        spare = np.maximum(0.0, f.cap_at(p) + (self._relay(f, p, L) if self.mesh else 0.0) - f.gen)
        left = 0.0 if self.steady else np.maximum(0.0, q.sum(1) - spare)
        cost += np.where(arrived, 0.0, R[idx] + self.w_backlog * left)
        cost += np.where(ok_all & (on | arrived), 0.0, 1e6)
        return cost

    def act(self, env, f, agent, aid):
        self.stats["steps"] += 1
        start = (float(agent.x), float(agent.y))
        g = (agent.goal_x, agent.goal_y)
        goal = np.array(g, float)
        if np.hypot(start[0] - g[0], start[1] - g[1]) < f.goal_r:
            self.commit = []
            return 0
        if self.commit:
            a = self.commit.pop(0)
            if a == 0 or env._is_move_valid(agent, a):
                return a
            self.commit = []
        pl = self.plan
        if (pl is None or pl["goal"] != g or pl["i"] >= len(pl["acts"])
                or np.hypot(*(pl["P"][pl["i"]] - np.array(start))) > 1e-6):
            self._replan(env, f, start, g)
            pl = self.plan
            if pl is None:
                return env.heuristic_move_action(aid) if agent.nav_path else 0
        i = pl["i"]
        cands = self._candidates(pl["acts"][i:])
        costs = self._score(f, start, goal, cands, _own_backlog(env, agent, f.ttl), i)
        b = int(np.argmin(costs))
        if costs[0] <= costs[b] + self.dev_margin or not cands[b][2]:
            pl["i"] += 1                                # follow the plan (deviation not now)
            return pl["acts"][i]
        seq, plen, _ = cands[b]
        self.stats["dev"] += 1
        self.commit = list(seq[1:plen])                 # finish the primitive, back on P[i]
        return seq[0]


def make_mpc_plan_action_fn(cfg):
    """cfg: c (required) + PlanMPC kwargs."""
    cfg = dict(cfg)
    ep = _EpisodeFields(cfg.pop("c"))
    planners, last_t, snap = {}, {}, {}

    def action_fn(env, aid):
        f = ep.get(env)
        agent = env.agent_map[aid]
        if aid not in planners or env.sim_time <= last_t[aid]:
            planners[aid] = PlanMPC(env, **cfg)
        last_t[aid] = env.sim_time
        g = (agent.goal_x, agent.goal_y)
        if getattr(agent, "_ctg_goal", None) != g:
            agent.nav_path, agent._ctg_goal = f.path((agent.x, agent.y), g), g
        me = planners[aid]
        if me.mesh:
            # Snapshot every rover's predicted path once per step, before any of them acts
            # this step, so all rovers see the same peer predictions.
            if snap.get("t") != env.sim_time:
                snap["t"], snap["first"] = env.sim_time, aid
                snap["pred"] = {o: (planners[o].predict(env.agent_map[o], me.H) if o in planners
                                    else np.repeat([[env.agent_map[o].x, env.agent_map[o].y]], me.H + 1, 0))
                                for o in env.agents if o not in env.scripted_agents}
            me.peers = np.array([v for o, v in snap["pred"].items() if o != aid]) if len(snap["pred"]) > 1 else None
        move = me.act(env, f, agent, aid)
        return [move] + [0] * (len(env.possible_agents) + 1)

    action_fn.planners = planners
    return action_fn


def make_astar_lattice_gnn_action_fn(c, ckpt=None, collect=None, beta=None, seed=0, fill_bs=False):
    """Lattice A* navigation + GNN-LSTM routing (gnn_router.GNNRouter, env routing "lp").
    ckpt: trained policy (None = run the LP itself, e.g. to collect labels). collect: directory to
    write per-episode (features, LP label) files. beta: probability of executing the LP's flows
    instead of the policy's each step (DAgger mixing; default 0 with a ckpt, 1 without)."""
    from .gnn_router import GNNRouter, load_policy
    inner = make_astar_lattice_action_fn(c)
    plans = inner.plans
    policy = (ckpt if ckpt in ("label", "labelcap") else load_policy(ckpt)) if ckpt else None
    b = (0.0 if policy is not None else 1.0) if beta is None else float(beta)
    count = [0]

    def predict(env, kk):
        out = np.zeros((kk, len(env.possible_agents), 2))
        for n, aid in enumerate(env.possible_agents):
            a = env.agent_map[aid]
            pl = plans.get(aid)
            seq = [pl["exp"]] + list(pl["pos"]) if pl else []
            last = (a.x, a.y)
            for L in range(kk):
                if L < len(seq):
                    last = seq[L]
                out[L, n] = last
        return out

    def action_fn(env, aid):
        if getattr(env, "lp_router", None) is None or getattr(env.lp_router, "_owner", None) is not action_fn:
            env.lp_router = GNNRouter(5, predict=predict, policy=policy, collect_dir=collect, beta=b, fill_bs=fill_bs,
                                      seed=hash((seed, getattr(env, "seed", 0), count[0])) % (2 ** 31))
            env.lp_router._owner = action_fn
            count[0] += 1
        return inner(env, aid)

    action_fn.plans = plans
    return action_fn
