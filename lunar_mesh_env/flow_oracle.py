"""
Offline routing oracle: max-flow over the time-expanded contact graph.

Given the trajectories an episode actually produced (every rover's position at the
start of every step), this computes the most unique packets ANY router could have
delivered to BS_0 from those positions: an upper bound on the routing side,
conditional on the trajectories. See docs/flow_oracle.md for the theory.

Scope, stated plainly: the joint optimum over trajectories AND routing is
intractable (mixed-integer, non-convex control over N rovers x T steps x 9 moves,
with link capacities that depend non-convexly on position through the radio maps,
plus the goal objective). This oracle bounds UB(routing | trajectories), which is
the tractable, defensible ceiling: comparing a method's unique_packets with the
oracle on its OWN trajectories separates routing quality (the ratio) from
navigation quality (the oracle value itself).

Time-expanded graph, one layer per env step t (positions at the start of step t,
which are the positions the env's neighbors / bs_connected and every datarate in
step t are computed from):
  - supply      source -> (t, i): packets rover i generated in step t
  - peer edge   (t, i) -> (t, j): exists if RSSI i->j OR j->i clears MIN_DBM_THRESHOLD
                (epidemic routing links a pair if either side lists the other);
                capacity = packets/step at max(rate_ij, rate_ji) (the env uses one
                direction's rate for both ways of a pair, so the max is safe)
  - uplink      (t, i) -> BS: RSSI i->BS clears the threshold; capacity at rate(i->BS)
  - holdover    (t, i) -> (t+1, i): uncapacitated (buffers ~10.7k packets never fill)
Unlimited hops within a layer (the env can relay A->B->BS inside one step).

Variants:
  nottl    single-commodity max-flow, TTL ignored. Exact, integral (scipy
           csgraph.maximum_flow), with the min cut extracted from the residual graph.
  fd       TTL enforced, full-duplex (every link at full rate at once, as epidemic
           routing does). Multi-commodity LP, one commodity per generation step g,
           alive in layers g..g+TTL (env: a packet generated at g survives the
           expiry check while sim_time - g <= TTL). LP relaxation >= integer optimum,
           so it is still a valid upper bound.
  airtime  fd + one radio per rover: sum over its outgoing links of flow/capacity
           <= 1 per step. Bounds single-radio routing (Lozano single-edge envs,
           astar_airtime*, scripted rules). NOT a bound for full epidemic routing.
  delay    (optional) second LP stage on fd: among max flows, minimise total
           generation-to-delivery delay (the min-cost-flow refinement).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

DEFAULT_MODES = ("nottl", "fd", "airtime")


# ---------------------------------------------------------------------------
# Trace: what an episode's trajectories look like to the oracle
# ---------------------------------------------------------------------------

@dataclass
class ContactTrace:
    positions: np.ndarray          # (T, N, 2) float: rover x, y at the START of step t (layer t)
    alive: np.ndarray              # (T, N) bool: energy > 0 at the start of step t
    gen: np.ndarray                # (T, N) int: packets rover i generated in step t
    bs_pos: tuple                  # (x, y)
    ttl: int
    min_dbm: float
    step_length: float = 20.0
    packet_bits: float = 1e7
    agent_ids: list = field(default_factory=list)
    map_name: str = ""
    seed: int = -1

    @property
    def T(self):
        return self.positions.shape[0]

    @property
    def N(self):
        return self.positions.shape[1]

    def save_npz(self, path):
        np.savez_compressed(
            path, positions=self.positions, alive=self.alive, gen=self.gen,
            bs_pos=np.asarray(self.bs_pos, dtype=float), ttl=self.ttl, min_dbm=self.min_dbm,
            step_length=self.step_length, packet_bits=self.packet_bits,
            agent_ids=np.asarray(self.agent_ids, dtype=str), map_name=self.map_name, seed=self.seed)

    @classmethod
    def load_npz(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(positions=z["positions"], alive=z["alive"], gen=z["gen"],
                   bs_pos=tuple(z["bs_pos"].tolist()), ttl=int(z["ttl"]), min_dbm=float(z["min_dbm"]),
                   step_length=float(z["step_length"]), packet_bits=float(z["packet_bits"]),
                   agent_ids=[str(a) for a in z["agent_ids"]], map_name=str(z["map_name"]),
                   seed=int(z["seed"]))


class TraceRecorder:
    """Records a ContactTrace from a live env. Call on_reset(env) right after
    env.reset() and on_step(env) right after every env.step()."""

    def __init__(self):
        self._pos, self._alive, self._gen = [], [], []
        self._last_gen = None
        self._env = None

    def _snapshot(self, env):
        agents = [env.agent_map[a] for a in env.possible_agents]
        self._pos.append([(a.x, a.y) for a in agents])
        self._alive.append([a.energy > 0 for a in agents])

    def _gen_counts(self, env):
        return np.array([env.agent_map[a].payload_manager.num_packets_generated
                         for a in env.possible_agents], dtype=np.int64)

    def on_reset(self, env):
        self.__init__()
        self._env = env
        self._snapshot(env)            # layer 1 = post-reset positions
        self._last_gen = self._gen_counts(env)

    def on_step(self, env):
        g = self._gen_counts(env)
        self._gen.append(g - self._last_gen)
        self._last_gen = g
        self._snapshot(env)            # start-of-next-step positions (layer t+1)

    def trace(self, map_name="", seed=-1) -> ContactTrace:
        env = self._env
        T = len(self._gen)
        return ContactTrace(
            positions=np.asarray(self._pos[:T], dtype=float),
            alive=np.asarray(self._alive[:T], dtype=bool),
            gen=np.asarray(self._gen, dtype=np.int64).reshape(T, len(env.possible_agents)),
            bs_pos=(float(env.base_station.x), float(env.base_station.y)),
            ttl=int(env.PACKET_TTL), min_dbm=float(env.MIN_DBM_THRESHOLD),
            step_length=float(env.STEP_LENGTH), packet_bits=float(_packet_bits()),
            agent_ids=list(env.possible_agents), map_name=map_name, seed=int(seed))


def _packet_bits():
    from lunar_mesh_env.marl_env import PACKET_SIZE_BITS
    return PACKET_SIZE_BITS


# ---------------------------------------------------------------------------
# Link capacities (same lookup, calibration and MCS table as the env)
# ---------------------------------------------------------------------------

@dataclass
class Capacities:
    peer: np.ndarray               # (T, N, N) int: packets/step on i->j (symmetric)
    bs: np.ndarray                 # (T, N) int: packets/step on i->BS
    gen: np.ndarray                # (T, N) int


def _rss_to_packets(radio_model, rss, step_length, packet_bits):
    """Vectorised radio_model.get_throughput_rss -> packets/step, using the env's
    own scalar table (so set_low_rate tiers etc. stay in sync) on unique values.
    floor() matches send_packets_rate_aware's `bits_sent + size <= limit_bits`;
    the 1e-9 guards against float error on exact multiples (6 Mbps -> 12 packets)."""
    flat = rss.ravel()
    uniq, inv = np.unique(flat, return_inverse=True)
    rate = np.array([radio_model.get_throughput_rss(float(v)) for v in uniq])
    pk = np.floor(rate * 1e6 * step_length / packet_bits + 1e-9).astype(np.int64)
    return pk[inv].reshape(rss.shape)


def link_rssi(radio_model, positions, bs_pos):
    """rss[t, i, j] = RSSI (dBm) at rover j from TX rover i; bs_rss[t, i] = at BS from TX i.
    Same pixel rounding and calibration as LunarRoverMeshEnv._update_connectivity_batch."""
    W, H = radio_model.width, radio_model.height
    ax = np.clip(np.round(positions[..., 0]), 0, W - 1).astype(int)
    ay = np.clip(np.round(positions[..., 1]), 0, H - 1).astype(int)
    bx = int(round(float(np.clip(bs_pos[0], 0, W - 1))))
    by = int(round(float(np.clip(bs_pos[1], 0, H - 1))))
    maps, cal = radio_model.maps, radio_model.calibration_offset_db
    rss = maps[ay[:, :, None], ax[:, :, None], ay[:, None, :], ax[:, None, :]].astype(np.float32) + cal
    bs_rss = maps[ay, ax, by, bx].astype(np.float32) + cal
    return rss, bs_rss


def link_capacities(radio_model, trace: ContactTrace) -> Capacities:
    rss, bs_rss = link_rssi(radio_model, trace.positions, trace.bs_pos)
    thr = trace.min_dbm
    T, N = trace.T, trace.N
    alive = trace.alive
    both_alive = alive[:, :, None] & alive[:, None, :]
    offdiag = ~np.eye(N, dtype=bool)[None]
    linked = ((rss > thr) | (rss.transpose(0, 2, 1) > thr)) & both_alive & offdiag
    pk = _rss_to_packets(radio_model, rss, trace.step_length, trace.packet_bits)
    peer = np.where(linked, np.maximum(pk, pk.transpose(0, 2, 1)), 0)
    bs_pk = _rss_to_packets(radio_model, bs_rss, trace.step_length, trace.packet_bits)
    bs = np.where((bs_rss > thr) & alive, bs_pk, 0)
    return Capacities(peer=peer.astype(np.int64), bs=bs.astype(np.int64),
                      gen=np.asarray(trace.gen, dtype=np.int64))


# ---------------------------------------------------------------------------
# TTL-free single-commodity max-flow + min cut
# ---------------------------------------------------------------------------

def max_flow_nottl(caps: Capacities):
    """Exact integral max-flow with TTL ignored, plus a breakdown of the min cut's
    capacity by edge kind (supply / uplink / peer / hold)."""
    T, N = caps.gen.shape
    S, K = 0, 1
    node = lambda t, i: 2 + t * N + i
    n_nodes = 2 + T * N
    big = int(caps.gen.sum()) + 1
    rows, cols, cap, kind = [], [], [], []

    def add(u, v, c, k):
        rows.append(u); cols.append(v); cap.append(int(c)); kind.append(k)

    for t in range(T):
        for i in range(N):
            if caps.gen[t, i] > 0:
                add(S, node(t, i), caps.gen[t, i], "supply")
            if caps.bs[t, i] > 0:
                add(node(t, i), K, caps.bs[t, i], "uplink")
            if t + 1 < T:
                add(node(t, i), node(t + 1, i), big, "hold")
            for j in range(N):
                if caps.peer[t, i, j] > 0:
                    add(node(t, i), node(t, j), caps.peer[t, i, j], "peer")

    rows, cols = np.array(rows), np.array(cols)
    cap = np.array(cap, dtype=np.int32)
    C = sp.csr_matrix((cap, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.int32)
    t0 = time.perf_counter()
    res = maximum_flow(C, S, K)
    value = int(res.flow_value)

    # Residual graph: r(u,v) = c(u,v) - f(u,v); res.flow is antisymmetric, so this also
    # gives reverse residuals f(u,v) on (v,u). The min cut's S side is what's reachable.
    R = (C.astype(np.int64) - res.flow.astype(np.int64)).tocsr()
    R.data = np.where(R.data > 0, 1, 0)
    R.eliminate_zeros()
    s_side = np.zeros(n_nodes, dtype=bool)
    s_side[breadth_first_order(R, S, directed=True, return_predecessors=False)] = True
    cut = {"supply": 0, "uplink": 0, "peer": 0, "hold": 0}
    for u, v, c, k in zip(rows, cols, cap, kind):
        if s_side[u] and not s_side[v]:
            cut[k] += int(c)
    assert sum(cut.values()) == value, (cut, value)   # max-flow = min-cut
    return {"value": value, "cut": cut, "solve_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# TTL-enforced multi-commodity LP (fd / airtime / delay)
# ---------------------------------------------------------------------------

def lp_flow(caps: Capacities, ttl: int, airtime: bool = False, min_delay: bool = False):
    """Max packets delivered with every packet generated in step g delivered by step
    g + ttl. Commodity g = all packets generated in step g (sources merge: they share
    one sink and one deadline). Returns value, per-step BS inflow, delay stats."""
    T, N = caps.gen.shape
    ttl = int(min(ttl, T - 1))

    # Per-layer edge lists.
    peer_e = [np.argwhere(caps.peer[t] > 0) for t in range(T)]          # (E, 2) src, dst
    peer_c = [caps.peer[t][tuple(e.T)] if len(e) else np.zeros(0) for t, e in zip(range(T), peer_e)]
    bs_e = [np.flatnonzero(caps.bs[t] > 0) for t in range(T)]
    bs_c = [caps.bs[t][e] for t, e in zip(range(T), bs_e)]

    # Shared rows: capacity rows (fd) or airtime rows, one block per layer.
    shared_rows, row = {}, 0
    if airtime:
        for t in range(T):
            for i in range(N):
                shared_rows[("air", t, i)] = row; row += 1
    else:
        for t in range(T):
            for k in range(len(peer_e[t])):
                shared_rows[("peer", t, k)] = row; row += 1
            for k in range(len(bs_e[t])):
                shared_rows[("bs", t, k)] = row; row += 1
    n_shared = row
    b = [0.0] * n_shared
    if airtime:
        b = [1.0] * n_shared
    else:
        for (kind, t, k), r in shared_rows.items():
            b[r] = float(peer_c[t][k] if kind == "peer" else bs_c[t][k])

    A_r, A_c, A_v = [], [], []
    obj, var_layer, var_age, var_is_bs = [], [], [], []
    nvar = 0

    for g in range(T):
        if caps.gen[g].sum() == 0:
            continue
        end = min(g + ttl, T - 1)
        # conservation rows for (g, t, i): out - in <= supply
        cons0 = row
        cons = lambda t, i: cons0 + (t - g) * N + i
        for t in range(g, end + 1):
            for i in range(N):
                b.append(float(caps.gen[g, i]) if t == g else 0.0)
        row += (end - g + 1) * N

        for t in range(g, end + 1):
            # peer edges
            for k, (i, j) in enumerate(peer_e[t]):
                v = nvar; nvar += 1
                obj.append(0.0); var_layer.append(t); var_age.append(t - g); var_is_bs.append(False)
                A_r += [cons(t, i), cons(t, j)]; A_c += [v, v]; A_v += [1.0, -1.0]
                if airtime:
                    A_r.append(shared_rows[("air", t, i)]); A_c.append(v); A_v.append(1.0 / peer_c[t][k])
                else:
                    A_r.append(shared_rows[("peer", t, k)]); A_c.append(v); A_v.append(1.0)
            # uplink edges
            for k, i in enumerate(bs_e[t]):
                v = nvar; nvar += 1
                obj.append(-1.0); var_layer.append(t); var_age.append(t - g); var_is_bs.append(True)
                A_r.append(cons(t, i)); A_c.append(v); A_v.append(1.0)
                if airtime:
                    A_r.append(shared_rows[("air", t, i)]); A_c.append(v); A_v.append(1.0 / bs_c[t][k])
                else:
                    A_r.append(shared_rows[("bs", t, k)]); A_c.append(v); A_v.append(1.0)
            # holdover edges (none out of the deadline layer: holding past it is useless)
            if t < end:
                for i in range(N):
                    v = nvar; nvar += 1
                    obj.append(0.0); var_layer.append(t); var_age.append(t - g); var_is_bs.append(False)
                    A_r += [cons(t, i), cons(t + 1, i)]; A_c += [v, v]; A_v += [1.0, -1.0]

    if nvar == 0:
        return {"value": 0.0, "bs_inflow": np.zeros(T), "status": 0, "solve_s": 0.0,
                "n_vars": 0, "n_rows": 0, "mean_delay": float("nan")}

    A = sp.csr_matrix((A_v, (A_r, A_c)), shape=(row, nvar))
    b = np.asarray(b)
    c = np.asarray(obj)
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"flow oracle LP failed: {res.message}")
    x = res.x
    value = float(-res.fun)

    var_layer = np.asarray(var_layer)
    var_age = np.asarray(var_age, dtype=float)
    is_bs = np.asarray(var_is_bs)
    out = {"value": value, "status": int(res.status), "n_vars": nvar, "n_rows": row}

    if min_delay:
        # Stage 2 (min-cost flow): keep throughput >= value - eps, minimise total delay.
        eps = 1e-6 * max(1.0, value)
        A2 = sp.vstack([A, sp.csr_matrix(c)])            # -sum(bs) <= -(value - eps)
        b2 = np.append(b, -(value - eps))
        res2 = linprog(np.where(is_bs, var_age, 0.0), A_ub=A2, b_ub=b2, bounds=(0, None), method="highs")
        if res2.status == 0:
            x = res2.x
    out["solve_s"] = time.perf_counter() - t0
    out["bs_inflow"] = np.bincount(var_layer[is_bs], weights=x[is_bs], minlength=T)
    delivered = x[is_bs].sum()
    out["mean_delay"] = float((x[is_bs] * var_age[is_bs]).sum() / delivered) if delivered > 1e-9 else float("nan")
    return out


# ---------------------------------------------------------------------------
# One-call entry point
# ---------------------------------------------------------------------------

def run_oracle(trace: ContactTrace, radio_model, modes=DEFAULT_MODES, ttl=None):
    """Returns a flat dict of oracle_* columns for one episode."""
    caps = link_capacities(radio_model, trace)
    ttl = trace.ttl if ttl is None else int(ttl)
    out = {
        "oracle_generated": int(caps.gen.sum()),
        "oracle_bs_cap": int(caps.bs.sum()),     # trivial cut: all uplinks, every step
    }
    if "nottl" in modes:
        mf = max_flow_nottl(caps)
        out["oracle_ub_nottl"] = mf["value"]
        cut_total = max(sum(mf["cut"].values()), 1)
        out["oracle_cut_bs_frac"] = mf["cut"]["uplink"] / cut_total
        out["oracle_cut_supply_frac"] = mf["cut"]["supply"] / cut_total
        out["oracle_cut_peer_frac"] = mf["cut"]["peer"] / cut_total
    if "fd" in modes or "delay" in modes:
        fd = lp_flow(caps, ttl, airtime=False, min_delay="delay" in modes)
        out["oracle_ub_fd"] = fd["value"]
        if "delay" in modes:
            out["oracle_min_mean_delay"] = fd["mean_delay"]
    if "airtime" in modes:
        out["oracle_ub_airtime"] = lp_flow(caps, ttl, airtime=True)["value"]
    return out
