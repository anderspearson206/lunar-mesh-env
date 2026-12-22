"""Receding-horizon LP router (routing_protocol="lp").

Every step, after packet generation/expiry and before movement, the router:
  1. reads the packets every rover holds, grouped by generation step (= commodity, so TTL is
     tracked exactly like flow_oracle.lp_flow);
  2. builds link capacities (packets/step) for layers t..t+k from the radio map: layer 0 at the
     current positions, layers 1..k at the positions predicted by `predict(env, k)` (e.g. the
     rovers' lattice-A* plans; rovers without a prediction are assumed to stay put);
  3. solves the oracle's multi-commodity LP over that window (future layers get the known
     constant telemetry generation), maximising deliveries with a tiny preference for older
     packets and against pointless peer hops;
  4. executes ONLY layer 0: rounds its flows to whole packets within each link's capacity and
     MOVES packets (no copies) along them in dependency order, so A->B->BS works in one step,
     then delivers to the BS.

Peer links use the directional rate rate(i->j) (stricter than the oracle's max of both
directions). Full duplex by default (every link at full rate at once, like the env's default
epidemic routing); airtime=True instead limits each rover to one radio's worth of airtime per
step (sum over its links of flow/capacity <= 1), like the single-radio routers.

k = 0 uses only current links (no foresight). See flow_oracle.py for the LP itself.

cap_model (what the router BELIEVES capacities are; execution always uses the real ones):
  "map"  radio map for every layer (default);
  "pl"   terrain-free distance-only model (median RSSI vs distance from this map's radio map) for
         every layer, current one included: no radio map, no link measurements;
  "plf"  real current links (as if measured) + path loss for future layers: isolates what the
         radio map adds as a PREDICTOR of future links.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .flow_oracle import link_rssi, _rss_to_packets, _packet_bits

EPS_AGE = 1e-4      # prefer delivering older packets among equal-value solutions
EPS_HOP = 1e-6      # discourage zero-value peer hops (also breaks flow cycles)


def _round_within(flows, cap):
    """Round a vector of nonneg flows to integers with sum <= floor(min(cap, sum)+eps),
    largest-remainder style."""
    flows = np.maximum(flows, 0.0)
    base = np.floor(flows + 1e-9).astype(np.int64)
    budget = int(np.floor(min(float(cap), float(flows.sum())) + 1e-6)) - int(base.sum())
    if budget > 0:
        frac = flows - base
        for idx in np.argsort(-frac)[:budget]:
            if frac[idx] > 1e-6:
                base[idx] += 1
    while base.sum() > cap:                     # only if floor already exceeds cap (numerics)
        base[np.argmax(base)] -= 1
    return base


_PL_CACHE = {}


def _pathloss_fit(radio_model, n=400_000):
    """Best distance-only (terrain-free) predictor of the same radio: median RSSI (calibration
    included) per 1 px distance bin over random pixel pairs of this map's radio map, made
    non-increasing in distance. Returns a lookup table indexed by round(d). (A global
    log-distance least-squares fit is a strawman here: the far, terrain-shadowed tail drags it
    to a ~30 px link range while real links reach ~40-60 px.)"""
    key = id(radio_model.maps)
    if key not in _PL_CACHE:
        m = radio_model.maps
        rng = np.random.default_rng(0)
        ty, tx, ry, rx = [rng.integers(0, sz, n) for sz in m.shape]
        rss = m[ty, tx, ry, rx].astype(np.float64) + radio_model.calibration_offset_db
        db = np.round(np.hypot(tx - rx, ty - ry)).astype(int)
        nb = int(np.ceil(np.hypot(*m.shape[:2]))) + 2
        table = np.full(nb, np.nan)
        for b in range(nb):
            v = rss[db == b]
            if len(v) >= 20:
                table[b] = np.median(v)
        idx = np.flatnonzero(~np.isnan(table))
        table = np.interp(np.arange(nb), idx, table[idx])
        _PL_CACHE[key] = np.minimum.accumulate(table).astype(np.float32)
    return _PL_CACHE[key]


class LPRouter:
    def __init__(self, k=0, predict=None, airtime=False, cap_model="map"):
        self.k, self.predict, self.airtime = int(k), predict, bool(airtime)
        assert cap_model in ("map", "pl", "plf"), cap_model
        self.cap_model = cap_model
        self.stats = {"solves": 0, "lp_value_l0": 0.0, "executed": 0, "rounding_loss": 0.0}

    # ------------------------------------------------------------------ capacities
    def _caps(self, env, agents, k):
        N = len(agents)
        P = np.zeros((k + 1, N, 2))
        P[0] = [(a.x, a.y) for a in agents]
        if k > 0:
            pred = self.predict(env, k) if self.predict else None
            for L in range(1, k + 1):
                P[L] = P[0] if pred is None else pred[L - 1]
        alive = np.array([a.energy > 0 for a in agents])
        rss, bs_rss = link_rssi(env.radio_model, P, (env.base_station.x, env.base_station.y))
        real = self._to_caps(env, rss, bs_rss, alive, N)
        if self.cap_model == "map":
            return real, real
        table = _pathloss_fit(env.radio_model)
        lut = lambda d: table[np.clip(np.round(d).astype(int), 0, len(table) - 1)]
        bx, by = env.base_station.x, env.base_station.y
        rss_m = lut(np.hypot(P[:, :, None, 0] - P[:, None, :, 0], P[:, :, None, 1] - P[:, None, :, 1]))
        bs_m = lut(np.hypot(P[..., 0] - bx, P[..., 1] - by))
        model = self._to_caps(env, rss_m, bs_m, alive, N)
        if self.cap_model == "plf":                        # current layer measured
            model[0][0], model[1][0] = real[0][0], real[1][0]
        return real, model

    @staticmethod
    def _to_caps(env, rss, bs_rss, alive, N):
        thr = float(env.MIN_DBM_THRESHOLD)
        bits = float(_packet_bits())
        pk = _rss_to_packets(env.radio_model, rss, float(env.STEP_LENGTH), bits)
        both = alive[None, :, None] & alive[None, None, :] & ~np.eye(N, dtype=bool)[None]
        linked = ((rss > thr) | (rss.transpose(0, 2, 1) > thr)) & both
        peer = np.where(linked, pk, 0).astype(np.int64)            # directional i->j
        bpk = _rss_to_packets(env.radio_model, bs_rss, float(env.STEP_LENGTH), bits)
        bs = np.where((bs_rss > thr) & alive[None], bpk, 0).astype(np.int64)
        return peer, bs

    # ------------------------------------------------------------------ LP
    def _solve(self, peer, bs, inv, fut_gen, t, ttl):
        """inv: {g: (N,) float} at layer 0; fut_gen: (k+1, N) generation entering at layer L>=1.
        Returns layer-0 flows {("p", g, i, j): x, ("b", g, i): x}."""
        K1, N = bs.shape
        k = K1 - 1
        comms = [(g, None) for g, v in inv.items() if v.sum() > 0] + \
                [(t + L, L) for L in range(1, k + 1) if fut_gen[L].sum() > 0]
        pe = [np.argwhere(peer[L] > 0) for L in range(K1)]
        be = [np.flatnonzero(bs[L] > 0) for L in range(K1)]
        row, b, shared = 0, [], {}
        for L in range(K1):
            if self.airtime:
                for i in range(N):
                    shared[("a", L, i)] = row; row += 1; b.append(1.0)
            else:
                for q, (i, j) in enumerate(pe[L]):
                    shared[("p", L, q)] = row; row += 1; b.append(float(peer[L, i, j]))
                for q, i in enumerate(be[L]):
                    shared[("b", L, q)] = row; row += 1; b.append(float(bs[L, i]))
        Ar, Ac, Av, obj, meta = [], [], [], [], []
        nv = 0
        for g, Lg in comms:
            start = 0 if Lg is None else Lg
            end = min(g + ttl - t, k)
            if start > end:
                continue
            c0 = row
            for L in range(start, end + 1):
                for i in range(N):
                    if L == start:
                        b.append(float(inv[g][i]) if Lg is None else float(fut_gen[Lg, i]))
                    else:
                        b.append(0.0)
            row += (end - start + 1) * N
            cons = lambda L, i: c0 + (L - start) * N + i
            for L in range(start, end + 1):
                for q, (i, j) in enumerate(pe[L]):
                    Ar += [cons(L, i), cons(L, j)]; Ac += [nv, nv]; Av += [1.0, -1.0]
                    if self.airtime:
                        Ar.append(shared[("a", L, i)]); Av.append(1.0 / peer[L, i, j])
                    else:
                        Ar.append(shared[("p", L, q)]); Av.append(1.0)
                    Ac.append(nv); obj.append(EPS_HOP); meta.append((L, "p", g, i, j)); nv += 1
                for q, i in enumerate(be[L]):
                    Ar.append(cons(L, i)); Ac.append(nv); Av.append(1.0)
                    if self.airtime:
                        Ar.append(shared[("a", L, i)]); Av.append(1.0 / bs[L, i])
                    else:
                        Ar.append(shared[("b", L, q)]); Av.append(1.0)
                    Ac.append(nv); obj.append(-(1.0 + EPS_AGE * (t + L - g))); meta.append((L, "b", g, i, -1)); nv += 1
                if L < end:
                    for i in range(N):
                        Ar += [cons(L, i), cons(L + 1, i)]; Ac += [nv, nv]; Av += [1.0, -1.0]
                        obj.append(0.0); meta.append((L, "h", g, i, i)); nv += 1
        if nv == 0:
            return {}
        A = sp.csr_matrix((Av, (Ar, Ac)), shape=(row, nv))
        res = linprog(np.asarray(obj), A_ub=A, b_ub=np.asarray(b), bounds=(0, None), method="highs")
        if res.status != 0:
            return {}
        self.stats["solves"] += 1
        out = {}
        for v, (L, kind, g, i, j) in enumerate(meta):
            if L == 0 and kind != "h" and res.x[v] > 1e-9:
                out[(kind, g, i, j)] = res.x[v]
        return out

    # ------------------------------------------------------------------ execution
    def state(self, env):
        """Everything the router reads at routing time (shared with gnn_router)."""
        agents = [env.agent_map[a] for a in env.possible_agents]
        N, t, ttl = len(agents), int(env.sim_time), int(env.PACKET_TTL)
        k = self.k
        (peer, bs), (peer_m, bs_m) = self._caps(env, agents, k)

        # inventory by commodity (env already dropped expired packets this step)
        held = [dict() for _ in agents]                       # i -> {g: [packets]}
        inv = {}
        for i, a in enumerate(agents):
            if a.energy <= 0:
                continue
            for p in a.payload_manager.buffer:
                held[i].setdefault(p.gen_step, []).append(p)
        for i in range(N):
            for g, lst in held[i].items():
                inv.setdefault(g, np.zeros(N))[i] += len(lst)
        num_tel = int(env.TELEMETRY_RATE_MBPS * env.STEP_LENGTH * 1e6 / _packet_bits())
        gen_mask = np.array([a.energy > 0 and a.id not in env.relay_agents
                             and not env.mission_done.get(a.id, False) for a in agents], float)
        fut_gen = np.tile(gen_mask * num_tel, (k + 1, 1))
        return dict(agents=agents, N=N, t=t, ttl=ttl, peer=peer, bs=bs, peer_m=peer_m, bs_m=bs_m,
                    held=held, inv=inv, fut_gen=fut_gen, gen_mask=gen_mask, num_tel=num_tel)

    def lp_flows(self, st):
        return self._solve(st["peer_m"], st["bs_m"], st["inv"], st["fut_gen"], st["t"], st["ttl"])

    def route(self, env, rewards):
        st = self.state(env)
        flows = self.lp_flows(st)
        self.execute(env, rewards, st, flows)

    def execute(self, env, rewards, st, flows):
        agents, N, peer, bs, held = st["agents"], st["N"], st["peer"], st["bs"], st["held"]
        self.stats["lp_value_l0"] += sum(x for (kind, *_), x in flows.items() if kind == "b")

        # --- integer peer moves, per edge within its capacity, in dependency order
        edge_f = {}
        for (kind, g, i, j), x in flows.items():
            if kind == "p":
                edge_f.setdefault((i, j), {})[g] = x
        order = self._topo([e for e in edge_f], N)
        for (i, j) in order:
            gs = sorted(edge_f[(i, j)])
            n = _round_within(np.array([edge_f[(i, j)][g] for g in gs]), peer[0, i, j])
            src, dst = agents[i], agents[j]
            for g, cnt in zip(gs, n):
                lst = held[i].get(g, [])
                for _ in range(min(int(cnt), len(lst))):
                    p = lst.pop()
                    self._move(src, dst, p)
                    held[j].setdefault(g, []).append(p)
                    env.packet_tx_log.append({"sender": src.id, "target": dst.id, "packet_id": p.packet_id,
                                              "datarate_mbps": float(peer[0, i, j])})
                    env.custom_links[(src, dst)] = 'green'

        # --- BS deliveries
        bsf = {}
        for (kind, g, i, _), x in flows.items():
            if kind == "b":
                bsf.setdefault(i, {})[g] = x
        station = env.base_station
        for i, d in bsf.items():
            gs = sorted(d)
            n = _round_within(np.array([d[g] for g in gs]), bs[0, i])
            a = agents[i]
            pre = station.num_packets_received
            for g, cnt in zip(gs, n):
                lst = held[i].get(g, [])
                for _ in range(min(int(cnt), len(lst))):
                    p = lst.pop()
                    self._remove(a, p)
                    station.receive_packet(p, env.sim_time)
                    env.packet_tx_log.append({"sender": a.id, "target": station.id, "packet_id": p.packet_id,
                                              "duplicate": False, "datarate_mbps": float(bs[0, i])})
                    env.custom_links[(a, station)] = 'cyan'
            delivered = station.num_packets_received - pre
            self.stats["executed"] += delivered
            if delivered > 0:
                rewards[a.id] += delivered * env.REWARD_PACKET_DELIVERY

    @staticmethod
    def _remove(agent, p):
        pm = agent.payload_manager
        pm.buffer.remove(p)
        pm._ids.discard(p.packet_id)
        pm.payload_size -= p.size

    def _move(self, src, dst, p):
        self._remove(src, p)
        dst.payload_manager.receive_packet(p)

    @staticmethod
    def _topo(edges, N):
        """Order edges so a node's incoming edges come before its outgoing ones (cycles, which
        the hop penalty makes rare, are broken arbitrarily)."""
        indeg = np.zeros(N, int)
        out = {i: [] for i in range(N)}
        for (i, j) in edges:
            indeg[j] += 1; out[i].append(j)
        order_nodes, ready, seen = [], [i for i in range(N) if indeg[i] == 0], set()
        while len(order_nodes) < N:
            if not ready:
                ready = [min((i for i in range(N) if i not in seen), key=lambda i: indeg[i])]
            i = ready.pop()
            if i in seen:
                continue
            seen.add(i); order_nodes.append(i)
            for j in out[i]:
                indeg[j] -= 1
                if indeg[j] == 0 and j not in seen:
                    ready.append(j)
        rank = {i: r for r, i in enumerate(order_nodes)}
        return sorted(edges, key=lambda e: rank[e[0]])
