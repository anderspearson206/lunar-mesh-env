"""GNN-LSTM router trained to imitate the receding-horizon LP router (lp_router.py).

Per step the mesh is a graph: nodes = rovers + the base station (last index), edges = current
radio links. Each rover's observation is local (what it could know from its own buffer, its own
links and its neighbours' beacons, incl. their next-k planned positions looked up in the radio map):
  node  : own buffer counts per packet age (0..TTL), own BS link capacity now and over the next k
          plan steps, generating flag, alive, degree; is_bs flag for the station node
  edge  : capacity i->j and j->i now and over the next k plan steps (rover-rover), or the BS link
Information spreads over L message-passing rounds along current links (= L beacon exchanges), and
an LSTM per node carries memory across steps.

Output, per rover i and packet age a: a distribution over outlets {each current out-link j, BS,
keep} = the share of i's packets of that age (incl. ones relayed to i this step) to send on each.
Labels come from the LP's layer-0 flows: share(i->j, a) = x(i->j, a) / (inventory + inflow).

Execution (GNNRouter.route) turns shares into whole packets, enforces the real link capacities
and moves packets in dependency order (like LPRouter.execute), so in-step multi-hop works.

Collect mode (DAgger): at every step the LP is also solved from the CURRENT state and its label is
recorded with the features; the LP's flows are executed with probability beta, else the GNN's.
"""
from __future__ import annotations

import atexit
import os

import numpy as np

from .lp_router import LPRouter, _round_within

NF, EF = 16, 13
CAP_SCALE, INV_SCALE = 100.0, 20.0
MAXM = 11                      # up to 10 rovers + BS


# ---------------------------------------------------------------------------- features / labels
def _ages(st):
    A = st["ttl"] + 1
    inv_age = np.zeros((st["N"], A))
    for g, v in st["inv"].items():
        inv_age[:, int(np.clip(st["t"] - g, 0, A - 1))] += v
    return inv_age


def features(st):
    """-> node (M,NF), edge (M,M,EF), adj (M,M) bool, omask (M,M) bool (directed sendable links),
    edge_full, adj_full (all alive pairs, future-only links included; full-information diagnostic),
    with M = N+1 (BS last). Uses the router's BELIEVED caps (model) for future layers and the
    real ones for which links exist now."""
    N, K1 = st["N"], st["peer_m"].shape[0]
    assert K1 == 6, "features assume k=5"
    M = N + 1
    alive = np.array([a.energy > 0 for a in st["agents"]], float)
    peer_m, bs_m, peer, bs = st["peer_m"], st["bs_m"], st["peer"], st["bs"]
    link = (peer[0] > 0) | (peer[0].T > 0)
    node = np.zeros((M, NF), np.float32)
    node[:N, 0:6] = _ages(st) / INV_SCALE
    node[:N, 6:12] = bs_m.T / CAP_SCALE
    node[:N, 12] = st["gen_mask"]
    node[:N, 13] = alive
    node[N, 14] = 1.0
    node[:N, 15] = link.sum(1) / 10.0
    adj = np.zeros((M, M), bool)
    adj[:N, :N] = link
    adj[:N, N] = bs[0] > 0
    adj[N, :N] = bs[0] > 0
    edge = np.zeros((M, M, EF), np.float32)
    edge[:N, :N, 0:6] = peer_m.transpose(1, 2, 0) / CAP_SCALE
    edge[:N, :N, 6:12] = peer_m.transpose(2, 1, 0) / CAP_SCALE
    edge[:N, N, 0:6] = bs_m.T / CAP_SCALE
    edge[N, :N, 6:12] = bs_m.T / CAP_SCALE
    edge[:N, N, 12] = 1.0
    edge[N, :N, 12] = 1.0
    # full-information variant (diagnostic, not decentralised): every alive pair, incl. links that
    # only exist in future layers
    alive_n = np.append(alive > 0, True)
    adj_full = alive_n[:, None] & alive_n[None, :] & ~np.eye(M, dtype=bool)
    edge_full = edge.copy()
    edge_full[~adj_full] = 0.0
    edge[~adj] = 0.0
    omask = np.zeros((M, M), bool)
    omask[:N, :N] = peer[0] > 0
    omask[:N, N] = bs[0] > 0
    return node, edge, adj, omask, edge_full, adj_full


def labels(st, flows):
    """LP layer-0 flows -> target shares (N, A, M+1) over outlets [nodes 0..N (BS=N), keep] and
    weights (N, A) = packets available (inventory + same-step inflow)."""
    N, t = st["N"], st["t"]
    A = st["ttl"] + 1
    M = N + 1
    out = np.zeros((N, A, M))
    inflow = np.zeros((N, A))
    for (kind, g, i, j), x in flows.items():
        a = int(np.clip(t - g, 0, A - 1))
        if kind == "p":
            out[i, a, j] += x
            inflow[j, a] += x
        else:
            out[i, a, N] += x
    avail = _ages(st) + inflow
    tgt = np.zeros((N, A, M + 1))
    ok = avail > 1e-9
    tgt[..., :M][ok] = out[ok] / avail[ok][:, None]
    s = tgt[..., :M].sum(-1)
    tgt[..., :M][ok] /= np.maximum(s[ok], 1.0)[:, None]          # numerics: shares sum <= 1
    tgt[..., M] = np.where(ok, 1.0 - tgt[..., :M].sum(-1), 0.0)
    return tgt.astype(np.float32), avail.astype(np.float32)


def _node_order(E):
    """Topological node order for directed flow graph E (N,N) bool: senders before receivers;
    cycles broken at the node with the fewest remaining incoming edges."""
    N = E.shape[0]
    E = E.copy()
    indeg = E.sum(0)
    done, order = np.zeros(N, bool), []
    while len(order) < N:
        ready = [i for i in range(N) if not done[i] and indeg[i] == 0]
        i = ready[0] if ready else min((i for i in range(N) if not done[i]), key=lambda i: indeg[i])
        done[i] = True
        order.append(i)
        indeg = indeg - E[i]
        E[i] = False
    return order


def cap_labels(st, flows):
    """LP layer-0 flows -> capacity-format output (M, M, A+1): [logit(use fraction), log age dist]."""
    N, t = st["N"], st["t"]
    A, M = st["ttl"] + 1, st["N"] + 1
    F = np.zeros((M, M, A))
    for (kind, g, i, j), x in flows.items():
        F[i, N if kind == "b" else j, int(np.clip(t - g, 0, A - 1))] += x
    cap = np.zeros((M, M)); cap[:N, :N] = st["peer"][0]; cap[:N, N] = st["bs"][0]
    f = F.sum(-1)
    u = np.clip(np.where(cap > 0, f / np.maximum(cap, 1), 0.0), 1e-6, 1 - 1e-6)
    out = np.zeros((M, M, A + 1))
    out[..., 0] = np.log(u / (1 - u))
    out[..., 1:] = np.log(F / np.maximum(f, 1e-12)[..., None] + 1e-9)
    return out


# ---------------------------------------------------------------------------- model
def build_model(H=64, L=3, A=6, lstm=True, lookahead=True, full=False, out="share"):
    import torch
    import torch.nn as nn

    def mlp(i, h, o):
        return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

    class GNNLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.H, self.A = H, A
            self.enc = mlp(NF, H, H)
            self.msg = nn.ModuleList([mlp(2 * H + EF, H, H) for _ in range(L)])
            self.upd = nn.ModuleList([mlp(3 * H, H, H) for _ in range(L)])
            self.norm = nn.ModuleList([nn.LayerNorm(H) for _ in range(L)])
            self.use_lstm, self.lookahead, self.full, self.out = lstm, lookahead, full, out
            self.lstm = nn.LSTMCell(H, H) if lstm else mlp(H, H, H)   # ablation: same depth, no memory
            self.head_e = mlp(2 * H + EF, H, A + 1 if out == "cap" else A)   # cap: [use-fraction logit, age logits]
            self.head_k = mlp(2 * H, H, A)

        def init_state(self, B, M, device):
            z = torch.zeros(B * M, self.H, device=device)
            return (z, z.clone())

        def pair(self, h, edge):
            B, M, H = h.shape
            return torch.cat([h[:, :, None].expand(B, M, M, H), h[:, None].expand(B, M, M, H), edge], -1)

        def forward(self, node, edge, adj, omask, hc):
            """node (B,M,NF) edge (B,M,M,EF) adj/omask (B,M,M) bool -> logits (B,M,A,M+1), hc."""
            B, M, _ = node.shape
            if not self.lookahead:             # ablation: current capacities only (like the k=0 LP)
                node = node.clone(); edge = edge.clone()
                node[..., 7:12] = 0.0
                edge[..., 1:6] = 0.0; edge[..., 7:12] = 0.0
            h = self.enc(node)
            adjf = adj.float()[..., None]
            deg = adjf.sum(2).clamp(min=1.0)
            for msg, upd, norm in zip(self.msg, self.upd, self.norm):
                m = msg(self.pair(h, edge)) * adjf                     # [b,i,j] message j -> i
                mean = m.sum(2) / deg
                mx = m.masked_fill(~adj[..., None], -1e4).max(2).values
                mx = torch.where(adj.any(2, keepdim=True), mx, torch.zeros_like(mx))
                h = norm(h + upd(torch.cat([h, mean, mx], -1)))
            if self.use_lstm:
                hx, cx = self.lstm(h.reshape(B * M, self.H), hc)
            else:
                hx, cx = self.lstm(h.reshape(B * M, self.H)), hc[1]
            hm = hx.view(B, M, self.H)
            g = torch.cat([h, hm], -1)
            le = self.head_e(self.pair(h + hm, edge))                  # (B,M,M,A) or (B,M,M,A+1)
            if self.out == "cap":
                return le, (hx, cx)
            le = le.masked_fill(~omask[..., None], -1e9).permute(0, 1, 3, 2)
            lk = self.head_k(g)[..., None]                             # (B,M,A,1)
            return torch.cat([le, lk], -1), (hx, cx)

    return GNNLSTM()


def load_policy(path, device="cpu"):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(**ck.get("arch", {}))
    model.load_state_dict(ck["model"])
    model.eval().to(device)
    return model


# ---------------------------------------------------------------------------- collection
import itertools
_COUNTER = itertools.count()
_PENDING = []          # routers with unflushed episodes (one per episode)


def _flush_all():
    while _PENDING:
        _PENDING.pop().flush()


atexit.register(_flush_all)


# ---------------------------------------------------------------------------- router
class GNNRouter(LPRouter):
    def __init__(self, k=5, predict=None, policy=None, collect_dir=None, beta=1.0, seed=0, cap_model="map", fill_bs=False):
        super().__init__(k=k, predict=predict, cap_model=cap_model)
        self.fill_bs = bool(fill_bs)
        assert k == 5
        self.policy, self.collect_dir, self.beta = policy, collect_dir, float(beta)
        self.rng = np.random.default_rng(seed)
        self.hc = None
        self.rec = []
        self.meta = {}
        self.stats.update({"gnn_steps": 0, "lp_steps": 0})
        if collect_dir:
            _flush_all()                      # previous episode's router (same process)
            _PENDING.append(self)

    def flush(self):
        if not self.rec or not self.collect_dir:
            return
        os.makedirs(self.collect_dir, exist_ok=True)
        keys = self.rec[0].keys()
        arr = {k: np.stack([r[k] for r in self.rec]) for k in keys}
        name = f"{self.meta.get('map', 'map')}_s{self.meta.get('seed', 0)}_n{self.meta.get('N', 0)}_{os.getpid()}_{next(_COUNTER)}.npz"
        np.savez_compressed(os.path.join(self.collect_dir, name), **arr,
                            meta=np.array([self.meta.get("map", ""), self.meta.get("seed", 0), self.meta.get("N", 0)], dtype=object))
        self.rec = []

    def _policy_shares(self, feats):
        import torch
        node, edge, adj, omask, edge_full, adj_full = feats
        if getattr(self.policy, "full", False):
            edge, adj = edge_full, adj_full
        M = node.shape[0]
        with torch.no_grad():
            if self.hc is None:
                self.hc = self.policy.init_state(1, M, "cpu")
            lg, self.hc = self.policy(torch.from_numpy(node)[None], torch.from_numpy(edge)[None],
                                      torch.from_numpy(adj)[None], torch.from_numpy(omask)[None], self.hc)
            if getattr(self.policy, "out", "share") == "cap":
                return lg[0].numpy()                                   # (M, M, A+1) raw
            return torch.softmax(lg[0], -1).numpy()                   # (M, A, M+1)

    def route(self, env, rewards):
        st = self.state(env)
        if not self.meta:
            self.meta = {"map": os.path.basename(getattr(env, "hm_path", "map")).replace(".npy", ""),
                         "seed": int(getattr(env, "seed", 0) or 0), "N": st["N"]}
        feats = features(st) if (self.policy is not None or self.collect_dir) else None
        if isinstance(self.policy, str) and self.policy == "labelcap":   # capacity-format ceiling check
            self.execute_cap(env, rewards, st, cap_labels(st, self.lp_flows(st)))
            return
        if isinstance(self.policy, str) and self.policy == "label":      # executor ceiling check
            tgt, _ = labels(st, self.lp_flows(st))
            shares = np.zeros((st["N"] + 1,) + tgt.shape[1:]); shares[:-1] = tgt
        else:
            shares = self._policy_shares(feats) if self.policy is not None else None
        use_lp = shares is None or self.rng.random() < self.beta
        flows = self.lp_flows(st) if (use_lp or self.collect_dir) else None
        if self.collect_dir:
            node, edge, adj, omask, edge_full, adj_full = feats
            tgt, w = labels(st, flows)
            self.rec.append({"node": node.astype(np.float16), "edge": edge.astype(np.float16), "adj": adj,
                             "edge_full": edge_full.astype(np.float16), "adj_full": adj_full, "omask": omask, "tgt": tgt.astype(np.float16), "w": w.astype(np.float32)})
        if use_lp:
            self.stats["lp_steps"] += 1
            self.execute(env, rewards, st, flows)
        else:
            self.stats["gnn_steps"] += 1
            if getattr(self.policy, "out", "share") == "cap":
                self.execute_cap(env, rewards, st, shares)
            else:
                self.execute_shares(env, rewards, st, shares)

    def execute_shares(self, env, rewards, st, shares):
        """shares (M, A, M+1): per rover/age the fraction to send to each node (BS = N) or keep."""
        agents, N, t, peer, bs, held = st["agents"], st["N"], st["t"], st["peer"], st["bs"], st["held"]
        A = st["ttl"] + 1
        capleft = np.zeros((N, N + 1), np.int64)
        capleft[:, :N] = peer[0]
        capleft[:, N] = bs[0]
        inv_age = _ages(st)
        exp = np.einsum("ia,iaj->ij", inv_age, shares[:N, :, :N])        # expected peer flows (ordering)
        np.fill_diagonal(exp, 0.0)
        order = _node_order(np.where(capleft[:, :N] > 0, exp, 0.0) > 1e-3)
        station = env.base_station
        for i in order:
            a = agents[i]
            if a.energy <= 0:
                continue
            delivered = 0
            gs = [g for g in sorted(held[i]) if held[i][g]]                 # oldest first
            if not gs:
                continue
            ages = [int(np.clip(t - g, 0, A - 1)) for g in gs]
            want = np.array([shares[i, ag, :N + 1] * len(held[i][g]) for g, ag in zip(gs, ages)])  # (G, N+1)
            want[:, capleft[i] <= 0] = 0.0
            for j in np.argsort(-want.sum(0)):
                D = want[:, j].sum()
                nj = int(min(np.floor(D + 0.5), capleft[i, j]))
                if nj <= 0:
                    continue
                per = _round_within(want[:, j] * (nj / D), nj)                # split over ages
                for g, c in zip(gs, per):
                    lst = held[i][g]
                    c = int(min(c, len(lst), capleft[i, j]))
                    capleft[i, j] -= c
                    for _ in range(c):
                        p = lst.pop()
                        if j == N:
                            self._remove(a, p)
                            pre = station.num_packets_received
                            station.receive_packet(p, env.sim_time)
                            delivered += station.num_packets_received - pre
                            env.packet_tx_log.append({"sender": a.id, "target": station.id, "packet_id": p.packet_id,
                                                      "duplicate": False, "datarate_mbps": float(bs[0, i])})
                            env.custom_links[(a, station)] = 'cyan'
                        else:
                            dst = agents[j]
                            self._move(a, dst, p)
                            held[j].setdefault(g, []).append(p)
                            env.packet_tx_log.append({"sender": a.id, "target": dst.id, "packet_id": p.packet_id,
                                                      "datarate_mbps": float(peer[0, i, j])})
                            env.custom_links[(a, dst)] = 'green'
            if self.fill_bs and capleft[i, N] > 0:          # top up the BS link (delivering is never worse)
                for g in sorted(held[i]):
                    lst = held[i][g]
                    while lst and capleft[i, N] > 0:
                        p = lst.pop()
                        self._remove(a, p)
                        pre = station.num_packets_received
                        station.receive_packet(p, env.sim_time)
                        delivered += station.num_packets_received - pre
                        capleft[i, N] -= 1
                        env.packet_tx_log.append({"sender": a.id, "target": station.id, "packet_id": p.packet_id,
                                                  "duplicate": False, "datarate_mbps": float(bs[0, i])})
                        env.custom_links[(a, station)] = 'cyan'
            self.stats["executed"] += delivered
            if delivered > 0:
                rewards[a.id] += delivered * env.REWARD_PACKET_DELIVERY

    # ------------------------------------------------------------------ capacity-relative output
    def _send(self, env, st, i, j, p, g):
        agents, N, peer, bs, held = st["agents"], st["N"], st["peer"], st["bs"], st["held"]
        a = agents[i]
        if j == N:
            station = env.base_station
            self._remove(a, p)
            pre = station.num_packets_received
            station.receive_packet(p, env.sim_time)
            env.packet_tx_log.append({"sender": a.id, "target": station.id, "packet_id": p.packet_id,
                                      "duplicate": False, "datarate_mbps": float(bs[0, i])})
            env.custom_links[(a, station)] = 'cyan'
            return station.num_packets_received - pre
        dst = agents[j]
        self._move(a, dst, p)
        held[j].setdefault(g, []).append(p)
        env.packet_tx_log.append({"sender": a.id, "target": dst.id, "packet_id": p.packet_id,
                                  "datarate_mbps": float(peer[0, i, j])})
        env.custom_links[(a, dst)] = 'green'
        return 0

    def execute_cap(self, env, rewards, st, out):
        """out (M, M, A+1): per link i->j a use-fraction logit (of the link's capacity this step) and
        age logits (which packet ages to send on it). Per node, in dependency order: BS link first,
        then peer links by requested amount; each link takes round(u * cap) packets, split over ages
        by the age distribution, shortfalls filled oldest-first."""
        agents, N, t, peer, bs, held = st["agents"], st["N"], st["t"], st["peer"], st["bs"], st["held"]
        A = st["ttl"] + 1
        cap = np.zeros((N, N + 1), np.int64)
        cap[:, :N] = peer[0]
        cap[:, N] = bs[0]
        u = 1.0 / (1.0 + np.exp(-out[:N, :N + 1, 0]))
        la = out[:N, :N + 1, 1:]
        pi = np.exp(la - la.max(-1, keepdims=True)); pi /= pi.sum(-1, keepdims=True)
        want = np.floor(u * cap + 0.5).astype(np.int64)
        np.fill_diagonal(want[:, :N], 0)
        order = _node_order((want[:, :N] > 0))
        for i in order:
            a = agents[i]
            if a.energy <= 0:
                continue
            delivered = 0
            links = [N] + sorted((j for j in range(N) if want[i, j] > 0), key=lambda j: -want[i, j])
            for j in links:
                n = int(want[i, j])
                if n <= 0:
                    continue
                gs = [g for g in sorted(held[i]) if held[i][g]]
                if not gs:
                    break
                ages = [int(np.clip(t - g, 0, A - 1)) for g in gs]
                avail = np.array([len(held[i][g]) for g in gs], float)
                n = int(min(n, avail.sum()))
                pa = np.array([pi[i, j, ag] for ag in ages])
                take = np.minimum(_round_within(pa / max(pa.sum(), 1e-12) * n, n), avail.astype(np.int64))
                short = n - int(take.sum())
                for q in range(len(gs)):                       # fill shortfall oldest-first
                    if short <= 0:
                        break
                    extra = int(min(short, avail[q] - take[q]))
                    take[q] += extra; short -= extra
                for g, c in zip(gs, take):
                    lst = held[i][g]
                    for _ in range(int(min(c, len(lst)))):
                        delivered += self._send(env, st, i, j, lst.pop(), g)
            if self.fill_bs:
                left = int(cap[i, N] - min(want[i, N], cap[i, N]))
                for g in sorted(held[i]):
                    lst = held[i][g]
                    while lst and left > 0:
                        delivered += self._send(env, st, i, N, lst.pop(), g); left -= 1
            self.stats["executed"] += delivered
            if delivered > 0:
                rewards[a.id] += delivered * env.REWARD_PACKET_DELIVERY
