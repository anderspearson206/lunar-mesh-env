"""
Remote-site relay experiment (conf/scenarios/remote_site_*.yaml).

Workers (every non-relay rover) do goals inside a work site far from the base station and drive
with A*; goal-free relays (env.relay_agents) try to bridge the site to the BS. One action_fn drives
both kinds, so a single benchmark spec ("site:<mode>") is one relay strategy:

  home  relays park where they start, next to the BS (no bridge; baseline)
  line  relays park evenly spaced on the straight BS -> site-centre line (map-free chain)
  chain relays park on the radio-map chain that maximises the site's mean bottleneck rate to the BS
        (single chain, DP on a stride-4 grid; see radio_chain_targets)
  mesh  relays park where the radio map predicts the most site->BS flow (_set_score; coordinate
        ascent from the better of line/chain; see radio_mesh_targets)
  geomesh  same search as mesh, but links come from a map-free distance model (disc_range_px)
  react    starts at the mesh targets, then every REPLAN steps re-optimises the same objective for
           the workers' predicted positions (their A* nav_path over the next HORIZON steps)
  georeact react with the map-free distance model

The site is the workers' agent_sectors box, so the same scenario works on every map.
"""

import os

import numpy as np

from .relay_planner import make_relay_action_fn
from .value_fn import throughput_mbps

GRID = 4                       # chain search grid stride (px)
# Placement can plan against RSSI minus a margin (hops parked at a rate-tier edge, ~-77 dBm, can drop a
# tier when relays stop 1-4 px off target). 4 dB was tried 2026-12-09 and did not help on train
# (d132 bound 5,777 vs 6,100 with 0), so the evaluated default is 0.
MARGIN_DB = 0.0
REPLAN, HORIZON, SAMPLE = 10, 20, 4   # reactive relays: replan period, look-ahead, sample spacing (steps)
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cache", "site_rssi")


def site_box(env):
    """(x_min, x_max, y_min, y_max) of the workers' sector (all workers share one box)."""
    workers = [a for a in env.possible_agents if a not in env.relay_agents]
    boxes = {env._sector_bounds(a) for a in workers}
    if len(boxes) != 1:
        raise ValueError(f"site: workers must share one sector, got {boxes}")
    return boxes.pop()


def line_targets(env):
    """Relay i of K parks at fraction (i+1)/(K+1) of the way from the BS to the site centre."""
    x0, x1, y0, y1 = site_box(env)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx, by = env.base_station.x, env.base_station.y
    relays = [a for a in env.possible_agents if a in env.relay_agents]
    k = len(relays)
    return {a: (bx + (cx - bx) * (i + 1) / (k + 1), by + (cy - by) * (i + 1) / (k + 1))
            for i, a in enumerate(relays)}


def _grid_rssi(env):
    """(G, G) dBm between stride-GRID cells, [tx_cell, rx_cell], calibration applied; cached per map."""
    rm = env.radio_model
    os.makedirs(_CACHE_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(env.hm_path))[0]
    path = os.path.join(_CACHE_DIR, f"{name}_s{GRID}.npy")
    if os.path.exists(path):
        R = np.load(path)
    else:
        sub = np.asarray(rm.maps[::GRID, ::GRID])                    # (64, 64, 256, 256)
        R = sub[:, :, ::GRID, ::GRID].reshape(sub.shape[0] * sub.shape[1], -1).astype(np.float16)
        np.save(path, R)
    return R.astype(np.float32) + float(rm.calibration_offset_db)


def radio_chain_targets(env, n_relays=None):
    """Relay targets maximising the site's mean bottleneck rate to the BS on the radio map.

    W_k[p] = best bottleneck rate (Mbps) from a relay at grid cell p to the BS using at most k
    other relays: W_0[p] = rate(p -> BS), W_k[p] = max(W_{k-1}[p], max_p' min(rate(p -> p'), W_{k-1}[p'])).
    The last relay p* maximises mean over site cells q of min(rate(q -> p*), W_{K-1}[p*]); the rest
    of the chain is read back from the argmax pointers. Links are sender-as-TX like the env's."""
    relays = [a for a in env.possible_agents if a in env.relay_agents]
    K = n_relays or len(relays)
    R = _grid_rssi(env)
    rate = throughput_mbps(R)                                         # (G, G) tx -> rx
    n = int(np.sqrt(R.shape[0]))
    ys, xs = np.divmod(np.arange(R.shape[0]), n)
    xs, ys = xs * GRID, ys * GRID
    bx, by = int(round(env.base_station.x)), int(round(env.base_station.y))
    w0 = throughput_mbps(np.asarray(env.radio_model.maps[::GRID, ::GRID, by, bx], np.float32).ravel()
                         + float(env.radio_model.calibration_offset_db))
    W, ptr = [w0], []
    for _ in range(K - 1):
        cand = np.minimum(rate, W[-1][None, :])                       # via p' (column)
        best = cand.argmax(1)
        via = cand[np.arange(len(best)), best]
        keep = W[-1] >= via
        ptr.append(np.where(keep, -1, best))
        W.append(np.maximum(W[-1], via))
    x0, x1, y0, y1 = site_box(env)
    site = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    score = np.minimum(rate[site], W[-1][None, :]).mean(0)           # (G,) last relay at p
    p = int(score.argmax())
    chain = [p]
    for k in range(K - 2, -1, -1):                                    # walk back toward the BS
        q = int(ptr[k][chain[-1]])
        if q < 0:
            continue
        chain.append(q)
    chain = chain[::-1]                                               # BS side first
    while len(chain) < len(relays):                                   # spare relays double up
        chain.append(chain[-1])
    pts = [(float(xs[c]), float(ys[c])) for c in chain]
    return {a: pts[i] for i, a in enumerate(relays)}, float(score[p])


def _set_score(rate, w0, site, nodes, n_workers=4):
    """Expected site -> BS flow proxy for candidate relay sets:
        max over relays r of min(W(r), n_workers * mean over site cells q of rate(q -> r))
    W(r) = r's widest-path (bottleneck) rate to the BS through the set; the second term is the
    workers' expected total access rate into r. All workers share one chain, so the bottleneck is
    either the chain or the access links. Validated against the oracle bound on the 26 train maps
    over four placements (line, chain, two searches): r = 0.76 / 0.83 at 92 / 132 px. An earlier
    proxy that counted any access link > 0 Mbps (0.30 / 0.88) parked relays at the BS with weak site
    links. nodes: (C, K) grid indices, one candidate relay set per row. Returns (C,)."""
    C, K = nodes.shape
    rr = rate[nodes[:, :, None], nodes[:, None, :]]                     # (C, K, K) tx -> rx
    W = w0[nodes]                                                     # (C, K) direct to BS
    for _ in range(K):
        W = np.maximum(W, np.minimum(rr, W[:, None, :]).max(2))
    access = n_workers * rate[site][:, nodes].mean(0)                 # (C, K) Mbps into r
    return np.minimum(W, access).max(1)


def _rate_tables(env, link_model="map"):
    """(rate (G,G) Mbps tx->rx, w0 (G,) Mbps cell->BS, xs, ys) on the stride-GRID grid."""
    n = env.heightmap.shape[0] // GRID
    ys, xs = np.divmod(np.arange(n * n), n)
    xs, ys = xs * GRID, ys * GRID
    bx, by = int(round(env.base_station.x)), int(round(env.base_station.y))
    if link_model == "disc":
        from .relay_planner import disc_range_px, usable_link_threshold
        Rr = disc_range_px(usable_link_threshold(env), float(env.radio_model.calibration_offset_db))
        d = np.hypot(xs[:, None] - xs[None, :], ys[:, None] - ys[None, :])
        rate = np.where(d < Rr, 1.0 - d / Rr, 0.0)                     # nearer = better, no terrain
        db = np.hypot(xs - bx, ys - by)
        return rate, np.where(db < Rr, 1.0 - db / Rr, 0.0), xs, ys
    rate = throughput_mbps(_grid_rssi(env) - MARGIN_DB)
    w0 = throughput_mbps(np.asarray(env.radio_model.maps[::GRID, ::GRID, by, bx], np.float32).ravel()
                         + float(env.radio_model.calibration_offset_db) - MARGIN_DB)
    return rate, w0, xs, ys


def _cell(x, y, n):
    return int(np.clip(round(y / GRID), 0, n - 1)) * n + int(np.clip(round(x / GRID), 0, n - 1))


def radio_mesh_targets(env, link_model="map", rounds=4, site_xy=None, start=None, tables=None):
    """Relay targets maximising _set_score (expected site -> BS flow through the relay set).
    site_xy: optional (N, 2) worker positions to serve instead of the uniform site box (cells may
    repeat, which weights them). start: optional {aid: (x, y)} warm start (else line / chain)."""
    relays = [a for a in env.possible_agents if a in env.relay_agents]
    rate, w0, xs, ys = tables if tables is not None else _rate_tables(env, link_model)
    n = int(np.sqrt(len(xs)))
    if site_xy is None:
        x0, x1, y0, y1 = site_box(env)
        site = np.nonzero((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))[0]
    else:
        site = np.array([_cell(x, y, n) for x, y in site_xy])
    cell = lambda x, y: _cell(x, y, n)
    if start is not None:
        starts = [[cell(*start[a]) for a in relays]]
    else:
        starts = [[cell(*line_targets(env)[a]) for a in relays]]
        if link_model == "map":
            starts.append([cell(*radio_chain_targets(env)[0][a]) for a in relays])
    nw = len(env.possible_agents) - len(relays)
    sc = _set_score(rate, w0, site, np.array(starts), nw)
    P = list(starts[int(sc.argmax())])
    best = float(sc.max())
    G = len(xs)
    for _ in range(rounds):
        moved = False
        for i in range(len(P)):
            cand = np.repeat(np.array(P)[None], G, 0)
            cand[:, i] = np.arange(G)
            s = np.concatenate([_set_score(rate, w0, site, cand[j:j + 512], nw) for j in range(0, G, 512)])
            j = int(s.argmax())
            if s[j] > best + 1e-9:
                P[i], best, moved = j, float(s[j]), True
        if not moved:
            break
    return {a: (float(xs[P[i]]), float(ys[P[i]])) for i, a in enumerate(relays)}, best


def predicted_worker_xy(env, horizon=HORIZON, sample=SAMPLE):
    """(N, 2) positions of every worker at t = 0, sample, ..., horizon steps ahead, walking its A*
    nav_path at MAX_DIST_PER_STEP per step (a worker that runs out of path stays at its end)."""
    out = []
    for aid in env.possible_agents:
        if aid in env.relay_agents:
            continue
        a = env.agent_map[aid]
        pts = np.array([(a.x, a.y)] + [tuple(p[:2]) for p in (a.nav_path or [])], float)
        seg = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        for t in range(0, horizon + 1, sample):
            d = min(t * env.MAX_DIST_PER_STEP, cum[-1])
            k = int(np.searchsorted(cum, d, side="right") - 1)
            k = min(k, len(pts) - 2) if len(pts) > 1 else 0
            if len(pts) == 1 or seg[k] == 0:
                out.append(pts[min(k, len(pts) - 1)])
            else:
                f = (d - cum[k]) / seg[k]
                out.append(pts[k] + f * (pts[k + 1] - pts[k]))
    return np.array(out)


def make_site_action_fn(worker_fn, mpc_cfg=None, mode="line"):
    """worker_fn(env, aid) drives the workers (e.g. make_astar_action_fn(cfg)); relays follow `mode`."""
    if mode not in ("home", "line", "chain", "mesh", "geomesh", "react", "georeact"):
        raise ValueError(f"site: unknown relay mode {mode!r}")
    relay_fns, last_time = {}, [None]

    def action_fn(env, aid):
        if aid not in env.relay_agents:
            return worker_fn(env, aid)
        if last_time[0] is None or env.sim_time < last_time[0]:     # new episode: fresh targets
            relay_fns.clear()
        last_time[0] = env.sim_time
        if aid not in relay_fns:
            if mode == "home":
                a = env.agent_map[aid]
                target = (a.x, a.y)
            elif mode == "line":
                target = line_targets(env)[aid]
            else:
                if "_targets" not in relay_fns:
                    lm = "disc" if mode.startswith("geo") else "map"
                    relay_fns["_tables"] = _rate_tables(env, lm)
                    relay_fns["_targets"] = (radio_chain_targets(env)[0] if mode == "chain" else
                                             radio_mesh_targets(env, lm, tables=relay_fns["_tables"])[0])
                    relay_fns["_replanned"] = 0
                target = relay_fns["_targets"][aid]
            relay_fns[aid] = make_relay_action_fn(mpc_cfg, fixed_target=target)
        if (mode in ("react", "georeact") and env.sim_time > 0 and env.sim_time % REPLAN == 0
                and relay_fns["_replanned"] != env.sim_time):
            relay_fns["_replanned"] = env.sim_time
            lm = "disc" if mode.startswith("geo") else "map"
            new, _ = radio_mesh_targets(env, lm, rounds=1, site_xy=predicted_worker_xy(env),
                                        start=relay_fns["_targets"], tables=relay_fns["_tables"])
            relay_fns["_targets"] = new
            for r, t in new.items():
                if r in relay_fns and r in relay_fns[r].state:
                    relay_fns[r].state[r]["target"] = t
        return relay_fns[aid](env, aid)

    action_fn.relay_fns = relay_fns
    return action_fn
