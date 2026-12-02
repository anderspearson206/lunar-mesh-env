"""
Goal-free relay planner for a rover whose only job is to keep the scripted rovers
("mushrs") connected to the base station.

The mushrs follow known routes at known speeds, so their future positions are exact. Every
`replan_every` steps the relay scores each candidate pixel p by the fraction of predicted
(mushr, time) samples over the next `horizon_steps` that are BS-connected:

    connected = direct(q -> BS)  OR  [ peer(q, p) AND p -> BS ]

with the env's own link rules (RSSI > env.MIN_DBM_THRESHOLD; agent-as-TX for the BS link; a peer
pair is linked if either side hears the other, which is what epidemic routing uses). Samples
that fall before the relay could physically arrive at p count only if they are direct, so travel
time is part of the score. The relay then drives to the best pixel with the usual MPPI planner
(terrain/slope handling) used as a pure navigator: its comm/BS cost terms are zeroed.

Target selection is stable: among pixels within `plateau` of the best score it takes the one
nearest to the relay, and it only abandons its current target if that has fallen more than
`margin` below the best.
"""

import numpy as np
from scipy import ndimage as ndi

from .mpc_planner import MPPIPlanner


def _grid_pixel(v, n):
    return int(np.clip(round(v), 0, n - 1))


_DISC_RANGE_CACHE = {}


def disc_range_px(thr, cal, n_maps=8, n_tx=20, seed=0):
    """Map-free link range (px): the distance at which the *median* RSSI over random transmitters
    on the first `n_maps` training maps (hm_0..) drops below thr. It uses only distance, never the
    Gas Works map, so a planner built on it stands for "no terrain-aware radio model"."""
    key = (round(float(thr), 1), float(cal))
    if key not in _DISC_RANGE_CACHE:
        from .algorithms import LOOKUP_ROOT
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:256, 0:256]
        bins = np.arange(0, 200, 4)
        rows = []
        for i in range(n_maps):
            m = np.load(f"{LOOKUP_ROOT}/radio_maps_hm_{i}.npy", mmap_mode="r")
            for _ in range(n_tx):
                tx, ty = rng.integers(20, 236, 2)
                a, d = m[ty, tx].astype(np.float32) + cal, np.hypot(xx - tx, yy - ty)
                rows.append([np.median(a[(d >= b) & (d < b + 4)]) for b in bins])
        prof = np.median(np.array(rows), axis=0)
        below = np.nonzero(prof < thr)[0]
        _DISC_RANGE_CACHE[key] = float(bins[below[0]] if len(below) else bins[-1])
    return _DISC_RANGE_CACHE[key]


def score_candidates(env, relay_xy, horizon_steps=48, sample_every=4, stride=2, margin_db=4.0,
                     link_model="map", robust_radius=0.0):
    """Returns (score, xs, ys): score[iy, ix] in [0, 1] for a relay at (xs[ix], ys[iy]).

    link_model "map" uses the env's radio map: the relay's own links (to the BS and to a mushr)
    must clear the usable-link threshold (usable_link_threshold) by margin_db, since the radio maps change by a few dB between
    adjacent transmitter pixels and MPPI stops up to a step short of its target. "disc" is the
    map-free baseline: linked iff within disc_range_px of each other, no terrain.
    robust_radius (px) averages each sample's relay connectivity over that neighbourhood, i.e.
    the chance of being connected if the relay is up to that far from where it thinks it is."""
    rm = env.radio_model
    maps, cal, thr = rm.maps, float(rm.calibration_offset_db), usable_link_threshold(env)
    link_thr = thr + margin_db
    H, W = env.heightmap.shape
    xs, ys = np.arange(0, W, stride), np.arange(0, H, stride)
    X, Y = np.meshgrid(xs, ys)
    bx, by = _grid_pixel(env.base_station.x, W), _grid_pixel(env.base_station.y, H)
    disc = link_model == "disc"
    R = disc_range_px(thr, cal) if disc else None

    bs_up_ok = (np.hypot(X - bx, Y - by) < R) if disc else (env.bs_radio_map_uplink[::stride, ::stride] > link_thr)
    tau_arrive = np.hypot(X - relay_xy[0], Y - relay_xy[1]) / env.MAX_DIST_PER_STEP   # steps to get to p
    k = 2 * int(round(robust_radius / stride)) + 1

    score = np.zeros(X.shape)
    n = 0
    for aid in env.scripted_agents:
        route, agent = env.scripted_paths[aid], env.agent_map[aid]
        step = env.MAX_DIST_PER_STEP * route.speed_scale
        for t in range(0, horizon_steps + 1, sample_every):
            qx, qy = route.point_at(agent._script_s + t * step)
            qxi, qyi = _grid_pixel(qx, W), _grid_pixel(qy, H)
            n += 1
            direct = (np.hypot(qx - bx, qy - by) < R) if disc else (float(maps[qyi, qxi, by, bx]) + cal > thr)
            if direct:                                                    # already connected directly
                score += 1.0
                continue
            if disc:
                relayed = (np.hypot(X - qx, Y - qy) < R) & bs_up_ok
            else:
                hears = maps[qyi, qxi][::stride, ::stride].astype(np.float32) + cal > link_thr   # p hears q
                heard = maps[::stride, ::stride, qyi, qxi].astype(np.float32) + cal > link_thr   # q hears p
                relayed = (hears | heard) & bs_up_ok
            if k > 1:
                relayed = ndi.uniform_filter(relayed.astype(float), size=k, mode="nearest")
            score += relayed * (t >= tau_arrive)
    return score / max(n, 1), xs, ys


def usable_link_threshold(env):
    """RSSI a link must exceed to carry data: the env's connection threshold, but never below the
    5.8 GHz rate table's -82 dBm cutoff unless the radio model has a low-rate tier below it
    (set_low_rate). A link that is flagged connected yet has 0 Mbps moves no packets, so planning
    against the bare threshold optimises connectivity flags, not delivery."""
    rm = env.radio_model
    return env.MIN_DBM_THRESHOLD if getattr(rm, "low_rate_mbps", 0.0) else max(env.MIN_DBM_THRESHOLD, -82.0)


def lap_steps(env, sample_every=4):
    """Steps for the slowest scripted rover to cover its whole route once (a full period)."""
    laps = []
    for aid, route in env.scripted_paths.items():
        laps.append(route.length * (1 if route.mode == "loop" else 2) / (env.MAX_DIST_PER_STEP * route.speed_scale))
    return int(np.ceil(max(laps) / sample_every) * sample_every) if laps else 48


def make_relay_action_fn(mpc_cfg=None, relay_cfg=None, fixed_target=None):
    """action_fn(env, agent_id) for rovers in env.relay_agents (one planner per relay).
    fixed_target=(x, y) parks the relay at that pixel instead of optimising (a baseline).
    relay_cfg keys: horizon_steps (or lap=True: one full period of the scripted routes), sample_every,
    stride, replan_every, plateau, margin (score hysteresis), margin_db / link_model / robust_radius
    (see score_candidates), loc_noise_std (px; the relay's own position estimate is the truth plus a
    Gauss-Markov error with this stationary std and per-step correlation loc_corr: it plans and
    navigates from the estimate, the env moves the true position).
    The mushrs' route positions stay exact: on fixed asphalt they know their along-track position."""
    cfg = {"horizon_steps": 48, "sample_every": 4, "stride": 2, "replan_every": 5,
           "plateau": 0.01, "margin": 0.03, "margin_db": 4.0, "link_model": "map", "robust_radius": 0.0,
           "lap": False, "loc_noise_std": 0.0, "loc_corr": 0.95, **(relay_cfg or {})}
    # The MPPI is only the navigator: no comm / BS / energy terms, so the cost is goal progress.
    nav_cfg = {**(mpc_cfg or {}), "w_comm": 0.0, "w_bs": 0.0, "w_comm_info": 0.0, "w_energy": 0.0,
               "w_buffer_urgency": 0.0, "w_value": 0.0}
    for k in ("use_agent_energy", "comm_info_checkpoint", "use_lozano_routing", "lozano_obs_extra",
              "value_fn_path"):
        nav_cfg.pop(k, None)

    state, last_time = {}, {}
    latest = {}

    def action_fn(env, aid):
        if aid not in env.relay_agents:
            raise ValueError(f"{aid} is not a relay agent; the relay planner only drives env.relay_agents")
        agent = env.agent_map[aid]
        if aid not in state or env.sim_time <= last_time[aid]:        # new episode
            state[aid] = {
                "planner": MPPIPlanner(
                    radio_model=env.radio_model, heightmap=env.heightmap, env_width=env.width,
                    env_height=env.height, max_dist_per_step=env.MAX_DIST_PER_STEP,
                    max_incline=env.MAX_INCLINE_PER_STEP, min_dbm=env.MIN_DBM_THRESHOLD, agent=None,
                    seed=env.seed + env.possible_agents.index(aid), **nav_cfg),
                "target": tuple(fixed_target) if fixed_target is not None else (agent.x, agent.y),
                "score": None, "err": np.zeros(2),
                "rng": np.random.default_rng(env.seed + 7919 + env.possible_agents.index(aid))}
        last_time[aid] = env.sim_time
        st = state[aid]

        # Position the relay believes it is at (see loc_noise_std above).
        if cfg["loc_noise_std"] > 0:
            rho = cfg["loc_corr"]
            st["err"] = rho * st["err"] + np.sqrt(1 - rho ** 2) * cfg["loc_noise_std"] * st["rng"].standard_normal(2)
        ex = float(np.clip(agent.x + st["err"][0], 0, env.width - 1))
        ey = float(np.clip(agent.y + st["err"][1], 0, env.height - 1))
        horizon = lap_steps(env, cfg["sample_every"]) if cfg["lap"] else cfg["horizon_steps"]

        if fixed_target is None and env.scripted_agents and env.sim_time % cfg["replan_every"] == 0:
            score, xs, ys = score_candidates(env, (ex, ey), horizon, cfg["sample_every"], cfg["stride"],
                                             cfg["margin_db"], cfg["link_model"], cfg["robust_radius"])
            if env.free_mask is not None:
                score = np.where(env.free_mask[np.ix_(ys, xs)], score, -1.0)
            best = float(score.max())
            tx, ty = st["target"]
            cur = float(score[min(int(round(ty / cfg["stride"])), score.shape[0] - 1),
                              min(int(round(tx / cfg["stride"])), score.shape[1] - 1)])
            if st["score"] is None or cur < best - cfg["margin"]:
                iy, ix = np.nonzero(score >= best - cfg["plateau"])
                d = np.hypot(xs[ix] - ex, ys[iy] - ey)
                k = int(np.argmin(d))
                st["target"] = (float(xs[ix[k]]), float(ys[iy[k]]))
                cur = float(score[iy[k], ix[k]])
            st["score"] = cur

        planner = st["planner"]
        planner.last_rollout = None
        move = planner.plan((ex, ey), st["target"], [], (env.base_station.x, env.base_station.y))
        r = planner.last_rollout
        latest[aid] = None if r is None else {
            "positions": r["positions"].astype(np.float32), "costs": r["costs"].astype(np.float32),
            "weights": r["weights"].astype(np.float32), "chosen_action": int(r["chosen_action"])}
        return [move] + [0] * (len(env.possible_agents) + 1)

    def get_debug():
        out = dict(latest)
        latest.clear()
        return out

    action_fn.get_debug = get_debug
    action_fn.state = state          # exposed for tests / inspection: aid -> {"target", "score"}
    return action_fn
