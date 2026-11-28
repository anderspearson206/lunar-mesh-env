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

from .mpc_planner import MPPIPlanner


def _grid_pixel(v, n):
    return int(np.clip(round(v), 0, n - 1))


def score_candidates(env, relay_xy, horizon_steps=48, sample_every=4, stride=2, margin_db=4.0):
    """Returns (score, xs, ys): score[iy, ix] in [0, 1] for a relay at (xs[ix], ys[iy]).
    The relay's own links (to the BS and to a mushr) must clear the threshold by margin_db: the
    radio maps change by a few dB between adjacent transmitter pixels and MPPI stops up to a step
    short of its target, so a spot that is connected by only a hair is not actually usable."""
    rm = env.radio_model
    maps, cal, thr = rm.maps, float(rm.calibration_offset_db), env.MIN_DBM_THRESHOLD
    link_thr = thr + margin_db
    H, W = env.heightmap.shape
    xs, ys = np.arange(0, W, stride), np.arange(0, H, stride)
    X, Y = np.meshgrid(xs, ys)
    bx, by = _grid_pixel(env.base_station.x, W), _grid_pixel(env.base_station.y, H)

    bs_up_ok = env.bs_radio_map_uplink[::stride, ::stride] > link_thr     # p -> BS
    step_relay = env.MAX_DIST_PER_STEP
    tau_arrive = np.hypot(X - relay_xy[0], Y - relay_xy[1]) / step_relay   # steps for the relay to get to p

    score = np.zeros(X.shape)
    n = 0
    for aid in env.scripted_agents:
        route, agent = env.scripted_paths[aid], env.agent_map[aid]
        step = env.MAX_DIST_PER_STEP * route.speed_scale
        for t in range(0, horizon_steps + 1, sample_every):
            qx, qy = route.point_at(agent._script_s + t * step)
            qxi, qyi = _grid_pixel(qx, W), _grid_pixel(qy, H)
            n += 1
            if float(maps[qyi, qxi, by, bx]) + cal > thr:                 # already connected directly
                score += 1.0
                continue
            hears = maps[qyi, qxi][::stride, ::stride].astype(np.float32) + cal > link_thr      # p hears q
            heard = maps[::stride, ::stride, qyi, qxi].astype(np.float32) + cal > link_thr      # q hears p
            score += (hears | heard) & bs_up_ok & (t >= tau_arrive)
    return score / max(n, 1), xs, ys


def make_relay_action_fn(mpc_cfg=None, relay_cfg=None, fixed_target=None):
    """action_fn(env, agent_id) for rovers in env.relay_agents (one planner per relay).
    fixed_target=(x, y) parks the relay at that pixel instead of optimising (a baseline).
    relay_cfg keys: horizon_steps, sample_every, stride, replan_every, plateau, margin (score
    hysteresis), margin_db (link safety margin, see score_candidates)."""
    cfg = {"horizon_steps": 48, "sample_every": 4, "stride": 2, "replan_every": 5,
           "plateau": 0.01, "margin": 0.03, "margin_db": 4.0, **(relay_cfg or {})}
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
                "score": None}
        last_time[aid] = env.sim_time
        st = state[aid]

        if fixed_target is None and env.scripted_agents and env.sim_time % cfg["replan_every"] == 0:
            score, xs, ys = score_candidates(env, (agent.x, agent.y), cfg["horizon_steps"],
                                             cfg["sample_every"], cfg["stride"], cfg["margin_db"])
            if env.free_mask is not None:
                score = np.where(env.free_mask[np.ix_(ys, xs)], score, -1.0)
            best = float(score.max())
            tx, ty = st["target"]
            cur = float(score[min(int(round(ty / cfg["stride"])), score.shape[0] - 1),
                              min(int(round(tx / cfg["stride"])), score.shape[1] - 1)])
            if st["score"] is None or cur < best - cfg["margin"]:
                iy, ix = np.nonzero(score >= best - cfg["plateau"])
                d = np.hypot(xs[ix] - agent.x, ys[iy] - agent.y)
                k = int(np.argmin(d))
                st["target"] = (float(xs[ix[k]]), float(ys[iy[k]]))
                cur = float(score[iy[k], ix[k]])
            st["score"] = cur

        planner = st["planner"]
        planner.last_rollout = None
        move = planner.plan((agent.x, agent.y), st["target"], [], (env.base_station.x, env.base_station.y))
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
