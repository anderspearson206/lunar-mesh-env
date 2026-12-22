"""
Standard benchmark for the rover navigation algorithms.

Runs every algorithm on the same (map, seed) episodes, collects per-episode
metrics, and reports per-algorithm statistics with confidence intervals. Maps
are the independent unit (episodes on one map share terrain), so CIs are
cluster-bootstrapped over per-map means. Protocol rules live in
conf/config.yaml's `benchmark:` section.
"""

import csv
import json
import math
import os
import subprocess
import time
from datetime import datetime

import numpy as np

from lunar_mesh_env.scenario import load_scenario
from lunar_mesh_env.algorithms import (
    LATEST_CHECKPOINT_FILE, LATEST_LOZANO_DQN_CHECKPOINT_FILE,
    LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE, REPO_ROOT, build_env,
    build_radio_model, get_algorithm, hm_path, lookup_maps_path, make_probe_env_fn,
    model_is_radio_aware, obs_extra_for_model, read_latest_checkpoint,
)
from lunar_mesh_env.pathfinding import a_star_search_rm

HEADLINE = ["goals_completed", "unique_packets"]

# name -> (higher_is_better, description)
METRICS = {
    "goals_completed":            (True,  "goals reached (all rovers)"),
    "time_to_first_goal":         (False, "steps until any rover reaches a goal"),
    "distance_travelled":         (None,  "distance moved (px, all rovers)"),
    "energy_used":                (False, "energy consumed (J, all rovers)"),
    "path_efficiency_first_goal": (True,  "A* path length / distance to first goal"),
    "blocked_steps":              (False, "move commands that didn't move the rover"),
    "unique_packets":             (True,  "unique packets at the base station"),
    "packets_generated":          (None,  "packets generated"),
    "delivery_ratio":             (True,  "unique packets / generated"),
    "duplicates":                 (False, "duplicate packets at the base station"),
    "packets_evicted_overflow":   (False, "packets evicted (buffer full) before delivery or expiry, all rovers"),
    "packets_dropped":            (False, "unique packets lost: never delivered and held by no rover at episode end (expired or evicted)"),
    "packets_in_flight_end":      (None,  "unique packets undelivered but still buffered at episode end"),
    "packets_expired":            (False, "packet copies dropped on TTL expiry, all rovers (counts copies, like evictions)"),
    "mean_delay_steps":           (False, "mean generation-to-delivery delay (steps)"),
    "bs_connected_frac":          (True,  "fraction of rover-steps connected to the BS"),
    "network_connected_frac":     (True,  "fraction of rover-steps connected to the mesh network (BS direct link OR at least one live peer link)"),
    "mean_rssi_bs":               (True,  "mean rover-to-BS RSSI (dBm)"),
    "scripted_reach_frac":        (True,  "fraction of scripted-rover steps with a path to the BS (direct or multi-hop via peers); nan without scripted rovers"),
    "wall_ms_per_step":           (False, "action_fn wall time per env step (ms, all rovers)"),
}
# Routing oracle (lunar_mesh_env/flow_oracle.py), filled only when benchmark.oracle.enabled.
# Kept out of METRICS so tuning code and oracle-free runs are unchanged.
ORACLE_METRICS = {
    "oracle_ub_fd":               (None,  "routing upper bound given these trajectories: TTL-enforced max-flow, full duplex"),
    "oracle_ub_airtime":          (None,  "same, one radio per rover (bounds single-edge/airtime routing, not epidemic)"),
    "oracle_ub_nottl":            (None,  "same, TTL ignored (exact integral max-flow)"),
    "oracle_bs_cap":              (None,  "trivial cut: total uplink capacity over the episode (packets)"),
    "oracle_cut_bs_frac":         (None,  "share of the TTL-free min cut made of BS uplink edges"),
    "oracle_cut_supply_frac":     (None,  "share of the TTL-free min cut made of supply (generation) edges"),
    "oracle_min_mean_delay":      (None,  "min mean delay (steps) among max flows (only with the 'delay' mode)"),
    "routing_efficiency":         (True,  "unique_packets / oracle_ub_fd"),
    "routing_efficiency_airtime": (True,  "unique_packets / oracle_ub_airtime"),
    "late_deliveries":            (False, "unique packets delivered after gen_step + TTL (env head-only expiry quirk)"),
    "max_delay_steps":            (None,  "largest generation-to-delivery delay of any delivered packet (steps)"),
    "oracle_solve_s":             (None,  "oracle wall time per episode (s)"),
}
TIMING_COLUMNS = ["wall_ms_per_step", "oracle_solve_s"]   # machine-dependent; excluded from determinism checks
ID_COLUMNS = ["algorithm", "map_name", "seed", "steps_run"]


# ---------------------------------------------------------------------------
# Scenario / algorithm resolution
# ---------------------------------------------------------------------------

MAP_SEED_STRIDE = 1000


def episode_seed(base_seed, map_index):
    """A seed alone fixes BS position, spawns and goals, independent of terrain, so
    reusing the same seeds on every map would replay identical layouts. Offsetting
    by map index gives each (map, seed) episode its own layout."""
    return base_seed + MAP_SEED_STRIDE * map_index


def resolve_scenario(config, split="test", smoke=False, steps=None, seeds_per_map=None, num_agents=None,
                     sector_restricted=False, min_dbm_threshold=None, bs_pos=None, scenario_file=None):
    bench = config.get("benchmark", {})
    maps_cfg = bench.get("maps", {})
    train_maps, test_maps = maps_cfg.get("train", []), maps_cfg.get("test", [])
    assert not set(train_maps) & set(test_maps), "benchmark.maps: train and test overlap"
    seeds_cfg = config.get("seeds", {})
    assert not set(seeds_cfg.get("train", [])) & set(seeds_cfg.get("eval", [])), \
        "seeds.train and seeds.eval overlap"

    maps = list(test_maps if split == "test" else train_maps)
    seed_pool = list(seeds_cfg.get("eval" if split == "test" else "train", []))
    n_seeds = seeds_per_map or bench.get("seeds_per_map", 2)
    assert len(seed_pool) >= n_seeds, f"need {n_seeds} seeds, config has {len(seed_pool)}"
    seeds = seed_pool[:n_seeds]
    steps = steps or bench.get("steps", 250)
    scn, ttl = {}, None
    if scenario_file:
        # A scenario YAML (conf/scenarios/*.yaml) fixes the map, rover count and BS position
        # and supplies scripted routes; explicit num_agents / bs_pos arguments still win.
        scn = load_scenario(scenario_file)
        maps = [scn["map"]] if scn.get("map") else maps   # map-free scenario: keep the split's maps
        num_agents = num_agents if num_agents is not None else scn["num_agents"]
        bs_pos = bs_pos if bs_pos is not None else scn["bs_pos"]
        min_dbm_threshold = min_dbm_threshold if min_dbm_threshold is not None else scn["min_dbm_threshold"]
        ttl = scn["ttl"]
    if smoke:
        maps, seeds, steps = maps[:2], seeds[:1], 30
    return {
        "split": split, "maps": maps, "seeds": seeds, "steps": steps,
        "seed_rule": f"episode seed = base seed + {MAP_SEED_STRIDE} * map index",
        "routing": bench.get("routing", "epidemic"),
        "ttl": ttl if ttl is not None else bench.get("ttl", 100),
        "num_agents": num_agents if num_agents is not None else config.get("num_agents", 3),
        "sector_restricted": sector_restricted,
        "min_dbm_threshold": min_dbm_threshold,
        "bs_pos": list(bs_pos) if bs_pos else None,
        "scenario_file": scenario_file,
    }


def parse_spec(spec):
    """'astar' / 'mpc' / 'random' pass through. 'ppo:<model>:<checkpoint>' or 'ppo:latest'
    (nav_only_epidemic, conf/latest_checkpoint.txt) become a PPO dict. 'dqn:<model>:
    <checkpoint>' or 'dqn:latest' (lozano_dqn, conf/latest_checkpoint_lozano_dqn.txt)
    become a DQN dict the same way. 'lozano_rl_nav:latest' (joint PPO nav+comm policy,
    conf/latest_checkpoint_lozano_rl_nav.txt) is its own prefix rather than going
    through 'ppo:' — it's a different model/action-space than nav_only_epidemic, so it
    needs its own "latest" pointer, same reasoning as 'dqn:' getting its own prefix."""
    if isinstance(spec, dict):
        return spec
    for prefix, algo_type, default_model, latest_file in (
        ("ppo:", "ppo", "nav_only_epidemic", LATEST_CHECKPOINT_FILE),
        ("dqn:", "dqn", "lozano_dqn", LATEST_LOZANO_DQN_CHECKPOINT_FILE),
        ("lozano_rl_nav:", "ppo", "lozano_rl_nav", LATEST_LOZANO_RL_NAV_CHECKPOINT_FILE),
    ):
        if not spec.startswith(prefix):
            continue
        rest = spec[len(prefix):]
        if rest == "latest":
            ckpt = read_latest_checkpoint(latest_file)
            if not ckpt:
                raise ValueError(f"{prefix}latest requested but {latest_file} is missing")
            return {"type": algo_type, "model": default_model, "checkpoint": ckpt}
        model, _, ckpt = rest.partition(":")
        return {"type": algo_type, "model": model, "checkpoint": ckpt}
    return spec


def _git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                             stderr=subprocess.DEVNULL, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# One episode
# ---------------------------------------------------------------------------

def _path_length(path):
    p = np.asarray(path, dtype=float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _reference_lengths(env):
    """A* (8dir, no radio bias) path length spawn -> first goal, per rover."""
    out = {}
    for aid, agent in env.agent_map.items():
        path = a_star_search_rm(env.heightmap, env.bs_radio_map,
                                (int(agent.x), int(agent.y)), (int(agent.goal_x), int(agent.goal_y)),
                                max_incline=env.MAX_INCLINE_PER_STEP, radio_weight=0.0)
        out[aid] = _path_length(path) if path else float("nan")
    return out


def _nanmean(xs):
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def _noop_action(env, aid):
    """All-zero action (idle, no transmit) for rovers the env drives itself (scripted routes)."""
    return np.zeros(len(env.action_space(aid).nvec), dtype=np.int64)


def _bs_reachable(env):
    """Agents with a path to the BS: bs_connected, or linked (either direction, as routing
    treats peers) through a chain of peers to one that is."""
    agents = list(env.agent_map.values())
    reach = {a.id for a in agents if a.bs_connected}
    frontier = [a for a in agents if a.id in reach]
    while frontier:
        a = frontier.pop()
        for b in agents:
            if b.id not in reach and (b in a.neighbors or a in b.neighbors):
                reach.add(b.id)
                frontier.append(b)
    return reach


def run_episode(env, action_fn, steps, seed, recorder=None):
    """Run one episode and return its metrics dict. No snapshots are kept. goals_completed
    and path efficiency count only planned rovers: a scripted rover's goals just follow
    from its route length and speed. recorder: optional flow_oracle.TraceRecorder."""
    env.reset(seed=seed)
    if recorder is not None:
        recorder.on_reset(env)
    bs = env.base_station
    ref_len = _reference_lengths(env)
    first_goal_dist = {}
    time_to_first_goal = float("nan")
    blocked = 0
    rssi_sum, conn_sum, net_conn_sum, rover_steps = 0.0, 0, 0, 0
    script_reach, script_steps = 0, 0
    action_time = 0.0
    steps_run = 0

    for _ in range(steps):
        before = {aid: (a.x, a.y) for aid, a in env.agent_map.items()}
        t0 = time.perf_counter()
        actions = {aid: _noop_action(env, aid) if aid in env.scripted_agents else action_fn(env, aid)
                   for aid in env.agents}
        action_time += time.perf_counter() - t0

        _, _, terms, truncs, _ = env.step(actions)
        steps_run += 1
        if recorder is not None:
            recorder.on_step(env)

        for aid, act in actions.items():
            cmd = act[0] if hasattr(act, "__len__") else act
            a = env.agent_map[aid]
            if int(cmd) != 0 and (a.x, a.y) == before[aid]:
                blocked += 1
            if aid in env.scripted_agents:
                continue
            if aid not in first_goal_dist and env.agent_goals_completed[aid] > 0:
                first_goal_dist[aid] = a.total_distance
                if math.isnan(time_to_first_goal):
                    time_to_first_goal = float(env.sim_time)
        if env.scripted_agents:
            reach = _bs_reachable(env)
            script_reach += sum(aid in reach for aid in env.scripted_agents)
            script_steps += len(env.scripted_agents)
        for a in env.agent_map.values():
            rover_steps += 1
            conn_sum += int(bool(a.bs_connected))
            net_conn_sum += int(bool(a.bs_connected or a.neighbors))
            rssi_sum += env.radio_model.get_signal_strength(a.x, a.y, bs.x, bs.y)

        if not env.agents or all(terms.values()) or all(truncs.values()):
            break

    effs = [ref_len[aid] / d for aid, d in first_goal_dist.items() if d > 0 and not math.isnan(ref_len[aid])]
    delays = [m["delay_steps"] for m in bs.delivered_metrics]
    generated = env.packets_generated
    unique = env.unique_packets_rcvd
    # Read buffers, not PayloadManager._ids: send_packet drops a packet's id while keeping it buffered.
    held = {p.packet_id for a in env.agent_map.values() for p in a.payload_manager.buffer}
    in_flight = len(held - bs.packets_received)
    return {
        "steps_run": steps_run,
        "goals_completed": int(sum(n for aid, n in env.agent_goals_completed.items()
                                  if aid not in env.scripted_agents)),
        "time_to_first_goal": time_to_first_goal,
        "distance_travelled": float(sum(a.total_distance for a in env.agent_map.values())),
        "energy_used": float(sum(env.START_ENERGY - a.energy for a in env.agent_map.values())),
        "path_efficiency_first_goal": float(np.mean(effs)) if effs else float("nan"),
        "blocked_steps": blocked,
        "unique_packets": unique,
        "packets_generated": generated,
        "delivery_ratio": unique / generated if generated else float("nan"),
        "duplicates": bs.num_duplicates_received,
        "packets_evicted_overflow": env.packets_evicted_overflow,
        "packets_dropped": generated - unique - in_flight,
        "packets_in_flight_end": in_flight,
        "packets_expired": int(sum(a.payload_manager.num_expired for a in env.agent_map.values())),
        "mean_delay_steps": float(np.mean(delays)) if delays else float("nan"),
        "bs_connected_frac": conn_sum / rover_steps if rover_steps else float("nan"),
        "network_connected_frac": net_conn_sum / rover_steps if rover_steps else float("nan"),
        "mean_rssi_bs": rssi_sum / rover_steps if rover_steps else float("nan"),
        "scripted_reach_frac": script_reach / script_steps if script_steps else float("nan"),
        "wall_ms_per_step": 1000.0 * action_time / max(steps_run, 1),
    }


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------

def oracle_columns(env, recorder, radio_model, unique, oracle_cfg, map_name, seed, trace_dir=None,
                   trace_name=None):
    """Routing-oracle columns for one finished episode (see lunar_mesh_env/flow_oracle.py)."""
    from lunar_mesh_env.flow_oracle import run_oracle
    trace = recorder.trace(map_name, seed)
    if trace_dir and oracle_cfg.get("save_traces", True):
        os.makedirs(trace_dir, exist_ok=True)
        trace.save_npz(os.path.join(trace_dir, f"{trace_name}.npz"))
    t0 = time.perf_counter()
    cols = run_oracle(trace, radio_model, modes=tuple(oracle_cfg.get("modes", ("nottl", "fd", "airtime"))))
    cols["oracle_solve_s"] = time.perf_counter() - t0
    nan = float("nan")
    for k in ORACLE_METRICS:
        cols.setdefault(k, nan)
    fd, air = cols["oracle_ub_fd"], cols["oracle_ub_airtime"]
    cols["routing_efficiency"] = unique / fd if fd and not math.isnan(fd) else nan
    cols["routing_efficiency_airtime"] = unique / air if air and not math.isnan(air) else nan
    delays = [m["delay_steps"] for m in env.base_station.delivered_metrics]
    cols["late_deliveries"] = sum(d > env.PACKET_TTL for d in delays)
    cols["max_delay_steps"] = float(max(delays)) if delays else nan
    return {k: cols[k] for k in ORACLE_METRICS}


def run_benchmark(scenario, specs, astar_cfg=None, mpc_cfg=None, astar_tuned_cfg=None,
                  log=print, on_map_done=None, oracle_cfg=None, run_dir=None):
    """Map-outer loop: for each map, run every algorithm on every seed, then release
    the map's radio model so only one 8.6 GB lookup file is hot at a time.
    Returns (rows, algorithms)."""
    maps, seeds = scenario["maps"], scenario["seeds"]
    for m in maps:
        if lookup_maps_path(m) is None:
            raise FileNotFoundError(f"No precomputed radio map for {m}")

    # Scripted-rover routes / free-area mask from the scenario YAML (None when not used).
    env_scn = load_scenario(scenario["scenario_file"]) if scenario.get("scenario_file") else {}

    def make_env(map_name, radio_model, env_cls, seed, routing=None, radio_bias=0.0, radio_aware=True,
                obs_extra=None):
        return build_env(map_name, radio_model, env_cls, scenario["num_agents"], seed=seed,
                         routing=routing if routing is not None else scenario["routing"],
                         ttl=scenario["ttl"], steps=scenario["steps"], radio_bias=radio_bias,
                         sector_restricted=scenario.get("sector_restricted", False),
                         min_dbm_threshold=scenario.get("min_dbm_threshold"),
                         agent_sectors=scenario.get("agent_sectors") or env_scn.get("agent_sectors"), bs_pos=scenario.get("bs_pos"),
                         burst_probability=scenario.get("burst_probability"),
                         buffer_capacity_bits=scenario.get("buffer_capacity_bits"),
                         burst_size_mbits=scenario.get("burst_size_mbits"), radio_aware=radio_aware,
                         obs_extra=obs_extra, spray_copies=scenario.get("spray_copies"),
                         scripted_paths=env_scn.get("scripted_paths"), free_mask=env_scn.get("free_mask"),
                         relay_agents=env_scn.get("relay_agents"))

    # Built per-spec (not shared across the suite): a spec's model name (e.g.
    # "lozano_dqn_noradio") determines whether its probe/env need the paper-faithful
    # observation instead of the radio-aware one — a single shared probe_env_fn would
    # silently give a "_noradio" policy the wrong observation shape's *semantics*
    # (same shape, wrong fields) if any other spec in the same suite is radio-aware.
    # Same reasoning for obs_extra ("_linkaware"/"_lookahead" models).
    algorithms = []
    for s in specs:
        spec = parse_spec(s)
        model = spec.get("model") if isinstance(spec, dict) else None
        radio_aware = model_is_radio_aware(model) if model else True
        obs_extra = obs_extra_for_model(model) if model else None
        probe_env_fn = make_probe_env_fn(maps[0], lookup_maps_path(maps[0]), scenario["num_agents"],
                                         seed=seeds[0], routing=scenario["routing"],
                                         ttl=scenario["ttl"], steps=scenario["steps"],
                                         radio_aware=radio_aware, obs_extra=obs_extra)
        algorithms.append(get_algorithm(spec, astar_cfg=astar_cfg, astar_tuned_cfg=astar_tuned_cfg,
                                        mpc_cfg=mpc_cfg, probe_env_fn=probe_env_fn))
    names = [a.name for a in algorithms]
    assert len(set(names)) == len(names), f"duplicate algorithm names: {names}"

    rows = []
    only = scenario.get("only_maps")
    for mi, map_name in enumerate(maps):
        if only and map_name not in only:
            continue  # keep mi = index in the full map list so episode seeds match full runs
        radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        low_rate = env_scn.get("low_rate_mbps") or scenario.get("low_rate_mbps")
        if low_rate:
            radio_model.set_low_rate(low_rate, scenario["min_dbm_threshold"] or -82.0)
        for alg in algorithms:
            for base_seed in seeds:
                seed = episode_seed(base_seed, mi)
                env = make_env(map_name, radio_model, alg.env_cls, seed,
                               routing=alg.routing_override, radio_bias=alg.radio_bias,
                               radio_aware=alg.radio_aware, obs_extra=alg.obs_extra)
                t0 = time.perf_counter()
                recorder = None
                if oracle_cfg and oracle_cfg.get("enabled"):
                    from lunar_mesh_env.flow_oracle import TraceRecorder
                    recorder = TraceRecorder()
                metrics = run_episode(env, alg.make_action_fn(), scenario["steps"], seed, recorder=recorder)
                extra = ""
                if recorder is not None:
                    metrics.update(oracle_columns(
                        env, recorder, radio_model, metrics["unique_packets"], oracle_cfg, map_name, seed,
                        trace_dir=os.path.join(run_dir, "traces") if run_dir else None,
                        trace_name=f"{alg.name.replace(':', '_').replace('/', '_')}__{map_name}__{seed}"))
                    extra = (f" oracle_fd={metrics['oracle_ub_fd']:.0f} "
                             f"eff={metrics['routing_efficiency']:.3f}")
                rows.append({"algorithm": alg.name, "map_name": map_name, "seed": seed, **metrics})
                log(f"[{mi + 1}/{len(maps)}] {map_name} seed={seed} {alg.name}: "
                    f"goals={metrics['goals_completed']} packets={metrics['unique_packets']}{extra} "
                    f"({time.perf_counter() - t0:.1f}s)")
        del radio_model
        if on_map_done:
            on_map_done(rows)
    return rows, algorithms


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def write_episodes(rows, path):
    cols = ID_COLUMNS + list(METRICS) + [m for m in ORACLE_METRICS if any(m in r for r in rows)]
    nan = float("nan")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            vals = {c: r.get(c, nan) for c in cols}
            w.writerow({c: repr(v) if isinstance(v, float) else v for c, v in vals.items()})


def read_episodes(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out = {"algorithm": r["algorithm"], "map_name": r["map_name"], "seed": int(r["seed"]),
                   "steps_run": int(r["steps_run"])}
            for m in METRICS:
                out[m] = float(r.get(m, "nan"))     # columns added after a run was recorded read as nan
            for m in ORACLE_METRICS:
                if m in r:
                    out[m] = float(r[m])
            rows.append(out)
    return rows


def make_meta(scenario, algorithms, astar_cfg, mpc_cfg, config, ppo_trained_on,
             astar_tuned_cfg=None):
    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "scenario": scenario,
        "algorithms": [{"name": a.name, "label": a.label, "checkpoint": a.checkpoint,
                        "model": a.model, "is_ppo": a.checkpoint is not None,
                        "routing_override": a.routing_override, "radio_bias": a.radio_bias,
                        "radio_aware": a.radio_aware, "obs_extra": a.obs_extra} for a in algorithms],
        "astar_cfg": astar_cfg, "astar_tuned_cfg": astar_tuned_cfg, "mpc_cfg": mpc_cfg,
        "ppo_trained_on": ppo_trained_on,
        "benchmark_cfg": config.get("benchmark", {}),
        "git": _git_info(),
    }


def new_run_dir(config, name):
    root = os.path.join(REPO_ROOT, config.get("benchmark", {}).get("results_dir", "results/benchmark"))
    d = os.path.join(root, f"{datetime.now():%Y%m%d_%H%M%S}_{name}")
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _per_map_means(rows, alg, metric, exclude_maps=()):
    """{map: mean over that map's seeds} for one algorithm, NaN-only maps dropped."""
    by_map = {}
    for r in rows:
        if r["algorithm"] == alg and r["map_name"] not in exclude_maps:
            by_map.setdefault(r["map_name"], []).append(r[metric])
    out = {m: _nanmean(v) for m, v in by_map.items()}
    return {m: v for m, v in out.items() if not math.isnan(v)}


def _bootstrap_ci(x, n_resamples=5000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _wilcoxon_p(diffs):
    from scipy.stats import wilcoxon
    d = np.asarray(diffs, dtype=float)
    if len(d) < 1 or np.all(d == 0):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def _fmt(x, digits=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(lines)


def debug_command(row, alg_meta, scenario):
    # debug_visualizer.py has no --astar-params-equivalent flag for the tuned-A*/
    # mpc_lozano variants (not in scope when those were added) — these run the same
    # underlying planner class, just without the tuned/trained extra, rather than
    # printing a broken command.
    if alg_meta["name"] in ("astar", "astar_spray", "astar_tuned", "astar_tuned_spray"):
        mode = "--astar"
    elif alg_meta["name"] in ("mpc", "mpc_spray", "mpc_lozano", "mpc_trial34", "mpc_trial51"):
        mode = "--mpc"
    elif alg_meta["is_ppo"]:
        mode = f"--model {alg_meta['model']} --checkpoint {alg_meta['checkpoint']}"
    else:
        mode = ""
    # Per-algorithm routing override (e.g. spray_and_wait) takes precedence over
    # the scenario's global routing for an accurate repro command.
    routing = alg_meta.get("routing_override") or scenario["routing"]
    sector_flag = " --sector-restricted" if scenario.get("sector_restricted") else ""
    return (f"python examples/debug_visualizer.py {mode} --map {row['map_name']} --seed {row['seed']} "
            f"--routing {routing} --ttl {scenario['ttl']} --steps {scenario['steps']}{sector_flag}").replace("  ", " ")


def build_report(rows, meta):
    sc = meta["scenario"]
    algs = meta["algorithms"]
    trained_on = set(meta.get("ppo_trained_on", []))

    def excluded(a):
        return trained_on if a["is_ppo"] else set()

    out = [f"# Benchmark summary ({meta['created']})", ""]
    out.append(f"- split: **{sc['split']}**, maps: {', '.join(sc['maps'])}")
    out.append(f"- base seeds: {sc['seeds']} ({sc.get('seed_rule', '')}), steps: {sc['steps']}, routing: {sc['routing']}, "
               f"ttl: {sc['ttl']}, rovers: {sc['num_agents']}")
    for a in algs:
        if a["is_ppo"] and trained_on & set(sc["maps"]):
            out.append(f"- `{a['name']}` was trained on {sorted(trained_on)}; those maps are excluded from "
                       f"its aggregate and from paired comparisons (per-map rows still show them).")
    out.append("")

    out.append("## Aggregate (mean of per-map means, 95% bootstrap CI over maps)")
    out.append("")
    body = []
    for metric, (_, desc) in METRICS.items():
        for a in algs:
            pm = _per_map_means(rows, a["name"], metric, excluded(a))
            v = np.array(list(pm.values()))
            lo, hi = _bootstrap_ci(v)
            body.append([metric, a["name"], len(v),
                         _fmt(v.mean() if len(v) else float("nan"), 3),
                         _fmt(float(np.median(v)) if len(v) else float("nan"), 3),
                         f"[{_fmt(lo, 3)}, {_fmt(hi, 3)}]"])
    out.append(_table(["metric", "algorithm", "n maps", "mean", "median", "95% CI"], body))
    out.append("")

    out.append("## Per-map (mean over seeds)")
    for metric in HEADLINE:
        out += ["", f"**{metric}**", ""]
        maps = sc["maps"]
        body = []
        for m in maps:
            cells = [m]
            for a in algs:
                vals = [r[metric] for r in rows if r["algorithm"] == a["name"] and r["map_name"] == m]
                tag = "*" if m in excluded(a) else ""
                cells.append(_fmt(_nanmean(vals), 1) + tag)
            body.append(cells)
        out.append(_table(["map"] + [a["name"] for a in algs], body))
    if any(a["is_ppo"] for a in algs) and trained_on & set(sc["maps"]):
        out += ["", "`*` = policy trained on this map (excluded from aggregates)."]
    out.append("")

    if len(algs) >= 2:
        base = algs[0]
        out.append(f"## Paired by map vs `{base['name']}` (difference = other - {base['name']})")
        out.append("")
        body = []
        for a in algs[1:]:
            ex = excluded(a) | excluded(base)
            for metric in METRICS:
                pa = _per_map_means(rows, base["name"], metric, ex)
                pb = _per_map_means(rows, a["name"], metric, ex)
                common = sorted(set(pa) & set(pb))
                if not common:
                    continue
                d = np.array([pb[m] - pa[m] for m in common])
                lo, hi = _bootstrap_ci(d)
                body.append([a["name"], metric, len(d), _fmt(d.mean(), 3), f"[{_fmt(lo, 3)}, {_fmt(hi, 3)}]",
                             f"{int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}",
                             _fmt(_wilcoxon_p(d), 4)])
        out.append(_table(["algorithm", "metric", "n maps", "mean diff", "95% CI", "higher/tie/lower", "Wilcoxon p"], body))
        out.append("")

    out += _oracle_section(rows, algs, excluded)

    out.append("## Worst episodes (lowest value, per headline metric)")
    for a in algs:
        for metric in HEADLINE:
            mine = sorted((r for r in rows if r["algorithm"] == a["name"]), key=lambda r: r[metric])[:3]
            out += ["", f"**{a['name']} / {metric}**", ""]
            for r in mine:
                out.append(f"- {r['map_name']} seed {r['seed']}: {r[metric]:g} — `{debug_command(r, a, sc)}`")
    out.append("")
    return "\n".join(out)


def _oracle_section(rows, algs, excluded):
    """Routing-oracle aggregate, present only when episodes carry oracle columns."""
    if not any("oracle_ub_fd" in r for r in rows):
        return []
    out = ["## Routing oracle (max-flow over the time-expanded contact graph)", "",
           "Upper bound on unique packets that ANY router could deliver from each method's own "
           "trajectories (lunar_mesh_env/flow_oracle.py, docs/flow_oracle.md). It bounds routing "
           "given trajectories; the joint trajectory+routing optimum is intractable and is not "
           "bounded here. `oracle_ub_fd` bounds every method (incl. epidemic); `oracle_ub_airtime` "
           "(one radio per rover) bounds single-edge methods only. Efficiency = unique_packets / bound.",
           ""]
    body = []
    for a in algs:
        cells = [a["name"]]
        for metric in ["unique_packets", "oracle_ub_fd", "routing_efficiency", "oracle_ub_airtime",
                       "routing_efficiency_airtime", "oracle_ub_nottl", "oracle_cut_bs_frac",
                       "late_deliveries"]:
            pm = _per_map_means([r for r in rows if metric in r], a["name"], metric, excluded(a))
            v = np.array(list(pm.values()))
            if not len(v):
                cells.append("n/a")
                continue
            lo, hi = _bootstrap_ci(v)
            cells.append(f"{_fmt(v.mean(), 3)} [{_fmt(lo, 3)}, {_fmt(hi, 3)}]")
        viol = sum(1 for r in rows if r["algorithm"] == a["name"] and "oracle_ub_fd" in r
                   and r["unique_packets"] > r["oracle_ub_fd"] + 1e-6)
        cells.append(str(viol))
        body.append(cells)
    out.append(_table(["algorithm", "unique", "UB fd", "eff fd", "UB airtime", "eff airtime",
                       "UB no-TTL", "BS share of min cut", "late deliveries", "episodes > UB fd"], body))
    out.append("")
    return out


def save_run(run_dir, rows, meta):
    write_episodes(rows, os.path.join(run_dir, "episodes.csv"))
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    report = build_report(rows, meta)
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write(report)
    return report
