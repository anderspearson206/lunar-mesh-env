"""
Closed-loop check of the standalone relay core (deploy/relay_node/relay_core.py): the simulator's
relay rover is driven by RelayCore (live mushr positions, no route/phase knowledge) with the same
MPPI navigator as the `relay` benchmark arm, and its delivered packets are compared with that arm.
--world-offset-db makes the simulated world's links that many dB stronger/weaker than the map the
tables were built from (a stand-in for a map that is wrong in the real world). The simulator's own
planner sees the true world, the standalone core only sees the tables, with its measurement
correction on (readings of its own received RSSI, as the ESP32 would give) or off (--no-measurements).

    python examples/relay_core_replay.py --seeds 99 211 199
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "deploy", "relay_node"))

import numpy as np

from lunar_mesh_env.algorithms import build_env, build_radio_model, get_algorithm, hm_path, lookup_maps_path
from lunar_mesh_env.benchmark import _noop_action
from lunar_mesh_env.marl_env import LunarRoverMeshEnv
from lunar_mesh_env.mpc_planner import MPPIPlanner
from lunar_mesh_env.scenario import load_scenario
from relay_core import RelayCore

MPC = {"horizon": 3, "num_samples": 128, "temperature": 1.75, "noise_sigma": 0.5, "w_goal": 2.0}
NAV = {**MPC, "w_comm": 0.0, "w_bs": 0.0, "w_comm_info": 0.0, "w_energy": 0.0, "w_buffer_urgency": 0.0, "w_value": 0.0}


def run_core(env, tables, seed, use_measurements):
    core = RelayCore(tables)
    relay = env.agent_map["rover_2"]
    planner = MPPIPlanner(radio_model=env.radio_model, heightmap=env.heightmap, env_width=env.width,
                          env_height=env.height, max_dist_per_step=env.MAX_DIST_PER_STEP,
                          max_incline=env.MAX_INCLINE_PER_STEP, min_dbm=env.MIN_DBM_THRESHOLD, agent=None,
                          seed=seed + 2, **NAV)
    rm = env.radio_model
    env.reset(seed=seed)
    for step in range(250):
        t = env.sim_time * 20.0
        for aid in env.scripted_agents:
            a = env.agent_map[aid]
            core.observe_mushr(t, aid, (a.x, a.y))
            if use_measurements and step % 2 == 0:          # the relay's ESP32 "hears" the mushr
                measured = rm.get_signal_strength(a.x, a.y, relay.x, relay.y)   # the world's true RSSI
                core.add_measurement("mushr_to_relay", measured, aid, (relay.x, relay.y))
        if step % 5 == 0:
            core.update((relay.x, relay.y))
        move = planner.plan((relay.x, relay.y), core.target, [], (env.base_station.x, env.base_station.y))
        acts = {a: (_noop_action(env, a) if a in env.scripted_agents else np.array([move, 0, 0, 0, 0]))
                for a in env.agents}
        env.step(acts)
    return env.unique_packets_rcvd, core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="conf/scenarios/gasworks_relay.yaml")
    ap.add_argument("--tables", default="deploy/relay_node/relay_tables_gasworks.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[99, 211, 199])
    ap.add_argument("--world-offset-db", type=float, default=0.0)
    ap.add_argument("--no-measurements", action="store_true")
    args = ap.parse_args()
    scn = load_scenario(args.scenario)
    rm = build_radio_model(np.load(hm_path(scn["map"])), lookup_maps_path(scn["map"]))
    if scn.get("low_rate_mbps"):
        rm.set_low_rate(scn["low_rate_mbps"], scn["min_dbm_threshold"] or -82.0)
    rm.calibration_offset_db += args.world_offset_db      # the world differs from the tables' map

    def make_env(seed):
        return build_env(scn["map"], rm, LunarRoverMeshEnv, scn["num_agents"], seed=seed, routing="epidemic",
                         ttl=scn["ttl"] or 100, steps=250, bs_pos=scn["bs_pos"],
                         min_dbm_threshold=scn["min_dbm_threshold"], scripted_paths=scn["scripted_paths"],
                         free_mask=scn["free_mask"], agent_sectors=scn["agent_sectors"],
                         relay_agents=scn["relay_agents"])

    ref_fn = get_algorithm("relay", mpc_cfg=MPC).make_action_fn()
    for seed in args.seeds:
        env = make_env(seed)
        env.reset(seed=seed)
        for _ in range(250):
            env.step({a: (_noop_action(env, a) if a in env.scripted_agents else np.array(ref_fn(env, a)))
                      for a in env.agents})
        ref = env.unique_packets_rcvd
        got, core = run_core(make_env(seed), args.tables, seed, not args.no_measurements)
        print(f"seed {seed}: sim relay planner {ref:5d} unique packets | standalone core {got:5d} "
              f"({100.0 * (got - ref) / ref:+.1f}%) | bias estimate {core.bias_db:+.1f} dB "
              f"from {len(core._residuals)} readings", flush=True)


if __name__ == "__main__":
    main()
