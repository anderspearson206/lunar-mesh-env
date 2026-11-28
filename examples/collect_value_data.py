"""
Collect (features, reward) transitions for the learned terminal value
(lunar_mesh_env/value_fn.py) by running a planner on the TRAIN split.

Each step, for every rover: value_fn.build_features at its actual position (same
features MPPIPlanner computes at rollout endpoints), then the step's reward
    goals reached + unique BS deliveries / PACKET_SCALE
where a packet is credited to the rover that first hands it to the BS.

Writes <out>.npz with feats (T, F), rewards (T,), episode (T,), agent (T,), step (T,),
map_idx (T,), plus a meta JSON string.

Usage
-----
    python examples/collect_value_data.py --num-agents 5 \
        --mpc-params results/optuna/train0_25/pareto/trial_57.yaml \
        --out results/value_fn/data/mpc_5agents_round0
    python examples/collect_value_data.py --smoke --out /tmp/vf_smoke
"""

import argparse
import json
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import yaml

from lunar_mesh_env.algorithms import (DEFAULT_CONFIG_PATH, build_env, build_radio_model, hm_path,
                                       load_config, lookup_maps_path, make_mpc_action_fn)
from lunar_mesh_env.benchmark import episode_seed, resolve_scenario
from lunar_mesh_env.marl_env import LunarRoverMeshEnv
from lunar_mesh_env.value_fn import FEATURE_NAMES, PACKET_SCALE, build_features


def rover_features(env, aid):
    a = env.agent_map[aid]
    bs = env.base_station
    others = [(o.x, o.y) for oid, o in env.agent_map.items() if oid != aid]
    rm = env.radio_model
    rss_bs = np.array([rm.get_signal_strength(a.x, a.y, bs.x, bs.y)])
    rss_peers = (np.array([[rm.get_signal_strength(a.x, a.y, ox, oy) for ox, oy in others]])
                 if others else None)
    st = a.payload_manager.get_state()
    return build_features(
        np.array([[a.x, a.y]]), np.array([a.goal_x, a.goal_y]), np.array([bs.x, bs.y]),
        [np.array(p) for p in others], rss_bs, rss_peers,
        buffer_fill=float(st["payload_size"]) / max(float(st["buffer_size"]), 1.0),
        t_frac=env.sim_time / max(env.EP_MAX_TIME, 1),
        goals_done_frac=env.agent_goals_completed[aid] / max(env.num_goals, 1),
        env_width=env.width, env_height=env.height,
    )[0]


def run_collection_episode(env, action_fn, steps, seed):
    env.reset(seed=seed)
    bs_id = env.base_station.id
    seen = set(env.base_station.packets_received)
    feats, rewards, agents, step_idx = [], [], [], []
    aids = list(env.possible_agents)
    for t in range(steps):
        live = list(env.agents)
        f_now = {aid: rover_features(env, aid) for aid in live}
        goals_before = dict(env.agent_goals_completed)
        actions = {aid: action_fn(env, aid) for aid in live}
        _, _, terms, truncs, _ = env.step(actions)

        delivered = {aid: 0 for aid in live}
        for e in env.packet_tx_log:
            if e["target"] == bs_id and e["packet_id"] not in seen:
                seen.add(e["packet_id"])
                if e["sender"] in delivered:
                    delivered[e["sender"]] += 1
        for aid in live:
            goals = env.agent_goals_completed[aid] - goals_before[aid]
            feats.append(f_now[aid])
            rewards.append(goals + delivered[aid] / PACKET_SCALE)
            agents.append(aids.index(aid))
            step_idx.append(t)
        if not env.agents or all(terms.values()) or all(truncs.values()):
            break
    return (np.array(feats, dtype=np.float32), np.array(rewards, dtype=np.float32),
            np.array(agents, dtype=np.int16), np.array(step_idx, dtype=np.int16))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output path (without .npz)")
    p.add_argument("--num-agents", type=int, default=None)
    p.add_argument("--seeds-per-map", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--min-dbm-threshold", type=float, default=None)
    p.add_argument("--mpc-params", type=str, default=None)
    p.add_argument("--value-fn", type=str, default=None,
                   help="Collect with MPC + this learned terminal value (POLO-style iteration)")
    p.add_argument("--w-value", type=float, default=0.0)
    p.add_argument("--smoke", action="store_true", help="2 maps x 1 seed x 30 steps")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = p.parse_args()

    config = load_config(args.config)
    scenario = resolve_scenario(config, "train", args.smoke, args.steps, args.seeds_per_map,
                                args.num_agents, False, args.min_dbm_threshold)
    mpc_cfg = dict(config.get("mpc", {}))
    if args.mpc_params:
        with open(args.mpc_params) as f:
            override = yaml.safe_load(f) or {}
        mpc_cfg.update(override.get("mpc", override))
    if args.value_fn and args.w_value:
        mpc_cfg.update({"value_fn_path": args.value_fn, "w_value": args.w_value})
    print(f"Scenario: {scenario}")

    all_f, all_r, all_ep, all_ag, all_t, all_map = [], [], [], [], [], []
    ep = 0
    for mi, map_name in enumerate(scenario["maps"]):
        radio_model = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        for base_seed in scenario["seeds"]:
            seed = episode_seed(base_seed, mi)
            env = build_env(map_name, radio_model, LunarRoverMeshEnv, scenario["num_agents"], seed=seed,
                            routing=scenario["routing"], ttl=scenario["ttl"], steps=scenario["steps"],
                            min_dbm_threshold=scenario.get("min_dbm_threshold"))
            t0 = time.perf_counter()
            f, r, ag, t = run_collection_episode(env, make_mpc_action_fn(mpc_cfg), scenario["steps"], seed)
            all_f.append(f); all_r.append(r); all_ag.append(ag); all_t.append(t)
            all_ep.append(np.full(len(r), ep, dtype=np.int32))
            all_map.append(np.full(len(r), mi, dtype=np.int16))
            print(f"[{mi + 1}/{len(scenario['maps'])}] {map_name} seed={seed}: {len(r)} transitions, "
                  f"return/rover={r.sum() / scenario['num_agents']:.2f} ({time.perf_counter() - t0:.1f}s)",
                  flush=True)
            ep += 1
        del radio_model

    meta = {"scenario": scenario, "mpc_cfg": {k: v for k, v in mpc_cfg.items() if k != "value_fn_path"},
            "value_fn": args.value_fn, "w_value": args.w_value, "feature_names": FEATURE_NAMES,
            "packet_scale": PACKET_SCALE}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, feats=np.concatenate(all_f), rewards=np.concatenate(all_r),
             episode=np.concatenate(all_ep), agent=np.concatenate(all_ag), step=np.concatenate(all_t),
             map_idx=np.concatenate(all_map), meta=json.dumps(meta, default=str))
    print(f"Wrote {args.out}.npz ({sum(len(r) for r in all_r)} transitions)")


if __name__ == "__main__":
    main()
