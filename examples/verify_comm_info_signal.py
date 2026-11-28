"""
Manual (Ray/torch-dependent) verification of MPPIPlanner's Lozano comm-info signal.
Not part of the fast pytest suite — this loads a real trained checkpoint. See
tests/test_comm_info_signal.py for the fast, checkpoint-free checks.

Checks, in order:
1. The new hypothetical-position graph construction (MPPIPlanner._build_comm_info_
   graph_batch) matches the live env's own graph construction (_build_graph_obs)
   exactly, when both are fed the same real live agent state — the strongest
   possible check, since there's no interpretation ambiguity about "what should the
   hypothetical answer be" when the candidate position IS the live position.
2. Direct model invocation (policy.model(...), what MPPIPlanner._run_comm_info_model
   does) agrees with RLlib's own action selection on which edge is best.
3. Timing of a realistic _batch_comm_info_lookup call, to sanity-check the ~5-20ms/
   rover/step budget estimated in the plan.

Usage:
    python examples/verify_comm_info_signal.py
    python examples/verify_comm_info_signal.py --checkpoint /path/to/checkpoint
"""

import argparse
import os
import sys
import time

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from lunar_mesh_env.algorithms import (
    LATEST_LOZANO_DQN_CHECKPOINT_FILE, build_env, build_radio_model, hm_path,
    load_comm_info_model, load_config, lookup_maps_path, make_probe_env_fn,
    read_latest_checkpoint,
)
from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoEnv
from lunar_mesh_env.mpc_planner import MPPIPlanner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--map", type=str, default=None)
    p.add_argument("--seed", type=int, default=211)
    args = p.parse_args()

    config = load_config()
    num_agents = config.get("num_agents", 3)
    map_name = args.map or config["benchmark"]["maps"]["test"][0]
    checkpoint = args.checkpoint or read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
    if not checkpoint:
        print("No checkpoint found (pass --checkpoint or train one first)")
        raise SystemExit(1)
    print(f"map={map_name} num_agents={num_agents} checkpoint={checkpoint}")

    # --- Build a real live env, step it a few times so agents/BS aren't at t=0 ---
    hm = np.load(hm_path(map_name))
    radio_model = build_radio_model(hm, lookup_maps_path(map_name))
    env = build_env(map_name, radio_model, LunarRoverMeshLozanoEnv, num_agents,
                    seed=args.seed, routing="none", ttl=100, steps=60)
    env.reset(seed=args.seed)
    for _ in range(10):
        actions = {aid: env.action_space(aid).sample() for aid in env.agents}
        env.step(actions)
        if not env.agents:
            env.reset(seed=args.seed)

    aid = env.agents[0]
    agent = env.agent_map[aid]
    others = [o for oid, o in env.agent_map.items() if oid != aid]

    # --- Check 1: hypothetical construction vs. live env construction ---
    live_feats, live_adj = env._build_graph_obs(aid)   # ground truth
    print(f"\nLive agent {aid} pos=({agent.x:.1f},{agent.y:.1f}) bs_connected={agent.bs_connected}")
    print(f"Live node_feats:\n{live_feats}")
    print(f"Live adj: {live_adj}")

    probe_env_fn = make_probe_env_fn(map_name, lookup_maps_path(map_name), num_agents,
                                     seed=args.seed, routing="none", ttl=100, steps=60)
    model = load_comm_info_model(checkpoint, probe_env_fn)

    planner = MPPIPlanner(radio_model=radio_model, heightmap=env.heightmap,
                          env_width=env.width, env_height=env.height,
                          min_dbm=env.MIN_DBM_THRESHOLD, radio_pos_quant=1, seed=0,
                          comm_model=model, w_comm_info=1.0)
    # radio_pos_quant=1 (finest grid) to minimize quantization error against the
    # live, unquantized bs_connected/neighbors computation.
    cand_key = (int(round(agent.x)), int(round(agent.y)))
    radio_maps = {cand_key: radio_model.generate_map((agent.x, agent.y), "5.8")}

    other_positions = [(o.x, o.y) for o in others]
    other_buffer_fills = [float(o.payload_manager.get_state()["payload_size"])
                          / max(float(o.payload_manager.get_state()["buffer_size"]), 1.0) for o in others]
    other_bs_connected = [bool(o.bs_connected) for o in others]
    self_st = agent.payload_manager.get_state()
    self_buffer_fill = float(self_st["payload_size"]) / max(float(self_st["buffer_size"]), 1.0)

    unique_keys, node_feats, adj = planner._build_comm_info_graph_batch(
        radio_maps, [np.array(p) for p in other_positions], other_buffer_fills,
        other_bs_connected, np.array([env.base_station.x, env.base_station.y]), self_buffer_fill,
    )
    print(f"\nHypothetical node_feats[0]:\n{node_feats[0]}")
    print(f"Hypothetical adj[0]: {adj[0]}")

    # atol accounts for candidate-position rounding to the nearest pixel (up to
    # 0.5px / 256 ~= 0.002 in normalized x/y and derived distance) — not a bug.
    match = np.allclose(node_feats[0], live_feats, atol=5e-3) and np.allclose(adj[0], live_adj, atol=5e-3)
    print(f"\n{'MATCH' if match else 'MISMATCH'} between hypothetical and live graph construction")
    if not match:
        print(f"  feat diff: {node_feats[0] - live_feats}")
        print(f"  adj diff: {adj[0] - live_adj}")

    # --- Check 2: direct model invocation vs. RLlib action selection ---
    scores = planner._run_comm_info_model(node_feats, adj)
    print(f"\ncomm-info score (max non-hold logit) at live position: {scores[0]:.3f}")

    import torch
    obs = env._get_obs(aid)
    with torch.no_grad():
        obs_batched = {k: torch.as_tensor(np.asarray(v))[None] for k, v in obs.items()}
        logits, _ = model({"obs": obs_batched}, [], None)
    direct_action = int(torch.argmax(logits[0]).item())

    from ray.rllib.algorithms.dqn import DQNConfig
    from ray.rllib.models import ModelCatalog
    from ray.tune.registry import register_env
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
    import ray

    def _probe_creator(cfg):
        raw = probe_env_fn(LunarRoverMeshLozanoEnv)
        wrapped = ParallelPettingZooEnv(raw)
        wrapped.observation_space = raw.observation_spaces[raw.possible_agents[0]]
        wrapped.action_space = raw.action_space(raw.possible_agents[0])
        return wrapped
    register_env("verify_comm_info_v1", _probe_creator)
    ray.init(ignore_reinit_error=True, num_gpus=0)
    obs_space = env.observation_space(aid)
    act_space = env.action_space(aid)
    cfg = (DQNConfig().environment("verify_comm_info_v1").framework("torch")
          .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
          .multi_agent(policies={"shared_policy": (None, obs_space, act_space, {})},
                       policy_mapping_fn=lambda *a, **k: "shared_policy")
          .env_runners(num_env_runners=0).resources(num_gpus=0)
          .training(model={"custom_model": "mlp_gat_lozano_model", "_disable_preprocessor_api": True},
                    hiddens=[], replay_buffer_config={"type": "MultiAgentPrioritizedReplayBuffer"}))
    algo = cfg.build()
    algo.restore(checkpoint)
    rllib_action, _, _ = algo.get_policy("shared_policy").compute_single_action(obs, explore=False)

    print(f"Direct model argmax action: {direct_action}")
    print(f"RLlib compute_single_action (explore=False): {rllib_action}")
    print("MATCH" if direct_action == int(rllib_action) else "MISMATCH", "on chosen edge")

    # --- Check 3: timing ---
    t0 = time.perf_counter()
    for _ in range(20):
        planner._batch_comm_info_lookup(
            radio_maps, [np.array(p) for p in other_positions], other_buffer_fills,
            other_bs_connected, np.array([env.base_station.x, env.base_station.y]), self_buffer_fill,
        )
    elapsed_ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"\n_batch_comm_info_lookup: {elapsed_ms:.2f} ms/call (K={len(radio_maps)} unique positions)")


if __name__ == "__main__":
    main()
