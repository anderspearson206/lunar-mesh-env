"""
Experiment: bursty traffic + buffer-aware MPC.

Bursty science-event traffic (dtn.burst_probability) is turned on, and the buffer
is shrunk (buffer_capacity_bits) and bursts enlarged (burst_size_mbits) so fill
actually becomes a real, binding constraint -- verified empirically: under the
project's DEFAULT dtn settings, TTL=5 expiry caps backlog far below the default
~13GB buffer capacity, so fill never exceeds ~3% regardless of burst settings.

Two calibrated severity levels (--severity):
  moderate (the original): mean fill ~0.55-0.70, crosses 0.7 roughly half the
    time -- a periodic, moderate stressor. Measured effect: real but modest
    (~2-3% relative improvement in delivery_ratio/unique_packets).
  severe (default, new): mean fill ~0.95-1.0, chronically saturated -- an
    unmanaged (A*) buffer incurs thousands of overflow evictions per episode
    (payload_manager.py's num_evicted_overflow -> env.packets_evicted_overflow
    -> the packets_evicted_overflow benchmark metric). Analogous to the crater
    scenario's chronic, structural bottleneck rather than an occasional stress
    event -- the comparison that actually matters here is "does buffer-aware
    MPC lose meaningfully less data than everything else," not fill percentage.

MPC-family methods get w_buffer_urgency (mpc_planner.py): once a rover's own
buffer fill crosses buffer_urgency_threshold=0.7, the BS-seeking reward scales
up linearly to (1+w_buffer_urgency)x by a full buffer -- "MPC monitors its
buffer and its cost to NOT seek connectivity increases once the buffer gets too
full." A*-family methods have no such mechanism at any tuning -- their path cost
never reads buffer state at all.

Usage:
    python examples/experiment_buffer_urgency.py --name buffer_urgency_severe
    python examples/experiment_buffer_urgency.py --name buffer_urgency_moderate --severity moderate
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, load_config
from lunar_mesh_env.benchmark import make_meta, new_run_dir, resolve_scenario, run_benchmark, save_run

SEVERITY = {
    "moderate": dict(burst_probability=0.5, burst_size_mbits=300.0, buffer_capacity_bits=1_500_000_000),
    "severe": dict(burst_probability=0.7, burst_size_mbits=500.0, buffer_capacity_bits=400_000_000),
}
W_BUFFER_URGENCY = 3.0
BUFFER_URGENCY_THRESHOLD = 0.7

SPECS = ["astar", "astar_tuned", "astar_spray", "astar_tuned_spray", "mpc", "mpc_spray",
         "mpc_lozano", "mpc_trial34", "mpc_trial51", "astar_tuned_dqn", "dqn:latest",
         "lozano_rl_nav:latest"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="buffer_urgency")
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--num-agents", type=int, default=2)
    p.add_argument("--severity", choices=["moderate", "severe"], default="severe")
    p.add_argument("--smoke", action="store_true", help="2 maps x 1 seed x 30 steps")
    p.add_argument("--mpc-params", type=str, default="results/optuna/train0_25/pareto/trial_57.yaml")
    p.add_argument("--astar-params", type=str, default="results/optuna_astar/run1/pareto/trial_15.yaml")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = p.parse_args()

    config = load_config(args.config)

    astar_cfg = {**DEFAULT_ASTAR_CFG, **config.get("astar", {})}
    astar_tuned_cfg = dict(astar_cfg)
    if args.astar_params:
        import yaml
        with open(args.astar_params) as f:
            override = yaml.safe_load(f) or {}
        astar_tuned_cfg.update(override.get("astar", override))
        print(f"A* tuned overrides from {args.astar_params}: {override.get('astar', override)}")

    mpc_cfg = dict(config.get("mpc", {}))
    if args.mpc_params:
        import yaml
        with open(args.mpc_params) as f:
            override = yaml.safe_load(f) or {}
        mpc_cfg.update(override.get("mpc", override))
        print(f"MPC overrides from {args.mpc_params}: {override.get('mpc', override)}")
    mpc_cfg["w_buffer_urgency"] = W_BUFFER_URGENCY
    mpc_cfg["buffer_urgency_threshold"] = BUFFER_URGENCY_THRESHOLD
    print(f"Buffer urgency enabled on MPC: w_buffer_urgency={W_BUFFER_URGENCY}, "
          f"threshold={BUFFER_URGENCY_THRESHOLD}")

    scenario = resolve_scenario(config, args.split, args.smoke, num_agents=args.num_agents)
    scenario.update(SEVERITY[args.severity])
    print(f"Severity: {args.severity} -> {SEVERITY[args.severity]}")
    print(f"Scenario: {scenario}\nAlgorithms: {SPECS}")

    run_dir = new_run_dir(config, args.name)

    def checkpoint_save(rows):
        from lunar_mesh_env.benchmark import write_episodes
        write_episodes(rows, os.path.join(run_dir, "episodes.csv"))

    rows, algorithms = run_benchmark(scenario, SPECS, astar_cfg=astar_cfg, mpc_cfg=mpc_cfg,
                                     astar_tuned_cfg=astar_tuned_cfg, on_map_done=checkpoint_save)
    meta = make_meta(scenario, algorithms, astar_cfg, mpc_cfg, config, [], astar_tuned_cfg=astar_tuned_cfg)
    report = save_run(run_dir, rows, meta)
    print("\n" + report)
    print(f"\nWrote {run_dir}")


if __name__ == "__main__":
    main()
