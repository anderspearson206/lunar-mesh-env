"""
Standard benchmark for the rover navigation algorithms.

Runs each algorithm on the same (map, seed) episodes and writes
results/benchmark/<timestamp>_<name>/{episodes.csv, meta.json, summary.md}.
The protocol (maps, seeds, steps, routing, algorithms) is set in the
`benchmark:` section of conf/config.yaml.

Usage
-----
    python examples/benchmark.py --name astar_baseline
    python examples/benchmark.py --suite astar,mpc --name astar_vs_mpc
    python examples/benchmark.py --suite astar,ppo:nav_only_epidemic:/path/to/checkpoint
    python examples/benchmark.py --suite astar,ppo:latest       # conf/latest_checkpoint.txt
    python examples/benchmark.py --split train --suite mpc      # tune on train maps/seeds only
    python examples/benchmark.py --suite astar,mpc --mpc-params results/optuna/<study>/pareto/trial_N.yaml
    python examples/benchmark.py --smoke                        # 2 maps x 1 seed x 30 steps
    python examples/benchmark.py --report-only results/benchmark/<run dir>
"""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, load_config
from lunar_mesh_env.benchmark import (
    build_report, make_meta, new_run_dir, read_episodes, resolve_scenario, run_benchmark, save_run,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=str, default=None,
                   help="Comma-separated algorithms (astar, mpc, random, ppo:<model>:<checkpoint>, ppo:latest). "
                        "Default: benchmark.algorithms from the config.")
    p.add_argument("--split", choices=["test", "train"], default="test",
                   help="test = held-out maps + seeds.eval (default); train = maps/seeds for tuning")
    p.add_argument("--name", type=str, default="run")
    p.add_argument("--smoke", action="store_true", help="2 maps x 1 seed x 30 steps")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--only-maps", type=str, default=None,
                   help="comma list: run only these maps of the split (seeds keep their full-list map index)")
    p.add_argument("--seeds-per-map", type=int, default=None)
    p.add_argument("--num-agents", type=int, default=None,
                   help="Override config num_agents for this run. Caution: trained checkpoints "
                        "(dqn:latest, lozano_rl_nav:latest, astar_tuned_dqn, mpc_lozano's comm model) "
                        "were trained at config num_agents (2) — verify they still load/behave "
                        "sensibly at a different count before trusting results.")
    p.add_argument("--sector-restricted", action="store_true",
                   help="CADRE-style: confine each rover's start position and every goal it's ever "
                        "assigned to its own vertical map strip (equal-width, full height) instead "
                        "of the full map — see LunarRoverMeshEnv's sector_restricted.")
    p.add_argument("--min-dbm-threshold", type=float, default=None,
                   help="Override conf/config.yaml's min_dbm_threshold (default -82.0) for this run "
                        "— the RSSI floor for a link to count as connected (bs_connected, peer "
                        "masks, coverage accounting, MPC's reachability checks).")
    p.add_argument("--low-rate-mbps", type=float, default=None,
                   help="Low-rate tier: links between --min-dbm-threshold and the 5.8 GHz table's -82 dBm "
                        "floor carry this many Mbps instead of 0 (radio_model.set_low_rate). Default off.")
    p.add_argument("--bs-pos", type=str, default=None,
                   help="Fix the base station at 'x,y' (pixels) instead of a random per-seed position")
    p.add_argument("--scenario", type=str, default=None,
                   help="Scenario YAML (e.g. conf/scenarios/gasworks.yaml): sets the map, rover count, "
                        "BS position and scripted rover routes. Overrides the config's benchmark.maps.")
    p.add_argument("--spray-copies", type=int, default=None,
                   help="Override LunarRoverMeshEnv's spray_copies (default 4) — the copy budget "
                        "each new packet starts with under spray_and_wait routing.")
    p.add_argument("--mpc-params", type=str, default=None,
                   help="YAML file (e.g. an Optuna results/optuna/<name>/pareto/trial_N.yaml) whose "
                        "`mpc:` values override the config's mpc section for this run")
    p.add_argument("--astar-params", type=str, default=None,
                   help="YAML file (e.g. an Optuna results/optuna_astar/<name>/pareto/trial_N.yaml) "
                        "whose `astar:` values are used for the astar_tuned/astar_tuned_spray algorithms "
                        "only (plain astar/astar_spray always use the untuned conf/planner/astar.yaml baseline)")
    p.add_argument("--oracle", action="store_true",
                   help="Also compute the routing oracle per episode: max-flow over the time-expanded "
                        "contact graph of the episode's own trajectories (lunar_mesh_env/flow_oracle.py). "
                        "Overrides benchmark.oracle.enabled.")
    p.add_argument("--oracle-modes", type=str, default=None,
                   help="Comma-separated oracle modes: nottl, fd, airtime, delay "
                        "(default benchmark.oracle.modes)")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--report-only", type=str, default=None,
                   help="Rebuild summary.md from an existing run dir")
    args = p.parse_args()

    if args.report_only:
        d = args.report_only
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        rows = read_episodes(os.path.join(d, "episodes.csv"))
        report = build_report(rows, meta)
        with open(os.path.join(d, "summary.md"), "w") as f:
            f.write(report)
        print(report)
        return

    config = load_config(args.config)
    bench = config.get("benchmark", {})
    specs = args.suite.split(",") if args.suite else bench.get("algorithms", ["astar"])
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
    scenario = resolve_scenario(config, args.split, args.smoke, args.steps, args.seeds_per_map, args.num_agents,
                                args.sector_restricted, args.min_dbm_threshold,
                                bs_pos=tuple(float(v) for v in args.bs_pos.split(",")) if args.bs_pos else None,
                                scenario_file=args.scenario)
    if args.only_maps:
        scenario["only_maps"] = args.only_maps.split(",")
        assert set(scenario["only_maps"]) <= set(scenario["maps"]), scenario["only_maps"]
    if args.spray_copies is not None:
        scenario["spray_copies"] = args.spray_copies
    if args.low_rate_mbps:
        scenario["low_rate_mbps"] = args.low_rate_mbps
    print(f"Scenario: {scenario}\nAlgorithms: {specs}")

    run_dir = new_run_dir(config, args.name + ("_smoke" if args.smoke else ""))
    ppo_trained_on = bench.get("ppo_trained_on", [])

    def checkpoint_save(rows):
        from lunar_mesh_env.benchmark import write_episodes
        write_episodes(rows, os.path.join(run_dir, "episodes.csv"))

    oracle_cfg = dict(bench.get("oracle", {}) or {})
    if args.oracle:
        oracle_cfg["enabled"] = True
    if args.oracle_modes:
        oracle_cfg["modes"] = args.oracle_modes.split(",")
    rows, algorithms = run_benchmark(scenario, specs, astar_cfg=astar_cfg, mpc_cfg=mpc_cfg,
                                     astar_tuned_cfg=astar_tuned_cfg, on_map_done=checkpoint_save,
                                     oracle_cfg=oracle_cfg, run_dir=run_dir)
    meta = make_meta(scenario, algorithms, astar_cfg, mpc_cfg, config, ppo_trained_on,
                     astar_tuned_cfg=astar_tuned_cfg)
    report = save_run(run_dir, rows, meta)
    print("\n" + report)
    print(f"\nWrote {run_dir}")


if __name__ == "__main__":
    main()
