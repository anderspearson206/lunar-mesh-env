"""
Experiment: crater relay necessity.

rover_0 is confined (sector_restricted-style) to a deep crater on hm_11 ((111,107),
depression depth ~8.9 -- see results/benchmark crater-shadow analysis); the base
station is placed at the map's farthest corner from the crater, so rover_0's direct
BS link is structurally poor (~17-19% connected, verified) regardless of which
planner controls it -- the crater blocks it, not route inefficiency. rover_1 is
confined to a corridor sector spanning from the crater's vicinity to the BS, so it
*can* relay rover_0's packets if it gets close enough -- verified: a peer link
is physically achievable (-40 to -48 dBm) within ~30-40 units of the crater center.

This is deliberately a harder test than the sector-restriction/peer-encounter
experiments: rover_1 has no reason to approach the crater except active
comm-awareness -- its own randomly-assigned goals are uniform over its whole
(large) sector, not pinned near rover_0. A planner with zero peer-position input
(A*) has no mechanism to ever prioritize the detour.

Usage:
    python examples/experiment_crater_relay.py --name crater_relay
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, load_config
from lunar_mesh_env.benchmark import make_meta, new_run_dir, run_benchmark, save_run

MAP = "hm_11"
AGENT_SECTORS = {
    "rover_0": (81.0, 141.0, 77.0, 137.0),     # the crater
    "rover_1": (90.0, 250.0, 60.0, 250.0),     # corridor: crater vicinity -> BS corner
}
BS_POS = (250.0, 250.0)   # farthest corner from the crater center (111,107), dist=206.5

SPECS = ["astar", "astar_tuned", "astar_spray", "astar_tuned_spray", "mpc", "mpc_spray",
         "mpc_lozano", "mpc_trial34", "mpc_trial51", "astar_tuned_dqn", "dqn:latest",
         "lozano_rl_nav:latest"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="crater_relay")
    p.add_argument("--seeds", type=str, default="99,211,19", help="comma-separated base seeds")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--mpc-params", type=str, default="results/optuna/train0_25/pareto/trial_57.yaml")
    p.add_argument("--astar-params", type=str, default="results/optuna_astar/run1/pareto/trial_15.yaml")
    p.add_argument("--skip-mpc-trial-variants", action="store_true",
                   help="Drop mpc_trial34/mpc_trial51 from SPECS. _load_mpc_trial_params() "
                        "always reads results/optuna/train0_25/pareto/trial_{34,51}.yaml — a "
                        "different Optuna study's results than whatever --mpc-params points "
                        "at, so this is needed whenever the two aren't comparable (e.g. a "
                        "re-tuned study under a different radio calibration).")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = p.parse_args()

    global SPECS
    if args.skip_mpc_trial_variants:
        SPECS = [s for s in SPECS if s not in ("mpc_trial34", "mpc_trial51")]

    config = load_config(args.config)
    bench = config.get("benchmark", {})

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

    scenario = {
        "split": "crater_relay", "maps": [MAP], "seeds": [int(s) for s in args.seeds.split(",")],
        "steps": args.steps, "seed_rule": "episode seed = base seed (single fixed map/BS/sectors)",
        "routing": bench.get("routing", "epidemic"), "ttl": bench.get("ttl", 5),
        "num_agents": 2, "agent_sectors": AGENT_SECTORS, "bs_pos": BS_POS,
    }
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
