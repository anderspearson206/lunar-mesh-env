"""
Experiment: CADRE 4-quadrant-style restriction, but B and C confined to their
BS-shadowed sub-regions (relay-through-A), 3 agents, one fixed map at a time.

Follow-up to scenario 8 (examples/experiment_cadre_4sector.py): visually inspecting
a map under that quadrant layout (via debug_visualizer.py's --agent-sectors overlay
and its cursor-coordinate readout) can show rover_1 (B) and rover_2 (C)'s sectors
each have an internal BS-connectivity split. AGENT_SECTORS/BS_POS/MAP below are
specific coordinates for ONE such map, verified against the real radio map before
running (see git history / docs/paper_scenarios.md for prior passes' exact RSSI
numbers and which map they were for) -- re-verify before trusting a specific "this
is the shadow" claim about whatever boxes/map are currently set here, since this
file gets repointed at a new map each time this experiment is repeated.

rover_0 is not necessarily the full, unrestricted quadrant (see its box below) --
check whether it's still the well-connected "relay hub" for whatever boxes are
currently set.

Single fixed map at a time -- the shadow geometry is terrain-specific to one map's
radio propagation and wouldn't mean anything on the other test maps (same
reasoning as experiment_crater_relay.py's fixed hm_11).

Usage:
    python examples/experiment_cadre_shadowed_bc.py --name cadre_shadowed_bc_hm33 \
      --map hm_33 --bs-pos "240,240" \
      --agent-sectors '{"rover_0": [0,100,0,100], "rover_1": [205,230,50,90], "rover_2": [50,90,200,250]}'
"""

import argparse
import json
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import lunar_mesh_env.algorithms as algorithms_mod
from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, load_config, read_latest_checkpoint
from lunar_mesh_env.benchmark import make_meta, new_run_dir, run_benchmark, save_run

# Defaults match the hm_33 run this script was last pointed at (git history / scenario 9
# in docs/paper_scenarios.md) -- override all three via CLI for a new map.
DEFAULT_MAP = "hm_33"
DEFAULT_AGENT_SECTORS = {
    "rover_0": (0.0, 100.0, 0.0, 100.0),
    "rover_1": (205.0, 230.0, 50.0, 90.0),
    "rover_2": (50.0, 90.0, 200.0, 250.0),
}
DEFAULT_BS_POS = (240.0, 240.0)

DQN_3AGENTS_POINTER = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_3agents.txt")
RL_NAV_3AGENTS_POINTER = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint_lozano_rl_nav_3agents_retry2.txt")

BASE_SPECS = ["astar", "astar_tuned", "astar_spray", "astar_tuned_spray", "mpc", "mpc_spray",
              "mpc_lozano", "mpc_trial34", "mpc_trial51", "astar_tuned_dqn"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="cadre_shadowed_bc")
    p.add_argument("--seeds", type=str, default="99,211,19", help="comma-separated base seeds")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--map", type=str, default=DEFAULT_MAP)
    p.add_argument("--agent-sectors", type=str, default=None,
                   help='JSON dict rover id -> [x_min,x_max,y_min,y_max], e.g. '
                        '\'{"rover_0": [0,100,0,100], "rover_1": [...], "rover_2": [...]}\'. '
                        f"Default: {DEFAULT_AGENT_SECTORS} (the last map this script was pointed at).")
    p.add_argument("--bs-pos", type=str, default=None, help='"x,y", default matches --agent-sectors\' default map')
    p.add_argument("--mpc-params", type=str, default="results/optuna/train0_25/pareto/trial_57.yaml")
    p.add_argument("--astar-params", type=str, default="results/optuna_astar/run1/pareto/trial_15.yaml")
    p.add_argument("--skip-mpc-trial-variants", action="store_true",
                   help="Drop mpc_trial34/mpc_trial51 from BASE_SPECS. _load_mpc_trial_params() "
                        "always reads results/optuna/train0_25/pareto/trial_{34,51}.yaml — a "
                        "different Optuna study's results than whatever --mpc-params points "
                        "at, so this is needed whenever the two aren't comparable (e.g. a "
                        "re-tuned study under a different radio calibration).")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    args = p.parse_args()

    MAP = args.map
    AGENT_SECTORS = ({k: tuple(v) for k, v in json.loads(args.agent_sectors).items()}
                     if args.agent_sectors else DEFAULT_AGENT_SECTORS)
    BS_POS = (tuple(float(v) for v in args.bs_pos.split(",")) if args.bs_pos else DEFAULT_BS_POS)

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

    dqn_ckpt = read_latest_checkpoint(DQN_3AGENTS_POINTER)
    rl_nav_ckpt = read_latest_checkpoint(RL_NAV_3AGENTS_POINTER)
    if not dqn_ckpt or not rl_nav_ckpt:
        raise ValueError(f"missing 3-agent checkpoint pointer: dqn={dqn_ckpt}, rl_nav={rl_nav_ckpt}")
    algorithms_mod.LATEST_LOZANO_DQN_CHECKPOINT_FILE = DQN_3AGENTS_POINTER
    base_specs = [s for s in BASE_SPECS if not args.skip_mpc_trial_variants or s not in ("mpc_trial34", "mpc_trial51")]
    SPECS = base_specs + [f"dqn:lozano_dqn:{dqn_ckpt}", f"lozano_rl_nav:lozano_rl_nav:{rl_nav_ckpt}"]

    scenario = {
        "split": "cadre_shadowed_bc", "maps": [MAP], "seeds": [int(s) for s in args.seeds.split(",")],
        "steps": args.steps, "seed_rule": "episode seed = base seed (single fixed map/BS/sectors)",
        "routing": bench.get("routing", "epidemic"), "ttl": bench.get("ttl", 5),
        "num_agents": 3, "agent_sectors": AGENT_SECTORS, "bs_pos": BS_POS,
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
