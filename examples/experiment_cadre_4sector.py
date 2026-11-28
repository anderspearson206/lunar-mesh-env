"""
Experiment: CADRE-style 4-quadrant sector restriction, 3 agents.

The map is divided into a 2x2 grid of 4 equal quadrants (not the usual N equal
vertical strips -- quadrants actually have corners, which "far corner" needs).
3 rovers each get one quadrant (sector_restricted-style: confines both start
position and every goal ever assigned); the 4th quadrant has no rover at all --
it's reserved for the base station, placed at its far corner (the map's own
outermost corner within that quadrant).

Quadrant layout (width=height=256.0):
    Q1 (0,128)x(0,128)     Q2 (128,256)x(0,128)
    rover_0                rover_1
    Q3 (0,128)x(128,256)   Q4 (128,256)x(128,256)
    rover_2                BS far corner (254,254)

Geometrically, Q2 (rover_1) and Q3 (rover_2) each share a direct edge with Q4
(the BS's quadrant) while Q1 (rover_0) only shares a single corner with it -- a
plausible a priori reason to expect rover_0 to be the most BS-isolated. A quick
3-map/2-seed plain-A* check (bs_connected_frac, mean_rssi_bs per rover) did NOT
bear this out: rover_0 was often the BEST-connected rover, not the worst (real
terrain/radio propagation dominates over quadrant adjacency, consistent with
this project's other radio-shadow/terrain-correlation findings) -- so this run
is reported as "4 quadrants, one reserved for the BS at its far corner" without
a presumed isolation asymmetry, not as a validated relay-necessity scenario like
the crater case.

Usage:
    python examples/experiment_cadre_4sector.py --name cadre_4sector
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import lunar_mesh_env.algorithms as algorithms_mod
from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG, load_config, read_latest_checkpoint
from lunar_mesh_env.benchmark import make_meta, new_run_dir, resolve_scenario, run_benchmark, save_run

AGENT_SECTORS = {
    "rover_0": (0.0, 128.0, 0.0, 128.0),      # Q1, top-left -- diagonal from the BS quadrant
    "rover_1": (128.0, 256.0, 0.0, 128.0),     # Q2, top-right -- borders the BS quadrant
    "rover_2": (0.0, 128.0, 128.0, 256.0),     # Q3, bottom-left -- borders the BS quadrant
}
BS_POS = (254.0, 254.0)   # far corner of Q4 (128,256)x(128,256), the unassigned 4th quadrant

# "latest" DQN/PPO checkpoints are 2-agent models (config default num_agents=2) and
# fail to load at num_agents=3 (observation/action space size mismatch). Use the
# same 3-agent checkpoints the formalized 3-agent baseline benchmark used instead
# (results/benchmark/20261005_103523_formalized_12method_3agents_v2/meta.json):
# lozano_dqn_..._3agents for DQN (also what astar_tuned_dqn/mpc_lozano need, via
# the module-level LATEST_LOZANO_DQN_CHECKPOINT_FILE patch below), and
# lozano_rl_nav_..._3agents_retry2 (not the non-retry _3agents) for the joint PPO.
DQN_3AGENTS_POINTER = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_3agents.txt")
RL_NAV_3AGENTS_POINTER = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint_lozano_rl_nav_3agents_retry2.txt")

BASE_SPECS = ["astar", "astar_tuned", "astar_spray", "astar_tuned_spray", "mpc", "mpc_spray",
              "mpc_lozano", "mpc_trial34", "mpc_trial51", "astar_tuned_dqn"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="cadre_4sector")
    p.add_argument("--split", choices=["test", "train"], default="test")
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

    dqn_ckpt = read_latest_checkpoint(DQN_3AGENTS_POINTER)
    rl_nav_ckpt = read_latest_checkpoint(RL_NAV_3AGENTS_POINTER)
    if not dqn_ckpt or not rl_nav_ckpt:
        raise ValueError(f"missing 3-agent checkpoint pointer: dqn={dqn_ckpt}, rl_nav={rl_nav_ckpt}")
    # astar_tuned_dqn and mpc_lozano both resolve their DQN checkpoint via this
    # module-level constant (read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
    # inside get_algorithm/make_mpc_action_fn) rather than taking it as a parameter --
    # point it at the 3-agent checkpoint for this process only, same substitution the
    # formalized 3-agent baseline benchmark used.
    algorithms_mod.LATEST_LOZANO_DQN_CHECKPOINT_FILE = DQN_3AGENTS_POINTER
    SPECS = BASE_SPECS + [f"dqn:lozano_dqn:{dqn_ckpt}", f"lozano_rl_nav:lozano_rl_nav:{rl_nav_ckpt}"]

    scenario = resolve_scenario(config, args.split, args.smoke, num_agents=3)
    scenario["agent_sectors"] = AGENT_SECTORS
    scenario["bs_pos"] = BS_POS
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
