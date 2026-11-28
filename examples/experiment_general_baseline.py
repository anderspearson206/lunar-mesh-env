"""
Experiment: general (unrestricted) baseline, all 9 test maps, one agent count at a
time. No sector restriction, no fixed BS -- goals and base station are drawn
randomly each seed, same as examples/benchmark.py's default scenario. This is the
reference point the shadow-relay/crater-relay series are sharper follow-ups to.

Exists as its own script (rather than just calling examples/benchmark.py directly)
because dqn:/lozano_rl_nav:/astar_tuned_dqn's checkpoints are trained per agent
count (conf/latest_checkpoint_lozano_{dqn,rl_nav}[_Nagents].txt) and examples/
benchmark.py has no flag to pick a non-"latest" one -- this resolves the right
pointer file for --num-agents and wires it in explicitly (dqn:/lozano_rl_nav: via
parse_spec's checkpoint-path form, astar_tuned_dqn/mpc_lozano via the
LATEST_LOZANO_DQN_CHECKPOINT_FILE module-attribute patch, same pattern
experiment_cadre_shadowed_bc.py uses for its one fixed agent count).

Checkpoint pointer per agent count (must all exist before running):
  2: conf/latest_checkpoint_lozano_dqn.txt, conf/latest_checkpoint_lozano_rl_nav.txt
  3: conf/latest_checkpoint_lozano_dqn_3agents.txt, conf/latest_checkpoint_lozano_rl_nav_3agents_retry2.txt
  4: conf/latest_checkpoint_lozano_dqn_4agents.txt, conf/latest_checkpoint_lozano_rl_nav_4agents.txt
  5: conf/latest_checkpoint_lozano_dqn_5agents.txt, conf/latest_checkpoint_lozano_rl_nav_5agents.txt

Usage:
    python examples/experiment_general_baseline.py --name formalized_12method_5agents --num-agents 5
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

# (dqn pointer, rl_nav pointer) per agent count -- the rl_nav 3-agent entry is
# deliberately the _retry2 pointer, not the plain _3agents one: the first 3-agent
# PPO training attempt had an issue and was retried; _retry2 is the one the
# existing formalized 3-agent baseline (results/benchmark/..._3agents_v2) actually
# used, confirmed from that run's own meta.json.
CHECKPOINT_POINTERS = {
    2: ("latest_checkpoint_lozano_dqn.txt", "latest_checkpoint_lozano_rl_nav.txt"),
    3: ("latest_checkpoint_lozano_dqn_3agents.txt", "latest_checkpoint_lozano_rl_nav_3agents_retry2.txt"),
    4: ("latest_checkpoint_lozano_dqn_4agents.txt", "latest_checkpoint_lozano_rl_nav_4agents.txt"),
    5: ("latest_checkpoint_lozano_dqn_5agents.txt", "latest_checkpoint_lozano_rl_nav_5agents.txt"),
}

BASE_SPECS = ["astar", "astar_tuned", "astar_spray", "astar_tuned_spray", "mpc", "mpc_spray",
              "mpc_lozano", "mpc_trial34", "mpc_trial51", "astar_tuned_dqn"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--num-agents", type=int, required=True, choices=sorted(CHECKPOINT_POINTERS))
    p.add_argument("--split", choices=["test", "train"], default="test")
    p.add_argument("--smoke", action="store_true", help="2 maps x 1 seed x 30 steps")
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

    dqn_pointer_name, rl_nav_pointer_name = CHECKPOINT_POINTERS[args.num_agents]
    dqn_pointer = os.path.join(_REPO_ROOT, "conf", dqn_pointer_name)
    rl_nav_pointer = os.path.join(_REPO_ROOT, "conf", rl_nav_pointer_name)
    dqn_ckpt = read_latest_checkpoint(dqn_pointer)
    rl_nav_ckpt = read_latest_checkpoint(rl_nav_pointer)
    if not dqn_ckpt or not rl_nav_ckpt:
        raise ValueError(f"missing {args.num_agents}-agent checkpoint pointer: dqn={dqn_ckpt}, rl_nav={rl_nav_ckpt}")
    # astar_tuned_dqn and mpc_lozano both resolve their DQN checkpoint via this
    # module-level constant (read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
    # inside get_algorithm/make_mpc_action_fn) rather than taking it as a parameter.
    algorithms_mod.LATEST_LOZANO_DQN_CHECKPOINT_FILE = dqn_pointer
    base_specs = [s for s in BASE_SPECS if not args.skip_mpc_trial_variants or s not in ("mpc_trial34", "mpc_trial51")]
    SPECS = base_specs + [f"dqn:lozano_dqn:{dqn_ckpt}", f"lozano_rl_nav:lozano_rl_nav:{rl_nav_ckpt}"]

    scenario = resolve_scenario(config, args.split, args.smoke, num_agents=args.num_agents)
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
