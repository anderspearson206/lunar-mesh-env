"""
Optuna MPC tuning scoped to one custom scenario: shadowed B/C sectors on hm_26, 3
agents (examples/experiment_cadre_shadowed_bc.py's "v2" geometry).

Sibling to examples/tune_mppi.py, which tunes over the standard 26-map train pool --
that script's build_episodes() asserts every tuning map is in benchmark.maps.train
(the project's train/test separation rule), so it can't be pointed at a single fixed
scenario like this one. hm_26 is itself a TEST-split map, so this is a deliberately
scenario-specific search, not a generalizable one: these trials train AND will later
be evaluated on the exact same map/seeds, so treat the resulting "pareto front" as
"best achievable for this one scenario," not as a fair held-out comparison the way
trial_34/51/57 (tuned on the train pool, evaluated on test) are.

Usage:
    python examples/tune_mppi_cadre_shadowed_bc.py --name cadre_shadowed_bc_mpc --trials 40 --workers 6
    python examples/tune_mppi_cadre_shadowed_bc.py --name cadre_shadowed_bc_mpc --report-only
"""

import argparse
import multiprocessing as mp
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from lunar_mesh_env.algorithms import (
    DEFAULT_CONFIG_PATH, load_comm_info_model, load_config, lookup_maps_path,
    make_probe_env_fn, read_latest_checkpoint,
)
from lunar_mesh_env.tuning import evaluate_params, objective_directions, suggest_params

MAP = "hm_26"
AGENT_SECTORS = {
    "rover_0": (0.0, 100.0, 0.0, 100.0),
    "rover_1": (128.0, 256.0, 0.0, 50.0),
    "rover_2": (64.0, 128.0, 192.0, 256.0),
}
BS_POS = (254.0, 254.0)
SEEDS = [99, 211]   # 2 seeds/trial for tuning speed; validate the winner on 99,211,19
STEPS = 250
NUM_AGENTS = 3

DQN_3AGENTS_POINTER = os.path.join(_REPO_ROOT, "conf", "latest_checkpoint_lozano_dqn_3agents.txt")


def _episodes_and_settings():
    episodes = [(MAP, s) for s in SEEDS]
    settings = {"steps": STEPS, "routing": "epidemic", "ttl": 5, "num_agents": NUM_AGENTS}
    return episodes, settings


def _load_tuning_comm_model(tcfg, episodes, settings):
    """Mirrors tune_mppi.py's helper, except the DQN checkpoint is resolved from the
    3-agent pointer directly (not "latest", which is the 2-agent model and fails to
    load at num_agents=3 -- see docs/paper_scenarios.md scenario 8's checkpoint
    gotcha) -- only loaded when w_comm_info is actually in the search space."""
    if "w_comm_info" not in tcfg["space"]:
        return None
    ckpt = read_latest_checkpoint(DQN_3AGENTS_POINTER)
    if ckpt is None:
        print(f"Warning: no 3-agent lozano_dqn checkpoint found ({DQN_3AGENTS_POINTER}) — "
              "trials will run with the comm-info term inert.")
        return None
    map_name, seed = episodes[0]
    probe_env_fn = make_probe_env_fn(map_name, lookup_maps_path(map_name), settings["num_agents"],
                                     seed=seed, routing=settings["routing"], ttl=settings["ttl"],
                                     steps=settings["steps"])
    print(f"Loading comm-info model from {ckpt} (once for this worker process)")
    return load_comm_info_model(ckpt, probe_env_fn)


def _study_paths(config, name):
    root = os.path.join(_REPO_ROOT, config["mpc_tuning"].get("results_dir", "results/optuna"), name)
    os.makedirs(root, exist_ok=True)
    return root, os.path.join(root, "study.journal")


def _open_study(config, name, objectives, sampler_seed):
    root, journal = _study_paths(config, name)
    storage = JournalStorage(JournalFileBackend(journal))
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, multivariate=True, constant_liar=True)
    return optuna.create_study(study_name=name, storage=storage, sampler=sampler, load_if_exists=True,
                               directions=objective_directions(objectives))


def _worker(config_path, name, objectives, n_trials, worker_idx):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = load_config(config_path)
    episodes, settings = _episodes_and_settings()
    tcfg = config["mpc_tuning"]
    space = tcfg["space"]
    base_cfg = dict(config["mpc"])
    radio_cache = {}
    comm_model = _load_tuning_comm_model(tcfg, episodes, settings)
    study = _open_study(config, name, objectives, sampler_seed=1000 + worker_idx)

    def objective(trial):
        params = suggest_params(trial, space)
        res = evaluate_params({**base_cfg, **params}, episodes, settings, radio_cache,
                              comm_model=comm_model, agent_sectors=AGENT_SECTORS, bs_pos=BS_POS)
        for k in ("wall_ms_per_step", "delivery_ratio", "bs_connected_frac", "energy_used"):
            trial.set_user_attr(k, res[k])
        trial.set_user_attr("per_episode_goals", res["per_episode_goals"])
        print(f"[worker {worker_idx}] trial {trial.number}: "
              + ", ".join(f"{m}={res[m]:.2f}" for m in objectives), flush=True)
        return tuple(res[m] for m in objectives)

    study.optimize(objective, n_trials=n_trials)


def plot_pareto(study, objectives, path, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    front = sorted(study.best_trials, key=lambda t: t.values[0])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter([t.values[0] for t in done], [t.values[1] for t in done],
               c="lightgray", edgecolors="gray", label=f"all trials ({len(done)})", zorder=1)
    ax.plot([t.values[0] for t in front], [t.values[1] for t in front], "-o", color="tab:red",
            label=f"Pareto front ({len(front)})", zorder=3)
    for t in front:
        ax.annotate(str(t.number), (t.values[0], t.values[1]), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, color="tab:red")
    base = next((t for t in done if t.number == 0), None)
    if base:
        ax.scatter([base.values[0]], [base.values[1]], marker="*", s=250, color="tab:blue",
                   edgecolors="black", label="trial 0 (current mpc: config)", zorder=4)
    dirs = objective_directions(objectives)
    ax.set_xlabel(f"{objectives[0]} ({dirs[0]})")
    ax.set_ylabel(f"{objectives[1]} ({dirs[1]})")
    ax.set_title(f"Pareto front: {study.study_name} (hm_26, shadowed B/C sectors)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if show:
        plt.show()
    plt.close(fig)


def report(config, name, objectives, show=False):
    study = _open_study(config, name, objectives, sampler_seed=0)
    root, _ = _study_paths(config, name)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\n{len(done)} completed trials")
    if not done:
        return
    study.trials_dataframe().to_csv(os.path.join(root, "trials.csv"), index=False)

    pareto = sorted(study.best_trials, key=lambda t: -t.values[0])
    pdir = os.path.join(root, "pareto")
    os.makedirs(pdir, exist_ok=True)
    print(f"\nPareto front ({len(pareto)} trials; trial 0 = the current mpc: config):")
    print("trial | " + " | ".join(objectives) + " | ms/step | params")
    for t in pareto:
        params = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.params.items()}
        print(f"{t.number:5d} | " + " | ".join(f"{v:.2f}" for v in t.values)
              + f" | {t.user_attrs.get('wall_ms_per_step', float('nan')):.0f} | {params}")
        with open(os.path.join(pdir, f"trial_{t.number}.yaml"), "w") as f:
            yaml.safe_dump({"mpc": dict(t.params)}, f, sort_keys=False)
    if len(objectives) == 2:
        plot_pareto(study, objectives, os.path.join(root, "pareto.png"), show)
    print(f"\nPer-trial params in {pdir}/trial_<n>.yaml")
    base = next((t for t in done if t.number == 0), None)
    if base:
        print("Baseline (trial 0): " + ", ".join(f"{m}={v:.2f}" for m, v in zip(objectives, base.values)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Study name (results/optuna/<name>/); reuse it to resume")
    p.add_argument("--trials", type=int, default=None, help="Trials to add (default: mpc_tuning.n_trials)")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes sharing the study")
    p.add_argument("--objectives", type=str, default=None,
                   help="Comma-separated metrics (default: mpc_tuning.objectives)")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    config = load_config(args.config)
    tcfg = config["mpc_tuning"]
    objectives = args.objectives.split(",") if args.objectives else tcfg["objectives"]
    objective_directions(objectives)

    episodes, settings = _episodes_and_settings()
    if not args.report_only:
        n_trials = args.trials or tcfg["n_trials"]
        print(f"Study '{args.name}': {n_trials} trials x {len(episodes)} episodes "
              f"({settings['steps']} steps), objectives={objectives}, workers={args.workers}")
        print(f"Scenario: map={MAP}, agent_sectors={AGENT_SECTORS}, bs_pos={BS_POS}")
        print(f"Episodes: {episodes}")
        study = _open_study(config, args.name, objectives, sampler_seed=0)
        if not study.trials:
            baseline = {k: config["mpc"][k] for k in tcfg["space"] if k in config["mpc"]}
            study.enqueue_trial(baseline)
            print(f"Enqueued current mpc: config as trial 0: {baseline}")

        share = [n_trials // args.workers + (1 if i < n_trials % args.workers else 0)
                 for i in range(args.workers)]
        if args.workers == 1:
            _worker(args.config, args.name, objectives, share[0], 0)
        else:
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=_worker, args=(args.config, args.name, objectives, s, i))
                     for i, s in enumerate(share) if s > 0]
            for pr in procs:
                pr.start()
            for pr in procs:
                pr.join()
    report(config, args.name, objectives, args.show)


if __name__ == "__main__":
    main()
