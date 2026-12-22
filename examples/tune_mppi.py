"""
Optuna hyperparameter search for the MPPI planner.

Scores each trial by running the planner on a fixed subset of the TRAIN maps/seeds
(never the test split) and optimises the objectives in conf/config.yaml's
`mpc_tuning:` section. With two objectives (default: goals_completed and
unique_packets, which conflict) the result is a Pareto front, not one optimum.
Trial 0 is the current `mpc:` config, so you can see whether the search beats it.

Usage
-----
    python examples/tune_mppi.py --name run1 --trials 60 --workers 6
    python examples/tune_mppi.py --name run1 --trials 30 --workers 6   # resume: adds 30 more
    python examples/tune_mppi.py --name goals_only --objectives goals_completed
    python examples/tune_mppi.py --name run1 --report-only            # also saves pareto.png
    python examples/tune_mppi.py --name run1 --report-only --show     # and opens the plot

Validate a candidate on the held-out test split (never tuned on):
    python examples/benchmark.py --suite astar,mpc --mpc-params results/optuna/run1/pareto/trial_17.yaml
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
    DEFAULT_CONFIG_PATH, LATEST_LOZANO_DQN_CHECKPOINT_FILE, load_comm_info_model,
    load_config, lookup_maps_path, make_probe_env_fn, read_latest_checkpoint,
)
from lunar_mesh_env.tuning import (
    build_episodes, evaluate_params, objective_directions, suggest_params,
)


def _load_tuning_comm_model(config, tcfg, episodes, settings, ov=None):
    """Loads the Lozano comm-info model once (per worker process), for reuse across
    every trial/episode's evaluate_params call — never reload the full RLlib DQN
    algorithm per trial or per episode. Only loaded when w_comm_info is actually in
    the search space; returns None (feature inert) otherwise or if no checkpoint
    exists."""
    if "w_comm_info" not in tcfg["space"]:
        return None
    ov = ov or {}
    ckpt_setting = ov.get("comm_checkpoint") or tcfg.get("comm_info_checkpoint", "latest")
    ckpt = (read_latest_checkpoint(LATEST_LOZANO_DQN_CHECKPOINT_FILE)
           if ckpt_setting == "latest" else ckpt_setting)
    if ckpt is None:
        print("Warning: w_comm_info is in mpc_tuning.space but no lozano_dqn checkpoint "
             f"found ({LATEST_LOZANO_DQN_CHECKPOINT_FILE}) — trials will run with the "
             "comm-info term inert.")
        return None
    map_name, seed = episodes[0]
    probe_env_fn = make_probe_env_fn(map_name, lookup_maps_path(map_name), settings["num_agents"],
                                     seed=seed, routing=settings["routing"], ttl=settings["ttl"],
                                     steps=settings["steps"], obs_extra=ov.get("comm_obs_extra"))
    print(f"Loading comm-info model from {ckpt} (once for this worker process)")
    return load_comm_info_model(ckpt, probe_env_fn, ov.get("comm_model_name") or "lozano_dqn")


def _apply_overrides(config, ov):
    """CLI overrides (see main): rover count, tuning-map subset, comm model obs layout."""
    if ov.get("num_agents"):
        config["num_agents"] = ov["num_agents"]
    if ov.get("max_maps"):
        config["mpc_tuning"]["maps"] = config["mpc_tuning"]["maps"][:ov["max_maps"]]
    if ov.get("comm_obs_extra"):
        config["mpc"]["lozano_obs_extra"] = ov["comm_obs_extra"]
    return config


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


def _worker(config_path, name, objectives, n_trials, worker_idx, ov=None):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    config = _apply_overrides(load_config(config_path), ov or {})
    episodes, settings = build_episodes(config)
    tcfg = config["mpc_tuning"]
    space = tcfg["space"]
    base_cfg = dict(config["mpc"])
    radio_cache = {}
    comm_model = _load_tuning_comm_model(config, tcfg, episodes, settings, ov)
    study = _open_study(config, name, objectives, sampler_seed=1000 + worker_idx)

    def objective(trial):
        params = suggest_params(trial, space)
        res = evaluate_params({**base_cfg, **params}, episodes, settings, radio_cache,
                              comm_model=comm_model)
        for k in ("wall_ms_per_step", "delivery_ratio", "bs_connected_frac", "energy_used"):
            trial.set_user_attr(k, res[k])
        trial.set_user_attr("per_episode_goals", res["per_episode_goals"])
        print(f"[worker {worker_idx}] trial {trial.number}: "
              + ", ".join(f"{m}={res[m]:.2f}" for m in objectives), flush=True)
        return tuple(res[m] for m in objectives)

    study.optimize(objective, n_trials=n_trials)


def plot_pareto(study, objectives, path, show=False):
    """Scatter of all completed trials, Pareto front highlighted (2 objectives only)."""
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
    ax.set_title(f"Pareto front: {study.study_name}")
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
    if len(objectives) == 1:
        best = study.best_trial
        with open(os.path.join(root, "best.yaml"), "w") as f:
            yaml.safe_dump({"mpc": best.params}, f, sort_keys=False)
        print(f"\nBest: trial {best.number} -> {os.path.join(root, 'best.yaml')}")
    else:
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
    p.add_argument("--show", action="store_true", help="Also open the Pareto plot in a window")
    p.add_argument("--enqueue", type=str, default=None,
                   help="Params yaml (e.g. a previous Pareto trial) to enqueue as an extra first trial")
    p.add_argument("--num-agents", type=int, default=None, help="Override config num_agents")
    p.add_argument("--max-maps", type=int, default=None, help="Tune on the first N tuning maps only")
    p.add_argument("--comm-checkpoint", type=str, default=None,
                   help="Lozano DQN checkpoint for w_comm_info (overrides mpc_tuning.comm_info_checkpoint)")
    p.add_argument("--comm-model-name", type=str, default=None,
                   help="Registry model of that checkpoint, e.g. lozano_dqn_holdhead_linkaware")
    p.add_argument("--comm-obs-extra", type=str, default=None,
                   help="Obs layout the checkpoint expects (e.g. linkaware); sets mpc.lozano_obs_extra")
    args = p.parse_args()
    ov = {"num_agents": args.num_agents, "max_maps": args.max_maps, "comm_checkpoint": args.comm_checkpoint,
          "comm_model_name": args.comm_model_name, "comm_obs_extra": args.comm_obs_extra}

    config = _apply_overrides(load_config(args.config), ov)
    tcfg = config["mpc_tuning"]
    objectives = args.objectives.split(",") if args.objectives else tcfg["objectives"]
    objective_directions(objectives)

    episodes, settings = build_episodes(config)
    if not args.report_only:
        n_trials = args.trials or tcfg["n_trials"]
        print(f"Study '{args.name}': {n_trials} trials x {len(episodes)} episodes "
              f"({settings['steps']} steps), objectives={objectives}, workers={args.workers}")
        print(f"Episodes: {episodes}")
        study = _open_study(config, args.name, objectives, sampler_seed=0)
        if not study.trials:
            baseline = {k: config["mpc"][k] for k in tcfg["space"] if k in config["mpc"]}
            study.enqueue_trial(baseline)
            print(f"Enqueued current mpc: config as trial 0: {baseline}")
            if args.enqueue:
                import yaml
                with open(args.enqueue) as fh:
                    prev = yaml.safe_load(fh)
                prev = prev.get("mpc", prev)
                prev = {k: v for k, v in prev.items() if k in tcfg["space"]}
                study.enqueue_trial(prev)
                print(f"Enqueued {args.enqueue}: {prev}")

        share = [n_trials // args.workers + (1 if i < n_trials % args.workers else 0)
                 for i in range(args.workers)]
        if args.workers == 1:
            _worker(args.config, args.name, objectives, share[0], 0, ov)
        else:
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=_worker, args=(args.config, args.name, objectives, s, i, ov))
                     for i, s in enumerate(share) if s > 0]
            for pr in procs:
                pr.start()
            for pr in procs:
                pr.join()
    report(config, args.name, objectives, args.show)


if __name__ == "__main__":
    main()
