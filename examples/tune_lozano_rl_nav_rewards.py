"""
Optuna search over the nav-vs-comm reward trade-off for train_ppo_lozano_rl_nav.py
(joint RL navigation + Lozano single-edge RL comm decision).

conf/planner/ppo.yaml's lozano_rl_nav_reward_tuning: section holds the search space.
Motivation (2026-09-30): the default reward_relay=10.0 completely collapsed
navigation (goals_completed=0.000 over the whole test split, every map) because
per-episode relay reward (~7000 delivered packets x 10.0 x ~1.4 avg touched agents ~
100,000) outweighed goal-arrival reward (~15 goals x 100.0 = 1,500) by ~100x. A
hand-picked reward_relay=0.3 partially fixed it (goals_completed 0.000 -> 1.400,
delivery_ratio actually improved slightly, 0.620 -> 0.698) but is nowhere near
astar's 14.7 goals/episode, hence a proper 2D search over reward_relay and
reward_goal_arrival instead of another one-shot guess.

Each trial trains a fresh policy on the TRAIN split (train_ppo_lozano_rl_nav.py's
default multi-map mode: benchmark.maps.train) under a sampled reward weighting, then
scores it on that same split (benchmark.maps.train + seeds.train — never the held-out
test split or seeds.eval, per the benchmark's protocol rule 3). Trials run
sequentially: each training run saturates all of training.num_env_runners.

Usage
-----
    python examples/tune_lozano_rl_nav_rewards.py --name run1
    python examples/tune_lozano_rl_nav_rewards.py --name run1 --trials 4   # resume, add 4 more
    python examples/tune_lozano_rl_nav_rewards.py --name run1 --report-only
    python examples/tune_lozano_rl_nav_rewards.py --name run1 --report-only --show

Validate a trial's checkpoint on the held-out test split (never tuned on):
    python examples/benchmark.py --suite astar,lozano_rl_nav:<checkpoint path>
(each trial's checkpoint path is printed during the run and saved under
results/optuna_lozano_rl_nav/<name>/pareto/trial_N.json).
"""

import argparse
import json
import os
import sys
import time

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from lunar_mesh_env.algorithms import DEFAULT_CONFIG_PATH, REPO_ROOT, load_config
from lunar_mesh_env.ppo_reward_tuning import build_eval_episodes, evaluate_ppo_checkpoint, train_trial
from lunar_mesh_env.tuning import objective_directions, suggest_params

TRAIN_SCRIPT = os.path.join(REPO_ROOT, "examples", "train_ppo_lozano_rl_nav.py")
TUNING_KEY = "lozano_rl_nav_reward_tuning"
MODEL = "lozano_rl_nav"


def _study_paths(config, name):
    root = os.path.join(_REPO_ROOT, config[TUNING_KEY].get("results_dir", "results/optuna_lozano_rl_nav"), name)
    os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(root, "logs"), exist_ok=True)
    return root, os.path.join(root, "study.journal")


def _open_study(config, name, objectives):
    root, journal = _study_paths(config, name)
    storage = JournalStorage(JournalFileBackend(journal))
    sampler = optuna.samplers.TPESampler(seed=0, multivariate=True, constant_liar=True)
    return optuna.create_study(study_name=name, storage=storage, sampler=sampler, load_if_exists=True,
                               directions=objective_directions(objectives))


def run_study(config, name, objectives, n_trials, iterations, num_agents):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root, _ = _study_paths(config, name)
    tcfg = config[TUNING_KEY]
    space = tcfg["space"]
    base_rewards = {k: v for k, v in config["ppo"].get("rewards", {}).items() if k in space}

    episodes = build_eval_episodes(config, tuning_key=TUNING_KEY)
    settings = {"steps": tcfg.get("eval_steps", 250), "routing": config["benchmark"]["routing"],
                "ttl": config["benchmark"]["ttl"], "num_agents": num_agents}
    radio_cache = {}

    study = _open_study(config, name, objectives)
    if not study.trials:
        study.enqueue_trial(base_rewards)
        print(f"Enqueued current ppo.rewards config as trial 0: {base_rewards}")

    def objective(trial):
        params = suggest_params(trial, space)
        run_name = f"reward_tune_{name}_trial{trial.number}"
        ckpt_out = os.path.join(root, "checkpoints", f"trial_{trial.number}.txt")
        log_path = os.path.join(root, "logs", f"trial_{trial.number}.log")
        t0 = time.time()
        checkpoint = train_trial(params, iterations, run_name, ckpt_out, log_path, train_script=TRAIN_SCRIPT,
                                  num_agents=num_agents)
        train_s = time.time() - t0
        res = evaluate_ppo_checkpoint(checkpoint, MODEL, episodes, settings, radio_cache)
        trial.set_user_attr("checkpoint", checkpoint)
        trial.set_user_attr("train_seconds", train_s)
        for k in ("delivery_ratio", "duplicates", "bs_connected_frac"):
            trial.set_user_attr(k, res[k])
        print(f"trial {trial.number}: " + ", ".join(f"{m}={res[m]:.2f}" for m in objectives)
              + f"  ({train_s:.0f}s train)  checkpoint={checkpoint}", flush=True)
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
                   edgecolors="black", label="trial 0 (current ppo.rewards config)", zorder=4)
    dirs = objective_directions(objectives)
    ax.set_xlabel(f"{objectives[0]} ({dirs[0]})")
    ax.set_ylabel(f"{objectives[1]} ({dirs[1]})")
    ax.set_title(f"Reward-weight Pareto front: {study.study_name}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if show:
        plt.show()
    plt.close(fig)


def report(config, name, objectives, show=False):
    study = _open_study(config, name, objectives)
    root, _ = _study_paths(config, name)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\n{len(done)} completed trials")
    if not done:
        return
    study.trials_dataframe().to_csv(os.path.join(root, "trials.csv"), index=False)

    pareto = sorted(study.best_trials, key=lambda t: -t.values[0])
    pdir = os.path.join(root, "pareto")
    os.makedirs(pdir, exist_ok=True)
    print(f"\nPareto front ({len(pareto)} trials; trial 0 = the current ppo.rewards config):")
    print("trial | " + " | ".join(objectives) + " | params | checkpoint")
    for t in pareto:
        params = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.params.items()}
        ckpt = t.user_attrs.get("checkpoint", "?")
        print(f"{t.number:5d} | " + " | ".join(f"{v:.2f}" for v in t.values) + f" | {params} | {ckpt}")
        with open(os.path.join(pdir, f"trial_{t.number}.json"), "w") as f:
            json.dump({"params": params, "checkpoint": ckpt, "values": dict(zip(objectives, t.values))}, f, indent=2)
    if len(objectives) == 2:
        plot_pareto(study, objectives, os.path.join(root, "pareto.png"), show)
    if len(objectives) == 1:
        best = study.best_trial
        with open(os.path.join(root, "best.json"), "w") as f:
            json.dump({"params": best.params, "checkpoint": best.user_attrs.get("checkpoint")}, f, indent=2)
        print(f"\nBest: trial {best.number} -> {os.path.join(root, 'best.json')}")
    base = next((t for t in done if t.number == 0), None)
    if base:
        print("Baseline (trial 0): " + ", ".join(f"{m}={v:.2f}" for m, v in zip(objectives, base.values)))
    if pareto:
        print(f"\nValidate on the held-out test split, e.g.:\n"
              f"  python examples/benchmark.py --suite astar,lozano_rl_nav:"
              f"{pareto[0].user_attrs.get('checkpoint')} --name validate_trial{pareto[0].number}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Study name (results/optuna_lozano_rl_nav/<name>/); reuse to resume")
    p.add_argument("--trials", type=int, default=None, help="Trials to add (default: lozano_rl_nav_reward_tuning.n_trials)")
    p.add_argument("--iterations", type=int, default=None,
                   help="Per-trial training iterations (default: lozano_rl_nav_reward_tuning.iterations)")
    p.add_argument("--objectives", type=str, default=None,
                   help="Comma-separated metrics (default: lozano_rl_nav_reward_tuning.objectives)")
    p.add_argument("--num-agents", type=int, default=None,
                   help="Agent count to train/eval every trial at (default: conf/config.yaml's num_agents, "
                        "currently 2). Each study is specific to one agent count -- a checkpoint trained at "
                        "one count can't be reused at another, so pick a distinct --name per count.")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--show", action="store_true", help="Also open the Pareto plot in a window")
    args = p.parse_args()

    config = load_config(args.config)
    tcfg = config[TUNING_KEY]
    objectives = args.objectives.split(",") if args.objectives else tcfg["objectives"]
    objective_directions(objectives)
    num_agents = args.num_agents if args.num_agents is not None else config.get("num_agents", 2)

    if not args.report_only:
        n_trials = args.trials or tcfg["n_trials"]
        iterations = args.iterations or tcfg["iterations"]
        print(f"Study '{args.name}': {n_trials} trials x {iterations} iterations each, "
              f"num_agents={num_agents}, objectives={objectives}")
        run_study(config, args.name, objectives, n_trials, iterations, num_agents)
    report(config, args.name, objectives, args.show)


if __name__ == "__main__":
    main()
