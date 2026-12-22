"""Run a benchmark spec on an explicit (maps, seeds) subset of the TRAIN split, e.g. to collect
GNN-router imitation data:  --spec "astar_lat_gnn:c=80:collect=<dir>".
Writes episodes.csv (+ summary) to a normal benchmark run dir."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import resolve_scenario, load_config, DEFAULT_CONFIG_PATH, DEFAULT_ASTAR_CFG  # noqa: E402
from lunar_mesh_env.benchmark import run_benchmark, make_meta, save_run, new_run_dir, write_episodes  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--maps", required=True, help="comma list of train map names")
    p.add_argument("--seeds", required=True, help="comma list of base seeds")
    p.add_argument("--num-agents", type=int, default=7)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--name", default="gnncollect")
    a = p.parse_args()
    config = load_config(DEFAULT_CONFIG_PATH)
    scn = resolve_scenario(config, "train", False, a.steps, None, a.num_agents, False, None)
    maps = a.maps.split(",")
    assert set(maps) <= set(scn["maps"]), f"not train maps: {set(maps) - set(scn['maps'])}"
    scn["maps"], scn["seeds"] = maps, [int(s) for s in a.seeds.split(",")]
    print(f"Scenario: {scn}\nSpec: {a.spec}", flush=True)
    run_dir = new_run_dir(config, a.name)
    rows, algs = run_benchmark(scn, [a.spec], astar_cfg={**DEFAULT_ASTAR_CFG, **config.get("astar", {})},
                               mpc_cfg=dict(config.get("mpc", {})), run_dir=run_dir,
                               on_map_done=lambda r: write_episodes(r, os.path.join(run_dir, "episodes.csv")))
    save_run(run_dir, rows, make_meta(scn, algs, DEFAULT_ASTAR_CFG, {}, config, []))
    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
