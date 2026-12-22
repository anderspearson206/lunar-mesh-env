"""
Re-solve the routing oracle offline from a benchmark run's saved traces.

A benchmark run with --oracle saves every episode's contact trace to
<run_dir>/traces/<alg>__<map>__<seed>.npz. This script recomputes the max-flow
bounds from those traces (e.g. at another TTL, or with the min-delay stage)
without rerunning any episode, joins them with episodes.csv, and prints the mean
of per-map means per algorithm.

    python examples/flow_oracle.py --run-dir results/benchmark/<run>
    python examples/flow_oracle.py --run-dir results/benchmark/<run> --ttl 25 --modes nottl,fd,airtime,delay

Writes <run_dir>/oracle[_ttl<T>].csv. See docs/flow_oracle.md.
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lunar_mesh_env.algorithms import build_radio_model, hm_path, lookup_maps_path  # noqa: E402
from lunar_mesh_env.flow_oracle import ContactTrace, run_oracle  # noqa: E402


def _safe(name):
    return name.replace(":", "_").replace("/", "_")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--ttl", type=int, default=None, help="Override the recorded TTL")
    p.add_argument("--modes", type=str, default="nottl,fd,airtime")
    args = p.parse_args()
    modes = tuple(args.modes.split(","))

    episodes = {}
    ep_path = os.path.join(args.run_dir, "episodes.csv")
    if os.path.exists(ep_path):
        with open(ep_path, newline="") as f:
            for r in csv.DictReader(f):
                episodes[(_safe(r["algorithm"]), r["map_name"], r["seed"])] = r

    files = sorted(glob.glob(os.path.join(args.run_dir, "traces", "*.npz")))
    if not files:
        sys.exit(f"no traces under {args.run_dir}/traces (run the benchmark with --oracle)")
    by_map = {}
    for path in files:
        alg, map_name, seed = os.path.basename(path)[:-4].split("__")
        by_map.setdefault(map_name, []).append((alg, seed, path))

    rows = []
    for map_name, items in by_map.items():
        radio = build_radio_model(np.load(hm_path(map_name)), lookup_maps_path(map_name))
        for alg, seed, path in items:
            trace = ContactTrace.load_npz(path)
            cols = run_oracle(trace, radio, modes=modes, ttl=args.ttl)
            ep = episodes.get((alg, map_name, seed), {})
            unique = float(ep.get("unique_packets", "nan"))
            row = {"algorithm": ep.get("algorithm", alg), "map_name": map_name, "seed": seed,
                   "ttl": args.ttl if args.ttl is not None else trace.ttl, "unique_packets": unique, **cols}
            for k, ub in (("routing_efficiency", "oracle_ub_fd"), ("routing_efficiency_airtime", "oracle_ub_airtime")):
                row[k] = unique / cols[ub] if cols.get(ub) else float("nan")
            rows.append(row)
            print(f"{map_name} {seed} {row['algorithm']}: unique={unique:.0f} "
                  + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in cols.items()))
        del radio

    out = os.path.join(args.run_dir, f"oracle{'' if args.ttl is None else f'_ttl{args.ttl}'}.csv")
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("\nMean of per-map means:")
    metrics = [m for m in ("unique_packets", "oracle_ub_fd", "routing_efficiency", "oracle_ub_airtime",
                           "routing_efficiency_airtime", "oracle_ub_nottl", "oracle_cut_bs_frac",
                           "oracle_min_mean_delay") if m in cols]
    print("algorithm".ljust(40) + "".join(m[:18].rjust(20) for m in metrics))
    for alg in dict.fromkeys(r["algorithm"] for r in rows):
        line = alg.ljust(40)
        for m in metrics:
            pm = {}
            for r in rows:
                if r["algorithm"] == alg and not np.isnan(float(r[m])):
                    pm.setdefault(r["map_name"], []).append(float(r[m]))
            line += (f"{np.mean([np.mean(v) for v in pm.values()]):.3f}" if pm else "n/a").rjust(20)
        print(line)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
