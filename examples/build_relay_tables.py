"""
Precompute the compact link tables the standalone relay core (deploy/relay_node/relay_core.py)
needs, from a scenario's radio map: for each scripted route, the predicted RSSI between every
sample along the route and every candidate relay pixel, plus the relay <-> base-station links.
The rover then needs ~tens of MB instead of the 8.6 GB radio-map file.

Usage (run where the radio map lives):
    python examples/build_relay_tables.py --scenario conf/scenarios/gasworks_relay.yaml \
        --out deploy/relay_node/relay_tables_gasworks.npz
"""

import argparse
import json
import os
import sys
from datetime import datetime

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from lunar_mesh_env.algorithms import build_radio_model, hm_path, lookup_maps_path
from lunar_mesh_env.scenario import load_scenario


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="conf/scenarios/gasworks_relay.yaml")
    p.add_argument("--out", default="deploy/relay_node/relay_tables_gasworks.npz")
    p.add_argument("--stride", type=int, default=2, help="candidate relay pixels every `stride` px")
    p.add_argument("--ds", type=float, default=2.0, help="px between samples along each route")
    args = p.parse_args()

    scn = load_scenario(args.scenario)
    assert scn["scripted_paths"], "scenario has no scripted routes"
    hm = np.load(hm_path(scn["map"]))
    rm = build_radio_model(hm, lookup_maps_path(scn["map"]))
    maps, cal = rm.maps, float(rm.calibration_offset_db)
    H, W = hm.shape
    bx, by = (int(round(v)) for v in scn["bs_pos"])
    st = args.stride

    # A link only carries data above the 5.8 GHz rate table's -82 dBm cutoff unless a low-rate tier
    # is configured (see relay_planner.usable_link_threshold).
    thr = scn["min_dbm_threshold"] if scn["min_dbm_threshold"] is not None else -82.0
    usable_thr = thr if scn.get("low_rate_mbps") else max(thr, -82.0)

    out = {"height": hm.astype(np.float32),
           "free": (scn["free_mask"] if scn["free_mask"] is not None else np.ones_like(hm, bool)),
           "bs_up": (maps[:, :, by, bx].astype(np.float32) + cal)[::st, ::st].astype(np.float16),
           "bs_dn": (maps[by, bx].astype(np.float32) + cal)[::st, ::st].astype(np.float16)}
    meta = {"stride": st, "usable_thr": usable_thr, "min_dbm_threshold": thr, "bs_xy": [bx, by],
            "map": scn["map"], "scenario": args.scenario, "created": datetime.now().isoformat(timespec="seconds"),
            "routes": {}, "agents": {}}

    # one table set per distinct polyline (the two mushrs share the hill loop)
    seen = {}
    for aid, route in scn["scripted_paths"].items():
        key = route.polyline.tobytes()
        if key not in seen:
            seen[key] = f"route{len(seen)}"
            name, n_closed = seen[key], int(route.length // args.ds)
            n = n_closed if route.mode == "loop" else n_closed + 1
            s_i = np.arange(n) * args.ds
            pts = np.array([route.point_at(s) for s in s_i], dtype=np.float32)
            qx = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
            qy = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
            out[f"{name}_pts"] = pts
            out[f"{name}_direct"] = np.array([float(maps[y, x, by, bx]) for x, y in zip(qx, qy)], np.float32) + cal
            out[f"{name}_hears"] = np.stack([maps[y, x][::st, ::st].astype(np.float32) + cal
                                             for x, y in zip(qx, qy)]).astype(np.float16)
            out[f"{name}_heard"] = np.stack([maps[::st, ::st, y, x].astype(np.float32) + cal
                                             for x, y in zip(qx, qy)]).astype(np.float16)
            meta["routes"][name] = {"mode": route.mode, "length": route.length, "ds": args.ds,
                                    "nominal_speed_pps": 4.0 * route.speed_scale / 20.0}   # 4 px per 20 s step
        meta["agents"][aid] = seen[route.polyline.tobytes()]

    out["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    size = os.path.getsize(args.out) / 1e6
    print(f"wrote {args.out}  ({size:.1f} MB)  routes={list(meta['routes'])}  agents={meta['agents']}  "
          f"usable_thr={usable_thr}")


if __name__ == "__main__":
    main()
