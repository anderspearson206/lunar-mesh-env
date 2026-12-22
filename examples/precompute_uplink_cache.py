"""Fill results/uplink_cache/ with the uplink RSSI column (radio_model.maps[:, :, by, bx], raw,
before calibration) for every (map, BS position) a lattice-nav Lozano DQN training can draw:
the given maps x seeds.train layouts x fleet sizes. LunarRoverMeshLozanoLatticeEnv reads it
instead of the 8.6 GB radio-map file. Usage:
  python examples/precompute_uplink_cache.py [--maps hm_0,hm_1,...] [--agents 3,7,10,15]"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lunar_mesh_env.algorithms import build_env, build_radio_model, hm_path, lookup_maps_path, load_config
from lunar_mesh_env.marl_env_lozano import LunarRoverMeshLozanoLatticeEnv

ap = argparse.ArgumentParser()
ap.add_argument("--maps", default=",".join(f"hm_{i}" for i in range(26)))
ap.add_argument("--agents", default="3,7,10,15")
a = ap.parse_args()
seeds = load_config().get("seeds", {}).get("train", [19])
os.makedirs(LunarRoverMeshLozanoLatticeEnv.UPLINK_CACHE_DIR, exist_ok=True)
for m in a.maps.split(","):
    rm = build_radio_model(np.load(hm_path(m)), lookup_maps_path(m))
    todo = {}
    for n in map(int, a.agents.split(",")):
        for s in seeds:
            env = build_env(m, rm, LunarRoverMeshLozanoLatticeEnv, n, seed=s)
            env.reset(seed=s)
            todo[env._uplink_cache_path()] = (int(round(env.base_station.x)), int(round(env.base_station.y)))
    for path, (bx, by) in sorted(todo.items(), key=lambda kv: (kv[1][1], kv[1][0])):
        if os.path.exists(path):
            continue
        t = time.time()
        col = np.ascontiguousarray(rm.maps[:, :, by, bx], dtype=np.float32)
        tmp = path + ".tmp.npy"
        np.save(tmp, col); os.replace(tmp, path)
        print(f"{m} bs=({bx},{by}) {time.time() - t:.1f}s", flush=True)
    print(f"{m}: {len(todo)} BS positions", flush=True)
