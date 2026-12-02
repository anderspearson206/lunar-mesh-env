"""
Loads a scenario YAML (see conf/scenarios/gasworks.yaml) into the env kwargs that
describe it: fixed BS position, rovers confined to fixed routes ("mushrs"), and an
optional mask of terrain the free-roaming rovers' starts/goals may land on.
"""

import os

import numpy as np
import yaml

from .path_graph import ScriptedRoute, build_path_graph, route_polyline

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def load_scenario(path):
    """Returns {"map", "num_agents", "bs_pos", "scripted_paths", "free_mask", "agent_sectors", "relay_agents",
    "min_dbm_threshold", "low_rate_mbps", "ttl"}; all but map/num_agents are env constructor kwargs (any may be None)."""
    with open(_abs(path)) as f:
        cfg = yaml.safe_load(f)

    scripted = None
    if cfg.get("scripted"):
        graph = build_path_graph(np.load(_abs(cfg["path_mask"])))
        scripted = {}
        for aid, spec in cfg["scripted"].items():
            scripted[aid] = ScriptedRoute(
                route_polyline(graph, spec["route"]), mode=spec.get("mode", "pingpong"),
                speed_scale=spec.get("speed_scale", 1.0), goal_spacing=spec.get("goal_spacing", 40.0),
                phase=spec.get("phase", 0.0))

    free_mask = None
    if cfg.get("free_min_height") is not None:
        free_mask = np.load(_abs(cfg["hm"])) > float(cfg["free_min_height"])

    bs = cfg.get("bs_pos")
    sectors = {aid: tuple(float(v) for v in box) for aid, box in (cfg.get("agent_sectors") or {}).items()} or None
    return {"map": cfg.get("map"), "num_agents": cfg.get("num_agents"),
            "bs_pos": tuple(bs) if bs else None, "scripted_paths": scripted, "free_mask": free_mask,
            "agent_sectors": sectors, "relay_agents": list(cfg.get("relay_agents") or []) or None,
            "min_dbm_threshold": cfg.get("min_dbm_threshold"), "low_rate_mbps": cfg.get("low_rate_mbps"),
            "ttl": cfg.get("ttl")}
