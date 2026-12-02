"""Standalone relay core (deploy/relay_node): route tracking, relay choice, RSSI bias correction, node I/O.

Uses a synthetic distance-based radio model on a 128x128 grid (no radio-map file needed)."""

import json
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "deploy", "relay_node"))

from relay_core import RelayCore, bearing_and_distance  # noqa: E402
from run_node import Node, parse_esp32  # noqa: E402

N, STRIDE, DS = 128, 2, 2.0
BS = (12.0, 110.0)
LOOP = np.array([(30, 30), (100, 30), (100, 100), (30, 100), (30, 30)], float)   # closed square, 280 px
THR = -82.0


def rssi_model(d):
    return -40.0 - 0.6 * d       # -82 dBm at 70 px


def _dist(ax, ay, bx, by):
    return np.hypot(np.asarray(ax) - bx, np.asarray(ay) - by)


def make_tables(path):
    seg = np.hypot(*np.diff(LOOP, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    n = int(length // DS)
    s = np.arange(n) * DS
    pts = np.stack([np.interp(s, cum, LOOP[:, 0]), np.interp(s, cum, LOOP[:, 1])], axis=1).astype(np.float32)
    xs = np.arange(0, N, STRIDE)
    X, Y = np.meshgrid(xs, xs)
    hears = np.stack([rssi_model(_dist(X, Y, q[0], q[1])) for q in pts]).astype(np.float16)
    direct = np.array([rssi_model(_dist(q[0], q[1], *BS)) for q in pts], np.float32)
    meta = {"stride": STRIDE, "usable_thr": THR, "bs_xy": list(BS), "map": "synthetic",
            "routes": {"route0": {"mode": "loop", "length": length, "ds": DS, "nominal_speed_pps": 0.2}},
            "agents": {"rover_0": "route0", "rover_1": "route0"}}
    np.savez_compressed(
        path, height=np.zeros((N, N), np.float32), free=np.ones((N, N), bool),
        bs_up=rssi_model(_dist(X, Y, *BS)).astype(np.float16), bs_dn=rssi_model(_dist(X, Y, *BS)).astype(np.float16),
        route0_pts=pts, route0_hears=hears, route0_heard=hears, route0_direct=direct, meta=np.array(json.dumps(meta)))
    return length


@pytest.fixture()
def tables(tmp_path):
    p = tmp_path / "tables.npz"
    make_tables(p)
    return str(p)


def point_on_loop(s):
    seg = np.hypot(*np.diff(LOOP, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = s % cum[-1]
    return (float(np.interp(s, cum, LOOP[:, 0])), float(np.interp(s, cum, LOOP[:, 1])))


def test_route_index_wraps_on_a_loop(tables):
    core = RelayCore(tables)
    r = core.T.routes["route0"]
    assert r.index_at(37.0) == r.index_at(37.0 + r.length)
    assert r.index_at(-DS) == len(r.pts) - 1


def test_velocity_is_recovered_across_the_loop_seam(tables):
    core = RelayCore(tables)
    v, L = 0.3, core.T.routes["route0"].length
    for k in range(60):                     # 60 * 20 s * 0.3 px/s = 360 px > one lap: crosses the seam
        core.observe_mushr(k * 20.0, "rover_0", point_on_loop(250.0 + v * k * 20.0))
    assert core.tracks["rover_0"].velocity() == pytest.approx(v, rel=0.05)
    assert 360 > L


def test_velocity_defaults_to_nominal_with_little_data(tables):
    core = RelayCore(tables)
    core.observe_mushr(0.0, "rover_0", point_on_loop(10.0))
    assert core.tracks["rover_0"].velocity() == pytest.approx(0.2)


def test_relay_target_bridges_a_mushr_the_base_station_cannot_hear(tables):
    core = RelayCore(tables, margin_db=4.0)
    far = point_on_loop(140.0)              # a corner far from the BS (more than 70 px away)
    assert _dist(*far, *BS) > 70
    core.observe_mushr(0.0, "rover_0", far)
    core.observe_mushr(0.0, "rover_1", far)
    d = core.update(relay_xy=(60.0, 60.0))
    tx, ty = d.target
    link_range = (abs(THR) - 40.0) / 0.6 - 4.0 / 0.6     # range with the 4 dB margin
    assert d.score > 0.5
    assert _dist(tx, ty, *BS) < link_range               # relay can reach the BS ...
    assert _dist(tx, ty, *far) < link_range              # ... and the mushr


def test_no_relay_needed_when_the_mushrs_are_already_in_range(tables):
    core = RelayCore(tables)
    near = (BS[0] + 20.0, BS[1] - 10.0)
    core.observe_mushr(0.0, "rover_0", near)
    core.observe_mushr(0.0, "rover_1", near)
    assert core.score((60.0, 60.0)).min() >= 0.0          # direct links count as connected everywhere
    assert core.update((60.0, 60.0)).score >= 0.99


def test_bias_recovers_a_constant_offset_and_is_clipped(tables):
    core = RelayCore(tables, bias_min_samples=5, bias_clip_db=15.0)
    core.observe_mushr(0.0, "rover_0", point_on_loop(10.0))
    relay = (50.0, 50.0)
    pred = rssi_model(_dist(*point_on_loop(10.0), *relay))
    for i in range(3):
        core.add_measurement("mushr_to_relay", pred + 8.0, "rover_0", relay)
    assert core.bias_db == 0.0                            # not enough samples yet
    for i in range(10):
        core.add_measurement("mushr_to_relay", pred + 8.0, "rover_0", relay)
    assert core.bias_db == pytest.approx(8.0, abs=0.2)
    for i in range(40):
        core.add_measurement("mushr_to_relay", pred + 40.0, "rover_0", relay)
    assert core.bias_db == 15.0                           # clipped


def test_positive_bias_makes_more_links_usable(tables):
    core = RelayCore(tables)
    core.observe_mushr(0.0, "rover_0", point_on_loop(140.0))
    assert core.score((60.0, 60.0), bias=10.0).max() >= core.score((60.0, 60.0), bias=0.0).max()
    assert core.score((60.0, 60.0), bias=-10.0).max() <= core.score((60.0, 60.0), bias=0.0).max()


def test_unevaluable_measurement_is_ignored(tables):
    core = RelayCore(tables)
    assert core.add_measurement("mushr_to_relay", -80.0, "rover_0", (50, 50)) is None   # mushr never seen
    assert core.add_measurement("mushr_to_relay", -80.0, "rover_9", (50, 50)) is None   # unknown id
    assert len(core._residuals) == 0


def test_bearing_points_north_for_decreasing_row():
    b, d = bearing_and_distance((100, 100), (100, 60))
    assert b == pytest.approx(0.0) and d == pytest.approx(40.0)
    b, _ = bearing_and_distance((100, 100), (140, 100))
    assert b == pytest.approx(90.0)


def test_esp32_message_parsing():
    assert parse_esp32({"from": "rover_0", "x": 5, "y": 6, "rssi": -88}) == [
        {"type": "mushr", "id": "rover_0", "x": 5, "y": 6},
        {"type": "rssi", "kind": "mushr_to_relay", "id": "rover_0", "rssi": -88}]
    assert parse_esp32({"from": "bs", "rssi": -75}) == [{"type": "rssi", "kind": "bs_to_relay", "rssi": -75}]
    assert parse_esp32({"hello": 1}) == []


def test_node_waits_for_data_then_logs_a_dry_run_decision(tables):
    node = Node(tables)
    assert node.tick() is None
    node.handle({"type": "own", "x": 60, "y": 60, "t": 0.0})
    assert node.tick() is None                            # still no mushr
    node.handle({"type": "mushr", "id": "rover_0", "x": point_on_loop(140.0)[0], "y": point_on_loop(140.0)[1], "t": 0.0})
    rec = node.tick()
    assert rec["dry_run"] is True and len(rec["target"]) == 2 and "bearing_deg" in rec
    json.dumps(rec)                                       # loggable


def test_node_converts_enu_with_the_assumed_origin(tables):
    node = Node(tables, origin_grid=(128.0, 128.0))
    node.handle({"type": "own", "e": -28.0, "n": 68.0})   # x = 128-28, y = 128-68
    assert node.own == (100.0, 60.0)


def test_core_module_needs_only_numpy_and_scipy():
    """The rover has numpy + scipy but no torch: relay_core may import nothing else third-party."""
    import ast
    tree = ast.parse(open(os.path.join(REPO_ROOT, "deploy", "relay_node", "relay_core.py")).read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module.split(".")[0])
    assert mods <= {"json", "collections", "dataclasses", "numpy", "scipy"}, mods
