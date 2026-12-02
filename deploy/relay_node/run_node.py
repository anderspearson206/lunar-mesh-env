"""
Dry-run node for the cube rover's relay planner. It reads messages, runs relay_core, and LOGS the
recommended target; it contains no motor or actuation code and never writes to any controller.

Input: JSON lines from --source, one of
    stdin | a file path | udp:<port> | serial:<device>[@baud]      (serial needs pyserial)
Messages (grid px: x = column, y = row, y grows southward; "t" in seconds, optional):
    {"type": "own",   "x": 130, "y": 100}                              the relay's own position
    {"type": "mushr", "id": "rover_0", "x": 93, "y": 91}               a scripted rover's position
    {"type": "rssi",  "kind": "mushr_to_relay", "id": "rover_0", "rssi": -88}   relay heard a mushr
    {"type": "rssi",  "kind": "bs_to_relay", "rssi": -75}              relay heard the base station
    {"type": "rssi",  "kind": "mushr_to_bs", "id": "rover_0", "rssi": -90}      BS heard a mushr
Position messages may carry east/north metres as "e"/"n" instead of x/y; they are converted with
--origin-grid (grid pixel of the ENU origin, default 128,128: ASSUMED, to be set once the real
georeference is known).

ESP32 peer messages (assumed format, to be confirmed against the real serial output):
    {"from": "rover_0", "x": 93, "y": 91, "rssi": -88}   -> mushr position + relay-heard RSSI
    {"from": "bs", "rssi": -75}                          -> bs_to_relay RSSI
See parse_esp32.

Output: one JSON line per --period seconds on stdout (and --log): target, score, bias, bearing/
distance to the target, and "dry_run": true.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relay_core import RelayCore, bearing_and_distance  # noqa: E402


def parse_esp32(msg):
    """Assumed ESP32 peer message -> list of node events (see module docstring)."""
    src = msg.get("from")
    if src is None:
        return []
    if src == "bs":
        return [{"type": "rssi", "kind": "bs_to_relay", "rssi": msg["rssi"]}] if "rssi" in msg else []
    ev = []
    if "x" in msg and "y" in msg:
        ev.append({"type": "mushr", "id": src, "x": msg["x"], "y": msg["y"]})
    if "rssi" in msg:
        ev.append({"type": "rssi", "kind": "mushr_to_relay", "id": src, "rssi": msg["rssi"]})
    return ev


class Node:
    def __init__(self, tables, origin_grid=(128.0, 128.0), **core_kwargs):
        self.core = RelayCore(tables, **core_kwargs)
        self.origin_grid = origin_grid
        self.own = None
        self.last_t = 0.0

    def _xy(self, ev):
        if "x" in ev and "y" in ev:
            return (float(ev["x"]), float(ev["y"]))
        if "e" in ev and "n" in ev:
            return (self.origin_grid[0] + float(ev["e"]), self.origin_grid[1] - float(ev["n"]))
        return None

    def handle(self, ev, now=None):
        t = float(ev.get("t", now if now is not None else time.time()))
        self.last_t = t
        kind = ev.get("type")
        if kind == "own":
            self.own = self._xy(ev)
        elif kind == "mushr" and self._xy(ev) is not None:
            self.core.observe_mushr(t, ev["id"], self._xy(ev))
        elif kind == "rssi":
            self.core.add_measurement(ev["kind"], ev["rssi"], mushr_id=ev.get("id"), relay_xy=self.own)

    def tick(self):
        """Decision record, or None until the relay's position and a mushr have been seen."""
        if self.own is None or not any(tr.obs for tr in self.core.tracks.values()):
            return None
        d = self.core.update(self.own)
        bearing, dist = bearing_and_distance(self.own, d.target)
        return {"t": self.last_t, "dry_run": True, "own": list(self.own), "target": list(d.target),
                "score": round(d.score, 3), "retargeted": d.retargeted, "bias_db": round(d.bias_db, 2),
                "n_measurements": d.n_measurements, "bearing_deg": round(bearing, 1),
                "distance_m": round(dist, 1), "mushrs": d.mushrs}


def _lines(source):
    if source == "stdin":
        yield from sys.stdin
    elif source.startswith("udp:"):
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", int(source[4:])))
        while True:
            yield s.recvfrom(65535)[0].decode(errors="replace")
    elif source.startswith("serial:"):
        import serial   # pyserial
        dev, _, baud = source[7:].partition("@")
        port = serial.Serial(dev, int(baud or 115200), timeout=1)
        while True:
            line = port.readline().decode(errors="replace")
            if line:
                yield line
    else:
        with open(source) as f:
            yield from f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "relay_tables_gasworks.npz"))
    p.add_argument("--source", default="stdin")
    p.add_argument("--esp32", action="store_true", help="interpret lines as ESP32 peer messages (parse_esp32)")
    p.add_argument("--period", type=float, default=20.0, help="seconds between decisions (the sim's step)")
    p.add_argument("--origin-grid", default="128,128", help="grid pixel x,y of the ENU origin (ASSUMED)")
    p.add_argument("--log", default=None, help="also append decisions to this file")
    args = p.parse_args()

    node = Node(args.tables, origin_grid=tuple(float(v) for v in args.origin_grid.split(",")))
    log = open(args.log, "a") if args.log else None
    next_t = 0.0
    for line in _lines(args.source):
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        for ev in (parse_esp32(msg) if args.esp32 else [msg]):
            node.handle(ev)
        now = node.last_t
        if now >= next_t:
            rec = node.tick()
            if rec is not None:
                out = json.dumps(rec)
                print(out, flush=True)
                if log:
                    log.write(out + "\n")
                    log.flush()
            next_t = now + args.period


if __name__ == "__main__":
    main()
