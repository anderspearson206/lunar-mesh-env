"""
Standalone relay core for the cube rover: decides WHERE the relay should be so the scripted rovers
("mushrs") stay connected to the base station. numpy + scipy only (no torch, no radio-map file).

It reads the compact link tables written by examples/build_relay_tables.py, which hold the radio
map's predicted RSSI for the mushr routes. Each tick it
  1. projects every mushr's reported position onto its route and estimates its direction/speed,
  2. predicts where each mushr will be over the next `horizon_s` seconds,
  3. scores every candidate relay pixel by the fraction of predicted (mushr, time) samples that are
     BS-connected, directly or through a one-hop relay there (same rules and travel-time accounting
     as lunar_mesh_env/relay_planner.py),
  4. keeps its current target unless a clearly better one appears,
and returns the target pixel. It does NOT drive anything: motion is the caller's job.

Measured RSSI (from the ESP32 mesh) corrects the map: `add_measurement` compares each reading with
the table's prediction for the same pair of positions, and the median residual becomes a single dB
bias applied to every predicted link (this also absorbs a constant radio-hardware offset).

Coordinates are the grid's: x = column, y = row, 1 px = 1 m; y increases southward.
Limitations: loop routes are fully supported; ping-pong routes assume a constant travel direction
between observations (reflecting at the ends), so near a turn-around the prediction is rough.
"""

import json
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


@dataclass
class Route:
    name: str
    mode: str                 # "loop" | "pingpong"
    length: float             # px of route (loop: closed length)
    ds: float                 # px between table samples
    pts: np.ndarray           # (n, 2) sample positions, sample i at arc length i * ds
    hears: np.ndarray         # (n, Hs, Ws) RSSI at pixel p from a transmitter at sample i
    heard: np.ndarray         # (n, Hs, Ws) RSSI at sample i from a transmitter at pixel p
    direct: np.ndarray        # (n,) RSSI at the BS from a transmitter at sample i
    nominal_speed_pps: float  # px per second the mushr is expected to move
    agents: list = field(default_factory=list)

    def project(self, xy):
        """(arc length, distance off the route) of the nearest table sample to xy."""
        d = np.hypot(self.pts[:, 0] - xy[0], self.pts[:, 1] - xy[1])
        i = int(np.argmin(d))
        return i * self.ds, float(d[i])

    def index_at(self, s):
        n = len(self.pts)
        if self.mode == "loop":
            return int(round((s % self.length) / self.ds)) % n
        u = s % (2.0 * self.length)
        u = u if u <= self.length else 2.0 * self.length - u
        return int(min(round(u / self.ds), n - 1))


class LinkTables:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.stride = int(self.meta["stride"])
        self.usable_thr = float(self.meta["usable_thr"])
        self.bs_xy = tuple(self.meta["bs_xy"])
        self.height = z["height"]
        self.free = z["free"]
        self.bs_up = z["bs_up"]       # RSSI at the BS from a transmitter at pixel p
        self.bs_dn = z["bs_dn"]       # RSSI at pixel p from a transmitter at the BS
        self.routes, self.route_of = {}, dict(self.meta["agents"])
        for name, r in self.meta["routes"].items():
            self.routes[name] = Route(
                name=name, mode=r["mode"], length=float(r["length"]), ds=float(r["ds"]),
                pts=z[f"{name}_pts"], hears=z[f"{name}_hears"], heard=z[f"{name}_heard"],
                direct=z[f"{name}_direct"], nominal_speed_pps=float(r["nominal_speed_pps"]),
                agents=[a for a, rn in self.route_of.items() if rn == name])


class _Track:
    """Unwrapped arc-length history of one mushr along its route."""

    def __init__(self, route, window_s):
        self.route, self.window_s = route, window_s
        self.obs = deque()            # (t, unwrapped s)
        self.last_xy = None

    def add(self, t, xy):
        s, _ = self.route.project(xy)
        if self.obs and self.route.mode == "loop":
            prev = self.obs[-1][1]
            delta = (s - prev + self.route.length / 2.0) % self.route.length - self.route.length / 2.0
            s = prev + delta
        self.obs.append((t, s))
        self.last_xy = xy
        while self.obs and t - self.obs[0][0] > self.window_s:
            self.obs.popleft()

    def velocity(self, min_span_s=45.0):
        """px/s along the route (signed), from a straight-line fit; nominal forward if too little data."""
        if len(self.obs) >= 3 and self.obs[-1][0] - self.obs[0][0] >= min_span_s:
            t, s = np.array(self.obs).T
            return float(np.polyfit(t - t[0], s, 1)[0])
        return self.route.nominal_speed_pps

    def arc_now(self):
        return self.obs[-1][1]


@dataclass
class Decision:
    target: tuple
    score: float
    bias_db: float
    n_measurements: int
    mushrs: dict
    retargeted: bool


class RelayCore:
    def __init__(self, tables, *, horizon_s=960.0, sample_s=80.0, relay_speed_pps=0.2,
                 margin_db=4.0, robust_radius=0.0, hysteresis=0.03, plateau=0.01,
                 track_window_s=240.0, bias_window=30, bias_min_samples=5, bias_clip_db=15.0):
        self.T = tables if isinstance(tables, LinkTables) else LinkTables(tables)
        self.horizon_s, self.sample_s = float(horizon_s), float(sample_s)
        self.relay_speed_pps = float(relay_speed_pps)
        self.margin_db, self.robust_radius = float(margin_db), float(robust_radius)
        self.hysteresis, self.plateau = float(hysteresis), float(plateau)
        self.bias_min_samples, self.bias_clip_db = int(bias_min_samples), float(bias_clip_db)
        self.tracks = {aid: _Track(self.T.routes[rn], track_window_s) for aid, rn in self.T.route_of.items()}
        self._residuals = deque(maxlen=int(bias_window))
        self.target, self._target_score = None, None
        st = self.T.stride
        h, w = self.T.height.shape
        self.xs, self.ys = np.arange(0, w, st), np.arange(0, h, st)
        self.X, self.Y = np.meshgrid(self.xs, self.ys)

    # ------------------------------------------------------------------ inputs
    def observe_mushr(self, t, agent_id, xy):
        """Latest reported position (grid px) of a scripted rover."""
        if agent_id in self.tracks:
            self.tracks[agent_id].add(t, xy)

    def _cell(self, xy):
        st = self.T.stride
        h, w = self.T.bs_up.shape
        return (int(np.clip(round(xy[1] / st), 0, h - 1)), int(np.clip(round(xy[0] / st), 0, w - 1)))

    def add_measurement(self, kind, rssi, mushr_id=None, relay_xy=None):
        """One measured RSSI (dBm) compared with the map's prediction for the same link.
        kinds: 'mushr_to_relay' (relay heard a mushr; needs mushr_id and relay_xy), 'bs_to_relay'
        (relay heard the BS; needs relay_xy), 'mushr_to_bs' (the BS heard a mushr; needs mushr_id).
        Returns the residual (measured - predicted) or None if it can't be evaluated."""
        pred = None
        if kind == "bs_to_relay" and relay_xy is not None:
            pred = float(self.T.bs_dn[self._cell(relay_xy)])
        elif kind in ("mushr_to_relay", "mushr_to_bs") and mushr_id in self.tracks and self.tracks[mushr_id].obs:
            tr = self.tracks[mushr_id]
            k = tr.route.index_at(tr.arc_now())
            if kind == "mushr_to_bs":
                pred = float(tr.route.direct[k])
            elif relay_xy is not None:
                pred = float(tr.route.hears[k][self._cell(relay_xy)])
        if pred is None:
            return None
        self._residuals.append(float(rssi) - pred)
        return self._residuals[-1]

    @property
    def bias_db(self):
        if len(self._residuals) < self.bias_min_samples:
            return 0.0
        return float(np.clip(np.median(self._residuals), -self.bias_clip_db, self.bias_clip_db))

    # ----------------------------------------------------------------- scoring
    def score(self, relay_xy, bias=None):
        """score[iy, ix] in [0, 1] for a relay at (xs[ix], ys[iy]), from the mushrs' predicted motion."""
        bias = self.bias_db if bias is None else bias
        thr, link_thr = self.T.usable_thr, self.T.usable_thr + self.margin_db
        bs_up_ok = self.T.bs_up.astype(np.float32) + bias > link_thr
        tau = np.hypot(self.X - relay_xy[0], self.Y - relay_xy[1]) / self.relay_speed_pps   # s to reach p
        k = 2 * int(round(self.robust_radius / self.T.stride)) + 1
        score, n = np.zeros(self.X.shape), 0
        for tr in self.tracks.values():
            if not tr.obs:
                continue
            v, s0 = tr.velocity(), tr.arc_now()
            for t in np.arange(0.0, self.horizon_s + 1e-9, self.sample_s):
                i = tr.route.index_at(s0 + v * t)
                n += 1
                if float(tr.route.direct[i]) + bias > thr:
                    score += 1.0
                    continue
                hears = tr.route.hears[i].astype(np.float32) + bias > link_thr
                heard = tr.route.heard[i].astype(np.float32) + bias > link_thr
                relayed = (hears | heard) & bs_up_ok
                if k > 1:
                    relayed = ndi.uniform_filter(relayed.astype(float), size=k, mode="nearest")
                score += relayed * (t >= tau)
        return score / max(n, 1)

    # ---------------------------------------------------------------- decision
    def update(self, relay_xy):
        """Choose the target pixel for a relay currently at relay_xy (grid px)."""
        score = np.where(self.T.free[np.ix_(self.ys, self.xs)], self.score(relay_xy), -1.0)
        best = float(score.max())
        retargeted = False
        cur = None
        if self.target is not None:
            cy = min(int(round(self.target[1] / self.T.stride)), score.shape[0] - 1)
            cx = min(int(round(self.target[0] / self.T.stride)), score.shape[1] - 1)
            cur = float(score[cy, cx])
        if self.target is None or cur < best - self.hysteresis:
            iy, ix = np.nonzero(score >= best - self.plateau)
            j = int(np.argmin(np.hypot(self.xs[ix] - relay_xy[0], self.ys[iy] - relay_xy[1])))
            self.target = (float(self.xs[ix[j]]), float(self.ys[iy[j]]))
            cur, retargeted = float(score[iy[j], ix[j]]), True
        self._target_score = cur
        return Decision(self.target, cur, self.bias_db, len(self._residuals),
                        {a: {"arc_s": t.arc_now(), "v_pps": t.velocity()} for a, t in self.tracks.items() if t.obs},
                        retargeted)


def bearing_and_distance(own_xy, target_xy):
    """Compass bearing (deg clockwise from north, grid y grows southward) and distance (px = m)."""
    dx, dy = target_xy[0] - own_xy[0], target_xy[1] - own_xy[1]
    return float(np.degrees(np.arctan2(dx, -dy)) % 360.0), float(np.hypot(dx, dy))
