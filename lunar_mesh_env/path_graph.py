"""
Turns a one-pixel-wide path mask (e.g. DATA/gasworks/asphalt_mask.npy) into a graph of
junctions/endpoints joined by ordered pixel chains, and walks routes through it.

Used for rovers confined to fixed paths ("mushrs"): a route is a list of node ids, and
`route_polyline` returns the (x, y) pixel polyline to follow. Pixel (x, y) means
column, row, the same convention as the env's agent.x / agent.y.
"""

import numpy as np
import networkx as nx
from scipy import ndimage as ndi

_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def build_path_graph(mask: np.ndarray) -> nx.Graph:
    """Nodes: endpoints and junction clusters (attr `pos` = (x, y), float). Edges:
    attr `chain` = ordered list of (x, y) pixels from the lower node id to the higher
    (reversed on demand by route_polyline), `length` = polyline arc length."""
    mask = mask.astype(bool)
    deg = (ndi.convolve(mask.astype(int), np.ones((3, 3), int), mode="constant") - 1) * mask
    node_px = (deg == 1) | (deg >= 3)
    lab, n = ndi.label(node_px, structure=np.ones((3, 3)))
    g = nx.Graph()
    pix2node = {}
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        g.add_node(i, pos=(float(xs.mean()), float(ys.mean())))
        for y, x in zip(ys, xs):
            pix2node[(int(y), int(x))] = i

    h, w = mask.shape
    seen_edges = set()
    for (y0, x0), a in list(pix2node.items()):
        for dy, dx in _N8:
            y1, x1 = y0 + dy, x0 + dx
            if not (0 <= y1 < h and 0 <= x1 < w) or not mask[y1, x1]:
                continue
            if pix2node.get((y1, x1)) == a:
                continue
            chain, prev, cur = [(x0, y0)], (y0, x0), (y1, x1)
            b = None
            while True:
                chain.append((cur[1], cur[0]))
                if cur in pix2node:
                    b = pix2node[cur]
                    break
                nxt = [(cur[0] + ddy, cur[1] + ddx) for ddy, ddx in _N8
                       if 0 <= cur[0] + ddy < h and 0 <= cur[1] + ddx < w
                       and mask[cur[0] + ddy, cur[1] + ddx]
                       and (cur[0] + ddy, cur[1] + ddx) != prev
                       and (cur[0] + ddy, cur[1] + ddx) not in chain_set(chain)]
                if not nxt:
                    break
                # prefer 4-connected continuation when both are available
                nxt.sort(key=lambda p: abs(p[0] - cur[0]) + abs(p[1] - cur[1]))
                prev, cur = cur, nxt[0]
            if b is None:
                continue
            key = (min(a, b), max(a, b), len(chain), chain[1])
            rkey = (min(a, b), max(a, b), len(chain), chain[-2])
            if key in seen_edges or rkey in seen_edges:
                continue
            seen_edges.add(key)
            ordered = chain if a <= b else chain[::-1]
            lo, hi = min(a, b), max(a, b)
            arr = np.asarray(ordered, float)
            length = float(np.hypot(*np.diff(arr, axis=0).T).sum())
            eid = g.number_of_edges(lo, hi)
            if g.has_edge(lo, hi):
                # parallel branch between the same two nodes: keep the shorter,
                # callers that need both use the multigraph-free `chain` of the first
                if length >= g[lo][hi]["length"]:
                    continue
            g.add_edge(lo, hi, chain=ordered, length=length)
    return g


def chain_set(chain):
    return set((x, y) for x, y in chain[:-1])


def route_polyline(g: nx.Graph, nodes) -> np.ndarray:
    """(x, y) polyline walking node -> node along each edge's chain."""
    pts = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        e = g[a][b]
        chain = e["chain"] if a <= b else e["chain"][::-1]
        pts.extend(chain if not pts else chain[1:])
    return np.asarray(pts, float)


class ScriptedRoute:
    """A rover that follows a fixed polyline at a fixed speed instead of being planned.

    Position is a pure function of unwrapped arc length `s` travelled: `loop` wraps s
    around the (closed) polyline, `pingpong` reflects it at both ends. Goals sit every
    `goal_spacing` px of s ahead of the rover and count as reached once s passes them,
    so goal counts depend only on speed and spacing, not on the terrain."""

    def __init__(self, polyline, mode="pingpong", speed_scale=1.0, goal_spacing=40.0, phase=0.0):
        assert mode in ("loop", "pingpong"), f"unknown route mode {mode!r}"
        self.polyline = np.asarray(polyline, float)
        seg = np.hypot(*np.diff(self.polyline, axis=0).T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])
        self.mode, self.speed_scale, self.goal_spacing = mode, float(speed_scale), float(goal_spacing)
        # Where on the route the rover starts, as a fraction of its length: two rovers on the
        # same loop with different phases drive it staggered.
        self.start_s = float(phase) * self.length

    def point_at(self, s: float):
        if self.mode == "loop":
            u = s % self.length
        else:
            u = s % (2.0 * self.length)
            u = u if u <= self.length else 2.0 * self.length - u
        i = int(np.clip(np.searchsorted(self.cum, u, side="right") - 1, 0, len(self.cum) - 2))
        seg = self.cum[i + 1] - self.cum[i]
        f = 0.0 if seg <= 0 else (u - self.cum[i]) / seg
        p = self.polyline[i] + f * (self.polyline[i + 1] - self.polyline[i])
        return float(p[0]), float(p[1])
